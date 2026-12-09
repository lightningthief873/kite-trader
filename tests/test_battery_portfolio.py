"""Battery Layer 2: portfolio engine, strategy wrappers, random baselines, walk-forward and
an end-to-end tournament on synthetic caches (no network)."""

from __future__ import annotations

import itertools
import math
from datetime import date, datetime, time, timedelta
from decimal import Decimal as D
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from kite_trader.costs.products import round_trip
from kite_trader.models import Candle
from kite_trader.research.battery import tournament as tn
from kite_trader.research.battery.baselines import (
    DailyRandomContext,
    RandomSummary,
    flag_cumsum,
    random_daily,
    shuffled_schedule,
    slot_spans,
    walk_forward,
)
from kite_trader.research.battery.config import BatterySettings
from kite_trader.research.battery.data import BatteryData
from kite_trader.research.battery.holdout import HoldoutGuard
from kite_trader.research.battery.portfolio import (
    PHASE_CLOSE,
    PHASE_INSIDE,
    PHASE_OPEN,
    REASON_ID,
    Candidates,
    CostModel,
    curve_metrics,
    drawdowns,
    equity_curve,
    fill_trade,
    holding_days,
    simulate,
    tick_down,
    tick_up,
    yearly_returns,
)
from kite_trader.research.battery.strategies import (
    DailyMatrix,
    DailySymbol,
    IntradaySymbol,
    QuantSpec,
    SwingParams,
    bar_exit,
    factor_ranking,
    intraday_candidates,
    market_filter_rows,
    post_results_signal,
    rebalance_rows,
    simulate_quant,
    swing_candidates,
)
from kite_trader.research.battery.tournament_report import ReportInfo, write_outputs
from kite_trader.utils.clock import IST
from kite_trader.weekly.data import Bars, DailyStore

CFG = BatterySettings()
CNC = CostModel.build("CNC", CFG.slippage)
MIS = CostModel.build("MIS", CFG.slippage)
BIG = 1e12  # median traded value: tier 1, negligible impact


# ------------------------------------------------------------------ costs and fills


@pytest.mark.parametrize("product", ["MIS", "CNC"])
def test_float_charges_match_the_decimal_calculators(product: str) -> None:
    cm = CostModel.build(product, CFG.slippage)
    rng = np.random.default_rng(1)
    for buy, sell in rng.uniform(500, 3_000_000, size=(300, 2)).round(2):
        exact = round_trip(product, D(str(buy)), D(str(sell))).total
        assert cm.charges(float(buy), float(sell)) == pytest.approx(float(exact), abs=0.021)
    assert cm.charges(10_000.0, 0.0) == pytest.approx(
        float(round_trip(product, D(10000), D(0)).total), abs=0.011
    )


def test_ticks_round_against_the_trader() -> None:
    assert tick_up(100.01) == 100.05 and tick_up(100.05) == 100.05
    assert tick_down(100.04) == 100.0 and tick_down(100.05) == 100.05


def test_slippage_tiers_impact_and_cap() -> None:
    hs = [float(t.half_spread_pct) for t in CFG.slippage.tiers]
    assert CNC.slip_pct(1, 0.0, 1e9) == pytest.approx(hs[0])
    assert CNC.slip_pct(4, 1e6, 1e8) == pytest.approx(hs[3] + 0.1 * math.sqrt(0.01) * 100)
    assert math.isnan(CNC.slip_pct(2, 2.1e6, 1e8))  # 2.1% of the day's value
    assert not math.isnan(CNC.slip_pct(2, 2.1e6, 1e8, capped=False))
    assert math.isnan(CNC.slip_pct(0, 1.0, 1e8))  # unknown tier


def test_fill_trade_whole_shares_and_costs() -> None:
    f = fill_trade(CNC, 10_000.0, 99.0, 110.0, 1, 1, BIG)
    assert not isinstance(f, str)
    assert f.entry_fill == tick_up(99.0 * (1 + CNC.slip_pct(1, 10_000.0, BIG) / 100))
    assert f.qty == math.floor(10_000.0 / f.entry_fill)
    assert f.gross == pytest.approx(f.qty * 11.0)
    assert f.pnl == pytest.approx(f.gross - f.slippage - f.charges)
    assert fill_trade(CNC, 50.0, 99.0, 110.0, 1, 1, BIG) == "unaffordable"
    assert fill_trade(CNC, 10_000.0, 99.0, 110.0, 1, 2, 1e5) == "liquidity"
    s = fill_trade(MIS, 10_000.0, 100.0, 90.0, -1, 1, BIG)  # short wins when price falls
    assert not isinstance(s, str) and s.gross > 0 and s.entry_fill <= 100.0


# ------------------------------------------------------------------ simulate


def cands(rows: list[tuple[int, int, int, float, float, float]]) -> Candidates:
    """(sym, entry_key, exit_key, entry, exit, mtv) longs."""
    return Candidates.from_rows(
        [(s, ek, xk, e, x, 1, m, 1, REASON_ID["time"]) for s, ek, xk, e, x, m in rows]
    )


def test_simulate_fills_slots_most_liquid_first_and_counts_skips() -> None:
    c = cands(
        [
            (0, 3, 9 + PHASE_CLOSE, 100.0, 110.0, 1e12),
            (1, 3, 9 + PHASE_CLOSE, 100.0, 110.0, 5e12),  # more liquid: taken first
            (2, 3, 9 + PHASE_CLOSE, 100.0, 110.0, 2e12),
        ]
    )
    book = simulate(c, 10_000.0, 2, CNC)
    assert sorted(book.trades.sym.tolist()) == [1, 2]
    assert book.skipped_slots == 1 and len(book) == 2
    assert book.final_equity == pytest.approx(10_000 + book.pnl.sum())


def test_exit_at_an_open_frees_the_slot_for_that_open() -> None:
    c = cands(
        [
            (0, 0, 2 * 3 + PHASE_OPEN, 100.0, 101.0, 1e12),
            (1, 2 * 3 + PHASE_OPEN, 4 * 3 + PHASE_CLOSE, 100.0, 101.0, 1e12),
            (2, 3 * 3 + PHASE_OPEN, 5 * 3 + PHASE_CLOSE, 100.0, 101.0, 1e12),
        ]
    )
    book = simulate(c, 10_000.0, 1, CNC)
    assert book.trades.sym.tolist() == [0, 1] and book.skipped_slots == 1


def test_mark_to_market_sizing_and_equity_curve() -> None:
    mark = np.array([[100.0], [200.0], [200.0], [200.0]])
    c = cands([(0, 0, 3 * 3 + PHASE_CLOSE, 100.0, 200.0, 1e12)])
    book = simulate(c, 100_000.0, 2, CNC, mark=mark)
    q, fill = book.qty[0], book.entry_fill[0]
    assert q == math.floor(50_000.0 / fill)
    eq = equity_curve(book, 4, mark=mark)
    assert eq[1] == pytest.approx(100_000 + q * (200.0 - fill))
    assert eq[3] == pytest.approx(book.final_equity)
    g = equity_curve(book, 4, mark=mark, gross=True)
    assert g[3] == pytest.approx(100_000 + q * 100.0)
    assert holding_days(book).tolist() == [4]


def test_curve_metrics_and_drawdowns() -> None:
    eq = np.array([100.0, 110.0, 99.0, 99.0, 121.0])
    mdd, longest = drawdowns(eq)
    assert mdd == pytest.approx(-10.0) and longest == 2
    dates = [
        date(2020, 1, 1),
        date(2020, 7, 1),
        date(2021, 1, 1),
        date(2021, 7, 1),
        date(2022, 1, 1),
    ]
    m = curve_metrics(eq, dates)
    assert m["cagr"] == pytest.approx((1.21 ** (365.25 / 731) - 1) * 100)
    yr = yearly_returns(eq, dates, 100.0)
    assert yr[2020] == pytest.approx(0.10) and yr[2022] == pytest.approx(121 / 99 - 1)


# ------------------------------------------------------------------ swing wrapper


def bars_from(
    o: list[float], h: list[float], lo: list[float], c: list[float], v: list[float] | None = None
) -> Bars:
    n = len(c)
    return Bars(
        np.array([date(2020, 1, 1) + timedelta(days=i) for i in range(n)], dtype=object),
        np.asarray(o, float),
        np.asarray(h, float),
        np.asarray(lo, float),
        np.asarray(c, float),
        np.asarray(v if v is not None else [1000.0] * n, float),
    )


def dsym(b: Bars, atr_val: float = 5.0, flag_next: list[bool] | None = None) -> DailySymbol:
    n = len(b.close)
    return DailySymbol(
        0,
        b,
        np.arange(n, dtype=np.int64),
        np.ones(n, dtype=bool),
        np.full(n, 1e10),
        np.ones(n, dtype=np.int8),
        np.full(n, atr_val),
        np.asarray(flag_next or [False] * n, dtype=bool),
        np.zeros(n, dtype=bool),
    )


def flat(n: int, px: float = 100.0) -> tuple[list[float], list[float], list[float], list[float]]:
    return [px] * n, [px + 1] * n, [px - 1] * n, [px] * n


def test_swing_stop_inside_the_bar_and_gap_through() -> None:
    o, h, lo, c = flat(10)
    lo[3] = 85.0  # stop = 100 - 2 x 5 = 90 touched inside bar 3
    sig = np.zeros(10, np.int8)
    sig[0] = 1
    (row,) = swing_candidates(dsym(bars_from(o, h, lo, c)), sig, 0, SwingParams())
    assert row[1] == 1 * 3 + PHASE_OPEN and row[2] == 3 * 3 + PHASE_INSIDE
    assert row[3] == 100.0 and row[4] == 90.0 and row[8] == REASON_ID["stop"]
    o2, h2, lo2, c2 = flat(10)
    o2[4], lo2[4] = 80.0, 79.0  # opens through the stop: fill at the open
    (row2,) = swing_candidates(dsym(bars_from(o2, h2, lo2, c2)), sig, 0, SwingParams())
    assert row2[2] == 4 * 3 + PHASE_OPEN and row2[4] == 80.0


def test_swing_time_stop_opposite_signal_and_corporate_action() -> None:
    o, h, lo, c = flat(30)
    sig = np.zeros(30, np.int8)
    sig[0] = 1
    (row,) = swing_candidates(dsym(bars_from(o, h, lo, c)), sig, 0, SwingParams())
    assert row[2] == 20 * 3 + PHASE_CLOSE and row[8] == REASON_ID["time"]  # entry day 1 = day 1
    sig[5] = -1
    (row,) = swing_candidates(dsym(bars_from(o, h, lo, c)), sig, 0, SwingParams())
    assert row[2] == 6 * 3 + PHASE_OPEN and row[8] == REASON_ID["signal"]
    fn = [False] * 30
    fn[3] = True
    sig[5] = 0
    (row,) = swing_candidates(dsym(bars_from(o, h, lo, c), flag_next=fn), sig, 0, SwingParams())
    assert row[2] == 3 * 3 + PHASE_CLOSE and row[8] == REASON_ID["corporate_action"]


def test_swing_skips_zero_volume_entries_and_waits_for_the_previous_exit() -> None:
    o, h, lo, c = flat(30)
    v = [1000.0] * 30
    v[1] = 0.0
    sig = np.zeros(30, np.int8)
    sig[0] = sig[2] = sig[5] = 1  # 0 -> entry on a dead bar; 5 is inside the trade from 2
    rows = swing_candidates(dsym(bars_from(o, h, lo, c, v)), sig, 0, SwingParams())
    assert [r[1] // 3 for r in rows] == [3]


def test_bar_exit_tiebreak_decides_stop_vs_target() -> None:
    calls: list[int] = []

    def tb(bar: int) -> str:
        calls.append(bar)
        return "target"

    hit = bar_exit(
        100, 111, 89, long=True, stop=90, target=110, gap_allowed=True, tiebreak=tb, bar=7
    )
    assert hit == (110, PHASE_INSIDE, "target") and calls == [7]
    hit = bar_exit(
        100,
        111,
        89,
        long=True,
        stop=90,
        target=110,
        gap_allowed=True,
        tiebreak=lambda _b: "stop",
        bar=7,
    )
    assert hit == (90, PHASE_INSIDE, "stop")


def test_post_results_signal() -> None:
    n = 30
    o, h, lo, c = flat(n)
    v = [1000.0] * n
    o[25], v[25] = 105.0, 3500.0  # +5% gap on 3.5x volume
    o[27], v[27] = 105.0, 3500.0  # same, but the market gapped 1.5%
    ig = np.zeros(n)
    ig[27] = 1.5
    sig = post_results_signal(bars_from(o, h, lo, c, v), ig)
    assert np.flatnonzero(sig).tolist() == [25]


# ------------------------------------------------------------------ intraday wrapper


def test_intraday_short_stop_and_cutoff() -> None:
    n = 12
    o, h, lo, c = flat(n)
    b = bars_from(o, h, lo, c)
    cut = np.array([5] * 6 + [11] * 6, dtype=np.int64)  # two days of 6 bars
    s = IntradaySymbol(
        0,
        b,
        np.arange(n, dtype=np.int64),
        cut,
        np.ones(n, bool),
        np.full(n, 1e10),
        np.ones(n, np.int8),
        np.full(n, 2.0),
    )
    sig = np.zeros(n, np.int8)
    sig[0] = -1  # short at bar 1, never stopped: exits at the cutoff bar's close
    sig[7] = 1
    rows = intraday_candidates(s, sig)
    assert rows[0][5] == -1 and rows[0][2] == 5 * 3 + PHASE_CLOSE
    assert rows[0][8] == REASON_ID["cutoff"]
    assert rows[1][1] == 8 * 3 and rows[1][2] == 11 * 3 + PHASE_CLOSE  # never crosses days
    h2 = list(h)
    h2[3] = 104.0  # short stop = 100 + 1.5 x 2 = 103
    s2 = IntradaySymbol(0, bars_from(o, h2, lo, c), s.gbar, cut, s.entry_ok, s.mtv, s.tier, s.atr)
    assert intraday_candidates(s2, sig)[0][2] == 3 * 3 + PHASE_INSIDE


# ------------------------------------------------------------------ quant


def synthetic_matrix(t: int = 400, m: int = 6, seed: int = 3) -> DailyMatrix:
    rng = np.random.default_rng(seed)
    drift = np.linspace(-0.001, 0.002, m)
    c = 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, (t, m)), axis=0))
    start = date(2015, 1, 1)
    dates = [start + timedelta(days=i) for i in range(t)]
    return DailyMatrix(
        dates,
        [f"S{j}" for j in range(m)],
        c.copy(),
        c * 1.01,
        c,
        c.copy(),
        np.ones((t, m), bool),
        np.ones((t, m), bool),
        np.full((t, m), 1e10),
        np.ones((t, m), np.int8),
        [[] for _ in range(m)],
        np.full(m, t - 1),
    )


def test_factor_ranking_momentum_prefers_the_strongest_drift() -> None:
    mat = synthetic_matrix()
    r = factor_ranking(mat, 399, "momentum_12_1")
    assert r[0] == 5 and sorted(r) == list(range(6))
    assert factor_ranking(mat, 100, "momentum_12_1") == []  # not enough history
    lv = factor_ranking(mat, 399, "low_volatility")
    assert len(lv) == 6


def test_simulate_quant_buffer_filter_and_turnover() -> None:
    mat = synthetic_matrix()
    rows = rebalance_rows(mat.dates, 260, 399)
    assert all(mat.dates[t].month != mat.dates[t + 1].month for t in rows)
    rk = {t: factor_ranking(mat, t, "momentum_12_1") for t in rows}
    on = dict.fromkeys(rows, True)
    off = dict.fromkeys(rows, False)
    buf = simulate_quant(
        mat, rk, on, QuantSpec("momentum_12_1", False, True), 100_000.0, 2, CNC, 399
    )
    nob = simulate_quant(
        mat, rk, on, QuantSpec("momentum_12_1", False, False), 100_000.0, 2, CNC, 399
    )
    assert 0 < len(buf) <= len(nob)  # the buffer never trades more
    assert np.all(buf.exit_day <= 399) and np.all(buf.entry_day > rows[0])
    cash = simulate_quant(
        mat, rk, off, QuantSpec("momentum_12_1", True, True), 100_000.0, 2, CNC, 399
    )
    assert len(cash) == 0  # the market filter is never on: always cash
    filt = market_filter_rows(np.linspace(100, 200, 400), [100, 300])
    assert filt == {100: False, 300: True}


# ------------------------------------------------------------------ random baselines


def test_shuffled_schedule_keeps_spans_and_never_overlaps() -> None:
    rng = np.random.default_rng(0)
    spans = [(10, 5, PHASE_CLOSE), (20, 3, PHASE_OPEN), (40, 7, PHASE_CLOSE)]
    for _ in range(50):
        sch = shuffled_schedule(spans, 0, 99, rng)
        assert len(sch) == 3
        occ = sorted(((e, x - e if p == PHASE_OPEN else x - e + 1) for e, x, p in sch))
        assert sorted(o for _, o in occ) == [3, 5, 7]
        for (e1, o1), (e2, _) in itertools.pairwise(occ):
            assert e1 + o1 <= e2
        assert all(0 <= e <= 99 and x <= 99 for e, x, _ in sch)


def test_random_daily_matches_trade_count_and_holds() -> None:
    mat = synthetic_matrix(t=400, m=20, seed=5)
    rng = np.random.default_rng(1)
    rows = []
    for k in range(30):
        e = 20 + k * 12
        rows.append(
            (
                k % 20,
                e * 3,
                (e + 5) * 3 + PHASE_CLOSE,
                float(mat.open[e, k % 20]),
                float(mat.close[e + 5, k % 20]),
                1e10,
            )
        )
    book = simulate(cands(rows), 100_000.0, 3, CNC, mark=mat.close_ff)
    ctx = DailyRandomContext(mat, flag_cumsum(mat), 20, 399)
    rb, dropped = random_daily(book, ctx, CNC, rng)
    assert dropped == 0 and len(rb) == len(book)
    assert sorted(holding_days(rb).tolist()) == sorted(holding_days(book).tolist())
    s = RandomSummary((1.0, 2.0, 3.0, 4.0), 0, 4.0)
    assert s.percentile_of(3.0) == pytest.approx(62.5) and s.p95 == pytest.approx(3.85)


def test_slot_spans_by_slot() -> None:
    c = cands(
        [(0, 0, 2 * 3 + PHASE_OPEN, 100, 101, 1e12), (1, 6, 4 * 3 + PHASE_CLOSE, 100, 101, 1e12)]
    )
    book = simulate(c, 100_000.0, 1, CNC)
    assert slot_spans(book) == {0: [(0, 2, PHASE_OPEN), (2, 3, PHASE_CLOSE)]}


def test_walk_forward_picks_on_the_in_sample_window_only() -> None:
    years = range(2011, 2018)
    bench = dict.fromkeys(years, 0.10)
    a = {y: 0.20 if y < 2016 else -0.10 for y in years}  # great in-sample, bad after
    b = dict.fromkeys(years, 0.12)
    wf = walk_forward({"a": a, "b": b}, bench, [2016, 2017])
    assert wf.picks == {2016: "a", 2017: "a"}  # 2012-2016 still favours a in 2017
    assert wf.oos_cagr == pytest.approx(-10.0) and wf.oos_excess == pytest.approx(-20.0)


# ------------------------------------------------------------------ end to end


def walk(n: int, seed: int, start: date, drift: float = 0.0) -> Bars:
    rng = np.random.default_rng(seed)
    c = 200 * np.exp(np.cumsum(rng.normal(drift, 0.015, n)))
    o = c * np.exp(rng.normal(0, 0.004, n))
    days: list[date] = []
    d = start
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return Bars(
        np.array(days, dtype=object),
        o,
        np.maximum(o, c) * 1.01,
        np.minimum(o, c) * 0.99,
        c,
        rng.lognormal(14, 0.3, n),
    )


def _write(store: DailyStore, sym: str, b: Bars) -> None:
    store.write(
        sym,
        [
            Candle(
                ts=datetime.combine(d, time(0, 0), tzinfo=IST),
                open=D(str(round(o, 2))),
                high=D(str(round(h, 2))),
                low=D(str(round(lo, 2))),
                close=D(str(round(c, 2))),
                volume=int(v),
            )
            for d, o, h, lo, c, v in zip(*b, strict=True)
        ],
    )


def test_tournament_end_to_end_in_sample_only(tmp_path: Path) -> None:
    store = DailyStore(tmp_path / "daily")
    n = 4150  # 2009-06 .. 2025-05: runs into the daily holdout
    start = date(2009, 6, 1)
    for k in ("NIFTY 500", "NIFTY 50", "NIFTY200 MOMENTUM 30"):
        _write(store, k, walk(n, 1, start, 0.0004))
    syms = [f"S{i}" for i in range(6)]
    for i, s in enumerate(syms):
        _write(store, s, walk(n, 10 + i, start, 0.0002 * i))
    data = BatteryData(HoldoutGuard(CFG), daily_store=store)
    ctx = tn.load_daily(data, CFG, syms, frozenset(), workers=1)
    assert ctx.dates[-1] <= CFG.periods.daily.in_sample_end
    assert ctx.dates[ctx.first] >= tn.BACKTEST_START
    tiers = ((10_000.0, 3), (100_000.0, 10))
    daily = tn.daily_candidates(
        ctx, ["ema_cross_9_21", "rsi2_10_90"], workers=1, progress=lambda _m: None
    )
    jobs = tn.classic_and_event_jobs(daily, None, tiers, 3, 7, tn.FAMILIES)
    jobs += tn.quant_jobs(ctx, tiers, 3, 7)
    view = tn.universe_view(ctx, "top200")
    shared = tn.Shared(
        {
            "nifty500": DailyRandomContext(
                ctx.matrix, flag_cumsum(ctx.matrix), ctx.first, ctx.last
            ),
            "top200": DailyRandomContext(
                view.matrix, flag_cumsum(view.matrix), ctx.first, ctx.last
            ),
        },
        None,
        {"CNC": CNC, "MIS": MIS},
    )
    results = tn.run_jobs(jobs, shared, workers=1, scratch=tmp_path, progress=lambda _m: None)
    assert len(results) == 3 + 16
    for r in results:
        for t in r.tiers:
            assert len(t.equity) == ctx.last - ctx.first + 2 and t.equity[0] == t.capital
            assert np.all(np.isfinite(t.equity)) and np.all(t.equity > 0)
            assert len(t.random.cagrs) == (3 if t.metrics["trades"] else 0)
    bench = tn.daily_benchmarks(ctx)
    board = tn.leaderboard(results, bench, None, min_excess=2.0, random_pct=95.0)
    assert board.height == 2 * (3 + 16)
    assert set(board["gate_e"].to_list()) == {"not run (holdout locked)"}
    assert board.filter(pl.col("post_hoc"))["strategy"].str.contains("nobuffer").all()
    wf = tn.quant_walk_forward(results, bench)
    info = ReportInfo("now", "abc", list(tn.FAMILIES), list(tiers), 3, 7, "d", "i", 6, 2.0, 95.0)
    paths = write_outputs(tmp_path / "out", board, results, bench, None, wf, info)
    text = paths["report"].read_text(encoding="utf-8")
    assert "IN-SAMPLE ONLY" in text and "Gate (e)" in text
    assert paths["leaderboard"].exists() and paths["cost_wall"].exists()


def test_tournament_script_has_no_unlock_flag() -> None:
    src = (Path(__file__).resolve().parents[1] / "scripts" / "run_battery_tournament.py").read_text(
        encoding="utf-8"
    )
    assert "--unlock-holdout" not in src.replace("there is no --unlock-holdout here", "")
