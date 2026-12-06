"""Battery Layer 1 engine: forward returns, intraday window / cutoff, cost hurdle,
statistics, the matched random baseline, assembly and the holdout lock."""

from __future__ import annotations

import math
from datetime import date, datetime, time, timedelta
from decimal import Decimal as D
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from kite_trader.costs.products import round_trip
from kite_trader.models import Candle, Instrument
from kite_trader.research.battery import layer1 as l1
from kite_trader.research.battery.config import BatterySettings
from kite_trader.research.battery.data import BatteryData
from kite_trader.research.battery.fastio import resample
from kite_trader.research.battery.holdout import HoldoutGuard
from kite_trader.research.battery.layer1_report import RunInfo, write_outputs
from kite_trader.research.battery.rules import RULES
from kite_trader.research.battery.stats import (
    Pool,
    benjamini_hochberg,
    bonferroni,
    clustered_se,
    random_baseline,
)
from kite_trader.research.battery.universe import (
    last_segment,
    segment_start,
    universe_symbols,
)
from kite_trader.utils.clock import IST
from kite_trader.weekly.data import Bars, DailyStore

CFG = BatterySettings()


def bars(o: list[float], c: list[float], start: date = date(2024, 1, 1)) -> Bars:
    n = len(c)
    oo, cc = np.asarray(o, float), np.asarray(c, float)
    return Bars(
        np.array([start + timedelta(days=i) for i in range(n)], dtype=object),
        oo,
        np.maximum(oo, cc) + 1,
        np.minimum(oo, cc) - 1,
        cc,
        np.full(n, 1000.0),
    )


# ------------------------------------------------------------------ daily forward returns


def test_daily_forward_returns_entry_next_open() -> None:
    b = bars([10, 20, 40, 80, 160], [11, 22, 44, 88, 176])
    r1, r2 = l1.daily_forward_returns(b, [1, 2])
    assert r1[0] == pytest.approx((22 / 20 - 1) * 100)  # open t+1 -> close t+1
    assert r2[0] == pytest.approx((44 / 20 - 1) * 100)  # open t+1 -> close t+2
    assert np.isnan(r1[4]) and np.isnan(r2[3])  # past the end


def test_daily_forward_returns_drop_flags_after_entry_and_skipped_entries() -> None:
    b = bars([10] * 6, [10] * 6)
    (r3,) = l1.daily_forward_returns(b, [3], flag_rows=[3])
    # from t: entry t+1, flag at row 3 is after the entry for t=0, 1 (t+2 <= 3 <= t+3)
    assert np.isnan(r3[0]) and np.isnan(r3[1])
    assert r3[2] == 0.0  # entry at row 3 itself: the gap is before the entry
    skip = np.array([False, True, False, False, False, False])
    (r1,) = l1.daily_forward_returns(b, [1], skip=skip)
    assert np.isnan(r1[0]) and r1[1] == 0.0


# ------------------------------------------------------------------ intraday


def minute_day(day: date, end: time = time(15, 30), base: float = 100.0) -> pl.DataFrame:
    """1-minute bars 09:15..end; open = base + k*0.01 and close = open + 0.005 (k = minute)."""
    start = datetime.combine(day, time(9, 15), tzinfo=IST)
    n = (end.hour * 60 + end.minute) - (9 * 60 + 15)
    ts = [start + timedelta(minutes=k) for k in range(n)]
    o = [base + 0.01 * k for k in range(n)]
    return pl.DataFrame(
        {
            "ts": ts,
            "open": o,
            "high": [x + 0.02 for x in o],
            "low": [x - 0.02 for x in o],
            "close": [x + 0.005 for x in o],
            "volume": [1000.0] * n,
        },
        schema={
            "ts": pl.Datetime("us", "Asia/Kolkata"),
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "volume": pl.Float64,
        },
    )


def five(df: pl.DataFrame) -> l1.IntradayBars:
    return l1.IntradayBars.from_frame(resample(df, 5))


def test_intraday_forward_returns_horizons_and_cutoff() -> None:
    ib = five(minute_day(date(2025, 3, 3)))
    rets = l1.intraday_forward_returns(ib, l1.INTRADAY_MINUTES, time(15, 10))
    i = int(np.flatnonzero(ib.start == 9 * 60 + 25)[0])  # signal bar 09:25-09:30
    entry = ib.bars.open[i + 1]  # 09:30 bar open
    # 15m: exit = close of the bar ending 09:45 (09:40 bar) = minute 09:44's close
    assert rets["15m"][i] == pytest.approx((ib.bars.close[i + 3] / entry - 1) * 100)
    assert rets["60m"][i] == pytest.approx((ib.bars.close[i + 12] / entry - 1) * 100)
    cut = int(np.flatnonzero(ib.start == 15 * 60 + 5)[0])  # 15:05-15:10 bar
    assert rets["cutoff"][i] == pytest.approx((ib.bars.close[cut] / entry - 1) * 100)
    late = int(np.flatnonzero(ib.start == 14 * 60 + 10)[0])  # entry 14:15, +60 = 15:15
    assert np.isnan(rets["60m"][late]) and np.isfinite(rets["30m"][late])
    assert np.isnan(rets["cutoff"][cut]) and np.isnan(rets["15m"][-1])  # nothing after


def test_intraday_cutoff_uses_the_days_last_bar_when_data_ends_early() -> None:
    ib = five(minute_day(date(2025, 3, 3), end=time(13, 0)))
    rets = l1.intraday_forward_returns(ib, l1.INTRADAY_MINUTES, time(15, 10))
    i = int(np.flatnonzero(ib.start == 10 * 60)[0])
    assert rets["cutoff"][i] == pytest.approx((ib.bars.close[-1] / ib.bars.open[i + 1] - 1) * 100)


def test_intraday_never_crosses_days() -> None:
    df = pl.concat([minute_day(date(2025, 3, 3)), minute_day(date(2025, 3, 4))])
    ib = five(df)
    rets = l1.intraday_forward_returns(ib, l1.INTRADAY_MINUTES, time(15, 10))
    last_day1 = int(np.flatnonzero(ib.day == date(2025, 3, 3).toordinal())[-1])
    assert all(np.isnan(rets[h][last_day1]) for h in rets)


def test_window_and_buckets() -> None:
    ib = five(minute_day(date(2025, 3, 3)))
    w = l1.window_mask(ib)
    ends = ib.start[w].astype(int) + 5
    assert ends.min() == 9 * 60 + 30 and ends.max() == 14 * 60 + 30
    b = l1.time_bucket(ib)[w]
    assert b.min() == 0 and b.max() == 9  # 14:30 joins the last bucket


def test_minute_daily_bars_and_splice() -> None:
    md = l1.minute_daily_bars(minute_day(date(2025, 1, 2)))
    assert md.open[0] == 100.0 and md.volume[0] == 1000.0 * 375
    daily = bars([1.0, 2.0], [1.5, 2.5], start=date(2024, 12, 31))  # 12-31, 2025-01-01
    s = l1.splice(daily, md, date(2025, 1, 1))
    assert list(s.dates) == [date(2024, 12, 31), date(2025, 1, 2)]
    assert s.close[0] == 1.5 and s.open[1] == 100.0


# ------------------------------------------------------------------ costs


def test_cost_hurdle_uses_the_1_lakh_tier_and_the_cost_model() -> None:
    cnc = l1.cost_hurdle(CFG, "CNC")
    mis = l1.cost_hurdle(CFG, "MIS")
    assert cnc.position == mis.position == 10000.0  # Rs 1,00,000 / 10 positions
    exp = float(round_trip("CNC", D(10000), D(10000)).total / D(10000) * 100)
    assert cnc.charges_pct == pytest.approx(exp)
    assert cnc.charges_pct > mis.charges_pct  # DP charge + STT on both sides
    mtv = np.array([1e9, 1e9, 4e5])
    out = cnc.pct(np.array([1, 2, 4]), mtv)
    imp = 0.1 * math.sqrt(1e4 / 1e9) * 100
    assert out[0] == pytest.approx(cnc.charges_pct + 2 * (0.02 + imp))
    assert out[1] == pytest.approx(cnc.charges_pct + 2 * (0.05 + imp))
    assert np.isnan(out[2])  # Rs 10,000 > 2% of Rs 4 lakh: skipped


# ------------------------------------------------------------------ statistics


def test_clustered_se_matches_formula() -> None:
    x = np.array([1.0, 2.0, 3.0, 10.0])
    g = np.array([1, 1, 2, 2])
    r = x - x.mean()
    sums = np.array([r[0] + r[1], r[2] + r[3]])
    assert clustered_se(x, g) == pytest.approx(math.sqrt(2 * np.sum(sums**2)) / 4)
    assert math.isnan(clustered_se(x, np.ones(4)))


def test_bh_and_bonferroni() -> None:
    p = [0.01, 0.04, 0.03, 0.005, math.nan]
    bh = benjamini_hochberg(p)
    # sorted 0.005, 0.01, 0.03, 0.04 with m = 4: 0.02, 0.02, 0.04, 0.04
    assert np.allclose(bh[:4], [0.02, 0.04, 0.04, 0.02]) and np.isnan(bh[4])
    assert np.allclose(bonferroni(p)[:4], [0.04, 0.16, 0.12, 0.02])


def test_random_baseline_matches_groups_and_direction() -> None:
    # group 1 candidates are worth +1 long, group 2 worth -1 long
    groups = np.array([1, 1, 1, 2, 2])
    gross = np.array([1.0, 1.0, 1.0, -1.0, -1.0])
    pool = Pool.build(groups, gross - 0.1, -gross - 0.1)
    rng = np.random.default_rng(1)
    # events: one long in group 1, one short in group 2 -> random mean exactly 0.9
    b = random_baseline(
        pool, np.array([1, 2]), np.array([1, -1]), np.array([2.0, 2.0]), draws=50, rng=rng
    )
    assert np.allclose(b.means, 0.9) and b.rule_mean == 2.0 and b.used == 2
    assert b.percentile == 100.0 and b.p_empirical == pytest.approx(1 / 51)
    assert math.isnan(b.p_normal)  # zero spread: no normal fit
    # an event in a group with no candidates is dropped
    b2 = random_baseline(pool, np.array([3]), np.array([1]), np.array([1.0]), draws=5, rng=rng)
    assert b2.used == 0


def test_random_baseline_is_reproducible_and_centred() -> None:
    rng = np.random.default_rng(0)
    vals = rng.normal(0, 1, 10_000)
    pool = Pool.build(np.zeros(10_000, dtype=np.int64), vals, -vals)
    g = np.zeros(500, dtype=np.int64)
    d = np.ones(500)
    a = random_baseline(pool, g, d, np.zeros(500), draws=200, rng=np.random.default_rng(5))
    b = random_baseline(pool, g, d, np.zeros(500), draws=200, rng=np.random.default_rng(5))
    assert np.array_equal(a.means, b.means)
    assert abs(a.null_mean - vals.mean()) < 0.02
    assert a.null_sd == pytest.approx(vals.std() / math.sqrt(500), rel=0.2)
    assert 0.0 < a.p_normal < 1.0


# ------------------------------------------------------------------ assembly


def walk(n: int, seed: int, start: date = date(2018, 1, 1)) -> Bars:
    rng = np.random.default_rng(seed)
    c = 200 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    o = c * np.exp(rng.normal(0, 0.005, n))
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
        rng.lognormal(13, 0.3, n),
    )


def daily_job(symbol: str, rules: tuple[str, ...]) -> l1.DailyJob:
    names = list(RULES)
    return l1.DailyJob(
        symbol,
        CFG,
        None,
        {},
        frozenset(),
        rules,
        {n: i for i, n in enumerate(names)},
        l1.cost_hurdle(CFG, "CNC"),
    )


def test_daily_from_bars_events_are_eligible_candidates() -> None:
    b = walk(700, 3)
    res = l1.daily_from_bars(daily_job("AAA", ("ema_cross_9_21", "rsi14_30_70")), b)
    dates = res.pool["date"]
    first_ok = b.dates[251].toordinal()  # 252 days of history
    assert dates.min() >= first_ok and np.all(np.isfinite(res.pool["hurdle"]))
    sig = RULES["ema_cross_9_21"].fn(b)
    pos = {d.toordinal(): i for i, d in enumerate(b.dates)}
    ema_rows = res.events["row"][res.events["rule"] == list(RULES).index("ema_cross_9_21")]
    dirs = res.events["direction"][res.events["rule"] == list(RULES).index("ema_cross_9_21")]
    for r, dd in zip(ema_rows, dirs, strict=True):
        assert sig[pos[int(dates[r])]] == dd != 0
    assert len(ema_rows) == int(np.sum(sig[pos[int(dates.min())] :] != 0))


def test_battery_rows_end_to_end(tmp_path: Path) -> None:
    rules = ("ema_cross_9_21", "rsi14_30_70")
    names = list(RULES)
    res = [l1.daily_from_bars(daily_job(f"S{i}", rules), walk(700, i)) for i in range(6)]
    c = l1.collect("daily", res, names)
    regime = dict.fromkeys(c.pool["date"].unique().to_list(), True)
    c = l1.add_context(c, regime, top_n=3)
    assert c.events.height and set(c.events["rule"].unique()) == set(rules)
    tops = c.pool.group_by("date").agg(pl.col("top_liquid").sum())["top_liquid"]
    assert int(tops.to_numpy().max()) <= 3
    rows = l1.battery_rows(
        c,
        list(rules),
        draws=40,
        seed=1,
        min_period_pct=60.0,
        rule_index={n: i for i, n in enumerate(names)},
    )
    assert len(rows) == len(rules) * 4
    for r in rows:  # regime and top-liquid splits are counted (all dates "up" here)
        assert r["n_regime_up"] == r["n"] and r["n_regime_down"] == 0
        assert 0 < r["n_top_liquid"] < r["n"]
    results = l1.finalize(rows, 0.05)
    assert {"p_bh", "p_bonferroni", "gate_a", "gate_b", "gate_c", "passes"} <= set(results.columns)
    v = l1.verdicts(results)
    assert v.height == len(rules)
    info = RunInfo(
        generated="now",
        git_commit="abc",
        timeframes=["daily"],
        rules=list(rules),
        all_rules=False,
        draws=40,
        seed=1,
        alpha=0.05,
        min_period_pct=60.0,
        periods={"daily": "test"},
        universe=6,
        hurdles={"daily": l1.cost_hurdle(CFG, "CNC")},
        skipped_liquidity={"daily": 0},
        candidates={"daily": c.pool.height},
        events={"daily": c.events.height},
    )
    paths = write_outputs(tmp_path, [c], results, v, info, rule_order=names)
    assert pl.read_parquet(paths["events"]).height == c.events.height
    assert pl.read_csv(paths["results"]).height == len(rows)
    text = paths["report"].read_text(encoding="utf-8")
    assert "PARTIAL RUN" in text and "Survivorship bias" in text and "price-only" in text
    assert "15:10" in text and paths["heatmap_daily"].exists()


def test_regime_by_date_lag() -> None:
    b = bars([1.0] * 205, [1.0] * 200 + [2.0] * 5)
    same = l1.regime_by_date(b, lag=0)
    prev = l1.regime_by_date(b, lag=1)
    d200 = b.dates[200].toordinal()
    assert same[d200] is True and prev[d200] is False


# ------------------------------------------------------------------ holdout


def test_daily_symbol_reads_only_in_sample(tmp_path: Path) -> None:
    b = walk(1900, 9, start=date(2018, 1, 1))  # runs well into 2025
    assert b.dates[-1] > CFG.periods.daily.holdout_start
    store = DailyStore(tmp_path)
    store.write(
        "AAA",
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
    data = BatteryData(HoldoutGuard(CFG), daily_store=store)
    res = l1.daily_symbol(daily_job("AAA", ("ema_cross_9_21",)), data)
    last = date.fromordinal(int(np.max(res.pool["date"])))
    assert last <= CFG.periods.daily.in_sample_end


# ------------------------------------------------------------------ data cleaning


def test_segment_start_keeps_the_last_contiguous_segment() -> None:
    cal = [date(2020, 1, 1) + timedelta(days=i) for i in range(200)]
    # bars 0..9, then a 20-day hole, bars 30..59, a 19-day hole, bars 79..99
    have = [*range(10), *range(30, 60), *range(79, 100)]
    ds = [cal[i] for i in have]
    assert segment_start(ds, cal, 20) == 10  # starts at cal[30]; the 19-day hole is kept
    assert segment_start(ds, cal, 19) == 40  # starts at cal[79]
    assert segment_start(ds, cal, 0) == 0
    b = Bars(np.array(ds, dtype=object), *(np.arange(len(ds), dtype=float) for _ in range(5)))
    assert last_segment(b, cal, 20).dates[0] == cal[30]


def test_excluded_symbols_are_rejected(tmp_path: Path) -> None:
    csv = tmp_path / "n.csv"
    csv.write_text("Symbol,Series\nAAA,EQ\nPRIVISCL,EQ\n", encoding="utf-8")
    excl = {"PRIVISCL": "broken series"}
    off = universe_symbols(csv, {}, ["EQ"], excl)
    assert list(off.kite_symbols) == ["AAA"] and "broken" in off.rejected["PRIVISCL"]
    inst = {
        s: Instrument(instrument_token=i, tradingsymbol=s, exchange="NSE", name=s)
        for i, s in enumerate(["AAA", "PRIVISCL"])
    }
    on = universe_symbols(csv, inst, ["EQ"], excl)
    assert [i.tradingsymbol for i in on.instruments] == ["AAA"]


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


def test_battery_data_trims_daily_reads(tmp_path: Path) -> None:
    store = DailyStore(tmp_path)
    idx = walk(400, 1, start=date(2023, 1, 2))
    _write(store, CFG.data.calendar_index, idx)
    stock = walk(400, 2, start=date(2023, 1, 2))
    keep = np.r_[0:5, 60:400]  # 5 pre-listing bars, a 55-day hole, then the real series
    _write(store, "NEW", Bars(*(a[keep] for a in stock)))  # type: ignore[arg-type]
    data = BatteryData(HoldoutGuard(CFG), daily_store=store)
    b = data.daily_bars(["NEW"])["NEW"]
    assert b.dates[0] == stock.dates[60] and len(b.dates) == 340


# ------------------------------------------------------------------ zero volume


def test_zero_volume_bars_cannot_fill_or_fire() -> None:
    b = bars([10] * 6, [10, 11, 12, 13, 14, 15])
    dead = np.array([False, False, True, False, False, False])
    (r1, r2) = l1.daily_forward_returns(b, [1, 2], untradable=dead)
    assert np.isnan(r1[1])  # entry at the zero-volume bar 2
    assert np.isnan(r2[0])  # exit at bar 2
    assert np.isfinite(r1[2])  # signal on bar 2 enters bar 3 (the signal itself is masked
    # by the candidate filter, tested below)
    w = walk(700, 3)
    vol = w.volume.copy()
    vol[400:420] = 0.0
    w0 = Bars(w.dates, w.open, w.high, w.low, w.close, vol)
    res = l1.daily_from_bars(daily_job("AAA", ("ema_cross_9_21",)), w0)
    ords = {d.toordinal() for d in w.dates[400:420]}
    assert not ords & set(res.pool["date"].tolist())  # no candidate (so no event) there


def test_intraday_zero_volume_exit_is_dropped() -> None:
    ib = five(minute_day(date(2025, 3, 3)))
    i = int(np.flatnonzero(ib.start == 9 * 60 + 25)[0])
    dead = np.zeros(len(ib.day), dtype=bool)
    dead[i + 3] = True  # the 15m exit bar
    rets = l1.intraday_forward_returns(ib, l1.INTRADAY_MINUTES, time(15, 10), dead)
    assert np.isnan(rets["15m"][i]) and np.isfinite(rets["30m"][i])
    dead[:] = False
    dead[i + 1] = True  # the entry bar
    rets = l1.intraday_forward_returns(ib, l1.INTRADAY_MINUTES, time(15, 10), dead)
    assert all(np.isnan(rets[h][i]) for h in rets)


# ------------------------------------------------------------------ sanity guard


def test_sanity_guard_drops_unexplained_outliers() -> None:
    w = walk(700, 4)
    c = w.close.copy()
    c[500:] *= 3.0  # a broken +200% jump inside bar 500 (no overnight gap to flag)
    o = w.open.copy()
    o[501:] *= 3.0
    broken = Bars(w.dates, o, np.maximum(o, c) * 1.01, np.minimum(o, c) * 0.99, c, w.volume)
    job = daily_job("BRK", ("ema_cross_9_21",))
    res = l1.daily_from_bars(job, broken)
    assert len(res.outliers["row"])
    flat_index = Bars(w.dates, np.full(700, 100.0), w.high, w.low, np.full(700, 100.0), w.volume)
    c1 = l1.collect("daily", [res], list(RULES), l1.daily_index_return(flat_index))
    assert c1.sanity_candidates == len(res.outliers["row"])
    for h in l1.DAILY_HORIZONS:
        vals = c1.pool[h].drop_nulls().drop_nans().to_numpy()
        assert np.all(np.abs(vals) <= l1.SANITY_LIMIT_PCT["daily"])
    if c1.sanity_events.height:
        assert set(c1.sanity_events["symbol"]) == {"BRK"}
    # the same move in the index explains it: nothing dropped
    same_index = Bars(w.dates, o, w.high, w.low, c, w.volume)
    c2 = l1.collect("daily", [res], list(RULES), l1.daily_index_return(same_index))
    assert c2.sanity_candidates == 0
