"""Layer 2 tournament: every strategy x capital tier, net of costs, against benchmarks and
200 matched random strategies (docs/PREREGISTRATION.md, "Layer 2" and the strategy gate).

IN-SAMPLE ONLY: all data comes through ``BatteryData`` with the holdout guard locked.

* Daily strategies (classic swing wrappers, event proxy, quant) trade from the first
  trading day of ``BACKTEST_START`` (2011: the 252-day history rule leaves nobody
  eligible during 2010) to 2024-12-31, whose close marks the end (open positions are
  sold at it). Benchmarks over the same window: NIFTY 50, NIFTY 500 (the gate's
  benchmark) and the matching factor index, price-only.
* Intraday strategies (classic MIS wrappers) trade the intraday in-sample period. Their
  benchmark is NIFTY 50 (built from its 1-minute data): NIFTY 500 has no 1-minute data
  and its daily data after 2024 is the daily holdout. Gate (d) (walk-forward) cannot be
  evaluated on ~15 months.
* Gate (e) (holdout) is not run here: the holdout stays locked until the final
  evaluation (Prompt 4).
"""

from __future__ import annotations

import math
import os
import pickle
import time as _time
import zlib
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from datetime import date, time
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import polars as pl

from kite_trader.research.battery import fastio
from kite_trader.research.battery.baselines import (
    DailyRandomContext,
    IntradayGrid,
    RandomSummary,
    buy_and_hold,
    random_daily,
    random_intraday,
    walk_forward,
)
from kite_trader.research.battery.config import BatterySettings
from kite_trader.research.battery.data import BatteryData, build_data
from kite_trader.research.battery.holdout import HoldoutGuard
from kite_trader.research.battery.indicators import atr
from kite_trader.research.battery.layer1 import (
    BAR_MINUTES,
    IntradayBars,
    minute_daily_bars,
    splice,
    window_mask,
)
from kite_trader.research.battery.portfolio import (
    PHASE_OPEN,
    REASONS,
    Book,
    Candidates,
    CostModel,
    chained_cagr,
    curve_metrics,
    equity_curve,
    holding_days,
    simulate,
    trade_metrics,
    yearly_returns,
    years_between,
)
from kite_trader.research.battery.rules import RULES
from kite_trader.research.battery.strategies import (
    ATR_PERIOD,
    DailyMatrix,
    DailySymbol,
    IntradaySymbol,
    QuantSpec,
    SwingParams,
    factor_ranking,
    intraday_candidates,
    market_filter_rows,
    post_results_signal,
    quant_specs,
    rebalance_rows,
    simulate_quant,
    swing_candidates,
)
from kite_trader.research.battery.universe import UniverseMatrix, stock_eligibility
from kite_trader.weekly.data import Bars, index_gaps

FloatArr = npt.NDArray[np.float64]

BACKTEST_START = date(2011, 1, 1)
OOS_YEARS = list(range(2016, 2025))  # walk-forward out-of-sample years (5-year IS before)
BARS_PER_DAY = 75  # 09:15 .. 15:30 in 5-minute bars
SESSION_OPEN_MIN = 9 * 60 + 15
EVENT_NAME = "post_results_drift_proxy"
FACTOR_INDEX = {
    "momentum_12_1": ["NIFTY200 MOMENTUM 30"],
    "low_volatility": ["NIFTY100 LOW VOLATILITY 30"],
    "momentum_lowvol_combo": ["NIFTY200 MOMENTUM 30", "NIFTY100 LOW VOLATILITY 30"],
    "high_52w": [],
}
FAMILIES = ("classic", "quant", "event")
# Every daily row is also compared with the momentum factor index (pre-unlock amendment 3).
MOMENTUM_INDEX = "NIFTY200 MOMENTUM 30"


# --------------------------------------------------------------------------- daily data


@dataclass
class DailyContext:
    matrix: DailyMatrix
    symbols_bars: dict[str, Bars]  # trimmed bars, cut to calendar dates
    indices: dict[str, Bars]  # aligned to the calendar (NaN where missing)
    first: int  # first trade row
    last: int  # last row (2024-12-31 close)
    thin: frozenset[date]
    top_liquid: npt.NDArray[np.bool_]  # point-in-time top 200 by 60-day median traded value
    universe: str = "nifty500"

    @property
    def dates(self) -> list[date]:
        return self.matrix.dates


def _align(b: Bars, pos: dict[date, int], t: int) -> tuple[npt.NDArray[np.int64], Bars]:
    rows = np.array([pos.get(d, -1) for d in b.dates], dtype=np.int64)
    ok = rows >= 0
    return rows[ok], _take(b, ok)


def _take(b: Bars, idx: npt.ArrayLike) -> Bars:
    """Rows ``idx`` (mask or indices) of every array of ``b``."""
    i = np.asarray(idx)
    return Bars(b.dates[i], b.open[i], b.high[i], b.low[i], b.close[i], b.volume[i])


def _matrix_from(um: UniverseMatrix, bars: dict[str, Bars]) -> tuple[DailyMatrix, dict[str, Bars]]:
    cal = list(um.dates)
    pos = {d: i for i, d in enumerate(cal)}
    t, m = len(cal), len(um.symbols)
    o, h, c = (np.full((t, m), np.nan) for _ in range(3))
    trad = np.zeros((t, m), dtype=bool)
    last_row = np.full(m, -1, dtype=np.int64)
    cut: dict[str, Bars] = {}
    for j, s in enumerate(um.symbols):
        b = bars.get(s)
        if b is None:
            continue
        rows, b2 = _align(b, pos, t)
        cut[s] = b2
        o[rows, j], h[rows, j], c[rows, j] = b2.open, b2.high, b2.close
        trad[rows, j] = b2.volume > 0
        last_row[j] = int(rows.max()) if len(rows) else -1
    flag_cols: list[list[int]] = [[] for _ in range(m)]
    col = {s: j for j, s in enumerate(um.symbols)}
    for f in um.flags:
        if f.symbol in col and f.day in pos:
            flag_cols[col[f.symbol]].append(pos[f.day])
    for fc in flag_cols:
        fc.sort()
    close_ff = pd.DataFrame(c).ffill().to_numpy()
    mat = DailyMatrix(
        cal,
        list(um.symbols),
        o,
        h,
        c,
        close_ff,
        trad,
        um.eligible,
        um.mtv,
        um.tier,
        flag_cols,
        last_row,
    )
    return mat, cut


def load_daily(
    data: BatteryData,
    cfg: BatterySettings,
    symbols: Sequence[str],
    thin: frozenset[date],
    *,
    workers: int,
    end: date | None = None,
    trade_start: date = BACKTEST_START,
) -> DailyContext:
    """Daily matrix from the in-sample start to ``end`` (default: the in-sample end; a
    later end needs the unlocked guard). Trading starts on the first day >= ``trade_start``;
    earlier rows are indicator and eligibility warm-up."""
    um = data.universe(symbols, end=end, workers=workers)
    bars = data.daily_bars(um.symbols, end=end, workers=workers)
    mat, cut = _matrix_from(um, bars)
    pos = {d: i for i, d in enumerate(mat.dates)}
    keys = [s.key for s in cfg.data.indices]
    ib = data.daily_bars(keys, end=end)
    indices: dict[str, Bars] = {}
    t = len(mat.dates)
    for k, b in ib.items():
        rows, b2 = _align(b, pos, t)
        arrs = [np.full(t, np.nan) for _ in range(5)]
        for a, src in zip(arrs, (b2.open, b2.high, b2.low, b2.close, b2.volume), strict=True):
            a[rows] = src
        indices[k] = Bars(np.array(mat.dates, dtype=object), *arrs)
    first = next(i for i, d in enumerate(mat.dates) if d >= trade_start)
    return DailyContext(mat, cut, indices, first, t - 1, thin, um.top_liquid)


UNIVERSES = ("nifty500", "top200")


def universe_view(ctx: DailyContext, universe: str) -> DailyContext:
    """The context with eligibility restricted to the point-in-time top 200 by liquidity
    ("top200", the less survivorship-biased subset) or unchanged ("nifty500")."""
    if universe == "nifty500":
        return ctx
    if universe != "top200":
        raise KeyError(f"unknown universe {universe!r}")
    m = replace(ctx.matrix, eligible=ctx.matrix.eligible & ctx.top_liquid)
    return replace(ctx, matrix=m, universe=universe)


GLITCH_PCT, CALM_PCT = 15.0, 5.0


def index_glitches(ctx: DailyContext) -> list[tuple[str, date, float]]:
    """Index closes moving > 15% in a day while NIFTY 500 moves < 5%: broken index data
    (seen in Kite's factor-index history). End-to-end CAGR survives a glitch that
    reverts; volatility, Sharpe and drawdown of that index do not."""
    ref = ctx.indices["NIFTY 500"].close
    with np.errstate(divide="ignore", invalid="ignore"):
        rr = (ref[1:] / ref[:-1] - 1) * 100
    out = []
    for k, b in ctx.indices.items():
        with np.errstate(divide="ignore", invalid="ignore"):
            r = (b.close[1:] / b.close[:-1] - 1) * 100
        bad = np.flatnonzero((np.abs(r) > GLITCH_PCT) & (np.abs(rr) < CALM_PCT))
        out += [(k, ctx.dates[i + 1], float(r[i])) for i in bad]
    return out


def daily_symbol(ctx: DailyContext, col: int) -> DailySymbol | None:
    m = ctx.matrix
    s = m.symbols[col]
    b = ctx.symbols_bars.get(s)
    if b is None or len(b.dates) < 3:
        return None
    pos = {d: i for i, d in enumerate(m.dates)}
    cal = np.array([pos[d] for d in b.dates], dtype=np.int64)
    flag_next = np.zeros(len(cal), dtype=bool)
    rows = set(m.flag_cols[col])
    for i in range(len(cal) - 1):
        if int(cal[i + 1]) in rows:
            flag_next[i] = True
    return DailySymbol(
        col,
        b,
        cal,
        m.eligible[cal, col],
        m.mtv[cal, col],
        m.tier[cal, col],
        atr(b, ATR_PERIOD),
        flag_next,
        np.array([d in ctx.thin for d in b.dates], dtype=bool),
    )


@dataclass(frozen=True)
class DailyCandidateJob:
    sym: DailySymbol
    rules: tuple[str, ...]
    first_entry: int
    index_gap: FloatArr  # NIFTY 500 gap % aligned with the stock's bars (event proxy)


def daily_candidate_job(job: DailyCandidateJob) -> dict[str, list[tuple[Any, ...]]]:
    """Candidate rows per strategy for one stock: every classic rule (swing wrapper) and
    the event proxy."""
    out: dict[str, list[tuple[Any, ...]]] = {}
    p = SwingParams()
    for name in job.rules:
        sig = RULES[name].fn(job.sym.bars)
        out[name] = swing_candidates(job.sym, sig, job.first_entry, p)
    ev = post_results_signal(job.sym.bars, job.index_gap)
    out[EVENT_NAME] = swing_candidates(
        job.sym, ev, job.first_entry, SwingParams(atr_mult=2.5, max_hold=20, opposite_exit=False)
    )
    return out


def daily_candidates(
    ctx: DailyContext, rules: Sequence[str], *, workers: int, progress: Callable[[str], None]
) -> dict[str, Candidates]:
    gap_by_date = index_gaps(_dense(ctx.indices["NIFTY 500"]))
    jobs = []
    for col in range(len(ctx.matrix.symbols)):
        s = daily_symbol(ctx, col)
        if s is None:
            continue
        ig = np.array([gap_by_date.get(d, np.nan) for d in s.bars.dates], dtype=float)
        jobs.append(DailyCandidateJob(s, tuple(rules), ctx.first, ig))
    progress(f"daily candidates: {len(jobs)} stocks x {len(rules)} rules + event proxy")
    res = fastio.parallel_map(daily_candidate_job, jobs, workers)
    names = [*rules, EVENT_NAME]
    return {n: Candidates.from_rows([r for d in res for r in d.get(n, [])]) for n in names}


def _dense(b: Bars) -> Bars:
    ok = np.isfinite(b.close) & np.isfinite(b.open)
    return _take(b, ok)


# --------------------------------------------------------------------------- intraday data


@dataclass(frozen=True)
class IntradayCandidateJob:
    symbol: str
    col: int
    cfg: BatterySettings
    latest: date
    start: date
    switch: date
    index_gap: dict[date, float]
    day_index: dict[date, int]
    rules: tuple[str, ...]


@dataclass
class IntradayOutput:
    col: int
    rows: dict[str, list[tuple[Any, ...]]]
    open: npt.NDArray[np.float32]  # [day, bar]
    close: npt.NDArray[np.float32]
    tradable: npt.NDArray[np.bool_]
    eligible: npt.NDArray[np.bool_]  # [day]
    mtv: FloatArr
    tier: npt.NDArray[np.int8]


def _empty_intraday(col: int, n_days: int) -> IntradayOutput:
    return IntradayOutput(
        col,
        {},
        np.full((n_days, BARS_PER_DAY), np.nan, dtype=np.float32),
        np.full((n_days, BARS_PER_DAY), np.nan, dtype=np.float32),
        np.zeros((n_days, BARS_PER_DAY), dtype=bool),
        np.zeros(n_days, dtype=bool),
        np.full(n_days, np.nan),
        np.zeros(n_days, dtype=np.int8),
    )


def intraday_candidate_job(job: IntradayCandidateJob) -> IntradayOutput:
    data = build_data(job.cfg, HoldoutGuard(job.cfg, intraday_latest=job.latest))
    minute = data.minute_frame(job.symbol, job.start)
    daily = data.daily_bars([job.symbol]).get(job.symbol) or fastio._empty_bars()
    return intraday_from_frames(job, minute, daily)


def intraday_from_frames(
    job: IntradayCandidateJob, minute: pl.DataFrame, daily: Bars
) -> IntradayOutput:
    n_days = len(job.day_index)
    out = _empty_intraday(job.col, n_days)
    if minute.is_empty():
        return out
    cfg = job.cfg
    ctx = splice(daily, minute_daily_bars(minute), job.switch)
    if len(ctx.dates) < 2:
        return out
    el = stock_eligibility(job.symbol, ctx, job.index_gap, cfg.data.universe, cfg.slippage)
    for i in range(1, len(ctx.dates)):  # day D uses the previous trading day
        di = job.day_index.get(ctx.dates[i])
        if di is not None:
            out.eligible[di] = bool(el.eligible[i - 1])
            out.mtv[di] = float(el.mtv[i - 1])
            out.tier[di] = int(el.tier[i - 1])
    ib = IntradayBars.from_frame(fastio.resample(minute, BAR_MINUTES))
    dates = [date.fromordinal(int(d)) for d in ib.day]
    didx = np.array([job.day_index.get(d, -1) for d in dates], dtype=np.int64)
    bod = (ib.start.astype(np.int64) - SESSION_OPEN_MIN) // BAR_MINUTES
    keep = (didx >= 0) & (bod >= 0) & (bod < BARS_PER_DAY)
    if not keep.any():
        return out
    sub = _take(ib.bars, keep)
    sib = IntradayBars(sub, ib.day[keep], ib.start[keep])
    didx, bod = didx[keep], bod[keep]
    out.open[didx, bod] = sub.open
    out.close[didx, bod] = sub.close
    out.tradable[didx, bod] = sub.volume > 0
    gbar = didx * BARS_PER_DAY + bod
    cut = _cutoff_bars(sib, cfg.intraday.exit_cutoff)
    entry_ok = window_mask(sib) & out.eligible[didx]
    s = IntradaySymbol(
        job.col, sub, gbar, cut, entry_ok, out.mtv[didx], out.tier[didx], atr(sub, ATR_PERIOD)
    )
    for name in job.rules:
        out.rows[name] = intraday_candidates(s, RULES[name].fn(sub))
    return out


def _cutoff_bars(ib: IntradayBars, cutoff: time) -> npt.NDArray[np.int64]:
    """Per bar: index of the last bar of its day ending at or before ``cutoff`` (-1 if
    none), read from the data."""
    n = len(ib.day)
    day = ib.day.astype(np.int64)
    end = ib.start.astype(np.int64) + BAR_MINUTES
    key = day * 1440 + end
    cut = cutoff.hour * 60 + cutoff.minute
    j = np.searchsorted(key, day * 1440 + cut, side="right") - 1
    jj = np.clip(j, 0, max(n - 1, 0))
    ok = (j >= 0) & (day[jj] == day)
    return np.where(ok, jj, -1).astype(np.int64)


@dataclass
class IntradayContext:
    grid: IntradayGrid
    candidates: dict[str, Candidates]
    nifty50: Bars  # daily bars over the grid days (from 1-minute data)
    symbols: list[str]


def intraday_candidates_all(
    data: BatteryData,
    cfg: BatterySettings,
    symbols: Sequence[str],
    rules: Sequence[str],
    *,
    latest: date,
    start: date,
    end: date,
    workers: int,
    index_context: tuple[Bars, dict[date, float], frozenset[date]],
    progress: Callable[[str], None],
) -> IntradayContext:
    spliced, gaps, regular = index_context
    days = sorted(d for d in regular if start <= d <= end)
    day_index = {d: i for i, d in enumerate(days)}
    switch = cfg.periods.daily.holdout_start
    jobs = [
        IntradayCandidateJob(s, j, cfg, latest, start, switch, gaps, day_index, tuple(rules))
        for j, s in enumerate(symbols)
    ]
    progress(f"intraday candidates: {len(jobs)} stocks x {len(rules)} rules")
    res = fastio.parallel_map(intraday_candidate_job, jobs, workers)
    n_days, m = len(days), len(symbols)
    grid = IntradayGrid(
        np.full((n_days, m, BARS_PER_DAY), np.nan, dtype=np.float32),
        np.full((n_days, m, BARS_PER_DAY), np.nan, dtype=np.float32),
        np.zeros((n_days, m, BARS_PER_DAY), dtype=bool),
        np.zeros((n_days, m), dtype=bool),
        np.full((n_days, m), np.nan),
        np.zeros((n_days, m), dtype=np.int8),
        BARS_PER_DAY,
        days,
    )
    for r in res:
        grid.open[:, r.col, :] = r.open
        grid.close[:, r.col, :] = r.close
        grid.tradable[:, r.col, :] = r.tradable
        grid.eligible[:, r.col] = r.eligible
        grid.mtv[:, r.col] = r.mtv
        grid.tier[:, r.col] = r.tier
    cands = {
        n: Candidates.from_rows([row for r in res for row in r.rows.get(n, [])]) for n in rules
    }
    pos = {d: i for i, d in enumerate(spliced.dates)}
    rows = [pos[d] for d in days if d in pos]
    n50 = _take(spliced, rows)
    return IntradayContext(grid, cands, n50, list(symbols))


# --------------------------------------------------------------------------- strategy jobs


@dataclass(frozen=True)
class StrategyJob:
    name: str
    family: str  # classic | quant | event
    timeframe: str  # daily | intraday
    product: str
    tiers: tuple[tuple[float, int], ...]  # (capital, max positions)
    draws: int
    seed: int
    candidates: Candidates | None = None
    quant: QuantSpec | None = None
    ranking: dict[int, list[int]] | None = None
    filter_ok: dict[int, bool] | None = None
    post_hoc: bool = False
    weight: float = 1.0  # rough cost, for the ETA
    universe: str = "nifty500"
    random_curves: bool = False  # keep the median random equity curve (holdout charts)


@dataclass
class TierResult:
    capital: float
    max_positions: int
    metrics: dict[str, float]
    equity: FloatArr  # net, at each close of the window (first point = capital)
    gross_equity: FloatArr
    yearly: dict[int, float]
    random: RandomSummary
    reasons: dict[str, int]
    random_median: FloatArr | None = None  # pointwise median random equity (if requested)


@dataclass
class StrategyResult:
    name: str
    family: str
    timeframe: str
    product: str
    post_hoc: bool
    universe: str = "nifty500"
    tiers: list[TierResult] = field(default_factory=list)
    seconds: float = 0.0


@dataclass
class Shared:
    """Data every strategy worker needs (loaded once per process)."""

    daily: dict[str, DailyRandomContext]  # by universe
    grid: IntradayGrid | None
    costs: dict[str, CostModel]


_SHARED: Shared | None = None


def _init_worker(path: str) -> None:
    global _SHARED  # noqa: PLW0603 - one read-only copy per worker process
    with open(path, "rb") as fh:
        _SHARED = pickle.load(fh)  # noqa: S301 - our own temporary file


def set_shared(shared: Shared) -> None:
    """In-process runs (tests, workers=1)."""
    global _SHARED  # noqa: PLW0603
    _SHARED = shared


def stable_seed(base: int, *parts: object) -> int:
    return zlib.crc32("|".join(map(str, (base, *parts))).encode()) & 0x7FFFFFFF


def run_strategy(job: StrategyJob) -> StrategyResult:
    assert _SHARED is not None, "worker not initialised"
    t0 = _time.monotonic()
    sh = _SHARED
    costs = sh.costs[job.product]
    res = StrategyResult(
        job.name, job.family, job.timeframe, job.product, job.post_hoc, job.universe
    )
    for ti, (capital, n) in enumerate(job.tiers):
        if job.timeframe == "daily":
            res.tiers.append(_daily_tier(job, sh.daily[job.universe], costs, capital, n, ti))
        else:
            assert sh.grid is not None
            res.tiers.append(_intraday_tier(job, sh.grid, costs, capital, n, ti))
    res.seconds = _time.monotonic() - t0
    return res


def _reasons(book: Book) -> dict[str, int]:
    c = Counter(book.trades.reason.tolist())
    return {REASONS[k]: int(v) for k, v in sorted(c.items())}


def _daily_tier(  # noqa: PLR0917
    job: StrategyJob, ctx: DailyRandomContext, costs: CostModel, capital: float, n: int, ti: int
) -> TierResult:
    m = ctx.m
    if job.quant is not None:
        assert job.ranking is not None and job.filter_ok is not None
        book = simulate_quant(m, job.ranking, job.filter_ok, job.quant, capital, n, costs, ctx.last)
    else:
        assert job.candidates is not None
        book = simulate(job.candidates, capital, n, costs, keys_per_day=3, mark=m.close_ff)
    rows = slice(ctx.first - 1, ctx.last + 1)
    dates = m.dates[rows]
    full = len(m.dates)
    eq = equity_curve(book, full, mark=m.close_ff)[rows]
    geq = equity_curve(book, full, mark=m.close_ff, gross=True)[rows]
    eq[0] = geq[0] = capital  # the day before the first trade day
    met = curve_metrics(eq, dates)
    yrs = years_between(dates[0], dates[-1])
    met |= trade_metrics(book, yrs, float(np.mean(eq)), hold=holding_days(book).astype(float))
    met["gross_cagr"] = curve_metrics(geq, dates)["cagr"]
    rng = np.random.default_rng(stable_seed(job.seed, job.name, job.universe, ti))
    cagrs, dropped, trades, curves = [], 0, [], []
    for _ in range(job.draws if len(book) else 0):
        rb, d = random_daily(book, ctx, costs, rng)
        cagrs.append(_final_cagr(rb, yrs))
        dropped += d
        trades.append(len(rb))
        if job.random_curves:
            rc = equity_curve(rb, full, mark=m.close_ff)[rows]
            rc[0] = capital
            curves.append(rc)
    return TierResult(
        capital,
        n,
        met,
        eq,
        geq,
        yearly_returns(eq, dates, capital),
        RandomSummary(tuple(cagrs), dropped, float(np.mean(trades)) if trades else 0.0),
        _reasons(book),
        np.median(np.vstack(curves), axis=0) if curves else None,
    )


def _final_cagr(book: Book, years: float) -> float:
    from kite_trader.research.battery.portfolio import cagr  # noqa: PLC0415

    return cagr(book.capital, book.final_equity, years)


def intraday_hold_minutes(book: Book, bars_per_day: int) -> FloatArr:
    eg, xg = book.trades.entry_key // 3, book.trades.exit_key // 3
    phase = book.trades.exit_key % 3
    return np.asarray(((xg - eg) + (phase != PHASE_OPEN)) * BAR_MINUTES, dtype=float)


def _intraday_tier(  # noqa: PLR0917
    job: StrategyJob, g: IntradayGrid, costs: CostModel, capital: float, n: int, ti: int
) -> TierResult:
    assert job.candidates is not None
    book = simulate(job.candidates, capital, n, costs, keys_per_day=g.keys_per_day)
    days = list(g.days)
    eq_days = equity_curve(book, len(days))
    geq_days = equity_curve(book, len(days), gross=True)
    eq = np.concatenate([[capital], eq_days])
    geq = np.concatenate([[capital], geq_days])
    dates = [days[0], *days]
    met = curve_metrics(eq, dates)
    yrs = years_between(dates[0], dates[-1])
    met |= trade_metrics(
        book, yrs, float(np.mean(eq)), hold=intraday_hold_minutes(book, g.bars_per_day)
    )
    met["gross_cagr"] = curve_metrics(geq, dates)["cagr"]
    rng = np.random.default_rng(stable_seed(job.seed, job.name, job.universe, ti))
    cagrs, dropped, trades = [], 0, []
    for _ in range(job.draws if len(book) else 0):
        rb, d = random_intraday(book, g, costs, rng)
        cagrs.append(_final_cagr(rb, yrs))
        dropped += d
        trades.append(len(rb))
    return TierResult(
        capital,
        n,
        met,
        eq,
        geq,
        {},
        RandomSummary(tuple(cagrs), dropped, float(np.mean(trades)) if trades else 0.0),
        _reasons(book),
    )


def run_jobs(
    jobs: Sequence[StrategyJob],
    shared: Shared,
    *,
    workers: int,
    scratch: Path,
    progress: Callable[[str], None],
) -> list[StrategyResult]:
    """Run strategy jobs in parallel (one shared-data copy per worker), printing progress
    and an ETA weighted by each job's expected cost."""
    total_w = sum(j.weight for j in jobs) or 1.0
    done_w = 0.0
    out: list[StrategyResult] = []
    t0 = _time.monotonic()
    n = fastio.worker_count(workers, len(jobs))

    def tick(r: StrategyResult, w: float) -> None:
        nonlocal done_w
        done_w += w
        el = _time.monotonic() - t0
        eta = el / done_w * (total_w - done_w) if done_w else math.nan
        progress(
            f"{len(out)}/{len(jobs)} strategies  {el / 60:5.1f} min  "
            f"ETA {eta / 60:5.1f} min  ({r.name})"
        )

    if n == 1:
        set_shared(shared)
        for j in jobs:
            out.append(run_strategy(j))
            tick(out[-1], j.weight)
        return out
    scratch.mkdir(parents=True, exist_ok=True)
    path = scratch / f"tournament_shared_{os.getpid()}.pkl"
    with path.open("wb") as fh:
        pickle.dump(shared, fh, protocol=pickle.HIGHEST_PROTOCOL)
    try:
        # heaviest first so the pool drains evenly
        order = sorted(jobs, key=lambda j: -j.weight)
        with ProcessPoolExecutor(
            max_workers=n, initializer=_init_worker, initargs=(str(path),)
        ) as pool:
            futs = {pool.submit(run_strategy, j): j for j in order}
            for f in as_completed(futs):
                out.append(f.result())
                tick(out[-1], futs[f].weight)
    finally:
        path.unlink(missing_ok=True)
    return out


def classic_and_event_jobs(  # noqa: PLR0917
    daily: dict[str, Candidates] | None,
    intraday: dict[str, Candidates] | None,
    tiers: tuple[tuple[float, int], ...],
    draws: int,
    seed: int,
    families: Iterable[str],
    *,
    universe: str = "nifty500",
) -> list[StrategyJob]:
    fam = set(families)
    jobs: list[StrategyJob] = []
    for name, c in (daily or {}).items():
        family = "event" if name == EVENT_NAME else "classic"
        if family not in fam:
            continue
        jobs.append(
            StrategyJob(
                name,
                family,
                "daily",
                "CNC",
                tiers,
                draws,
                seed,
                candidates=c,
                weight=1.0 + len(c) / 20000,
                universe=universe,
            )
        )
    if "classic" in fam:
        for name, c in (intraday or {}).items():
            jobs.append(
                StrategyJob(
                    name,
                    "classic",
                    "intraday",
                    "MIS",
                    tiers,
                    draws,
                    seed,
                    candidates=c,
                    weight=1.0 + len(c) / 20000,
                )
            )
    return jobs


def quant_jobs(
    ctx: DailyContext,
    tiers: tuple[tuple[float, int], ...],
    draws: int,
    seed: int,
    *,
    universe: str = "nifty500",
) -> list[StrategyJob]:
    m = ctx.matrix
    rows = rebalance_rows(m.dates, ctx.first, ctx.last)
    filt = market_filter_rows(ctx.indices["NIFTY 500"].close, rows)
    rankings = {
        f: {t: factor_ranking(m, t, f) for t in rows} for f in {s.factor for s in quant_specs()}
    }
    return [
        StrategyJob(
            spec.name,
            "quant",
            "daily",
            "CNC",
            tiers,
            draws,
            seed,
            quant=spec,
            ranking=rankings[spec.factor],
            filter_ok=filt,
            post_hoc=spec.post_hoc,
            weight=3.0,
            universe=universe,
        )
        for spec in quant_specs()
    ]


# --------------------------------------------------------------------------- leaderboard


@dataclass(frozen=True)
class Benchmark:
    name: str
    metrics: dict[str, float]
    equity: FloatArr
    yearly: dict[int, float]
    dates: list[date]


def daily_benchmarks(ctx: DailyContext, capital: float = 1.0) -> dict[str, Benchmark]:
    out = {}
    rows = slice(ctx.first - 1, ctx.last + 1)
    dates = ctx.dates[rows]
    for k, b in ctx.indices.items():
        if not np.isfinite(b.open[ctx.first]):
            continue
        eq = np.concatenate(
            [[capital], buy_and_hold(b.open, b.close, ctx.first, ctx.last, capital)]
        )
        out[k] = Benchmark(
            k, curve_metrics(eq, dates), eq, yearly_returns(eq, dates, capital), dates
        )
    return out


def intraday_benchmark(ic: IntradayContext, capital: float = 1.0) -> Benchmark:
    b = ic.nifty50
    days = list(ic.grid.days)
    eq = np.concatenate([[capital], buy_and_hold(b.open, b.close, 0, len(b.close) - 1, capital)])
    dates = [days[0], *days]
    return Benchmark("NIFTY 50", curve_metrics(eq, dates), eq, {}, dates)


def leaderboard(
    results: Sequence[StrategyResult],
    daily_bench: dict[str, Benchmark],
    intra_bench: Benchmark | None,
    *,
    min_excess: float,
    random_pct: float,
) -> pl.DataFrame:
    """One row per strategy x tier with the gate checks (a)-(d); (e) is not run."""
    wf = quant_walk_forward(results, daily_bench)
    n500 = daily_bench.get("NIFTY 500")
    rows = []
    for r in results:
        for t in r.tiers:
            m = t.metrics
            if r.timeframe == "daily":
                bench = n500
                bench_name = "NIFTY 500"
            else:
                bench = intra_bench
                bench_name = "NIFTY 50"
            b_cagr = bench.metrics["cagr"] if bench else math.nan
            b_sharpe = bench.metrics["sharpe"] if bench else math.nan
            excess = m["cagr"] - b_cagr
            p95 = t.random.p95
            if r.timeframe == "intraday":
                d_val, d_note = math.nan, "n/a: ~15-month intraday in-sample"
            elif r.family == "quant":
                factor = r.name.split("_filter")[0].split("_nobuffer")[0]
                w = wf.get((factor, t.capital, r.universe))
                d_val = w.oos_excess if w else math.nan
                d_note = "walk-forward over buffer x filter"
            else:
                d_val = chained_cagr(t.yearly, OOS_YEARS) - (
                    chained_cagr(n500.yearly, OOS_YEARS) if n500 else math.nan
                )
                d_note = "fixed rule: 2016-2024 out-of-sample years"
            factor_cols = {}
            if r.family == "quant":
                factor = r.name.split("_filter")[0].split("_nobuffer")[0]
                idx = FACTOR_INDEX.get(factor, [])
                for k in idx:
                    if k in daily_bench:
                        factor_cols[k] = daily_bench[k].metrics["cagr"]
            trades = int(m["trades"])
            gate_a = trades > 0 and excess >= min_excess
            gate_b = trades > 0 and m["sharpe"] > b_sharpe
            gate_c = trades > 0 and math.isfinite(p95) and m["cagr"] > p95
            gate_d = trades > 0 and math.isfinite(d_val) and d_val > 0
            rows.append(
                {
                    "family": r.family,
                    "strategy": r.name,
                    "timeframe": r.timeframe,
                    "product": r.product,
                    "post_hoc": r.post_hoc,
                    "universe": r.universe,
                    "capital": t.capital,
                    "max_positions": t.max_positions,
                    "cagr": m["cagr"],
                    "gross_cagr": m["gross_cagr"],
                    "benchmark": bench_name,
                    "benchmark_cagr": b_cagr,
                    "excess_cagr": excess,
                    "factor_index": ", ".join(factor_cols) or None,
                    "excess_vs_momentum30": (
                        m["cagr"] - daily_bench[MOMENTUM_INDEX].metrics["cagr"]
                        if r.timeframe == "daily" and MOMENTUM_INDEX in daily_bench
                        else None
                    ),
                    "excess_vs_factor": (
                        m["cagr"] - float(np.mean(list(factor_cols.values())))
                        if factor_cols
                        else None
                    ),
                    "vol": m["vol"],
                    "sharpe": m["sharpe"],
                    "benchmark_sharpe": b_sharpe,
                    "sortino": m["sortino"],
                    "max_dd": m["max_dd"],
                    "longest_dd_days": m["longest_dd_days"],
                    "trades": trades,
                    "trades_per_year": m["trades_per_year"],
                    "avg_hold": m["avg_hold"],
                    "hold_unit": "days" if r.timeframe == "daily" else "minutes",
                    "win_rate": m["win_rate"],
                    "profit_factor": m["profit_factor"],
                    "charges": m["charges"],
                    "slippage": m["slippage"],
                    "cost_pct_per_year": m["cost_pct_per_year"],
                    "skipped_liquidity": int(m["skipped_liquidity"]),
                    "skipped_unaffordable": int(m["skipped_unaffordable"]),
                    "skipped_no_slot": int(m["skipped_slots"]),
                    "random_p95_cagr": p95,
                    "random_percentile": t.random.percentile_of(m["cagr"]),
                    "random_mean_trades": t.random.mean_trades,
                    "random_dropped": t.random.dropped,
                    "oos_excess": d_val,
                    "gate_d_basis": d_note,
                    "gate_a": gate_a,
                    "gate_b": gate_b,
                    "gate_c": gate_c,
                    "gate_d": gate_d,
                    "gate_e": "not run (holdout locked)",
                    "pass_a_to_d": gate_a and gate_b and gate_c and gate_d,
                }
            )
    df = pl.DataFrame(rows, infer_schema_length=None)
    return df.sort(["pass_a_to_d", "excess_cagr"], descending=[True, True], nulls_last=True)


def quant_walk_forward(
    results: Sequence[StrategyResult], daily_bench: dict[str, Benchmark]
) -> dict[tuple[str, float, str], Any]:
    """(factor, capital, universe) -> WalkForward over the four buffer x filter
    variants."""
    n500 = daily_bench.get("NIFTY 500")
    if n500 is None:
        return {}
    by: dict[tuple[str, float, str], dict[str, dict[int, float]]] = {}
    for r in results:
        if r.family != "quant":
            continue
        factor = r.name.split("_filter")[0].split("_nobuffer")[0]
        for t in r.tiers:
            by.setdefault((factor, t.capital, r.universe), {})[r.name] = t.yearly
    return {k: walk_forward(v, n500.yearly, OOS_YEARS) for k, v in by.items()}
