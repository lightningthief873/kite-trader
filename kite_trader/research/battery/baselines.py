"""Layer 2 baselines: random strategies, index buy-and-hold, walk-forward.

Random strategies (gate (c)): 200 per strategy x tier, with the strategy's own trade
count, holding periods, product and tier, on random eligible stocks and dates.

* Daily: the strategy's book is split into its slots. Each slot's timeline is a sequence
  of occupied spans (one per trade: its holding period and exit type, open or close) and
  idle gaps; a random strategy shuffles the spans and the gaps of every slot
  independently (same counts and lengths, new dates) and puts a random stock into each
  span: eligible on the day before the entry, tradable (volume > 0) on the entry and exit
  days, no split flag in between, affordable (one share fits the strategy's smallest
  position) and liquid enough for its largest one. Up to ``MAX_REDRAWS`` draws per span;
  spans still without a stock are dropped (counted). It then runs through the same
  ``simulate`` (same costs, sizing and slots) and is scored by its CAGR.
* Intraday: each trading day of the strategy keeps its schedule (entry and exit bars,
  directions) and is moved to a random in-sample day (distinct days), with random stocks
  that are eligible that day and tradable at both bars.

Walk-forward (gate (d)): for the quant strategies' free choices (keep-buffer on/off,
market filter on/off), rolling 5-year in-sample / 1-year out-of-sample windows within
2011..2024: in each window the variant with the best in-sample excess CAGR over NIFTY 500
is picked, its next calendar year is the out-of-sample year, and the chained
out-of-sample years give the out-of-sample excess CAGR. Calendar-year returns come from
each variant's continuous backtest (a position opened before a window's first day is
carried in), which is how the strategy would actually have been run.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from kite_trader.research.battery.portfolio import (
    PHASE_OPEN,
    REASON_ID,
    Book,
    Candidates,
    CostModel,
    chained_cagr,
    simulate,
)
from kite_trader.research.battery.strategies import DailyMatrix

FloatArr = npt.NDArray[np.float64]
BoolArr = npt.NDArray[np.bool_]
IntArr = npt.NDArray[np.int64]

MAX_REDRAWS = 60
WF_IS_YEARS = 5
_RANDOM_REASON = REASON_ID["time"]


# --------------------------------------------------------------------------- random daily


def slot_spans(book: Book) -> dict[int, list[tuple[int, int, int]]]:
    """Per slot: (entry day, occupied days, exit phase) sorted by entry. A trade exiting
    at an open occupies entry .. exit-1; otherwise entry .. exit."""
    out: dict[int, list[tuple[int, int, int]]] = {}
    ed, xd = book.entry_day.tolist(), book.exit_day.tolist()
    ph = (book.trades.exit_key % 3).tolist()
    for s, e, x, p in zip(book.slot.tolist(), ed, xd, ph, strict=True):
        occ = (x - e) if p == PHASE_OPEN else (x - e + 1)
        out.setdefault(int(s), []).append((int(e), max(int(occ), 1), int(p)))
    for v in out.values():
        v.sort()
    return out


def shuffled_schedule(
    spans: list[tuple[int, int, int]], first: int, last: int, rng: np.random.Generator
) -> list[tuple[int, int, int]]:
    """One slot's spans and idle gaps in random order: (entry day, exit day, phase)."""
    gaps = []
    cursor = first
    for e, occ, _ in spans:
        gaps.append(max(e - cursor, 0))
        cursor = e + occ
    gaps.append(max(last + 1 - cursor, 0))
    order = rng.permutation(len(spans))
    gap_order = rng.permutation(len(gaps))
    day = first
    out = []
    for k, i in enumerate(order):
        day += gaps[gap_order[k]]
        _, occ, p = spans[i]
        e = day
        x = e + occ if p == PHASE_OPEN else e + occ - 1
        out.append((e, min(x, last), p if x <= last else 2))
        day += occ
    return out


@dataclass
class DailyRandomContext:
    m: DailyMatrix
    cumflag: npt.NDArray[np.int32]  # cumulative split flags per column through each row
    first: int  # first trade row (entry)
    last: int  # last row


def flag_cumsum(m: DailyMatrix) -> npt.NDArray[np.int32]:
    f = np.zeros(m.close.shape, dtype=np.int32)
    for j, rows in enumerate(m.flag_cols):
        for r in rows:
            f[r, j] += 1
    return np.cumsum(f, axis=0, dtype=np.int32)


def _value_bounds(book: Book, max_adv: float) -> tuple[float, float]:
    """(max share price, min median traded value) for random stocks: one share must fit
    a typical small position of the strategy (10th percentile of its entry values; the
    minimum would let one cash-capped leftover entry block every draw) and a typical
    large one (90th percentile) must stay under the liquidity cap."""
    values = book.qty * book.entry_fill
    lo, hi = np.percentile(values, [10, 90])
    return float(lo), float(hi) / max_adv


def _draw(
    valid_fn: Any, size: int, n_cols: int, rng: np.random.Generator
) -> tuple[npt.NDArray[np.int64], BoolArr]:
    cols = rng.integers(0, n_cols, size=size)
    ok = valid_fn(np.arange(size), cols)
    for _ in range(MAX_REDRAWS):
        bad = np.flatnonzero(~ok)
        if not len(bad):
            break
        cols[bad] = rng.integers(0, n_cols, size=len(bad))
        ok[bad] = valid_fn(bad, cols[bad])
    return cols, ok


def random_daily(
    book: Book, ctx: DailyRandomContext, costs: CostModel, rng: np.random.Generator
) -> tuple[Book, int]:
    """One random daily strategy matched to ``book``: (its book, spans dropped)."""
    if not len(book):
        return book, 0
    sched = [
        x
        for spans in slot_spans(book).values()
        for x in shuffled_schedule(spans, ctx.first, ctx.last, rng)
    ]
    e = np.array([s[0] for s in sched], dtype=np.int64)
    x = np.array([s[1] for s in sched], dtype=np.int64)
    p = np.array([s[2] for s in sched], dtype=np.int64)
    sig = np.maximum(e - 1, 0)
    m = ctx.m
    max_price, min_mtv = _value_bounds(book, costs.max_adv)

    def valid(i: npt.NDArray[np.int64], j: npt.NDArray[np.int64]) -> BoolArr:
        ee, xx, ss = e[i], x[i], sig[i]
        with np.errstate(invalid="ignore"):
            return np.asarray(
                m.eligible[ss, j]
                & m.tradable[ee, j]
                & m.tradable[xx, j]
                & (ctx.cumflag[xx, j] - ctx.cumflag[ee, j] == 0)
                & (m.close[ss, j] <= max_price)
                & (m.mtv[ss, j] >= min_mtv),
                dtype=bool,
            )

    cols, ok = _draw(valid, len(e), len(m.symbols), rng)
    keep = np.flatnonzero(ok)
    e, x, p, sig, cols = e[keep], x[keep], p[keep], sig[keep], cols[keep]
    exit_raw = np.where(p == PHASE_OPEN, m.open[x, cols], m.close[x, cols])
    c = Candidates(
        cols.astype(np.int32),
        e * 3,
        x * 3 + p,
        m.open[e, cols].astype(np.float64),
        exit_raw.astype(np.float64),
        np.ones(len(e), dtype=np.int8),
        m.mtv[sig, cols].astype(np.float64),
        m.tier[sig, cols].astype(np.int8),
        np.full(len(e), _RANDOM_REASON, dtype=np.int8),
    )
    sim = simulate(c, book.capital, book.max_positions, costs, keys_per_day=3, mark=m.close_ff)
    return sim, int(len(ok) - len(keep))


# --------------------------------------------------------------------------- random intraday


@dataclass
class IntradayGrid:
    """5-minute prices of every stock on the intraday grid: [day, symbol, bar of day]."""

    open: npt.NDArray[np.float32]
    close: npt.NDArray[np.float32]
    tradable: BoolArr
    eligible: BoolArr  # [day, symbol]: eligible (previous day's data) on a regular day
    mtv: FloatArr  # [day, symbol]
    tier: npt.NDArray[np.int8]  # [day, symbol]
    bars_per_day: int
    days: list[Any] = field(default_factory=list)  # date of each day index

    @property
    def keys_per_day(self) -> int:
        return self.bars_per_day * 3


def random_intraday(
    book: Book, g: IntradayGrid, costs: CostModel, rng: np.random.Generator
) -> tuple[Book, int]:
    """One random intraday strategy matched to ``book``."""
    if not len(book):
        return book, 0
    nb = g.bars_per_day
    eg = book.trades.entry_key // 3
    xg = book.trades.exit_key // 3
    p = (book.trades.exit_key % 3).astype(np.int64)
    day = eg // nb
    be, bx = eg % nb, xg % nb
    real_days = np.unique(day)
    pool = np.flatnonzero(g.eligible.any(axis=1))
    v_days = rng.choice(pool, size=len(real_days), replace=len(real_days) > len(pool))
    v = v_days[np.searchsorted(real_days, day)]
    max_price, min_mtv = _value_bounds(book, costs.max_adv)

    def valid(i: npt.NDArray[np.int64], j: npt.NDArray[np.int64]) -> BoolArr:
        vv, b1, b2 = v[i], be[i], bx[i]
        with np.errstate(invalid="ignore"):
            return np.asarray(
                g.eligible[vv, j]
                & g.tradable[vv, j, b1]
                & g.tradable[vv, j, b2]
                & (g.open[vv, j, b1] <= max_price)
                & (g.mtv[vv, j] >= min_mtv),
                dtype=bool,
            )

    cols, ok = _draw(valid, len(v), g.open.shape[1], rng)
    keep = np.flatnonzero(ok)
    v, be, bx, p, cols = v[keep], be[keep], bx[keep], p[keep], cols[keep]
    exit_raw = np.where(p == PHASE_OPEN, g.open[v, cols, bx], g.close[v, cols, bx])
    c = Candidates(
        cols.astype(np.int32),
        (v * nb + be) * 3,
        (v * nb + bx) * 3 + p,
        g.open[v, cols, be].astype(np.float64),
        exit_raw.astype(np.float64),
        book.trades.direction[keep].astype(np.int8),
        g.mtv[v, cols].astype(np.float64),
        g.tier[v, cols].astype(np.int8),
        np.full(len(v), _RANDOM_REASON, dtype=np.int8),
    )
    sim = simulate(c, book.capital, book.max_positions, costs, keys_per_day=g.keys_per_day)
    return sim, int(len(ok) - len(keep))


@dataclass(frozen=True)
class RandomSummary:
    cagrs: tuple[float, ...]
    dropped: int  # spans/trades that found no valid random stock, over all draws
    mean_trades: float

    @property
    def p95(self) -> float:
        return float(np.percentile(self.cagrs, 95)) if self.cagrs else math.nan

    def percentile_of(self, value: float) -> float:
        """% of random strategies with a lower CAGR (ties count half)."""
        if not self.cagrs or not math.isfinite(value):
            return math.nan
        a = np.asarray(self.cagrs)
        return float((np.sum(a < value) + 0.5 * np.sum(a == value)) / len(a) * 100)


# --------------------------------------------------------------------------- benchmarks


def buy_and_hold(
    open_: FloatArr, close: FloatArr, first: int, last: int, capital: float
) -> FloatArr:
    """Buy at ``first``'s open, mark at each close through ``last`` (price-only, no costs:
    an index is not directly tradable)."""
    c = np.asarray(close[first : last + 1], dtype=float)
    c = _ffill(c)
    return capital * c / float(open_[first])


def _ffill(x: FloatArr) -> FloatArr:
    out = x.copy()
    for i in range(1, len(out)):
        if not np.isfinite(out[i]):
            out[i] = out[i - 1]
    return out


# --------------------------------------------------------------------------- walk-forward


@dataclass(frozen=True)
class WalkForward:
    oos_years: tuple[int, ...]
    picks: dict[int, str]  # out-of-sample year -> variant picked on the 5 years before
    oos_cagr: float
    benchmark_oos_cagr: float

    @property
    def oos_excess(self) -> float:
        return self.oos_cagr - self.benchmark_oos_cagr


def walk_forward(
    variants: dict[str, dict[int, float]],
    benchmark: dict[int, float],
    oos_years: list[int],
    is_years: int = WF_IS_YEARS,
) -> WalkForward:
    """Pick, for each out-of-sample year Y, the variant with the best excess CAGR over
    years Y-is_years .. Y-1 (ties: first in ``variants`` order), and chain the picks'
    year-Y returns."""
    picks: dict[int, str] = {}
    oos: dict[int, float] = {}
    for y in oos_years:
        window = list(range(y - is_years, y))
        bench = chained_cagr(benchmark, window)
        best, best_x = None, -math.inf
        for name, yr in variants.items():
            x = chained_cagr(yr, window) - bench
            if math.isfinite(x) and x > best_x:
                best, best_x = name, x
        if best is None:
            continue
        picks[y] = best
        oos[y] = variants[best].get(y, math.nan)
    used = sorted(oos)
    return WalkForward(
        tuple(used),
        picks,
        chained_cagr(oos, used),
        chained_cagr(benchmark, used),
    )
