"""Layer 1 signal battery: forward returns after every pre-registered rule event, net of
costs, against a matched random-entry baseline (docs/PREREGISTRATION.md).

Data: IN-SAMPLE ONLY, read through ``BatteryData`` (the holdout guard stays locked).

Daily (CNC): every eligible stock-day of the in-sample period (2010..2024). Event at day t
(known at its close) -> entry at day t+1's open -> exit at the close of day t+h,
h = 1, 5, 10, 20 trading days. Eligibility and liquidity are read at t. Returns that span
a split-detector flag (a flagged overnight gap after the entry) are dropped. Events on
thin special-session days (and entries on them) are skipped.

Intraday (MIS): 5-minute bars resampled from the 1-minute in-sample data. Events whose
signal bar CLOSES between 09:30 and 14:30 -> entry at the next 5-minute bar's open (same
day) -> exit at the close of the bar ending ``h`` minutes after the entry (15, 30, 60) or
at the exit cutoff (15:10, pre-results amendment: the last bar ending at or before 15:10,
or the day's last bar if the data ends earlier). A fixed horizon that would end after
15:10 is not measured (no truncated horizons). Eligibility and liquidity on day D are read
at the stock's previous trading day. The daily context for intraday eligibility is the
daily cache through the daily in-sample end (2024-12-31) followed by daily bars built from
the 1-minute in-sample data: the daily cache after 2024 is the DAILY holdout and stays
locked. For the same reason the intraday regime and split reference use NIFTY 50 (the
only index with 1-minute data), spliced the same way.

Returns are % in the trade direction (short = -long). Net = gross - cost hurdle, the
hurdle being round-trip charges + 2 x slippage (``CostHurdle``) at the Rs 1,00,000 tier's
position size (capital / max positions), CNC for daily, MIS for intraday.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, time
from decimal import Decimal
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from kite_trader.costs.products import round_trip
from kite_trader.research.battery import fastio
from kite_trader.research.battery.config import BatterySettings
from kite_trader.research.battery.data import BatteryData, build_data
from kite_trader.research.battery.holdout import HoldoutGuard
from kite_trader.research.battery.indicators import sma
from kite_trader.research.battery.rules import RULES, RuleSpec
from kite_trader.research.battery.stats import (
    Pool,
    benjamini_hochberg,
    bonferroni,
    clustered_se,
    random_baseline,
)
from kite_trader.research.battery.universe import stock_eligibility
from kite_trader.weekly.data import Bars, index_gaps

log = logging.getLogger(__name__)

FloatArr = npt.NDArray[np.float64]
DAILY_HORIZONS: tuple[str, ...] = ("1d", "5d", "10d", "20d")
DAILY_STEPS: dict[str, int] = {"1d": 1, "5d": 5, "10d": 10, "20d": 20}
INTRADAY_HORIZONS: tuple[str, ...] = ("15m", "30m", "60m", "cutoff")
INTRADAY_MINUTES: dict[str, int] = {"15m": 15, "30m": 30, "60m": 60}
BAR_MINUTES = 5
WINDOW_START = time(9, 30)  # earliest signal-bar close
WINDOW_END = time(14, 30)  # latest signal-bar close
BUCKET_MINUTES = 30  # time-of-day buckets for the intraday random baseline
MIN_INDEX_MINUTES = 300  # days with fewer NIFTY 50 1-minute bars are special sessions
REGIME_SMA = 200
# Sanity guard: a forward return beyond +/- this % that the index (NIFTY 500 daily, NIFTY 50
# intraday) does not explain (|stock - index| also beyond it) is dropped and listed.
SANITY_LIMIT_PCT: dict[str, float] = {"daily": 50.0, "intraday": 20.0}
HURDLE_TIER_CAPITAL = Decimal(100000)  # pre-registered: costs at the Rs 1,00,000 tier
TIMEFRAMES = ("daily", "intraday")
PRODUCT = {"daily": "CNC", "intraday": "MIS"}


def horizons(timeframe: str) -> tuple[str, ...]:
    return DAILY_HORIZONS if timeframe == "daily" else INTRADAY_HORIZONS


def _mod(t: time) -> int:
    return t.hour * 60 + t.minute


# --------------------------------------------------------------------------- costs


@dataclass(frozen=True)
class CostHurdle:
    """Round-trip cost of one position as % of its value: charges (exact Decimal, computed
    once at a flat price) + per order (x2) half-spread by liquidity tier + impact
    ``k x sqrt(position / median daily traded value)``. NaN when the order would exceed
    ``max_adv`` of the median daily traded value (skipped and counted by the caller)."""

    product: str
    position: float  # Rs per position
    charges_pct: float
    half_spread_pct: tuple[float, ...]  # by liquidity tier, most liquid first
    impact_k: float
    max_adv: float

    def pct(self, tier: npt.ArrayLike, mtv: npt.ArrayLike) -> FloatArr:
        t = np.asarray(tier, dtype=np.int64)
        m = np.asarray(mtv, dtype=float)
        hs = np.array([np.nan, *self.half_spread_pct])[np.clip(t, 0, len(self.half_spread_pct))]
        with np.errstate(divide="ignore", invalid="ignore"):
            frac = self.position / m
            impact = self.impact_k * np.sqrt(frac) * 100
            out = self.charges_pct + 2 * (hs + impact)
        return np.where(np.isfinite(m) & (m > 0) & (frac <= self.max_adv), out, np.nan)


def cost_hurdle(cfg: BatterySettings, product: str) -> CostHurdle:
    tier = next((t for t in cfg.capital_tiers if t.capital == HURDLE_TIER_CAPITAL), None)
    if tier is None:
        raise ValueError(f"battery.yaml has no Rs {HURDLE_TIER_CAPITAL} capital tier")
    pos = (tier.capital / tier.max_positions).quantize(Decimal("0.01"))
    charges = round_trip(product, pos, pos).total
    return CostHurdle(
        product,
        float(pos),
        float(charges / pos * 100),
        tuple(float(t.half_spread_pct) for t in cfg.slippage.tiers),
        float(cfg.slippage.impact_k),
        float(cfg.slippage.max_adv_fraction),
    )


# --------------------------------------------------------------------------- per-symbol output


@dataclass
class SymbolResult:
    """Pool rows (eligible candidates) and rule events (indices into the pool rows)."""

    symbol: str
    pool: dict[str, np.ndarray]  # column -> array, one row per candidate
    events: dict[str, np.ndarray]  # rule (int16), row (int32), direction (int8)
    skipped_liquidity: int = 0
    # candidate returns beyond the sanity limit (checked against the index in ``collect``):
    # row, horizon (index into horizons()), ret, entry_day, entry_min, exit_day, exit_min
    outliers: dict[str, np.ndarray] = field(default_factory=dict)


def _empty_result(symbol: str) -> SymbolResult:
    return SymbolResult(symbol, {}, {})


def _outliers(
    rets_at_rows: Sequence[FloatArr],
    limit: float,
    entry: tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]],
    exits: Sequence[tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]],
) -> dict[str, np.ndarray]:
    """Pool rows whose return at some horizon exceeds +/- ``limit`` %, with the entry and
    exit (day ordinal, minute of day) of that window, for the index check."""
    parts: dict[str, list[np.ndarray]] = {
        k: [] for k in ("row", "horizon", "ret", "entry_day", "entry_min", "exit_day", "exit_min")
    }
    for h_i, (r, (xd, xm)) in enumerate(zip(rets_at_rows, exits, strict=True)):
        with np.errstate(invalid="ignore"):
            hit = np.flatnonzero(np.abs(r) > limit)
        parts["row"].append(hit.astype(np.int64))
        parts["horizon"].append(np.full(len(hit), h_i, dtype=np.int8))
        parts["ret"].append(r[hit].astype(np.float64))
        parts["entry_day"].append(entry[0][hit])
        parts["entry_min"].append(entry[1][hit])
        parts["exit_day"].append(xd[hit])
        parts["exit_min"].append(xm[hit])
    return {k: np.concatenate(v) for k, v in parts.items()}


def _rule_events(
    specs: Sequence[RuleSpec], rule_ids: Mapping[str, int], bars: Bars, rows: npt.NDArray[np.int64]
) -> dict[str, np.ndarray]:
    """Events of every rule at the candidate bars ``rows`` (bar index of each pool row)."""
    r_ids, r_rows, r_dirs = [], [], []
    for spec in specs:
        sig = spec.fn(bars)[rows]
        hit = np.flatnonzero(sig)
        r_ids.append(np.full(len(hit), rule_ids[spec.name], dtype=np.int16))
        r_rows.append(hit.astype(np.int32))
        r_dirs.append(sig[hit].astype(np.int8))
    return {
        "rule": np.concatenate(r_ids) if r_ids else np.array([], np.int16),
        "row": np.concatenate(r_rows) if r_rows else np.array([], np.int32),
        "direction": np.concatenate(r_dirs) if r_dirs else np.array([], np.int8),
    }


# --------------------------------------------------------------------------- daily


def daily_forward_returns(
    bars: Bars,
    steps: Sequence[int],
    flag_rows: Sequence[int] = (),
    skip: npt.ArrayLike = (),
    untradable: npt.ArrayLike = (),
) -> list[FloatArr]:
    """Long return (%) from bar t+1's open to bar t+h's close, per step h. NaN past the
    end, when the entry bar is in ``skip`` (bool mask), when the entry or the exit bar is
    ``untradable`` (zero volume: nothing fills there), or when a flagged bar (an
    unadjusted gap) lies in t+2..t+h, i.e. after the entry."""
    n = len(bars.close)
    flags = np.zeros(n + 1, dtype=np.int64)
    for fr in flag_rows:
        flags[fr + 1] += 1
    cum = np.cumsum(flags)  # cum[i] = flags at rows < i
    skip_arr = np.asarray(skip, dtype=bool) if len(np.asarray(skip)) else np.zeros(n, bool)
    dead = np.asarray(untradable, dtype=bool) if len(np.asarray(untradable)) else np.zeros(n, bool)
    out: list[FloatArr] = []
    idx = np.arange(n)
    for h in steps:
        r = np.full(n, np.nan)
        ok = idx + h < n
        t = idx[ok]
        entry = bars.open[t + 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            r[t] = (bars.close[t + h] / entry - 1) * 100
        spans = np.zeros(n, dtype=bool)
        spans[t] = (cum[t + h + 1] - cum[t + 2]) > 0
        bad_entry = np.zeros(n, dtype=bool)
        bad_entry[t] = skip_arr[t + 1] | dead[t + 1] | dead[t + h]
        r[spans | bad_entry | ~(np.isfinite(r))] = np.nan
        out.append(r)
    return out


@dataclass(frozen=True)
class DailyJob:
    symbol: str
    cfg: BatterySettings
    intraday_latest: date | None
    index_gap: dict[date, float]
    thin: frozenset[date]
    rules: tuple[str, ...]
    rule_ids: dict[str, int]
    hurdle: CostHurdle


def daily_symbol(job: DailyJob, data: BatteryData | None = None) -> SymbolResult:
    data = data or build_data(job.cfg, HoldoutGuard(job.cfg, intraday_latest=job.intraday_latest))
    bars = data.daily_bars([job.symbol]).get(job.symbol)
    if bars is None or len(bars.dates) < 2:
        return _empty_result(job.symbol)
    return daily_from_bars(job, bars)


def daily_from_bars(job: DailyJob, bars: Bars) -> SymbolResult:
    cfg = job.cfg
    el = stock_eligibility(job.symbol, bars, job.index_gap, cfg.data.universe, cfg.slippage)
    thin = np.array([d in job.thin for d in bars.dates], dtype=bool)
    pos = {d: i for i, d in enumerate(bars.dates)}
    flag_rows = [pos[f.day] for f in el.flags]
    zero = ~(bars.volume > 0)  # zero-volume days are not tradable
    steps = [DAILY_STEPS[h] for h in DAILY_HORIZONS]
    rets = daily_forward_returns(bars, steps, flag_rows, thin, zero)
    hurdle = job.hurdle.pct(el.tier, el.mtv)
    candidate = el.eligible & ~thin & ~zero  # no rule fires on a zero-volume day
    skipped = int(np.sum(candidate & ~np.isfinite(hurdle) & np.isfinite(el.mtv)))
    rows = np.flatnonzero(candidate & np.isfinite(hurdle))
    pool: dict[str, np.ndarray] = {
        "date": np.array([bars.dates[i].toordinal() for i in rows], dtype=np.int32),
        "tier": el.tier[rows].astype(np.int8),
        "mtv": el.mtv[rows].astype(np.float64),
        "hurdle": hurdle[rows].astype(np.float32),
    }
    for h, r in zip(DAILY_HORIZONS, rets, strict=True):
        pool[h] = r[rows].astype(np.float32)
    n = len(bars.dates)
    ords = np.array([d.toordinal() for d in bars.dates], dtype=np.int64)
    zeros = np.zeros(len(rows), dtype=np.int64)
    entry = (ords[np.minimum(rows + 1, n - 1)], zeros)
    exits = [(ords[np.minimum(rows + s, n - 1)], zeros) for s in steps]
    out = _outliers([r[rows] for r in rets], SANITY_LIMIT_PCT["daily"], entry, exits)
    specs = [RULES[n_] for n_ in job.rules]
    events = _rule_events(specs, job.rule_ids, bars, rows)
    return SymbolResult(job.symbol, pool, events, skipped, out)


# --------------------------------------------------------------------------- intraday


def minute_daily_bars(minute: pl.DataFrame) -> Bars:
    """Daily bars built from 1-minute bars (open first, high max, low min, close last,
    volume sum), for dates where the daily cache is holdout."""
    if minute.is_empty():
        return fastio._empty_bars()
    d = (
        minute.group_by(pl.col("ts").dt.date().alias("date"), maintain_order=True)
        .agg(
            pl.col("open").first(),
            pl.col("high").max(),
            pl.col("low").min(),
            pl.col("close").last(),
            pl.col("volume").sum(),
        )
        .sort("date")
    )
    return Bars(
        np.array(d["date"].to_list(), dtype=object),
        *(d[c].to_numpy().astype(np.float64) for c in ("open", "high", "low", "close", "volume")),
    )


def splice(daily: Bars, minute_daily: Bars, switch: date) -> Bars:
    """``daily`` before ``switch`` followed by ``minute_daily`` from ``switch`` on."""
    a = np.array([d < switch for d in daily.dates], dtype=bool)
    b = np.array([d >= switch for d in minute_daily.dates], dtype=bool)
    return Bars(
        *(
            np.concatenate([x[a], y[b]]).astype(x.dtype if i else object)
            for i, (x, y) in enumerate(zip(daily, minute_daily, strict=True))
        )
    )


@dataclass(frozen=True)
class IntradayBars:
    """5-minute bars as arrays plus their position in the session."""

    bars: Bars  # dates = bar start (numpy datetime64[us])
    day: npt.NDArray[np.int32]  # date ordinal
    start: npt.NDArray[np.int16]  # minute of day of the bar start (IST)

    @classmethod
    def from_frame(cls, df: pl.DataFrame) -> IntradayBars:
        ts = df["ts"]
        bars = Bars(
            ts.dt.replace_time_zone(None).to_numpy(),
            *(
                df[c].to_numpy().astype(np.float64)
                for c in ("open", "high", "low", "close", "volume")
            ),
        )
        day = np.array([d.toordinal() for d in ts.dt.date().to_list()], dtype=np.int32)
        start = (ts.dt.hour().cast(pl.Int16) * 60 + ts.dt.minute().cast(pl.Int16)).to_numpy()
        return cls(bars, day, start.astype(np.int16))


def intraday_forward_returns(
    ib: IntradayBars,
    minutes: Mapping[str, int],
    cutoff: time,
    untradable: npt.ArrayLike = (),
) -> dict[str, FloatArr]:
    """Long return (%) per bar: entry at the next bar's open (same day), exit at the close
    of the last bar ending at or before entry + h minutes (h ending after ``cutoff`` -> NaN),
    and for "cutoff" the last bar of the day ending at or before ``cutoff``. NaN when the
    entry or the exit bar is ``untradable`` (zero volume)."""
    nxt, exits = intraday_exits(ib, minutes, cutoff, untradable)
    out: dict[str, FloatArr] = {}
    for name, j in exits.items():
        r = np.full(len(ib.day), np.nan)
        ok = j >= 0
        with np.errstate(divide="ignore", invalid="ignore"):
            r[ok] = (ib.bars.close[j[ok]] / ib.bars.open[nxt[ok]] - 1) * 100
        r[~np.isfinite(r)] = np.nan
        out[name] = r
    return out


def intraday_exits(
    ib: IntradayBars,
    minutes: Mapping[str, int],
    cutoff: time,
    untradable: npt.ArrayLike = (),
) -> tuple[npt.NDArray[np.int64], dict[str, npt.NDArray[np.int64]]]:
    """(entry bar per bar, {horizon: exit bar per bar or -1}); see
    ``intraday_forward_returns``."""
    n = len(ib.day)
    names = [*minutes, "cutoff"]
    if n < 2:
        return np.zeros(n, dtype=np.int64), {k: np.full(n, -1, dtype=np.int64) for k in names}
    dead = np.asarray(untradable, dtype=bool) if len(np.asarray(untradable)) else np.zeros(n, bool)
    day = ib.day.astype(np.int64)
    end = ib.start.astype(np.int64) + BAR_MINUTES
    key = day * 1440 + end  # sorted (bars are in time order)
    nxt = np.arange(n) + 1
    has_next = np.zeros(n, dtype=bool)
    has_next[:-1] = day[1:] == day[:-1]
    nxt = np.minimum(nxt, n - 1)
    entry_start = ib.start[nxt].astype(np.int64)
    cut = _mod(cutoff)

    def exit_at(target_end: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
        j = np.searchsorted(key, day * 1440 + target_end, side="right") - 1
        jj = np.clip(j, 0, n - 1)
        ok = has_next & (j >= nxt) & (day[jj] == day) & (target_end <= cut)
        ok &= ~dead[nxt] & ~dead[jj]
        return np.where(ok, jj, -1).astype(np.int64)

    out = {name: exit_at(entry_start + m) for name, m in minutes.items()}
    out["cutoff"] = exit_at(np.full(n, cut, dtype=np.int64))
    return nxt.astype(np.int64), out


def window_mask(ib: IntradayBars) -> npt.NDArray[np.bool_]:
    """Signal bars that close between 09:30 and 14:30 inclusive."""
    end = ib.start.astype(np.int64) + BAR_MINUTES
    return (end >= _mod(WINDOW_START)) & (end <= _mod(WINDOW_END))


def time_bucket(ib: IntradayBars) -> npt.NDArray[np.int8]:
    end = ib.start.astype(np.int64) + BAR_MINUTES
    n_buckets = (_mod(WINDOW_END) - _mod(WINDOW_START)) // BUCKET_MINUTES
    b = (end - _mod(WINDOW_START)) // BUCKET_MINUTES
    return np.clip(b, 0, n_buckets - 1).astype(np.int8)


@dataclass(frozen=True)
class IntradayJob:
    symbol: str
    cfg: BatterySettings
    intraday_latest: date
    start: date  # first minute date to read
    switch: date  # first date taken from minute-derived daily bars (daily holdout start)
    index_gap: dict[date, float]
    days: frozenset[date]  # regular sessions (special sessions excluded)
    rules: tuple[str, ...]
    rule_ids: dict[str, int]
    hurdle: CostHurdle


def intraday_symbol(job: IntradayJob, data: BatteryData | None = None) -> SymbolResult:
    data = data or build_data(job.cfg, HoldoutGuard(job.cfg, intraday_latest=job.intraday_latest))
    minute = data.minute_frame(job.symbol, job.start)
    if minute.is_empty():
        return _empty_result(job.symbol)
    daily = data.daily_bars([job.symbol]).get(job.symbol) or fastio._empty_bars()
    return intraday_from_frames(job, minute, daily)


def intraday_from_frames(job: IntradayJob, minute: pl.DataFrame, daily: Bars) -> SymbolResult:
    cfg = job.cfg
    ctx = splice(daily, minute_daily_bars(minute), job.switch)
    if len(ctx.dates) < 2:
        return _empty_result(job.symbol)
    el = stock_eligibility(job.symbol, ctx, job.index_gap, cfg.data.universe, cfg.slippage)
    # day D uses the stock's previous trading day (known before D's session)
    prev = {
        d.toordinal(): (bool(el.eligible[i - 1]), int(el.tier[i - 1]), float(el.mtv[i - 1]))
        for i, d in enumerate(ctx.dates)
        if i > 0
    }
    ib = IntradayBars.from_frame(fastio.resample(minute, BAR_MINUTES))
    zero = ~(ib.bars.volume > 0)  # zero-volume bars are not tradable
    nxt, exit_idx = intraday_exits(ib, INTRADAY_MINUTES, cfg.intraday.exit_cutoff, zero)
    rets = intraday_forward_returns(ib, INTRADAY_MINUTES, cfg.intraday.exit_cutoff, zero)
    days_ok = {d.toordinal() for d in job.days}
    uniq = np.unique(ib.day)
    info = {int(d): prev.get(int(d), (False, 0, math.nan)) for d in uniq}
    elig = np.array([info[int(d)][0] and int(d) in days_ok for d in ib.day], dtype=bool)
    tier = np.array([info[int(d)][1] for d in ib.day], dtype=np.int8)
    mtv = np.array([info[int(d)][2] for d in ib.day], dtype=np.float64)
    hurdle = job.hurdle.pct(tier, mtv)
    candidate = elig & window_mask(ib) & ~zero  # no rule fires on a zero-volume bar
    skipped = int(np.sum(candidate & ~np.isfinite(hurdle) & np.isfinite(mtv)))
    rows = np.flatnonzero(candidate & np.isfinite(hurdle))
    pool: dict[str, np.ndarray] = {
        "date": ib.day[rows],
        "minute": (ib.start[rows] + BAR_MINUTES).astype(np.int16),  # signal-bar close
        "bucket": time_bucket(ib)[rows],
        "tier": tier[rows],
        "mtv": mtv[rows],
        "hurdle": hurdle[rows].astype(np.float32),
    }
    for h in INTRADAY_HORIZONS:
        pool[h] = rets[h][rows].astype(np.float32)
    day64 = ib.day.astype(np.int64)
    start64 = ib.start.astype(np.int64)
    entry = (day64[nxt[rows]], start64[nxt[rows]])
    exits = []
    for h in INTRADAY_HORIZONS:
        j = np.maximum(exit_idx[h][rows], 0)
        exits.append((day64[j], start64[j] + BAR_MINUTES))
    out = _outliers(
        [rets[h][rows] for h in INTRADAY_HORIZONS], SANITY_LIMIT_PCT["intraday"], entry, exits
    )
    specs = [RULES[n] for n in job.rules]
    events = _rule_events(specs, job.rule_ids, ib.bars, rows)
    return SymbolResult(job.symbol, pool, events, skipped, out)


# --------------------------------------------------------------------------- assembly


def _daily_job(job: DailyJob) -> SymbolResult:
    return daily_symbol(job)


def _intraday_job(job: IntradayJob) -> SymbolResult:
    return intraday_symbol(job)


@dataclass
class Collected:
    """All candidates (pool) and all events of one timeframe, as polars frames."""

    timeframe: str
    pool: pl.DataFrame
    events: pl.DataFrame
    skipped_liquidity: int = 0
    # sanity guard: dropped event returns (one row per event x horizon) and the number of
    # candidate returns dropped (random-baseline pool)
    sanity_events: pl.DataFrame = field(default_factory=pl.DataFrame)
    sanity_candidates: int = 0


IndexReturn = Callable[[pl.DataFrame], FloatArr]


def daily_index_return(index: Bars) -> IndexReturn:
    """Index return (%) over each outlier's window: open of the entry day to close of the
    exit day (NaN if the index has no bar there)."""
    o = {d.toordinal(): float(x) for d, x in zip(index.dates, index.open, strict=True)}
    c = {d.toordinal(): float(x) for d, x in zip(index.dates, index.close, strict=True)}

    def ret(df: pl.DataFrame) -> FloatArr:
        a = np.array([o.get(int(d), np.nan) for d in df["entry_day"].to_list()])
        b = np.array([c.get(int(d), np.nan) for d in df["exit_day"].to_list()])
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.asarray((b / a - 1) * 100, dtype=np.float64)

    return ret


def intraday_index_return(ib: IntradayBars) -> IndexReturn:
    """Index return (%) from the open of the bar starting at the entry minute to the close
    of the bar ending at the exit minute (5-minute index bars)."""
    day = ib.day.astype(np.int64) * 1440
    o = dict(zip((day + ib.start).tolist(), ib.bars.open.tolist(), strict=True))
    c = dict(zip((day + ib.start + BAR_MINUTES).tolist(), ib.bars.close.tolist(), strict=True))

    def ret(df: pl.DataFrame) -> FloatArr:
        ek = (df["entry_day"] * 1440 + df["entry_min"]).to_list()
        xk = (df["exit_day"] * 1440 + df["exit_min"]).to_list()
        a = np.array([o.get(int(k), np.nan) for k in ek])
        b = np.array([c.get(int(k), np.nan) for k in xk])
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.asarray((b / a - 1) * 100, dtype=np.float64)

    return ret


def collect(
    timeframe: str,
    results: Sequence[SymbolResult],
    rule_names: Sequence[str],
    index_return: IndexReturn | None = None,
) -> Collected:
    """Concatenate per-symbol results. Sanity guard (with ``index_return``): a candidate
    return beyond +/- ``SANITY_LIMIT_PCT`` that the index does not explain (|stock -
    index| also beyond the limit, or no index bar) is set to null, so neither events nor
    the random baseline use it; the affected events are listed in ``sanity_events``."""
    pools, evs, outs = [], [], []
    offset = 0
    skipped = 0
    for res in results:
        skipped += res.skipped_liquidity
        if not res.pool or not len(res.pool["date"]):
            continue
        n = len(res.pool["date"])
        pools.append(pl.DataFrame({"symbol": [res.symbol] * n, **res.pool}))
        if res.outliers and len(res.outliers["row"]):
            od = dict(res.outliers)
            od["row"] = od["row"].astype(np.int64) + offset
            outs.append(pl.DataFrame({"symbol": [res.symbol] * len(od["row"]), **od}))
        e = res.events
        if len(e["row"]):
            evs.append(
                pl.DataFrame(
                    {
                        "rule_id": e["rule"],
                        "row": e["row"].astype(np.int64) + offset,
                        "direction": e["direction"],
                    }
                )
            )
        offset += n
    pool = pl.concat(pools) if pools else pl.DataFrame()
    if pool.is_empty():
        return Collected(timeframe, pool, pl.DataFrame(), skipped)
    pool = pool.with_row_index("row").with_columns(pl.col("row").cast(pl.Int64))
    names = pl.DataFrame(
        {"rule_id": np.arange(len(rule_names), dtype=np.int16), "rule": list(rule_names)}
    )
    raw_events = pl.concat(evs).join(names, on="rule_id").drop("rule_id") if evs else None
    sanity_events, n_bad = pl.DataFrame(), 0
    if outs and index_return is not None:
        o = pl.concat(outs)
        limit = SANITY_LIMIT_PCT[timeframe]
        idx = index_return(o)
        excess = o["ret"].to_numpy() - idx
        bad = ~(np.abs(excess) <= limit)  # NaN index (no bar) counts as unexplained
        o = o.with_columns(pl.Series("index_ret", idx), pl.Series("bad", bad)).filter("bad")
        n_bad = o.height
        hs = horizons(timeframe)
        for h_i, h in enumerate(hs):
            rows = o.filter(pl.col("horizon") == h_i)["row"]
            if len(rows):
                pool = pool.with_columns(
                    pl.when(pl.col("row").is_in(rows.implode()))
                    .then(None)
                    .otherwise(pl.col(h))
                    .alias(h)
                )
        if raw_events is not None:
            sanity_events = (
                o.join(raw_events, on="row")
                .with_columns(
                    pl.col("horizon").map_elements(lambda i: hs[i], return_dtype=pl.Utf8),
                    pl.from_epoch((pl.col("entry_day").cast(pl.Int64) - 719163) * 86400, "s")
                    .dt.date()
                    .alias("entry_date"),
                    pl.from_epoch((pl.col("exit_day").cast(pl.Int64) - 719163) * 86400, "s")
                    .dt.date()
                    .alias("exit_date"),
                )
                .select(
                    "rule",
                    "symbol",
                    "direction",
                    "horizon",
                    "entry_date",
                    "entry_min",
                    "exit_date",
                    "exit_min",
                    "ret",
                    "index_ret",
                )
                .sort("symbol", "entry_date", "rule", "horizon")
            )
    events = raw_events.join(pool, on="row") if raw_events is not None else pl.DataFrame()
    return Collected(timeframe, pool, events, skipped, sanity_events, n_bad)


def add_context(c: Collected, regime_up: Mapping[int, bool], top_n: int) -> Collected:
    """Regime (index above its 200-day SMA, by date ordinal) and the point-in-time
    top-N-by-liquidity flag (rank of median traded value among that date's candidates)."""
    if c.pool.is_empty():
        return c
    day = c.pool.select("symbol", "date", "mtv").unique(["symbol", "date"])
    day = day.with_columns(
        (pl.col("mtv").rank("ordinal", descending=True).over("date") <= top_n).alias("top_liquid")
    ).select("symbol", "date", "top_liquid")
    reg = pl.DataFrame(
        {"date": list(regime_up), "regime_up": list(regime_up.values())},
        schema={"date": pl.Int32, "regime_up": pl.Boolean},
    )

    def enrich(df: pl.DataFrame) -> pl.DataFrame:
        if df.is_empty():
            return df
        return df.join(day, on=["symbol", "date"], how="left").join(reg, on="date", how="left")

    return Collected(
        c.timeframe,
        enrich(c.pool),
        enrich(c.events),
        c.skipped_liquidity,
        c.sanity_events,
        c.sanity_candidates,
    )


def regime_by_date(index: Bars, *, lag: int = 0) -> dict[int, bool]:
    """Date ordinal -> close above its 200-day SMA, read ``lag`` bars earlier (0 = same
    day's close, for daily events; 1 = the previous close, for intraday events)."""
    up = index.close > sma(index.close, REGIME_SMA)
    ok = np.isfinite(sma(index.close, REGIME_SMA))
    out: dict[int, bool] = {}
    for i, d in enumerate(index.dates):
        j = i - lag
        if j >= 0 and ok[j]:
            out[d.toordinal()] = bool(up[j])
    return out


# --------------------------------------------------------------------------- statistics


def _group_key(df: pl.DataFrame, timeframe: str) -> npt.NDArray[np.int64]:
    d = np.asarray(df["date"].to_numpy(), dtype=np.int64)
    if timeframe == "daily":
        return d
    return np.asarray(d * 16 + df["bucket"].to_numpy().astype(np.int64), dtype=np.int64)


def _period(df: pl.DataFrame, timeframe: str) -> pl.Expr:
    dt = pl.from_epoch((pl.col("date").cast(pl.Int64) - 719163) * 86400, time_unit="s").dt.date()
    return dt.dt.year().cast(pl.Utf8) if timeframe == "daily" else dt.dt.strftime("%Y-%m")


def _mean(x: npt.ArrayLike) -> float:
    a = np.asarray(x, dtype=float)
    return float(a.mean()) if len(a) else math.nan


def battery_rows(
    c: Collected,
    rule_names: Sequence[str],
    *,
    draws: int,
    seed: int,
    min_period_pct: float,
    rule_index: Mapping[str, int],
    progress: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """One row per rule x horizon for timeframe ``c.timeframe``."""
    tf = c.timeframe
    rows: list[dict[str, Any]] = []
    if c.pool.is_empty():
        return rows
    tf_i = TIMEFRAMES.index(tf)
    for h_i, h in enumerate(horizons(tf)):
        valid = c.pool.filter(pl.col(h).is_not_null() & pl.col(h).is_not_nan())
        r = valid[h].to_numpy().astype(np.float64)
        hur = valid["hurdle"].to_numpy().astype(np.float64)
        pool = Pool.build(_group_key(valid, tf), r - hur, -r - hur)
        ev_h = (
            c.events.filter(pl.col(h).is_not_null() & pl.col(h).is_not_nan())
            if not c.events.is_empty()
            else c.events
        )
        for name in rule_names:
            e = ev_h.filter(pl.col("rule") == name) if not ev_h.is_empty() else ev_h
            row: dict[str, Any] = {"rule": name, "timeframe": tf, "horizon": h}
            row.update(_describe(e, h, tf, min_period_pct))
            if len(e):
                rng = np.random.default_rng([seed, tf_i, h_i, rule_index[name]])
                d = e["direction"].to_numpy().astype(np.int64)
                net = d * e[h].to_numpy().astype(np.float64) - e["hurdle"].to_numpy()
                b = random_baseline(pool, _group_key(e, tf), d, net, draws=draws, rng=rng)
                row.update(
                    {
                        "random_mean_net": b.null_mean,
                        "random_sd": b.null_sd,
                        "excess_vs_random": b.excess,
                        "percentile_vs_random": b.percentile,
                        "p_empirical": b.p_empirical,
                        "p_value": b.p_normal,
                    }
                )
            rows.append(row)
            if progress:
                progress(f"{tf} {h} {name}: n={row['n']}")
    return rows


def _flag(e: pl.DataFrame, col: str, value: bool) -> npt.NDArray[np.bool_]:
    """Rows where boolean column ``col`` equals ``value`` (nulls and a missing column:
    False)."""
    if col not in e.columns:
        return np.zeros(len(e), dtype=bool)
    return np.asarray((e[col] == value).fill_null(False).to_numpy(), dtype=bool)


def _describe(e: pl.DataFrame, h: str, tf: str, min_period_pct: float) -> dict[str, Any]:
    nan = math.nan
    out: dict[str, Any] = {"n": len(e)}
    if not len(e):
        return out | {"days": 0}
    d = e["direction"].to_numpy().astype(np.int64)
    gross = d * e[h].to_numpy().astype(np.float64)
    hur = e["hurdle"].to_numpy().astype(np.float64)
    net = gross - hur
    dates = e["date"].to_numpy()
    se = clustered_se(net, dates)
    mean_net = float(net.mean())
    per = (
        e.with_columns(pl.Series("net", net), _period(e, tf).alias("period"))
        .group_by("period")
        .agg(pl.col("net").mean())
    )
    pos = float(np.mean(per["net"].to_numpy() > 0) * 100) if len(per) else nan
    out |= {
        "days": len(np.unique(dates)),
        "n_long": int((d > 0).sum()),
        "n_short": int((d < 0).sum()),
        "mean_gross": float(gross.mean()),
        "mean_hurdle": float(hur.mean()),
        "mean_net": mean_net,
        "median_net": float(np.median(net)),
        "pct_positive": float((net > 0).mean() * 100),
        "se_clustered": se,
        "t_clustered": mean_net / se if se and math.isfinite(se) and se > 0 else nan,
        "periods": len(per),
        "pct_positive_periods": pos,
        "net_long": _mean(net[d > 0]),
        "net_short": _mean(net[d < 0]),
    }
    tiers = e["tier"].to_numpy()
    for t in (1, 2, 3, 4):
        m = tiers == t
        out[f"n_tier{t}"] = int(m.sum())
        out[f"net_tier{t}"] = _mean(net[m])
    up = _flag(e, "regime_up", True)
    down = _flag(e, "regime_up", False)
    out |= {"n_regime_up": int(up.sum()), "net_regime_up": _mean(net[up])}
    out |= {"n_regime_down": int(down.sum()), "net_regime_down": _mean(net[down])}
    top = _flag(e, "top_liquid", True)
    out |= {"n_top_liquid": int(top.sum()), "net_top_liquid": _mean(net[top])}
    out["gate_a"] = mean_net > 0
    out["gate_c"] = math.isfinite(pos) and pos >= min_period_pct
    return out


def finalize(rows: list[dict[str, Any]], alpha: float) -> pl.DataFrame:
    """Add BH / Bonferroni across ALL rows and the gate verdicts."""
    df = pl.DataFrame(rows, infer_schema_length=None)
    if df.is_empty():
        return df
    if "p_value" not in df.columns:
        df = df.with_columns(pl.lit(None, pl.Float64).alias("p_value"))
    p = df["p_value"].fill_null(math.nan).to_numpy().astype(float)
    df = df.with_columns(
        pl.Series("p_bh", benjamini_hochberg(p)).fill_nan(None),
        pl.Series("p_bonferroni", bonferroni(p)).fill_nan(None),
    )
    df = df.with_columns(
        (pl.col("p_bh") < alpha).fill_null(False).alias("gate_b"),
        (pl.col("p_bonferroni") < alpha).fill_null(False).alias("bonferroni_ok"),
        pl.col("gate_a").fill_null(False),
        pl.col("gate_c").fill_null(False),
    )
    return df.with_columns(
        (pl.col("gate_a") & pl.col("gate_b") & pl.col("gate_c")).alias("passes")
    ).sort("p_bh", nulls_last=True)


def verdicts(results: pl.DataFrame) -> pl.DataFrame:
    """One row per rule x timeframe: pass / beats random but not costs / ... ."""
    out = []
    for (rule, tf), g in results.group_by(["rule", "timeframe"], maintain_order=True):
        best = g.sort("p_bh", nulls_last=True)
        if g["passes"].any():
            v = "PASS"
        elif (g["gate_a"] & g["gate_b"]).any():
            v = "beats random and costs, inconsistent across periods"
        elif g["gate_b"].any():
            v = "beats random, not costs"
        elif g["gate_a"].any():
            v = "net positive, not better than random"
        else:
            v = "nothing"
        top = best.row(0, named=True)
        out.append(
            {
                "rule": rule,
                "timeframe": tf,
                "verdict": v,
                "best_horizon": top["horizon"],
                "best_p_bh": top.get("p_bh"),
                "best_mean_net": top.get("mean_net"),
                "n": int(g["n"].fill_null(0).to_numpy().max()),
            }
        )
    return pl.DataFrame(out)


def daily_index_context(data: BatteryData, cfg: BatterySettings) -> tuple[Bars, dict[date, float]]:
    """The calendar index (NIFTY 500) in-sample bars and its overnight gaps."""
    idx = data.daily_bars([cfg.data.calendar_index]).get(cfg.data.calendar_index)
    if idx is None:
        raise FileNotFoundError(f"no {cfg.data.calendar_index} daily data")
    return idx, index_gaps(idx)


def intraday_index_context(
    data: BatteryData, start: date, switch: date, index_symbol: str = "NIFTY 50"
) -> tuple[Bars, dict[date, float], frozenset[date]]:
    """NIFTY 50: daily cache before ``switch`` + 1-minute-derived daily bars after, its
    gaps, and the regular intraday sessions (>= MIN_INDEX_MINUTES 1-minute bars)."""
    minute = data.minute_frame(index_symbol, start)
    if minute.is_empty():
        raise FileNotFoundError(f"no {index_symbol} 1-minute data")
    daily = data.daily_bars([index_symbol]).get(index_symbol) or fastio._empty_bars()
    spliced = splice(daily, minute_daily_bars(minute), switch)
    counts = minute.group_by(pl.col("ts").dt.date().alias("d")).len()
    days = frozenset(
        d
        for d, n in zip(counts["d"].to_list(), counts["len"].to_list(), strict=True)
        if n >= MIN_INDEX_MINUTES
    )
    return spliced, index_gaps(spliced), days


def thin_from_metadata(
    data: BatteryData, symbols: Sequence[str], cfg: BatterySettings, workers: int
) -> frozenset[date]:
    from kite_trader.research.battery.qa import thin_days  # noqa: PLC0415

    cal = data.daily_dates(cfg.data.calendar_index)
    dates = data.daily_dates_many(symbols, workers=workers)
    return frozenset(thin_days(dates, cal))
