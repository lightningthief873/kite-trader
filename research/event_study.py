"""Event study: raw forward returns after intraday setups. No sizing, no stops.

For every setup ("event") in an events YAML (default ``config/event_study.yaml``), find
every occurrence in the cached 1-minute history whose signal candle starts at/after
``window.start`` and closes by ``window.end`` (09:30-10:15), then measure, in the trade
direction:

* forward return at each horizon (+5/+15/+30/+60 min): close of the candle that ends N
  minutes after entry, vs the entry price;
* MFE / MAE: best / worst high-low excursion within ``excursion_minutes`` (60) of entry.

The entry time is the signal candle's close (the signal is only known then). The entry price
is that close (``entry_price: close``) or the next candle's open (``next_open``).
Returns are percentages in float64. This is analysis only: nothing here becomes an order price.

Per setup the report gives count, distinct days, mean and median return, % positive
events, % positive days (days whose mean event return beats the hurdle), and the mean
minus ``cost_hurdle_pct`` (0.15% = round-trip charges + slippage). It shows them overall
and split by year, month, NIFTY 50 direction at 09:30 and side.

Event kinds (each one's ``params`` are validated by its own model below):
* ``orb_breakout``: a 1-min close beyond the 09:15-09:30 high/low (x buffer). Optional
  range, relative-volume and daily-ATR filters, as in the ORB scanner.
* ``vwap_stretch``: a candle beyond session VWAP +/- k std that closes back inside or
  leaves a rejection wick. Fades toward VWAP. The live scanner checks only the 09:29
  candle; this checks every candle in the window.
* ``gap_go``: gap in band, first 15 min closed beyond the open in the gap direction, then
  a close beyond the first-15 high (gap up) / low (gap down).
* ``gap_fill``: gap in band, price back through the open but not filled by 09:30, then a
  close beyond the previous candle's low/high on the prev-close side of the open.
* ``opening_drive``: the 09:15-09:30 period, read as one candle, closes in the top
  ``1 - min_close_position`` of its range on high relative volume, then a 1-min close
  above its high. The short mirror (bottom of range, close below the low) is optional.
* ``rs_vwap_pullback`` (cross-sectional): each day, among tradable stocks with first-15
  relative volume >= the minimum, the ``top_n`` by relative strength at 09:30 (stock
  return - NIFTY return) are long candidates and the ``top_n`` weakest are short
  candidates. Event = first close back above VWAP after a candle touched it (low <=
  VWAP) at/after 09:30. Mirrored for shorts.
``inherit: <strategy>`` takes defaults from ``strategies.<strategy>`` in settings.yaml,
so the baseline events track the live configuration. ``filters`` (side, NIFTY direction
at 09:30, NIFTY's 09:15-09:30 move) apply to each trigger before ``max_per_day``, so
"first trigger" means the first one that passes the filters.

Caveats when reading the results:
* Occurrences on the same day are correlated (one market move triggers many symbols),
  so ``days`` is closer to the effective sample size than ``n``.
* +30/+60 min horizons from a late signal run past the 10:30 square-off. They measure
  the signal, not a trade you are allowed to hold.
* The universe is today's NIFTY 100 applied to the past (survivorship bias); stocks
  that listed or demerged recently only have history from their listing.
* The live scanner's top-N ranking, spread filter and charge filter are not applied:
  this is every occurrence, not what the trader would have picked.
"""

from __future__ import annotations

import bisect
import logging
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from kite_trader.backtest.data_loader import HistoryStore
from kite_trader.config import ConfigError, UniverseSettings
from kite_trader.data.indicators import atr
from kite_trader.utils.clock import IST

log = logging.getLogger(__name__)

FloatArr = npt.NDArray[np.float64]
IntArr = npt.NDArray[np.int64]
BoolArr = npt.NDArray[np.bool_]

LONG, SHORT = 1, -1
CRORE = 10_000_000.0
NIFTY_UP, NIFTY_DOWN, NIFTY_FLAT, NIFTY_NA = "up", "down", "flat", "n/a"
Direction = Literal["both", "long", "short"]
PriceBase = Literal["prev_close", "open"]


def minute_of_day(t: time) -> int:
    return t.hour * 60 + t.minute


# --------------------------------------------------------------------------- day data


@dataclass(frozen=True, slots=True)
class DayBars:
    """One symbol's 1-min candles for one day; ``minute`` = candle START, minutes after 00:00."""

    day: date
    minute: IntArr
    open: FloatArr
    high: FloatArr
    low: FloatArr
    close: FloatArr
    volume: FloatArr

    def __len__(self) -> int:
        return len(self.minute)


@dataclass(frozen=True, slots=True)
class DayContext:
    """What a detector may know about the day. NaN = unknown.

    prev_close / atr_pct / avg_first15_volume / tradable come from days strictly before.
    nifty_* describe NIFTY 50 at 09:30. selected_side is set for cross-sectional events
    (LONG / SHORT when the symbol was picked that day, 0 otherwise)."""

    prev_close: float = math.nan
    atr_pct: float = math.nan
    avg_first15_volume: float = math.nan
    tradable: bool = True
    nifty_0930: str = NIFTY_NA
    nifty_open_move: float = math.nan  # NIFTY 09:29 close - 09:15 open (points)
    selected_side: int = 0


@dataclass(frozen=True, slots=True)
class NiftyDay:
    """NIFTY 50 levels for one day: the 09:15 open, the 09:30 value (close of the last
    candle before the opening-range end) and the previous close."""

    open: float = math.nan
    close_0930: float = math.nan
    prev_close: float = math.nan

    def _ref(self, base: PriceBase) -> float:
        return self.prev_close if base == "prev_close" else self.open

    def ret(self, base: PriceBase) -> float:
        """% return at 09:30 from the previous close or today's open (NaN if unknown)."""
        ref = self._ref(base)
        if not (ref > 0 and self.close_0930 > 0):
            return math.nan
        return (self.close_0930 / ref - 1) * 100

    def direction(self, base: PriceBase) -> str:
        ref = self._ref(base)
        if not (ref > 0 and self.close_0930 > 0):
            return NIFTY_NA
        if self.close_0930 > ref:
            return NIFTY_UP
        return NIFTY_DOWN if self.close_0930 < ref else NIFTY_FLAT

    @property
    def open_move(self) -> float:
        return self.close_0930 - self.open


# --------------------------------------------------------------------------- config


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _no_sexagesimal(v: Any) -> Any:
    if isinstance(v, int):
        raise ValueError("quote times in YAML (unquoted 10:15 is read as the integer 615)")
    return v


class Window(_Model):
    start: time = time(9, 30)
    end: time = time(10, 15)

    _times = field_validator("start", "end", mode="before")(_no_sexagesimal)

    @model_validator(mode="after")
    def _order(self) -> Window:
        if self.start >= self.end:
            raise ValueError("window.start must be before window.end")
        return self


class NiftyConfig(_Model):
    symbol: str = "NIFTY 50"
    instrument_token: int = 256265  # NSE index token; verify against the instrument dump
    # 09:30 value (09:29 candle close) compared with the previous day's close or today's open
    reference: PriceBase = "prev_close"


class EventFilters(_Model):
    """Per-trigger filters, applied before ``max_per_day``."""

    side: Literal["long", "short"] | None = None
    nifty_0930: Literal["up", "down"] | None = None  # NIFTY direction at 09:30 (nifty.reference)
    nifty_open_move: Literal["aligned", "against"] | None = None  # vs NIFTY 09:15 -> 09:30

    def passes(self, side: int, ctx: DayContext) -> bool:
        if self.side is not None and side != (LONG if self.side == "long" else SHORT):
            return False
        if self.nifty_0930 is not None and ctx.nifty_0930 != self.nifty_0930:
            return False
        if self.nifty_open_move is not None:
            move = ctx.nifty_open_move
            if not (move > 0 or move < 0):  # unknown (NaN) or flat
                return False
            aligned = (move > 0) == (side == LONG)
            if aligned != (self.nifty_open_move == "aligned"):
                return False
        return True


class EventSpec(_Model):
    name: str = Field(min_length=1)
    kind: str
    description: str = ""
    inherit: str | None = None  # strategies.<name> in settings.yaml supplies defaults
    max_per_day: int = Field(default=1, ge=1)  # per symbol; 1 = first trigger only
    params: dict[str, Any] = Field(default_factory=dict)
    filters: EventFilters = EventFilters()


class StudyConfig(_Model):
    cost_hurdle_pct: float = Field(default=0.15, ge=0)
    horizons: list[int] = Field(default_factory=lambda: [5, 15, 30, 60], min_length=1)
    excursion_minutes: int = Field(default=60, ge=1)
    history_years: int = Field(default=2, ge=1, le=10)  # span the CLI downloads
    session_open: time = time(9, 15)
    opening_range_end: time = time(9, 30)
    window: Window = Window()
    entry_price: Literal["close", "next_open"] = "close"
    apply_universe: bool = True  # same price band + liquidity filters as the live universe
    min_group_events: int = Field(default=30, ge=1)  # smaller groups are flagged as thin
    nifty: NiftyConfig = NiftyConfig()
    events: list[EventSpec] = Field(min_length=1)

    _times = field_validator("session_open", "opening_range_end", mode="before")(_no_sexagesimal)

    @field_validator("horizons")
    @classmethod
    def _horizons(cls, v: list[int]) -> list[int]:
        if any(h < 1 for h in v):
            raise ValueError("horizons must be >= 1 minute")
        return sorted(set(v))

    @model_validator(mode="after")
    def _unique_names(self) -> StudyConfig:
        names = [e.name for e in self.events]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(f"duplicate event names: {dupes}")
        if self.session_open >= self.opening_range_end:
            raise ValueError("session_open must be before opening_range_end")
        return self


def load_study_config(path: Path) -> StudyConfig:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must contain a YAML mapping")
    try:
        return StudyConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"{path}: {exc}") from exc


# --------------------------------------------------------------------------- event params


class OrbParams(_Model):
    entry_buffer_pct: float = Field(default=0.0, ge=0)
    min_range_pct: float | None = None  # None = no filter
    max_range_pct: float | None = None
    min_relative_volume: float | None = None
    min_atr_pct: float | None = None
    min_or_candles: int = Field(default=10, ge=1)
    direction: Direction = "both"


class VwapStretchParams(_Model):
    band_std: float = Field(default=2.0, gt=0)
    max_gap_pct: float | None = None
    min_wick_ratio: float = Field(default=0.5, gt=0, le=1)
    require_rejection: bool = True  # closed back inside the band, or a big rejection wick
    require_vwap_beyond_entry: bool = True  # VWAP still on the profitable side of the close
    min_candles: int = Field(default=5, ge=2)
    direction: Direction = "both"


class GapGoParams(_Model):
    min_gap_pct: float = Field(default=0.8, ge=0)
    max_gap_pct: float = Field(default=3.0, gt=0)
    entry_buffer_pct: float = Field(default=0.0, ge=0)
    min_or_candles: int = Field(default=10, ge=1)


class GapFillParams(_Model):
    min_gap_pct: float = Field(default=0.8, ge=0)
    max_gap_pct: float = Field(default=3.0, gt=0)
    min_or_candles: int = Field(default=10, ge=1)


class OpeningDriveParams(_Model):
    min_close_position: float = Field(default=0.8, gt=0, lt=1)  # 0.8 = top 20% of range
    min_relative_volume: float | None = Field(default=2.0, gt=0)
    entry_buffer_pct: float = Field(default=0.0, ge=0)
    min_or_candles: int = Field(default=10, ge=1)
    direction: Direction = "long"  # short mirror: bottom of range, close below the low


class RsPullbackParams(_Model):
    top_n: int = Field(default=5, ge=1)
    min_relative_volume: float = Field(default=2.0, ge=0)  # first-15 vs 20-day average
    rs_from: PriceBase = "prev_close"  # returns at 09:30 measured from here
    require_rs_sign: bool = True  # leaders need RS > 0, laggards RS < 0
    min_or_candles: int = Field(default=10, ge=1)
    direction: Direction = "both"


# --------------------------------------------------------------------------- helpers


@dataclass(frozen=True, slots=True)
class Times:
    session_open: int
    or_end: int
    win_start: int
    win_end: int

    @classmethod
    def from_config(cls, cfg: StudyConfig) -> Times:
        return cls(
            minute_of_day(cfg.session_open),
            minute_of_day(cfg.opening_range_end),
            minute_of_day(cfg.window.start),
            minute_of_day(cfg.window.end),
        )


Hit = tuple[int, int]  # (candle index, LONG | SHORT)
Detector = Callable[[DayBars, DayContext, Any, Times], list[Hit]]
Selection = dict[tuple[str, date], int]  # (symbol, day) -> LONG | SHORT
Selector = Callable[[pd.DataFrame, Mapping[date, NiftyDay], Any], Selection]


def _in_window(bars: DayBars, t: Times) -> BoolArr:
    """Candle starts at/after the window start and closes by its end (10:14 closes 10:15)."""
    return (bars.minute >= t.win_start) & (bars.minute + 1 <= t.win_end)


def _opening_range(bars: DayBars, t: Times) -> IntArr:
    return np.flatnonzero((bars.minute >= t.session_open) & (bars.minute < t.or_end))


def _first15_rvol(bars: DayBars, orc: IntArr, ctx: DayContext) -> float:
    """09:15-09:30 volume / its 20-day average (NaN without a baseline)."""
    base = ctx.avg_first15_volume
    return float(bars.volume[orc].sum()) / base if base > 0 else math.nan


def _fresh(cond: BoolArr) -> BoolArr:
    """True where ``cond`` turns on (not on the previous candle too)."""
    prev = np.concatenate(([False], cond[:-1]))
    return cond & ~prev


def _hits(long_cond: BoolArr, short_cond: BoolArr, window: BoolArr) -> list[Hit]:
    longs = np.flatnonzero(_fresh(long_cond & window))
    shorts = np.flatnonzero(_fresh(short_cond & window))
    out = [(int(i), LONG) for i in longs] + [(int(i), SHORT) for i in shorts]
    return sorted(out)


def _allowed(direction: Direction, n: int) -> tuple[BoolArr, BoolArr]:
    on = np.ones(n, dtype=bool)
    off = np.zeros(n, dtype=bool)
    return (off if direction == "short" else on), (off if direction == "long" else on)


# --------------------------------------------------------------------------- detectors


def detect_orb(bars: DayBars, ctx: DayContext, p: OrbParams, t: Times) -> list[Hit]:
    orc = _opening_range(bars, t)
    if len(orc) < p.min_or_candles:
        return []
    hi = float(bars.high[orc].max())
    lo = float(bars.low[orc].min())
    mid = (hi + lo) / 2
    range_pct = (hi - lo) / mid * 100
    if p.min_range_pct is not None and range_pct < p.min_range_pct:
        return []
    if p.max_range_pct is not None and range_pct > p.max_range_pct:
        return []
    rvol_min = p.min_relative_volume
    if rvol_min is not None and not _first15_rvol(bars, orc, ctx) >= rvol_min:  # NaN fails
        return []
    if p.min_atr_pct is not None and not ctx.atr_pct >= p.min_atr_pct:
        return []
    buf = p.entry_buffer_pct / 100
    ok_long, ok_short = _allowed(p.direction, len(bars))
    return _hits(
        (bars.close > hi * (1 + buf)) & ok_long,
        (bars.close < lo * (1 - buf)) & ok_short,
        _in_window(bars, t),
    )


def vwap_and_std(bars: DayBars) -> tuple[FloatArr, FloatArr]:
    """Session VWAP of typical price and its volume-weighted std, cumulative per candle
    (same formula as ``indicators.vwap_bands``)."""
    tp = (bars.high + bars.low + bars.close) / 3.0
    cum_v = np.cumsum(bars.volume)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.cumsum(tp * bars.volume) / cum_v
        mean_sq = np.cumsum(tp * tp * bars.volume) / cum_v
    std = np.sqrt(np.clip(mean_sq - mean * mean, 0.0, None))
    return mean.astype(np.float64), std.astype(np.float64)


def detect_vwap_stretch(
    bars: DayBars, ctx: DayContext, p: VwapStretchParams, t: Times
) -> list[Hit]:
    n = len(bars)
    session = bars.minute >= t.session_open
    if n == 0 or not session.any():
        return []
    if p.max_gap_pct is not None:
        if not ctx.prev_close > 0:
            return []
        first = int(np.flatnonzero(session)[0])
        gap = (bars.open[first] - ctx.prev_close) / ctx.prev_close * 100
        if abs(gap) > p.max_gap_pct:
            return []
    vw, std = vwap_and_std(bars)
    upper, lower = vw + p.band_std * std, vw - p.band_std * std
    o, h, low, c = bars.open, bars.high, bars.low, bars.close
    rng = h - low
    with np.errstate(divide="ignore", invalid="ignore"):
        long_wick = np.where(rng > 0, (np.minimum(o, c) - low) / rng, 0.0)
        short_wick = np.where(rng > 0, (h - np.maximum(o, c)) / rng, 0.0)
    stretched_low = low < lower
    stretched_high = (h > upper) & ~stretched_low  # scanner order: the low side wins
    long_ok = stretched_low
    short_ok = stretched_high
    if p.require_rejection:
        long_ok = long_ok & ((c >= lower) | (long_wick >= p.min_wick_ratio))
        short_ok = short_ok & ((c <= upper) | (short_wick >= p.min_wick_ratio))
    if p.require_vwap_beyond_entry:
        long_ok = long_ok & (vw > c)
        short_ok = short_ok & (vw < c)
    enough = np.cumsum(session) >= p.min_candles
    ok_long, ok_short = _allowed(p.direction, n)
    return _hits(long_ok & enough & ok_long, short_ok & enough & ok_short, _in_window(bars, t))


@dataclass(frozen=True, slots=True)
class GapSetup:
    up: bool
    day_open: float
    prev_close: float
    close15: float
    high15: float
    low15: float

    @property
    def moved(self) -> float:
        """First-15-min move from the open, in the gap direction."""
        return (self.close15 - self.day_open) * (1 if self.up else -1)


def gap_setup(
    bars: DayBars, ctx: DayContext, t: Times, *, min_gap: float, max_gap: float, min_or: int
) -> GapSetup | None:
    orc = _opening_range(bars, t)
    if len(orc) < min_or or not ctx.prev_close > 0:
        return None
    day_open = float(bars.open[orc[0]])
    gap_pct = (day_open - ctx.prev_close) / ctx.prev_close * 100
    if not min_gap <= abs(gap_pct) <= max_gap or gap_pct == 0:
        return None
    return GapSetup(
        up=gap_pct > 0,
        day_open=day_open,
        prev_close=ctx.prev_close,
        close15=float(bars.close[orc[-1]]),
        high15=float(bars.high[orc].max()),
        low15=float(bars.low[orc].min()),
    )


def detect_gap_go(bars: DayBars, ctx: DayContext, p: GapGoParams, t: Times) -> list[Hit]:
    g = gap_setup(
        bars, ctx, t, min_gap=p.min_gap_pct, max_gap=p.max_gap_pct, min_or=p.min_or_candles
    )
    if g is None or not g.moved > 0:
        return []
    buf = p.entry_buffer_pct / 100
    off = np.zeros(len(bars), dtype=bool)
    if g.up:
        return _hits(bars.close > g.high15 * (1 + buf), off, _in_window(bars, t))
    return _hits(off, bars.close < g.low15 * (1 - buf), _in_window(bars, t))


def detect_gap_fill(bars: DayBars, ctx: DayContext, p: GapFillParams, t: Times) -> list[Hit]:
    g = gap_setup(
        bars, ctx, t, min_gap=p.min_gap_pct, max_gap=p.max_gap_pct, min_or=p.min_or_candles
    )
    if g is None or not g.moved < 0:
        return []
    if (g.close15 - g.prev_close) * (1 if g.up else -1) <= 0:
        return []  # already filled by 09:30
    c = bars.close
    prev_low = np.concatenate(([np.inf], bars.low[:-1]))
    prev_high = np.concatenate(([-np.inf], bars.high[:-1]))
    off = np.zeros(len(bars), dtype=bool)
    if g.up:  # fade down toward prev close; target must still be below the entry
        cond = (c < prev_low) & (c < g.day_open) & (c > g.prev_close)
        return _hits(off, cond, _in_window(bars, t))
    cond = (c > prev_high) & (c > g.day_open) & (c < g.prev_close)
    return _hits(cond, off, _in_window(bars, t))


def detect_opening_drive(
    bars: DayBars, ctx: DayContext, p: OpeningDriveParams, t: Times
) -> list[Hit]:
    orc = _opening_range(bars, t)
    if len(orc) < p.min_or_candles:
        return []
    hi = float(bars.high[orc].max())
    lo = float(bars.low[orc].min())
    if hi <= lo:
        return []
    rvol_min = p.min_relative_volume
    if rvol_min is not None and not _first15_rvol(bars, orc, ctx) >= rvol_min:
        return []
    position = (float(bars.close[orc[-1]]) - lo) / (hi - lo)  # 0 = at the low, 1 = high
    buf = p.entry_buffer_pct / 100
    off = np.zeros(len(bars), dtype=bool)
    long_cond = off
    short_cond = off
    if p.direction != "short" and position >= p.min_close_position:
        long_cond = bars.close > hi * (1 + buf)
    if p.direction != "long" and position <= 1 - p.min_close_position:
        short_cond = bars.close < lo * (1 - buf)
    return _hits(long_cond, short_cond, _in_window(bars, t))


def detect_rs_pullback(bars: DayBars, ctx: DayContext, p: RsPullbackParams, t: Times) -> list[Hit]:
    """For a symbol picked by ``rs_selection``: first close back on the trend side of
    VWAP after a candle touched VWAP at/after 09:30 (the touching candle can be it)."""
    side = ctx.selected_side
    if side == 0 or len(bars) == 0:
        return []
    vw, _ = vwap_and_std(bars)
    after = bars.minute >= t.or_end
    off = np.zeros(len(bars), dtype=bool)
    window = _in_window(bars, t)
    if side == LONG:
        touched = np.logical_or.accumulate((bars.low <= vw) & after)
        return _hits(touched & (bars.close > vw), off, window)
    touched = np.logical_or.accumulate((bars.high >= vw) & after)
    return _hits(off, touched & (bars.close < vw), window)


# --------------------------------------------------------------------------- cross-section

FEATURE_COLS = ["symbol", "day", "tradable", "or_candles", "rvol", "ret_prev_close", "ret_open"]


def day_features(
    symbol: str, minute: pd.DataFrame, contexts: Mapping[date, DayContext], t: Times
) -> pd.DataFrame:
    """Per day at 09:30: first-15 relative volume and return from prev close / open."""
    if not len(minute):
        return pd.DataFrame(columns=FEATURE_COLS)
    opening = minute[(minute["minute"] >= t.session_open) & (minute["minute"] < t.or_end)]
    g = opening.groupby("day", sort=True)
    agg = pd.DataFrame(
        {
            "open": g["open"].first(),
            "close": g["close"].last(),
            "volume": g["volume"].sum(),
            "or_candles": g["close"].size(),
        }
    )
    rows: list[dict[str, Any]] = []
    for day, r in agg.iterrows():
        d = day if isinstance(day, date) else pd.Timestamp(str(day)).date()
        ctx = contexts.get(d, DayContext())
        close, open_ = float(r["close"]), float(r["open"])
        base = ctx.avg_first15_volume
        rows.append(
            {
                "symbol": symbol,
                "day": d,
                "tradable": ctx.tradable,
                "or_candles": int(r["or_candles"]),
                "rvol": float(r["volume"]) / base if base > 0 else math.nan,
                "ret_prev_close": (close / ctx.prev_close - 1) * 100
                if ctx.prev_close > 0
                else math.nan,
                "ret_open": (close / open_ - 1) * 100 if open_ > 0 else math.nan,
            }
        )
    return pd.DataFrame(rows, columns=FEATURE_COLS)


def rs_selection(
    features: pd.DataFrame, nifty: Mapping[date, NiftyDay], p: RsPullbackParams
) -> Selection:
    """Each day: of the tradable stocks with rvol >= the minimum, the ``top_n`` strongest
    (stock return - NIFTY return at 09:30) go LONG and the ``top_n`` weakest go SHORT."""
    if features.empty:
        return {}
    f = features[
        features["tradable"].astype(bool)
        & (features["or_candles"] >= p.min_or_candles)
        & (features["rvol"] >= p.min_relative_volume)
    ]
    col = "ret_prev_close" if p.rs_from == "prev_close" else "ret_open"
    index_ret = [nifty[d].ret(p.rs_from) if d in nifty else math.nan for d in f["day"]]
    f = f.assign(rs=f[col].to_numpy(dtype=float) - np.asarray(index_ret, dtype=float))
    f = f.dropna(subset=["rs"])
    out: Selection = {}
    for day, g in f.groupby("day", sort=True):
        d = day if isinstance(day, date) else pd.Timestamp(str(day)).date()
        if p.direction != "short":
            lead = g.nlargest(p.top_n, "rs")
            if p.require_rs_sign:
                lead = lead[lead["rs"] > 0]
            for sym in lead["symbol"]:
                out[(str(sym), d)] = LONG
        if p.direction != "long":
            lag = g.nsmallest(p.top_n, "rs")
            if p.require_rs_sign:
                lag = lag[lag["rs"] < 0]
            for sym in lag["symbol"]:
                out.setdefault((str(sym), d), SHORT)
    return out


# --------------------------------------------------------------------------- kinds


@dataclass(frozen=True, slots=True)
class EventKind:
    params: type[_Model]
    detect: Detector
    aliases: Mapping[str, str] = field(default_factory=dict)  # settings key -> param key
    select: Selector | None = None  # cross-sectional: picks (symbol, day, side) first


KINDS: dict[str, EventKind] = {
    "orb_breakout": EventKind(OrbParams, detect_orb),
    "vwap_stretch": EventKind(VwapStretchParams, detect_vwap_stretch),
    "gap_go": EventKind(GapGoParams, detect_gap_go, {"go_entry_buffer_pct": "entry_buffer_pct"}),
    "gap_fill": EventKind(GapFillParams, detect_gap_fill),
    "opening_drive": EventKind(OpeningDriveParams, detect_opening_drive),
    "rs_vwap_pullback": EventKind(RsPullbackParams, detect_rs_pullback, select=rs_selection),
}


@dataclass(frozen=True, slots=True)
class ResolvedEvent:
    spec: EventSpec
    params: _Model
    detect: Detector
    select: Selector | None = None

    @property
    def name(self) -> str:
        return self.spec.name


def resolve_events(
    cfg: StudyConfig, strategies: Mapping[str, Any], only: Iterable[str] | None = None
) -> list[ResolvedEvent]:
    """Validate each event's params. ``strategies`` = ``Settings.strategies`` (for inherit)."""
    wanted = set(only) if only else None
    if wanted:
        unknown = wanted - {e.name for e in cfg.events}
        if unknown:
            raise ConfigError(f"unknown setups: {sorted(unknown)}")
    out: list[ResolvedEvent] = []
    for spec in cfg.events:
        if wanted is not None and spec.name not in wanted:
            continue
        kind = KINDS.get(spec.kind)
        if kind is None:
            raise ConfigError(f"event {spec.name}: unknown kind {spec.kind!r} ({sorted(KINDS)})")
        base: dict[str, Any] = {}
        if spec.inherit:
            strat = strategies.get(spec.inherit)
            if strat is None:
                raise ConfigError(f"event {spec.name}: no strategies.{spec.inherit} to inherit")
            fields = kind.params.model_fields
            for key, value in {**strat.scanner, **strat.params}.items():
                target = kind.aliases.get(key, key)
                if target in fields:
                    base[target] = value
        try:
            params = kind.params.model_validate({**base, **spec.params})
        except ValidationError as exc:
            raise ConfigError(f"event {spec.name}: {exc}") from exc
        out.append(ResolvedEvent(spec, params, kind.detect, kind.select))
    return out


# --------------------------------------------------------------------------- outcomes


@dataclass(frozen=True, slots=True)
class Outcome:
    entry: float
    returns: tuple[float, ...]  # % in trade direction, one per horizon (NaN = no data)
    mfe: float  # % >= 0
    mae: float  # % <= 0


def measure(
    bars: DayBars,
    i: int,
    side: int,
    *,
    horizons: Sequence[int],
    excursion_minutes: int,
    entry_price: Literal["close", "next_open"] = "close",
) -> Outcome | None:
    """Forward returns and excursions for a signal on candle ``i`` (entry at its close)."""
    m = bars.minute
    t_entry = int(m[i]) + 1
    first = i + 1  # first candle after entry
    if entry_price == "close":
        entry = float(bars.close[i])
    else:
        if first >= len(bars):
            return None
        entry = float(bars.open[first])
    if not entry > 0:
        return None
    last = int(m[-1])
    rets: list[float] = []
    for h in horizons:
        ends = t_entry + h - 1  # START minute of the candle that closes at entry + h
        if ends > last:
            rets.append(math.nan)
            continue
        j = int(np.searchsorted(m, ends, side="right")) - 1
        rets.append(side * (float(bars.close[j]) - entry) / entry * 100)

    x_end = t_entry + excursion_minutes - 1
    mfe = mae = math.nan
    stop = int(np.searchsorted(m, x_end, side="right"))
    if x_end <= last and stop > first:
        hi = float(bars.high[first:stop].max())
        lo = float(bars.low[first:stop].min())
        fav, adv = (hi - entry, lo - entry) if side == LONG else (entry - lo, entry - hi)
        mfe = max(0.0, fav) / entry * 100
        mae = min(0.0, adv) / entry * 100
    return Outcome(entry, tuple(rets), mfe, mae)


# --------------------------------------------------------------------------- history


def load_minute_frame(store: HistoryStore, symbol: str) -> pd.DataFrame:
    """All cached 1-min candles for ``symbol`` as floats, sorted, with ``day``/``minute``."""
    files = sorted((store.root / "minute" / symbol).glob("*.parquet"))
    cols = ["ts", "open", "high", "low", "close", "volume"]
    frames = [f for f in (pd.read_parquet(p) for p in files) if len(f)]
    if not frames:
        return pd.DataFrame(columns=[*cols, "day", "minute"])
    df = pd.concat(frames, ignore_index=True)
    ts = pd.to_datetime(df["ts"])
    ts = ts.dt.tz_localize(IST) if ts.dt.tz is None else ts.dt.tz_convert(IST)
    out = pd.DataFrame({"ts": ts})
    for c in ("open", "high", "low", "close", "volume"):
        out[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    out = out.dropna().drop_duplicates("ts").sort_values("ts", ignore_index=True)
    out["day"] = out["ts"].dt.date
    out["minute"] = (out["ts"].dt.hour * 60 + out["ts"].dt.minute).astype(np.int64)
    return out


def load_daily_frame(store: HistoryStore, symbol: str, minute: pd.DataFrame) -> pd.DataFrame:
    """Daily OHLCV indexed by date: the day file, or aggregated from minute candles."""
    path = store.day_path(symbol)
    if path.exists():
        raw = pd.read_parquet(path)
        ts = pd.to_datetime(raw["ts"])
        days = (ts.dt.tz_localize(IST) if ts.dt.tz is None else ts.dt.tz_convert(IST)).dt.date
        df = pd.DataFrame({"day": days})
        for c in ("open", "high", "low", "close", "volume"):
            df[c] = pd.to_numeric(raw[c], errors="coerce").astype(float)
    elif len(minute):
        g = minute.groupby("day")
        df = pd.DataFrame(
            {
                "open": g["open"].first(),
                "high": g["high"].max(),
                "low": g["low"].min(),
                "close": g["close"].last(),
                "volume": g["volume"].sum(),
            }
        ).reset_index()
    else:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    return df.dropna().drop_duplicates("day").sort_values("day").set_index("day")


def day_contexts(
    daily: pd.DataFrame,
    minute: pd.DataFrame,
    days: Iterable[date],
    universe: UniverseSettings,
    *,
    lookback: int = 20,
    atr_period: int = 14,
    session_open: time = time(9, 15),
    or_end: time = time(9, 30),
    apply_universe: bool = True,
) -> dict[date, DayContext]:
    """Per-day pre-open facts, from data strictly before each day (as ``DailyStats``)."""
    d_days = list(daily.index)
    if d_days:
        atr_s = atr(daily, atr_period).to_numpy(dtype=float)
        value = (daily["close"] * daily["volume"]).rolling(lookback, min_periods=lookback)
        avg_value = value.mean().to_numpy(dtype=float)
        closes = daily["close"].to_numpy(dtype=float)
    need = max(lookback, atr_period + 1)

    lo, hi = minute_of_day(session_open), minute_of_day(or_end)
    opening = minute[(minute["minute"] >= lo) & (minute["minute"] < hi)] if len(minute) else minute
    f15 = opening.groupby("day")["volume"].sum() if len(opening) else pd.Series(dtype=float)
    f15_days = list(f15.index)
    f15_vals = f15.to_numpy(dtype=float)

    min_value = float(universe.min_avg_traded_value_cr) * CRORE
    out: dict[date, DayContext] = {}
    for d in days:
        k = bisect.bisect_left(d_days, d) - 1  # last daily candle strictly before d
        prev_close = atr_pct = value_d = math.nan
        enough = False
        if k >= 0:
            prev_close = float(closes[k])
            atr_pct = float(atr_s[k]) / prev_close * 100 if prev_close > 0 else math.nan
            value_d = float(avg_value[k])
            enough = k + 1 >= need
        j = bisect.bisect_left(f15_days, d)
        recent = f15_vals[max(0, j - lookback) : j]
        avg15 = float(recent.mean()) if len(recent) else math.nan
        tradable = True
        if apply_universe:
            tradable = (
                enough
                and float(universe.min_price) <= prev_close <= float(universe.max_price)
                and value_d >= min_value
            )
        out[d] = DayContext(prev_close, atr_pct, avg15, tradable)
    return out


def nifty_days(
    minute: pd.DataFrame,
    daily: pd.DataFrame | None,
    *,
    session_open: time = time(9, 15),
    or_end: time = time(9, 30),
) -> dict[date, NiftyDay]:
    """NIFTY 50 per day: 09:15 open, 09:30 value (close of the last candle before
    ``or_end``) and previous close (official daily close if cached, else last 1-min close)."""
    if not len(minute):
        return {}
    start, cut = minute_of_day(session_open), minute_of_day(or_end)
    official = daily["close"] if daily is not None and len(daily) else pd.Series(dtype=float)
    out: dict[date, NiftyDay] = {}
    prev_last = math.nan
    for d, g in minute.groupby("day", sort=True):
        day = d if isinstance(d, date) else pd.Timestamp(str(d)).date()
        session = g[g["minute"] >= start]
        before = session[session["minute"] < cut]
        earlier = official[official.index < day]
        out[day] = NiftyDay(
            open=float(session["open"].iloc[0]) if len(session) else math.nan,
            close_0930=float(before["close"].iloc[-1]) if len(before) else math.nan,
            prev_close=float(earlier.iloc[-1]) if len(earlier) else prev_last,
        )
        prev_last = float(g["close"].iloc[-1])
    return out


def nifty_direction(
    minute: pd.DataFrame,
    daily: pd.DataFrame | None,
    *,
    or_end: time = time(9, 30),
    reference: PriceBase = "prev_close",
) -> dict[date, str]:
    """NIFTY 50 at 09:30 vs the previous close or today's open: up / down / flat / n/a."""
    return {d: n.direction(reference) for d, n in nifty_days(minute, daily, or_end=or_end).items()}


# --------------------------------------------------------------------------- study


def ret_col(h: int) -> str:
    return f"ret_{h}m"


def _bars(day: date, g: pd.DataFrame) -> DayBars:
    return DayBars(
        day=day,
        minute=g["minute"].to_numpy(dtype=np.int64),
        open=g["open"].to_numpy(dtype=np.float64),
        high=g["high"].to_numpy(dtype=np.float64),
        low=g["low"].to_numpy(dtype=np.float64),
        close=g["close"].to_numpy(dtype=np.float64),
        volume=g["volume"].to_numpy(dtype=np.float64),
    )


def symbol_events(
    symbol: str,
    minute: pd.DataFrame,
    contexts: Mapping[date, DayContext],
    events: Sequence[ResolvedEvent],
    cfg: StudyConfig,
    *,
    nifty: Mapping[date, NiftyDay],
    selections: Mapping[str, Selection] | None = None,
    start: date | None = None,
    end: date | None = None,
) -> list[dict[str, Any]]:
    t = Times.from_config(cfg)
    x = cfg.excursion_minutes
    picks = selections or {}
    rows: list[dict[str, Any]] = []
    if not len(minute):
        return rows
    for d, g in minute.groupby("day", sort=True):
        day = d if isinstance(d, date) else pd.Timestamp(str(d)).date()
        if (start and day < start) or (end and day > end):
            continue
        ctx = contexts.get(day, DayContext())
        if not ctx.tradable:
            continue
        nd = nifty.get(day)
        if nd is not None:
            ctx = replace(
                ctx, nifty_0930=nd.direction(cfg.nifty.reference), nifty_open_move=nd.open_move
            )
        bars = _bars(day, g)
        for ev in events:
            ev_ctx = ctx
            if ev.select is not None:
                side_picked = picks.get(ev.name, {}).get((symbol, day), 0)
                if side_picked == 0:
                    continue
                ev_ctx = replace(ctx, selected_side=side_picked)
            hits = [
                h
                for h in ev.detect(bars, ev_ctx, ev.params, t)
                if ev.spec.filters.passes(h[1], ev_ctx)
            ]
            for i, side in hits[: ev.spec.max_per_day]:
                o = measure(
                    bars,
                    i,
                    side,
                    horizons=cfg.horizons,
                    excursion_minutes=x,
                    entry_price=cfg.entry_price,
                )
                if o is None:
                    continue
                closes = int(bars.minute[i]) + 1
                row: dict[str, Any] = {
                    "setup": ev.name,
                    "symbol": symbol,
                    "date": day.isoformat(),
                    "year": f"{day:%Y}",
                    "month": f"{day:%Y-%m}",
                    "signal_time": f"{closes // 60:02d}:{closes % 60:02d}",
                    "side": "LONG" if side == LONG else "SHORT",
                    "entry": round(o.entry, 2),
                    "nifty_0930": ev_ctx.nifty_0930,
                }
                for h, r in zip(cfg.horizons, o.returns, strict=True):
                    row[ret_col(h)] = r
                row[f"mfe_{x}m"] = o.mfe
                row[f"mae_{x}m"] = o.mae
                rows.append(row)
    return rows


def event_columns(cfg: StudyConfig) -> list[str]:
    x = cfg.excursion_minutes
    base = ["setup", "symbol", "date", "year", "month", "signal_time", "side", "entry"]
    return [
        *base,
        "nifty_0930",
        *(ret_col(h) for h in cfg.horizons),
        f"mfe_{x}m",
        f"mae_{x}m",
    ]


@dataclass(frozen=True, slots=True)
class StudyInputs:
    symbols: Sequence[str]
    universe: UniverseSettings
    lookback: int = 20
    atr_period: int = 14


def _prepare(
    store: HistoryStore, symbol: str, inputs: StudyInputs, cfg: StudyConfig
) -> tuple[pd.DataFrame, dict[date, DayContext]] | None:
    minute = load_minute_frame(store, symbol)
    if not len(minute):
        log.warning("no cached minute data", extra={"symbol": symbol})
        return None
    ctx = day_contexts(
        load_daily_frame(store, symbol, minute),
        minute,
        sorted(set(minute["day"])),
        inputs.universe,
        lookback=inputs.lookback,
        atr_period=inputs.atr_period,
        session_open=cfg.session_open,
        or_end=cfg.opening_range_end,
        apply_universe=cfg.apply_universe,
    )
    return minute, ctx


def run_study(
    store: HistoryStore,
    inputs: StudyInputs,
    cfg: StudyConfig,
    events: Sequence[ResolvedEvent],
    *,
    start: date | None = None,
    end: date | None = None,
    nifty: Mapping[date, NiftyDay] | None = None,
    progress: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Every occurrence of every event across ``symbols``, one row each.

    Cross-sectional events need a first pass over all symbols (09:30 features, ranked per
    day) before detection; the data is then read again in the second pass."""
    index = nifty or {}
    t = Times.from_config(cfg)
    n_sym = len(inputs.symbols)
    selections: dict[str, Selection] = {}
    cross = [ev for ev in events if ev.select is not None]
    if cross:
        feats: list[pd.DataFrame] = []
        for n, sym in enumerate(inputs.symbols, 1):
            if progress:
                progress(f"ranking [{n}/{n_sym}] {sym}")
            prepared = _prepare(store, sym, inputs, cfg)
            if prepared is not None:
                feats.append(day_features(sym, prepared[0], prepared[1], t))
        features = (
            pd.concat(feats, ignore_index=True) if feats else pd.DataFrame(columns=FEATURE_COLS)
        )
        for ev in cross:
            assert ev.select is not None
            selections[ev.name] = ev.select(features, index, ev.params)

    rows: list[dict[str, Any]] = []
    for n, sym in enumerate(inputs.symbols, 1):
        if progress:
            progress(f"scanning [{n}/{n_sym}] {sym}")
        prepared = _prepare(store, sym, inputs, cfg)
        if prepared is None:
            continue
        minute, ctx = prepared
        rows.extend(
            symbol_events(
                sym,
                minute,
                ctx,
                events,
                cfg,
                nifty=index,
                selections=selections,
                start=start,
                end=end,
            )
        )
    return pd.DataFrame(rows, columns=event_columns(cfg))


# --------------------------------------------------------------------------- summary

SPLITS: list[tuple[str, str | None]] = [
    ("all", None),
    ("year", "year"),
    ("month", "month"),
    ("nifty_0930", "nifty_0930"),
    ("side", "side"),
]


def group_stats(df: pd.DataFrame, cfg: StudyConfig) -> dict[str, Any]:
    """Count, days, and per horizon: mean, median, % positive events, % days whose mean
    event return beats the hurdle, mean - hurdle. MFE/MAE mean and median."""
    x = cfg.excursion_minutes
    out: dict[str, Any] = {
        "n": len(df),
        "days": int(df["date"].nunique()) if len(df) else 0,
    }
    for h in cfg.horizons:
        col = ret_col(h)
        s = df[col].dropna().astype(float) if len(df) else pd.Series(dtype=float)
        mean = float(s.mean()) if len(s) else math.nan
        out[f"mean_{h}m"] = mean
        out[f"median_{h}m"] = float(s.median()) if len(s) else math.nan
        out[f"pct_pos_{h}m"] = float((s > 0).mean() * 100) if len(s) else math.nan
        by_day = df.groupby("date")[col].mean().dropna() if len(s) else pd.Series(dtype=float)
        out[f"days_pos_{h}m"] = (
            float((by_day > cfg.cost_hurdle_pct).mean() * 100) if len(by_day) else math.nan
        )
        out[f"net_{h}m"] = mean - cfg.cost_hurdle_pct
    for k in (f"mfe_{x}m", f"mae_{x}m"):
        s = df[k].dropna().astype(float) if len(df) else pd.Series(dtype=float)
        out[f"{k}_mean"] = float(s.mean()) if len(s) else math.nan
        out[f"{k}_median"] = float(s.median()) if len(s) else math.nan
    return out


def summarize(events_df: pd.DataFrame, cfg: StudyConfig, setups: Sequence[str]) -> pd.DataFrame:
    """One row per (setup, split, group). Splits: all, year, month, NIFTY at 09:30, side."""
    rows: list[dict[str, Any]] = []
    for setup in setups:
        sub = events_df[events_df["setup"] == setup]
        for split, col in SPLITS:
            if col is None:
                groups: list[tuple[str, pd.DataFrame]] = [("all", sub)]
            else:
                groups = [(str(k), g) for k, g in sub.groupby(col, sort=True)]
            for name, g in groups:
                rows.append({"setup": setup, "split": split, "group": name, **group_stats(g, cfg)})
    return pd.DataFrame(rows)


def _f(v: Any, fmt: str = "+.3f") -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else format(v, fmt)


def _cell(r: pd.Series, h: int) -> str:
    """'net pos/d+' for one horizon, e.g. '-0.157 49/31'."""
    pos, dpos = _f(r[f"pct_pos_{h}m"], ".0f"), _f(r[f"days_pos_{h}m"], ".0f")
    return f"{_f(r[f'net_{h}m'])} {pos}/{dpos}"


def format_report(summary: pd.DataFrame, cfg: StudyConfig, events: Sequence[ResolvedEvent]) -> str:
    x = cfg.excursion_minutes
    hz = cfg.horizons
    hurdle = cfg.cost_hurdle_pct
    lines = [
        f"Returns in % of entry, in the trade direction. net = mean - {hurdle}% cost hurdle. "
        f"Entry = signal candle {cfg.entry_price.replace('_', ' ')}.",
        f"pos = % of events > 0. d+ = % of days whose mean event return beats {hurdle}%.",
        f"* = fewer than {cfg.min_group_events} events (thin). Same-day events are "
        "correlated: weigh 'days' more than 'n'.",
    ]
    for ev in events:
        rows = summary[summary["setup"] == ev.name]
        overall = rows[rows["split"] == "all"].iloc[0]
        lines += ["", f"== {ev.name} [{ev.spec.kind}] " + "=" * max(0, 60 - len(ev.name))]
        if ev.spec.description:
            lines.append(ev.spec.description)
        lines.append(f"n={overall['n']}  days={overall['days']}")
        if overall["n"] == 0:
            lines.append("no occurrences")
            continue
        lines.append(f"{'horizon':>8} {'mean':>8} {'median':>8} {'pos%':>6} {'d+%':>6} {'net':>8}")
        for h in hz:
            lines.append(
                f"{'+' + str(h) + 'm':>8} {_f(overall[f'mean_{h}m']):>8} "
                f"{_f(overall[f'median_{h}m']):>8} {_f(overall[f'pct_pos_{h}m'], '.0f'):>6} "
                f"{_f(overall[f'days_pos_{h}m'], '.0f'):>6} {_f(overall[f'net_{h}m']):>8}"
            )
        lines.append(
            f"MFE {x}m mean {_f(overall[f'mfe_{x}m_mean'])} median "
            f"{_f(overall[f'mfe_{x}m_median'])} | MAE {x}m mean "
            f"{_f(overall[f'mae_{x}m_mean'])} median {_f(overall[f'mae_{x}m_median'])}"
        )
        head = f"{'group':<14}{'n':>6}{'days':>6}" + "".join(
            f"{'net+' + str(h) + 'm pos/d+':>19}" for h in hz
        )
        lines += ["", head]
        for split, _ in SPLITS[1:]:
            part = rows[rows["split"] == split]
            if part.empty:
                continue
            lines.append(f"-- {split}")
            for _, r in part.iterrows():
                thin = "*" if r["n"] < cfg.min_group_events else " "
                cells = "".join(f"{_cell(r, h):>19}" for h in hz)
                lines.append(f"{str(r['group']) + thin:<14}{r['n']:>6}{r['days']:>6}{cells}")
    return "\n".join(lines)


def write_outputs(
    events_df: pd.DataFrame, summary: pd.DataFrame, report: str, out_dir: Path
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "events.csv", out_dir / "summary.csv", out_dir / "report.txt"]
    events_df.to_csv(paths[0], index=False, float_format="%.4f")
    summary.to_csv(paths[1], index=False, float_format="%.4f")
    paths[2].write_text(report + "\n", encoding="utf-8")
    return paths
