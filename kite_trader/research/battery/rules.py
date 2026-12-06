"""Layer 1 rule library: the pre-registered classic rules (docs/PREREGISTRATION.md).

Each rule is one vectorised function ``rule(bars) -> Signal``: an int8 array aligned with
the bars, +1 = long event, -1 = short event, 0 = nothing, at bar ``t``. An event at ``t``
uses bars ``0..t`` only (it is known at ``t``'s close); the battery enters at bar
``t+1``'s open. ``events(name, symbol, bars)`` turns a signal into (symbol, timestamp,
direction) rows. Textbook parameters only, no tuning.

Conventions used by every rule:

* "x crosses above y" at t: x[t] > y[t] and x[t-1] <= y[t-1] (both defined on both bars).
  "crosses below" mirrors it. Rules fire on the bar of the cross only (one event per
  crossing, not one per bar spent beyond it).
* Candlestick trend context (as the books state, close vs the 20-period SMA): measured on
  the bar just BEFORE the pattern's first bar. Reversal patterns need the opposite trend
  (bullish patterns: close < SMA20 there = downtrend); breakout patterns (inside bar, NR7)
  trade with the trend (long only if close > SMA20 on the bar before the breakout bar).
* body = |close - open|, range = high - low, upper shadow = high - max(open, close),
  lower shadow = min(open, close) - low. Bars with zero range never form a pattern.
* On 5-minute bars the series runs across sessions (indicators are not reset each day,
  as on a chart); the battery keeps only events inside its intraday window.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import polars as pl

from kite_trader.research.battery import indicators as ind
from kite_trader.weekly.data import Bars

Signal = npt.NDArray[np.int8]
FloatArr = npt.NDArray[np.float64]
BoolArr = npt.NDArray[np.bool_]
LONG, SHORT = 1, -1


# --------------------------------------------------------------------------- helpers


def _prev(x: FloatArr) -> FloatArr:
    return ind.shift(np.asarray(x, dtype=float), 1)


def cross_up(a: FloatArr, b: FloatArr | float) -> BoolArr:
    """a[t] > b[t] and a[t-1] <= b[t-1], all four defined."""
    bb = np.broadcast_to(np.asarray(b, dtype=float), np.shape(a)).astype(float)
    pa, pb = _prev(a), _prev(bb)
    with np.errstate(invalid="ignore"):
        return np.asarray((a > bb) & (pa <= pb), dtype=bool)


def cross_down(a: FloatArr, b: FloatArr | float) -> BoolArr:
    bb = np.broadcast_to(np.asarray(b, dtype=float), np.shape(a)).astype(float)
    pa, pb = _prev(a), _prev(bb)
    with np.errstate(invalid="ignore"):
        return np.asarray((a < bb) & (pa >= pb), dtype=bool)


def _signal(long: BoolArr, short: BoolArr | None = None) -> Signal:
    out = np.zeros(len(long), dtype=np.int8)
    out[np.asarray(long, dtype=bool)] = LONG
    if short is not None:
        s = np.asarray(short, dtype=bool)
        out[s & (out == 0)] = SHORT  # never both on one bar; long wins (cannot happen)
    return out


def _flip(state: npt.NDArray[np.int8]) -> Signal:
    """+1 where a +1/-1 state turns +1 from -1, -1 where it turns -1 from +1."""
    prev = np.concatenate([[0], state[:-1]]).astype(np.int8)
    return _signal((state == 1) & (prev == -1), (state == -1) & (prev == 1))


def _lag(x: BoolArr, k: int) -> BoolArr:
    """x delayed by k bars (False-filled)."""
    out = np.zeros(len(x), dtype=bool)
    if k < len(x):
        out[k:] = x[: len(x) - k]
    return out


def _lagf(x: FloatArr, k: int) -> FloatArr:
    return ind.shift(np.asarray(x, dtype=float), k)


class _Candle:
    """Per-bar candle geometry, shifted views by ``k`` bars back."""

    def __init__(self, b: Bars) -> None:
        self.o, self.h, self.l, self.c = b.open, b.high, b.low, b.close
        self.body = np.abs(self.c - self.o)
        self.range = self.h - self.l
        self.upper = self.h - np.maximum(self.o, self.c)
        self.lower = np.minimum(self.o, self.c) - self.l
        sma20 = ind.sma(self.c, 20)
        with np.errstate(invalid="ignore"):
            self.down = np.asarray(self.c < sma20, dtype=bool)  # downtrend at this bar
            self.up = np.asarray(self.c > sma20, dtype=bool)

    def at(self, name: str, k: int) -> FloatArr:
        return _lagf(getattr(self, name), k)


# --------------------------------------------------------------------------- trend


def ema_cross_9_21(b: Bars) -> Signal:
    """Long when EMA(9) of close crosses above EMA(21); short when it crosses below."""
    return _ema_cross(b, 9, 21)


def ema_cross_20_50(b: Bars) -> Signal:
    """Long when EMA(20) crosses above EMA(50); short when it crosses below."""
    return _ema_cross(b, 20, 50)


def ema_cross_50_200(b: Bars) -> Signal:
    """Golden cross (long): EMA(50) crosses above EMA(200). Death cross (short): below."""
    return _ema_cross(b, 50, 200)


def _ema_cross(b: Bars, fast: int, slow: int) -> Signal:
    f, s = ind.ema(b.close, fast), ind.ema(b.close, slow)
    return _signal(cross_up(f, s), cross_down(f, s))


def close_cross_ema20(b: Bars) -> Signal:
    """Long when the close crosses above EMA(20); short when it crosses below."""
    e = ind.ema(b.close, 20)
    return _signal(cross_up(b.close, e), cross_down(b.close, e))


def macd_signal_cross(b: Bars) -> Signal:
    """MACD(12,26,9): long when the MACD line crosses above its signal line, short below."""
    line, sig = ind.macd(b.close)
    return _signal(cross_up(line, sig), cross_down(line, sig))


def macd_zero_cross(b: Bars) -> Signal:
    """MACD(12,26): long when the MACD line crosses above 0, short when it crosses below."""
    line, _ = ind.macd(b.close)
    return _signal(cross_up(line, 0.0), cross_down(line, 0.0))


def supertrend_flip(b: Bars) -> Signal:
    """Supertrend(10, 3): long when the trend flips up (close above the upper band), short
    when it flips down (close below the lower band)."""
    return _flip(ind.supertrend(b, 10, 3.0))


def psar_flip(b: Bars) -> Signal:
    """Parabolic SAR(0.02, 0.2): long when the SAR flips below price (the high crossed it),
    short when it flips above price (the low crossed it)."""
    return _flip(ind.parabolic_sar(b, 0.02, 0.2))


def _donchian(b: Bars, n: int) -> Signal:
    hh = _lagf(ind.rolling_max(b.high, n), 1)  # highest high of the previous n bars
    ll = _lagf(ind.rolling_min(b.low, n), 1)
    return _signal(cross_up(b.close, hh), cross_down(b.close, ll))


def donchian_20(b: Bars) -> Signal:
    """Long when the close crosses above the highest high of the previous 20 bars; short
    when it crosses below the lowest low of the previous 20 bars."""
    return _donchian(b, 20)


def donchian_55(b: Bars) -> Signal:
    """Donchian 55: as donchian_20 with a 55-bar channel."""
    return _donchian(b, 55)


def adx_di_cross(b: Bars) -> Signal:
    """ADX(14): long when +DI crosses above -DI while ADX > 25; short when -DI crosses above
    +DI while ADX > 25 (ADX read on the crossing bar)."""
    a, pdi, mdi = ind.adx(b, 14)
    with np.errstate(invalid="ignore"):
        strong = np.asarray(a > 25, dtype=bool)
    return _signal(cross_up(pdi, mdi) & strong, cross_up(mdi, pdi) & strong)


def high_52w(b: Bars) -> Signal:
    """Long only, daily only: the close crosses above the highest high of the previous 252
    trading days (52 weeks)."""
    hh = _lagf(ind.rolling_max(b.high, 252), 1)
    return _signal(cross_up(b.close, hh))


# --------------------------------------------------------------------------- mean reversion


def rsi14_30_70(b: Bars) -> Signal:
    """RSI(14), Wilder: long when it crosses back above 30 (was < 30, now >= 30); short when
    it crosses back below 70 (was > 70, now <= 70)."""
    r = ind.rsi(b.close, 14)
    pr = _prev(r)
    with np.errstate(invalid="ignore"):
        return _signal((pr < 30) & (r >= 30), (pr > 70) & (r <= 70))


def rsi2_10_90(b: Bars) -> Signal:
    """RSI(2), Wilder: long when it drops below 10 (was >= 10, now < 10); short when it
    rises above 90 (was <= 90, now > 90). One event per excursion."""
    r = ind.rsi(b.close, 2)
    pr = _prev(r)
    with np.errstate(invalid="ignore"):
        return _signal((pr >= 10) & (r < 10), (pr <= 90) & (r > 90))


def bollinger_reentry(b: Bars) -> Signal:
    """Bollinger(20, 2): long when the previous close was below the lower band and this close
    is back at/above it; short when the previous close was above the upper band and this
    close is back at/below it."""
    lo, _, hi = ind.bollinger(b.close, 20, 2.0)
    pc, plo, phi = _prev(b.close), _prev(lo), _prev(hi)
    with np.errstate(invalid="ignore"):
        return _signal((pc < plo) & (b.close >= lo), (pc > phi) & (b.close <= hi))


def stochastic_cross(b: Bars) -> Signal:
    """Stochastic(14,3,3): long when slow %K crosses above %D with %K below 20 on the
    previous bar; short when %K crosses below %D with %K above 80 on the previous bar."""
    k, d = ind.stochastic(b, 14, 3, 3)
    pk = _prev(k)
    with np.errstate(invalid="ignore"):
        return _signal(cross_up(k, d) & (pk < 20), cross_down(k, d) & (pk > 80))


def cci_reentry(b: Bars) -> Signal:
    """CCI(20): long when it crosses back above -100 (was < -100, now >= -100); short when
    it crosses back below +100 (was > 100, now <= 100)."""
    c = ind.cci(b, 20)
    pc = _prev(c)
    with np.errstate(invalid="ignore"):
        return _signal((pc < -100) & (c >= -100), (pc > 100) & (c <= 100))


def williams_r_reentry(b: Bars) -> Signal:
    """Williams %R(14): long when it crosses back above -80 (was < -80, now >= -80); short
    when it crosses back below -20 (was > -20, now <= -20)."""
    w = ind.williams_r(b, 14)
    pw = _prev(w)
    with np.errstate(invalid="ignore"):
        return _signal((pw < -80) & (w >= -80), (pw > -20) & (w <= -20))


# --------------------------------------------------------------------------- candlesticks


def engulfing(b: Bars) -> Signal:
    """Bullish (long): bar t-1 bearish, bar t bullish, open[t] <= close[t-1], close[t] >=
    open[t-1] and body[t] > body[t-1], in a downtrend at t-2. Bearish (short): mirrored,
    in an uptrend at t-2."""
    k = _Candle(b)
    o1, c1, body1 = k.at("o", 1), k.at("c", 1), k.at("body", 1)
    with np.errstate(invalid="ignore"):
        bull = (c1 < o1) & (k.c > k.o) & (k.o <= c1) & (k.c >= o1) & (k.body > body1)
        bear = (c1 > o1) & (k.c < k.o) & (k.o >= c1) & (k.c <= o1) & (k.body > body1)
    return _signal(bull & _lag(k.down, 2), bear & _lag(k.up, 2))


def hammer(b: Bars) -> Signal:
    """Long only: lower shadow >= 2 x body and upper shadow <= 10% of the range, in a
    downtrend at t-1."""
    k = _Candle(b)
    with np.errstate(invalid="ignore"):
        shape = (k.range > 0) & (k.lower >= 2 * k.body) & (k.upper <= 0.1 * k.range)
    return _signal(shape & _lag(k.down, 1))


def shooting_star(b: Bars) -> Signal:
    """Short only: upper shadow >= 2 x body and lower shadow <= 10% of the range, in an
    uptrend at t-1."""
    k = _Candle(b)
    with np.errstate(invalid="ignore"):
        shape = (k.range > 0) & (k.upper >= 2 * k.body) & (k.lower <= 0.1 * k.range)
    return _signal(np.zeros(len(shape), dtype=bool), shape & _lag(k.up, 1))


def doji_after_move(b: Bars) -> Signal:
    """Doji (body <= 10% of a non-zero range) after a 3-bar move: three consecutive higher
    closes into bar t-1 (close[t-4] < close[t-3] < close[t-2] < close[t-1]) in an uptrend
    at t-1 -> short; three consecutive lower closes in a downtrend at t-1 -> long."""
    k = _Candle(b)
    c1, c2, c3, c4 = (k.at("c", i) for i in (1, 2, 3, 4))
    with np.errstate(invalid="ignore"):
        doji = (k.range > 0) & (k.body <= 0.1 * k.range)
        rise = (c4 < c3) & (c3 < c2) & (c2 < c1)
        fall = (c4 > c3) & (c3 > c2) & (c2 > c1)
    return _signal(doji & fall & _lag(k.down, 1), doji & rise & _lag(k.up, 1))


def morning_evening_star(b: Bars) -> Signal:
    """Morning star (long), bars t-2, t-1, t: t-2 bearish with body >= 50% of its range;
    t-1 a small body (<= 30% of t-2's body) with its body at/below t-2's close; t bullish
    closing above t-2's body midpoint; downtrend at t-3. Evening star (short) mirrored
    (star body at/above t-2's close, close below the midpoint, uptrend at t-3). No gap is
    required (gaps between bodies are rare on NSE daily and 5-minute bars)."""
    k = _Candle(b)
    o2, c2, body2, rng2 = k.at("o", 2), k.at("c", 2), k.at("body", 2), k.at("range", 2)
    o1, c1, body1 = k.at("o", 1), k.at("c", 1), k.at("body", 1)
    mid = (o2 + c2) / 2
    with np.errstate(invalid="ignore"):
        first_long = (rng2 > 0) & (body2 >= 0.5 * rng2)
        small = body1 <= 0.3 * body2
        morning = (
            first_long & (c2 < o2) & small & (np.maximum(o1, c1) <= c2) & (k.c > k.o) & (k.c > mid)
        )
        evening = (
            first_long & (c2 > o2) & small & (np.minimum(o1, c1) >= c2) & (k.c < k.o) & (k.c < mid)
        )
    return _signal(morning & _lag(k.down, 3), evening & _lag(k.up, 3))


def three_soldiers_crows(b: Bars) -> Signal:
    """Three white soldiers (long): bars t-2, t-1, t each bullish with body >= 50% of its
    range, closes rising, each open within the previous bar's body; downtrend at t-3.
    Three black crows (short): mirrored (bearish, closes falling), uptrend at t-3."""
    k = _Candle(b)
    with np.errstate(invalid="ignore"):
        strong = (k.range > 0) & (k.body >= 0.5 * k.range)
        po, pc = k.at("o", 1), k.at("c", 1)
        bull1 = strong & (k.c > k.o)
        bear1 = strong & (k.c < k.o)
        bull_step = bull1 & _lag(bull1, 1) & (k.c > pc) & (k.o >= po) & (k.o <= pc)
        bear_step = bear1 & _lag(bear1, 1) & (k.c < pc) & (k.o <= po) & (k.o >= pc)
    soldiers = bull_step & _lag(bull_step, 1)
    crows = bear_step & _lag(bear_step, 1)
    return _signal(soldiers & _lag(k.down, 3), crows & _lag(k.up, 3))


def inside_bar_breakout(b: Bars) -> Signal:
    """Bar t-1 is an inside bar (high <= high[t-2], low >= low[t-2], range smaller). Long
    when close[t] > high[t-1] in an uptrend at t-1; short when close[t] < low[t-1] in a
    downtrend at t-1."""
    k = _Candle(b)
    h1, l1, r1 = k.at("h", 1), k.at("l", 1), k.at("range", 1)
    h2, l2, r2 = k.at("h", 2), k.at("l", 2), k.at("range", 2)
    with np.errstate(invalid="ignore"):
        inside = (h1 <= h2) & (l1 >= l2) & (r1 < r2)
        return _signal(inside & (k.c > h1) & _lag(k.up, 1), inside & (k.c < l1) & _lag(k.down, 1))


def nr7_breakout(b: Bars) -> Signal:
    """Bar t-1 is an NR7 (its range is the narrowest of bars t-7..t-1, ties allowed). Long
    when close[t] > high[t-1] in an uptrend at t-1; short when close[t] < low[t-1] in a
    downtrend at t-1."""
    k = _Candle(b)
    r1 = k.at("range", 1)
    min7 = _lagf(ind.rolling_min(k.range, 7), 1)
    h1, l1 = k.at("h", 1), k.at("l", 1)
    with np.errstate(invalid="ignore"):
        nr7 = (r1 <= min7) & (r1 > 0)
        return _signal(nr7 & (k.c > h1) & _lag(k.up, 1), nr7 & (k.c < l1) & _lag(k.down, 1))


# --------------------------------------------------------------------------- volume


def volume_spike(b: Bars) -> Signal:
    """Volume > 2 x the average volume of the previous 20 bars, with the close in the top
    25% of the bar's range (long) or the bottom 25% (short)."""
    avg = _lagf(ind.sma(b.volume, 20), 1)
    rng = b.high - b.low
    with np.errstate(divide="ignore", invalid="ignore"):
        loc = np.where(rng > 0, (b.close - b.low) / rng, np.nan)
        spike = (b.volume > 2 * avg) & (avg > 0)
        return _signal(spike & (loc >= 0.75), spike & (loc <= 0.25))


# --------------------------------------------------------------------------- registry


@dataclass(frozen=True)
class RuleSpec:
    name: str
    family: str
    fn: Callable[[Bars], Signal]
    daily_only: bool = False
    sides: str = "both"  # "both", "long" or "short"

    @property
    def warmup(self) -> int:
        """Bars needed before the rule can fire (for the look-ahead test's cut points)."""
        return 260 if self.name in {"ema_cross_50_200", "high_52w"} else 60


RULES: dict[str, RuleSpec] = {
    r.name: r
    for r in [
        RuleSpec("ema_cross_9_21", "trend", ema_cross_9_21),
        RuleSpec("ema_cross_20_50", "trend", ema_cross_20_50),
        RuleSpec("ema_cross_50_200", "trend", ema_cross_50_200),
        RuleSpec("close_cross_ema20", "trend", close_cross_ema20),
        RuleSpec("macd_signal_cross", "trend", macd_signal_cross),
        RuleSpec("macd_zero_cross", "trend", macd_zero_cross),
        RuleSpec("supertrend_flip", "trend", supertrend_flip),
        RuleSpec("psar_flip", "trend", psar_flip),
        RuleSpec("donchian_20", "trend", donchian_20),
        RuleSpec("donchian_55", "trend", donchian_55),
        RuleSpec("adx_di_cross", "trend", adx_di_cross),
        RuleSpec("high_52w", "trend", high_52w, daily_only=True, sides="long"),
        RuleSpec("rsi14_30_70", "mean_reversion", rsi14_30_70),
        RuleSpec("rsi2_10_90", "mean_reversion", rsi2_10_90),
        RuleSpec("bollinger_reentry", "mean_reversion", bollinger_reentry),
        RuleSpec("stochastic_cross", "mean_reversion", stochastic_cross),
        RuleSpec("cci_reentry", "mean_reversion", cci_reentry),
        RuleSpec("williams_r_reentry", "mean_reversion", williams_r_reentry),
        RuleSpec("engulfing", "candlestick", engulfing),
        RuleSpec("hammer", "candlestick", hammer, sides="long"),
        RuleSpec("shooting_star", "candlestick", shooting_star, sides="short"),
        RuleSpec("doji_after_move", "candlestick", doji_after_move),
        RuleSpec("morning_evening_star", "candlestick", morning_evening_star),
        RuleSpec("three_soldiers_crows", "candlestick", three_soldiers_crows),
        RuleSpec("inside_bar_breakout", "candlestick", inside_bar_breakout),
        RuleSpec("nr7_breakout", "candlestick", nr7_breakout),
        RuleSpec("volume_spike", "volume", volume_spike),
    ]
}


def rules_for(timeframe: str, names: list[str] | None = None) -> list[RuleSpec]:
    """Rules run on ``timeframe`` ("daily" or "intraday"), optionally only ``names``."""
    if names:
        unknown = sorted(set(names) - set(RULES))
        if unknown:
            raise KeyError(f"unknown rules {unknown}; known: {sorted(RULES)}")
    picked = [RULES[n] for n in names] if names else list(RULES.values())
    return [r for r in picked if timeframe == "daily" or not r.daily_only]


def events(name: str, symbol: str, bars: Bars) -> pl.DataFrame:
    """The rule's events as rows (symbol, ts, direction); ts = the signal bar's
    timestamp (date for daily bars, bar start for intraday bars)."""
    sig = RULES[name].fn(bars)
    idx = np.flatnonzero(sig)
    return pl.DataFrame(
        {
            "symbol": [symbol] * len(idx),
            "ts": [bars.dates[i] for i in idx],
            "direction": sig[idx].astype(np.int8),
        }
    )
