"""Causal technical indicators for the battery rule library (numpy, float64).

Every function returns an array aligned with its input in which element ``i`` uses only
elements ``0..i`` (completed bars), NaN until its window is full. That lets a rule compute
an indicator once over a whole series and read it at bar ``t`` without look-ahead;
``tests/test_battery_rules.py`` checks ``f(x)[:k] == f(x[:k])`` for each of them.

Textbook definitions:

* EMA(n): alpha = 2 / (n + 1), seeded with the first value, NaN for the first n-1 bars.
* Wilder smoothing (RSI, ATR, ADX): alpha = 1 / n.
* RSI (Wilder): ``kite_trader.weekly.strategies.indicators.rsi`` (shared).
* ATR (Wilder): ``kite_trader.data.indicators.atr`` (shared).
* Bollinger(n, k): SMA(n) +/- k x population standard deviation (ddof 0) of n closes.
* Stochastic(14, 3, 3): raw %K = 100 (C - LL14) / (HH14 - LL14); slow %K = SMA3(raw %K);
  %D = SMA3(slow %K).
* CCI(20): (TP - SMA20(TP)) / (0.015 x mean absolute deviation of TP over 20), TP = HLC/3.
* Williams %R(14): -100 (HH14 - C) / (HH14 - LL14).
* ADX(14) with +DI / -DI: Wilder-smoothed directional movement over Wilder ATR.
* Supertrend(10, 3): bands HL2 +/- 3 x ATR(10) with the usual ratchet; trend flips when
  the close crosses the active band.
* Parabolic SAR(0.02 step, 0.2 max): Wilder's recursion; flips when price crosses the SAR.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd

from kite_trader.data.indicators import atr as _wilder_atr_frame
from kite_trader.weekly.data import Bars
from kite_trader.weekly.strategies.indicators import rsi as _rsi
from kite_trader.weekly.strategies.indicators import sma as _sma

FloatArr = npt.NDArray[np.float64]
IntArr = npt.NDArray[np.int8]


def _arr(s: pd.Series) -> FloatArr:
    return np.array(s.to_numpy(dtype=float), dtype=np.float64)


def sma(x: FloatArr, n: int) -> FloatArr:
    return _sma(np.asarray(x, dtype=float), n)


def ema(x: FloatArr, n: int) -> FloatArr:
    """EMA, alpha 2/(n+1), seeded with the first value; NaN for the first n-1 bars."""
    out = _arr(pd.Series(np.asarray(x, dtype=float)).ewm(span=n, adjust=False).mean())
    out[: n - 1] = np.nan
    return out


def rsi(x: FloatArr, n: int) -> FloatArr:
    return _rsi(np.asarray(x, dtype=float), n)


def wilder(x: FloatArr, n: int) -> FloatArr:
    """Wilder smoothing (alpha 1/n), NaN until ``n`` values have been seen."""
    return _arr(pd.Series(x).ewm(alpha=1 / n, adjust=False, min_periods=n).mean())


def rolling_max(x: FloatArr, n: int) -> FloatArr:
    return _arr(pd.Series(x).rolling(n, min_periods=n).max())


def rolling_min(x: FloatArr, n: int) -> FloatArr:
    return _arr(pd.Series(x).rolling(n, min_periods=n).min())


def shift(x: FloatArr, k: int = 1) -> FloatArr:
    """``x`` delayed by ``k`` bars (NaN-filled): ``shift(x)[t] == x[t-1]``."""
    out = np.full(len(x), np.nan)
    if k < len(x):
        out[k:] = x[: len(x) - k]
    return out


def atr(b: Bars, n: int) -> FloatArr:
    """Wilder ATR (seed = SMA of the first n true ranges)."""
    df = pd.DataFrame({"high": b.high, "low": b.low, "close": b.close})
    return _arr(_wilder_atr_frame(df, n))


def bollinger(x: FloatArr, n: int = 20, k: float = 2.0) -> tuple[FloatArr, FloatArr, FloatArr]:
    """(lower, middle, upper)."""
    s = pd.Series(x)
    mid = _arr(s.rolling(n, min_periods=n).mean())
    sd = _arr(s.rolling(n, min_periods=n).std(ddof=0))
    return mid - k * sd, mid, mid + k * sd


def macd(x: FloatArr, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[FloatArr, FloatArr]:
    """(MACD line = EMA12 - EMA26, signal line = EMA9 of the MACD line)."""
    line = ema(x, fast) - ema(x, slow)
    sig = np.full(len(x), np.nan)
    ok = np.flatnonzero(np.isfinite(line))
    if len(ok):
        sig[ok[0] :] = ema(line[ok[0] :], signal)
    return line, sig


def stochastic(
    b: Bars, n: int = 14, k_smooth: int = 3, d_smooth: int = 3
) -> tuple[FloatArr, FloatArr]:
    """(slow %K, %D) in 0..100."""
    hh, ll = rolling_max(b.high, n), rolling_min(b.low, n)
    rng = hh - ll
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = np.where(rng > 0, 100 * (b.close - ll) / rng, 50.0)
    raw[~np.isfinite(rng)] = np.nan
    k = sma(raw, k_smooth)
    return k, sma(k, d_smooth)


def cci(b: Bars, n: int = 20) -> FloatArr:
    tp = (b.high + b.low + b.close) / 3
    mean = np.full(len(tp), np.nan)
    mad = np.full(len(tp), np.nan)
    if len(tp) >= n:
        w = np.lib.stride_tricks.sliding_window_view(tp, n)
        m = w.mean(axis=1)
        mean[n - 1 :] = m
        mad[n - 1 :] = np.abs(w - m[:, None]).mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.asarray((tp - mean) / (0.015 * mad), dtype=np.float64)
    out[mad == 0] = 0.0
    return out


def williams_r(b: Bars, n: int = 14) -> FloatArr:
    hh, ll = rolling_max(b.high, n), rolling_min(b.low, n)
    rng = hh - ll
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(rng > 0, -100 * (hh - b.close) / rng, -50.0)
    out[~np.isfinite(rng)] = np.nan
    return out


def adx(b: Bars, n: int = 14) -> tuple[FloatArr, FloatArr, FloatArr]:
    """(ADX, +DI, -DI), Wilder."""
    up = b.high - shift(b.high)
    down = shift(b.low) - b.low
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    prev = shift(b.close)
    tr = np.fmax(b.high - b.low, np.fmax(np.abs(b.high - prev), np.abs(b.low - prev)))
    plus_dm[0] = minus_dm[0] = np.nan  # no previous bar
    tr[0] = np.nan
    s_tr = wilder(tr[1:], n)
    s_p, s_m = wilder(plus_dm[1:], n), wilder(minus_dm[1:], n)
    with np.errstate(divide="ignore", invalid="ignore"):
        pdi = np.where(s_tr > 0, 100 * s_p / s_tr, 0.0)
        mdi = np.where(s_tr > 0, 100 * s_m / s_tr, 0.0)
        tot = pdi + mdi
        dx = np.where(tot > 0, 100 * np.abs(pdi - mdi) / tot, 0.0)
    pdi[~np.isfinite(s_tr)] = mdi[~np.isfinite(s_tr)] = dx[~np.isfinite(s_tr)] = np.nan
    adx_ = np.full(len(dx), np.nan)
    ok = np.flatnonzero(np.isfinite(dx))
    if len(ok):
        adx_[ok[0] :] = wilder(dx[ok[0] :], n)
    pad = np.array([np.nan])
    return np.concatenate([pad, adx_]), np.concatenate([pad, pdi]), np.concatenate([pad, mdi])


def supertrend(b: Bars, n: int = 10, mult: float = 3.0) -> IntArr:
    """Trend direction per bar: +1 up, -1 down, 0 before the ATR exists. Starts up."""
    a = atr(b, n)
    hl2 = (b.high + b.low) / 2
    basic_up, basic_dn = hl2 + mult * a, hl2 - mult * a
    out = np.zeros(len(a), dtype=np.int8)
    fu = fl = np.nan
    trend = 1
    for i in range(len(a)):
        if not np.isfinite(a[i]):
            continue
        if not np.isfinite(fu):  # first bar with an ATR
            fu, fl = basic_up[i], basic_dn[i]
            out[i] = trend
            continue
        pc = b.close[i - 1]
        nfu = basic_up[i] if (basic_up[i] < fu or pc > fu) else fu
        nfl = basic_dn[i] if (basic_dn[i] > fl or pc < fl) else fl
        if trend == 1 and b.close[i] < nfl:
            trend = -1
        elif trend == -1 and b.close[i] > nfu:
            trend = 1
        fu, fl = nfu, nfl
        out[i] = trend
    return out


def parabolic_sar(b: Bars, step: float = 0.02, max_af: float = 0.2) -> IntArr:
    """Position of price vs Wilder's SAR per bar: +1 (SAR below, long), -1 (SAR above),
    0 on the first bar. The initial trend is set by bar 1's close vs bar 0's."""
    n = len(b.close)
    out = np.zeros(n, dtype=np.int8)
    if n < 2:
        return out
    hi, lo = b.high, b.low
    long_ = bool(b.close[1] >= b.close[0])
    sar = lo[0] if long_ else hi[0]
    ep = hi[1] if long_ else lo[1]
    af = step
    out[1] = 1 if long_ else -1
    for i in range(2, n):
        sar = sar + af * (ep - sar)
        if long_:
            sar = min(sar, lo[i - 1], lo[i - 2])
            if lo[i] < sar:  # flip to short
                long_, sar, ep, af = False, ep, lo[i], step
            elif hi[i] > ep:
                ep, af = hi[i], min(af + step, max_af)
        else:
            sar = max(sar, hi[i - 1], hi[i - 2])
            if hi[i] > sar:  # flip to long
                long_, sar, ep, af = True, ep, hi[i], step
            elif lo[i] < ep:
                ep, af = lo[i], min(af + step, max_af)
        out[i] = 1 if long_ else -1
    return out
