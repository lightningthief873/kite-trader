"""Causal (trailing-window) daily indicators over a whole series.

Every function returns an array aligned with its input where element ``i`` uses only
elements ``0..i`` (NaN until the window is full). That is what lets a strategy compute an
indicator once over the full history and read it at the decision day without look-ahead;
``tests/test_weekly_strategies.py`` checks ``f(x)[:k] == f(x[:k])`` for each of them.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd

from kite_trader.weekly.calendar import week_monday
from kite_trader.weekly.data import Bars, FloatArr


def _arr(s: pd.Series) -> FloatArr:
    return np.array(s.to_numpy(dtype=float), dtype=np.float64)  # writable copy


def sma(x: FloatArr, n: int) -> FloatArr:
    return _arr(pd.Series(x).rolling(n, min_periods=n).mean())


def pct_return(x: FloatArr, n: int) -> FloatArr:
    """Return over the last ``n`` bars, as a fraction."""
    out = np.full(len(x), np.nan)
    if len(x) > n:
        with np.errstate(divide="ignore", invalid="ignore"):
            out[n:] = x[n:] / x[:-n] - 1
    return out


def volatility(x: FloatArr, n: int) -> FloatArr:
    """Standard deviation of the last ``n`` daily returns (fraction, not annualised)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        r = pd.Series(x).pct_change(fill_method=None)
    return _arr(r.rolling(n, min_periods=n).std())


def atr(b: Bars, n: int) -> FloatArr:
    """Average true range: simple mean of the last ``n`` true ranges, in rupees."""
    prev = np.concatenate([[np.nan], b.close[:-1]])
    tr = np.fmax(b.high - b.low, np.fmax(np.abs(b.high - prev), np.abs(b.low - prev)))
    return sma(tr, n)


def rsi(x: FloatArr, n: int) -> FloatArr:
    """Wilder's RSI (exponential smoothing alpha = 1/n, seeded at the first change)."""
    d = pd.Series(x).diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    down = (-d).clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        out = _arr(100 - 100 / (1 + up / down))
    out[(down.to_numpy() == 0) & (up.to_numpy() > 0)] = 100.0
    return out


def _week_ids(dates: npt.NDArray[np.object_]) -> npt.NDArray[np.int64]:
    return np.array([week_monday(d).toordinal() for d in dates], dtype=np.int64)


def week_start_close(b: Bars) -> FloatArr:
    """Close of the last bar BEFORE the current calendar week (the base of 'this week's
    return'); NaN for the first week."""
    wk = _week_ids(b.dates)
    out = np.full(len(wk), np.nan)
    first_of_week = np.flatnonzero(np.diff(wk, prepend=wk[0] - 1))
    for i, j in zip(first_of_week, [*first_of_week[1:], len(wk)], strict=True):
        if i > 0:
            out[i:j] = b.close[i - 1]
    return out


def week_avg_volume(b: Bars) -> FloatArr:
    """Average daily volume of the current calendar week, days through this one."""
    s = pd.Series(b.volume)
    return _arr(s.groupby(_week_ids(b.dates)).expanding().mean().reset_index(level=0, drop=True))


def prior_weeks_avg_volume(b: Bars, weeks: int) -> FloatArr:
    """Mean of the previous ``weeks`` COMPLETE calendar weeks' average daily volume
    (weeks before the current one); NaN until that many weeks exist. Per-day averages
    keep holiday-shortened weeks comparable."""
    wk = _week_ids(b.dates)
    per_week = pd.Series(b.volume).groupby(wk).mean()
    trailing = per_week.rolling(weeks, min_periods=weeks).mean().shift(1)
    return np.asarray(trailing.reindex(wk).to_numpy(dtype=float), dtype=np.float64)
