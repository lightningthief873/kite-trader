"""Vectorised indicators on pandas OHLCV frames.

Indicators are analytics and run in float64. Anything that becomes an order price is
converted back to ``Decimal`` and rounded to tick by the caller (see scanners).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from kite_trader.models import Candle

OHLCV = ["open", "high", "low", "close", "volume"]


def candles_to_frame(candles: Sequence[Candle]) -> pd.DataFrame:
    """Candles -> DataFrame (float64 columns, tz-aware ``ts`` index)."""
    if not candles:
        return pd.DataFrame(columns=OHLCV, index=pd.DatetimeIndex([], name="ts"), dtype=float)
    return pd.DataFrame(
        {
            "open": [float(c.open) for c in candles],
            "high": [float(c.high) for c in candles],
            "low": [float(c.low) for c in candles],
            "close": [float(c.close) for c in candles],
            "volume": [float(c.volume) for c in candles],
        },
        index=pd.DatetimeIndex([c.ts for c in candles], name="ts"),
    )


def true_range(df: pd.DataFrame) -> pd.Series:
    """max(high-low, |high-prev_close|, |low-prev_close|); first bar is high-low."""
    prev_close = df["close"].shift(1)
    ranges = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()],
        axis=1,
    )
    return ranges.max(axis=1, skipna=True)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder's ATR: seed = SMA of the first ``period`` TRs, then
    ``atr_t = (atr_{t-1} * (period - 1) + tr_t) / period``. First ``period-1`` values NaN."""
    if period < 1:
        raise ValueError("period must be >= 1")
    tr = true_range(df)
    if len(tr) < period:
        return pd.Series(np.nan, index=df.index, dtype=float)
    seeded = tr.astype(float).copy()
    seeded.iloc[: period - 1] = np.nan
    seeded.iloc[period - 1] = tr.iloc[:period].mean()
    return seeded.ewm(alpha=1.0 / period, adjust=False).mean()


def typical_price(df: pd.DataFrame) -> pd.Series:
    return (df["high"] + df["low"] + df["close"]) / 3.0


def _session_keys(df: pd.DataFrame) -> pd.Index:
    return pd.Index(pd.DatetimeIndex(df.index).date)


def vwap(df: pd.DataFrame) -> pd.Series:
    """Session-anchored VWAP of typical price; resets at each calendar date."""
    tp = typical_price(df)
    keys = _session_keys(df)
    cum_pv = (tp * df["volume"]).groupby(keys).cumsum()
    cum_v = df["volume"].groupby(keys).cumsum()
    return (cum_pv / cum_v.replace(0.0, np.nan)).rename("vwap")


def vwap_bands(df: pd.DataFrame, num_std: float = 2.0) -> pd.DataFrame:
    """VWAP with volume-weighted standard-deviation bands.

    ``var_t = sum(v * tp^2) / sum(v) - vwap_t^2`` (session-anchored, clipped at 0).
    Columns: vwap, std, upper, lower.
    """
    tp = typical_price(df)
    keys = _session_keys(df)
    cum_v = df["volume"].groupby(keys).cumsum().replace(0.0, np.nan)
    mean = (tp * df["volume"]).groupby(keys).cumsum() / cum_v
    mean_sq = (tp * tp * df["volume"]).groupby(keys).cumsum() / cum_v
    std = np.sqrt((mean_sq - mean * mean).clip(lower=0.0))
    return pd.DataFrame(
        {"vwap": mean, "std": std, "upper": mean + num_std * std, "lower": mean - num_std * std}
    )


def ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential moving average, alpha = 2 / (period + 1), seeded with the first value."""
    return series.ewm(span=period, adjust=False).mean()


def relative_volume(volume: float, average_volume: float) -> float:
    """Current volume / average volume; NaN when the average is unknown or zero."""
    if average_volume <= 0 or np.isnan(average_volume):
        return float("nan")
    return float(volume) / float(average_volume)


def relative_volume_series(volume: pd.Series, lookback: int) -> pd.Series:
    """Each bar's volume vs the mean of the previous ``lookback`` bars (excludes itself)."""
    baseline = volume.rolling(lookback, min_periods=lookback).mean().shift(1)
    return volume / baseline.replace(0.0, np.nan)
