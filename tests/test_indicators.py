"""Indicator maths against hand-computed values."""

from __future__ import annotations

import math
from datetime import timedelta

import pandas as pd
import pytest

from kite_trader.data.indicators import (
    atr,
    candles_to_frame,
    ema,
    relative_volume,
    relative_volume_series,
    true_range,
    vwap,
    vwap_bands,
)
from tests.market import OPEN, bar


def frame(rows: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    """rows of (high, low, close, volume) at consecutive minutes."""
    idx = pd.DatetimeIndex([OPEN + timedelta(minutes=i) for i in range(len(rows))])
    h, low, c, v = zip(*rows, strict=True)
    return pd.DataFrame({"open": c, "high": h, "low": low, "close": c, "volume": v}, index=idx)


ATR_ROWS = [
    (10.0, 8.0, 9.0, 1.0),  # TR = 2 (high-low; no prev close)
    (11.0, 9.0, 10.5, 1.0),  # TR = max(2, |11-9|, |9-9|) = 2
    (13.0, 10.0, 12.0, 1.0),  # TR = max(3, 2.5, 0.5) = 3
    (12.5, 11.0, 11.5, 1.0),  # TR = max(1.5, 0.5, 1) = 1.5
    (14.0, 11.5, 13.5, 1.0),  # TR = max(2.5, 2.5, 0) = 2.5
    (13.0, 12.0, 12.5, 1.0),  # TR = max(1, 0.5, 1.5) = 1.5  (gap below prev close)
]


def test_true_range() -> None:
    assert true_range(frame(ATR_ROWS)).tolist() == [2.0, 2.0, 3.0, 1.5, 2.5, 1.5]


def test_wilder_atr_hand_computed() -> None:
    # period 3: seed = (2+2+3)/3 = 7/3
    # then atr = (prev*2 + tr)/3: 37/18, 119/54, 319/162
    a = atr(frame(ATR_ROWS), 3)
    assert math.isnan(a.iloc[0]) and math.isnan(a.iloc[1])
    assert a.iloc[2] == pytest.approx(7 / 3)
    assert a.iloc[3] == pytest.approx(37 / 18)
    assert a.iloc[4] == pytest.approx(119 / 54)
    assert a.iloc[5] == pytest.approx(319 / 162)


def test_atr_short_series_is_nan() -> None:
    assert atr(frame(ATR_ROWS[:2]), 3).isna().all()


VWAP_ROWS = [
    (101.0, 99.0, 100.0, 100.0),  # TP 100, V 100
    (102.0, 100.0, 101.0, 200.0),  # TP 101, V 200
    (103.0, 101.0, 102.0, 100.0),  # TP 102, V 100
]


def test_vwap_hand_computed() -> None:
    # 100; (100*100 + 101*200)/300 = 100.6667; (30200 + 10200)/400 = 101.0
    v = vwap(frame(VWAP_ROWS))
    assert v.tolist() == pytest.approx([100.0, 30200 / 300, 101.0])


def test_vwap_std_bands_hand_computed() -> None:
    # bar 3: E[tp^2] = (100*10000 + 200*10201 + 100*10404)/400 = 10201.5
    #        var = 10201.5 - 101^2 = 0.5 -> std = 0.70711; 2-std bands = 101 +/- 1.41421
    b = vwap_bands(frame(VWAP_ROWS), 2.0).iloc[-1]
    assert b["std"] == pytest.approx(math.sqrt(0.5))
    assert b["upper"] == pytest.approx(101 + 2 * math.sqrt(0.5))
    assert b["lower"] == pytest.approx(101 - 2 * math.sqrt(0.5))
    first = vwap_bands(frame(VWAP_ROWS), 2.0).iloc[0]
    assert first["std"] == pytest.approx(0.0)  # a single bar has no dispersion


def test_vwap_resets_each_session() -> None:
    df = frame(VWAP_ROWS * 2)
    df.index = pd.DatetimeIndex(list(df.index[:3]) + [t + timedelta(days=1) for t in df.index[:3]])
    v = vwap(df)
    assert v.iloc[3] == pytest.approx(100.0)  # day 2 starts fresh
    assert v.iloc[5] == pytest.approx(101.0)


def test_ema_hand_computed() -> None:
    # span 3 -> alpha 0.5: 1, 1.5, 2.25, 3.125
    assert ema(pd.Series([1.0, 2.0, 3.0, 4.0]), 3).tolist() == [1.0, 1.5, 2.25, 3.125]


def test_relative_volume() -> None:
    assert relative_volume(150_000, 75_000) == 2.0
    assert math.isnan(relative_volume(10, 0))
    rv = relative_volume_series(pd.Series([10.0, 10.0, 10.0, 30.0]), 3)
    assert math.isnan(rv.iloc[2]) and rv.iloc[3] == 3.0


def test_candles_to_frame() -> None:
    df = candles_to_frame([bar(0, "100", "101", "99", "100.5", 500)])
    assert df.iloc[0].to_dict() == {
        "open": 100.0,
        "high": 101.0,
        "low": 99.0,
        "close": 100.5,
        "volume": 500.0,
    }
    assert candles_to_frame([]).empty
