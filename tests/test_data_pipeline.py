"""Instrument cache, daily stats and universe construction (fake broker, no network)."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from decimal import Decimal as D
from pathlib import Path

import pytest

from kite_trader.config import Settings, UniverseSettings, resolve_path
from kite_trader.data.daily_stats import DailyStats, DailyStatsService, compute_daily_stats
from kite_trader.data.instruments import InstrumentStore
from kite_trader.data.universe import build_universe, load_constituents, select_instruments
from kite_trader.models import Candle, Instrument
from kite_trader.utils.clock import IST
from tests.conftest import ist
from tests.market import DAY, stats
from tests.test_paper_broker import FakeData


def daily_candles(n: int, *, close: str = "100", volume: int = 1_000_000) -> list[Candle]:
    """n days before DAY with high = close+5, low = close-5 -> TR 10 every day."""
    c = D(close)
    return [
        Candle(
            datetime.combine(DAY - timedelta(days=n - i), time(0), tzinfo=IST),
            c,
            c + 5,
            c - 5,
            c,
            volume,
        )
        for i in range(n)
    ]


def opening_15m(n: int, volume: int) -> list[Candle]:
    out = []
    for i in range(n):
        d = DAY - timedelta(days=n - i)
        out.append(
            Candle(
                datetime.combine(d, time(9, 15), tzinfo=IST), D(100), D(101), D(99), D(100), volume
            )
        )
        out.append(
            Candle(datetime.combine(d, time(9, 30), tzinfo=IST), D(100), D(101), D(99), D(100), 999)
        )  # not the opening candle
    return out


def test_compute_daily_stats_hand_values() -> None:
    daily = daily_candles(25)
    # A candle dated today must be ignored (no look-ahead).
    daily.append(Candle(ist(2026, 12, 4, 0, 0), D(200), D(300), D(100), D(250), 9))
    s = compute_daily_stats(
        "INFY", 1, daily, opening_15m(22, 60_000), DAY, lookback=20, atr_period=14
    )
    assert s is not None
    assert s.prev_close == D("100") and s.prev_high == D("105") and s.prev_low == D("95")
    assert s.atr == D("10.0000")  # constant TR of 10
    assert s.atr_pct == D("10")
    assert s.avg_volume == 1_000_000
    assert s.avg_traded_value == D("100000000.00")  # 100 * 1,000,000 = Rs 10 crore
    assert s.avg_first15_volume == 60_000
    assert s.days == 25


def test_insufficient_history_returns_none() -> None:
    assert compute_daily_stats("NEW", 1, daily_candles(10), [], DAY) is None


class HistoryBroker(FakeData):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.instrument_calls = 0
        self.history_calls: list[tuple[int, str]] = []

    def get_instruments(self, exchange: str = "NSE") -> list[Instrument]:
        self.instrument_calls += 1
        return [
            Instrument(408065, "INFY", tick_size=D("0.05"), name="Infosys"),
            Instrument(2885, "RELIANCE"),
        ]

    def get_historical(
        self, instrument_token: int, from_dt: datetime, to_dt: datetime, interval: str
    ) -> list[Candle]:
        self.history_calls.append((instrument_token, interval))
        assert to_dt.date() < DAY  # never asks for today's data
        return daily_candles(30) if interval == "day" else opening_15m(20, 50_000)


def test_instrument_store_caches_per_day(settings: Settings, tmp_path: Path) -> None:
    broker = HistoryBroker(settings)
    store = InstrumentStore(broker, tmp_path, clock=lambda: ist(2026, 12, 4, 8, 45))
    first = store.by_symbol()
    assert first["INFY"].name == "Infosys" and first["INFY"].tick_size == D("0.05")
    again = InstrumentStore(broker, tmp_path, clock=lambda: ist(2026, 12, 4, 9, 0)).load()
    assert broker.instrument_calls == 1 and len(again) == 2
    InstrumentStore(broker, tmp_path, clock=lambda: ist(2026, 12, 5, 8, 45)).load()
    assert broker.instrument_calls == 2  # new day -> fresh download


def test_daily_stats_service_caches(settings: Settings, tmp_path: Path) -> None:
    broker = HistoryBroker(settings)
    svc = DailyStatsService(broker, tmp_path, clock=lambda: ist(2026, 12, 4, 8, 50))
    insts = [Instrument(408065, "INFY")]
    out = svc.load_or_build(insts)
    assert out[408065].avg_first15_volume == 50_000
    assert broker.history_calls == [(408065, "day"), (408065, "5minute")]
    svc2 = DailyStatsService(broker, tmp_path, clock=lambda: ist(2026, 12, 4, 9, 5))
    assert svc2.load_or_build(insts) == out
    assert len(broker.history_calls) == 2  # served from cache


def test_load_constituents_official_format(tmp_path: Path) -> None:
    p = tmp_path / "ind_nifty100list.csv"
    p.write_text(
        "﻿Company Name,Industry,Symbol,Series,ISIN Code\n"
        "Infosys Ltd.,IT,INFY,EQ,INE009A01021\n"
        "Some Co,X,SOMEBE,BE,INE000000000\n"
        "Infosys Ltd.,IT,infy,EQ,INE009A01021\n",
        encoding="utf-8",
    )
    assert load_constituents(p) == ["INFY"]


def test_repo_constituents_file_loads(settings: Settings) -> None:
    syms = load_constituents(resolve_path(settings.universe.constituents_csv))
    assert len(syms) == 100 and len(set(syms)) == 100 and "M&M" in syms


def test_universe_filters() -> None:
    insts = {s: Instrument(i, s) for i, s in enumerate(["AAA", "BBB", "CCC", "DDD", "EEE"], 1)}
    selected, rejected = select_instruments(
        ["AAA", "BBB", "CCC", "DDD", "ZZZ", "EEE"], insts, exclude=["eee"]
    )
    assert rejected["ZZZ"].startswith("not in instrument dump")
    assert rejected["EEE"].startswith("excluded")
    st = {
        1: stats(1, "AAA", "500", "10", avg_value="600000000"),  # Rs 60 cr: keep
        2: stats(2, "BBB", "40", "1", avg_value="600000000"),  # price < 50
        3: stats(3, "CCC", "6000", "100", avg_value="600000000"),  # price > 5000
        4: stats(4, "DDD", "500", "10", avg_value="400000000"),  # Rs 40 cr: illiquid
    }
    uni = build_universe(selected, st, UniverseSettings(), rejected)
    assert [m.symbol for m in uni.members] == ["AAA"]
    assert "outside band" in uni.rejected["BBB"] and "outside band" in uni.rejected["CCC"]
    assert "below minimum" in uni.rejected["DDD"]
    assert set(uni.stats) == {1}


def test_universe_rejects_missing_stats() -> None:
    uni = build_universe([Instrument(7, "NEW")], {}, UniverseSettings())
    assert "no daily stats" in uni.rejected["NEW"]


@pytest.mark.parametrize("bad", [{"min_price": 100, "max_price": 50}])
def test_universe_settings_validation(bad: dict[str, int]) -> None:
    with pytest.raises(ValueError, match="min_price"):
        UniverseSettings.model_validate(bad)


def test_daily_stats_json_round_trip() -> None:
    s = stats(1, "AAA", "500.05", "12.3456")
    assert DailyStats.from_json(s.to_json()) == s
    assert isinstance(s.as_of, date)


def test_five_minute_bars_give_atr_and_first15_volume() -> None:
    bars = []
    for d in range(3):
        day = DAY - timedelta(days=3 - d)
        for i in range(6):  # 09:15 .. 09:40, high-low 2 -> TR 2
            ts = datetime.combine(day, time(9, 15), tzinfo=IST) + timedelta(minutes=5 * i)
            bars.append(Candle(ts, D(100), D(101), D(99), D(100), 1_000 * (i + 1)))
    s = compute_daily_stats("A", 1, daily_candles(25), bars, DAY, atr_period=14)
    assert s is not None
    assert s.atr_5m == D("2.0000")
    assert s.avg_first15_volume == 6_000  # 09:15 + 09:20 + 09:25 = 1k + 2k + 3k
