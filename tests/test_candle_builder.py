from __future__ import annotations

from datetime import datetime
from decimal import Decimal as D

from kite_trader.data.candle_builder import CandleBuilder, aggregate
from kite_trader.models import Instrument, Tick
from tests.conftest import ist
from tests.market import bar

TOKEN = 408065
INFY = Instrument(TOKEN, "INFY")


def tick(ts: datetime, price: str, cum_vol: int | None, **kw: str) -> Tick:
    extra = {k: D(v) for k, v in kw.items()}
    return Tick(TOKEN, D(price), ts, volume=cum_vol, **extra)


def test_ticks_become_one_minute_candles() -> None:
    b = CandleBuilder([INFY])
    b.on_tick(tick(ist(2026, 12, 4, 9, 8), "99.00", 1_000))  # pre-open auction: no candle
    b.on_tick(tick(ist(2026, 12, 4, 9, 15, 1), "100.00", 1_500))
    b.on_tick(tick(ist(2026, 12, 4, 9, 15, 20), "101.00", 1_800))
    b.on_tick(tick(ist(2026, 12, 4, 9, 15, 40), "99.50", 2_000))
    b.on_tick(tick(ist(2026, 12, 4, 9, 15, 59), "100.50", 2_100))
    b.on_tick(tick(ist(2026, 12, 4, 9, 16, 3), "100.60", 2_400))  # closes the 09:15 bar
    (c,) = b.candles(TOKEN)
    assert c.ts == ist(2026, 12, 4, 9, 15)
    assert (c.open, c.high, c.low, c.close) == (D("100"), D("101"), D("99.5"), D("100.5"))
    # Volume baseline is 0, so the 09:15 candle includes the 1,000 pre-open auction volume.
    assert c.volume == 2_100


def test_close_until_finalises_quiet_symbols() -> None:
    b = CandleBuilder([INFY])
    b.on_tick(tick(ist(2026, 12, 4, 9, 29, 10), "100", 500))
    assert b.candles(TOKEN) == []
    b.close_until(ist(2026, 12, 4, 9, 29, 59))
    assert b.candles(TOKEN) == []  # minute not over yet
    b.close_until(ist(2026, 12, 4, 9, 30))
    assert len(b.candles(TOKEN)) == 1


def test_out_of_order_tick_counts_volume_not_price() -> None:
    b = CandleBuilder([INFY])
    b.on_tick(tick(ist(2026, 12, 4, 9, 16, 1), "100", 1_000))
    b.on_tick(tick(ist(2026, 12, 4, 9, 15, 59), "150", 1_200))  # late
    b.close_until(ist(2026, 12, 4, 9, 17))
    (c,) = b.candles(TOKEN)
    assert c.high == D("100") and c.volume == 1_200


def test_unknown_tokens_ignored_and_snapshot() -> None:
    b = CandleBuilder([INFY])
    b.on_tick(Tick(999, D("1"), ist(2026, 12, 4, 9, 20)))
    b.on_tick(
        tick(
            ist(2026, 12, 4, 9, 20, 5),
            "100",
            10,
            best_bid="99.95",
            best_ask="100.00",
            day_open="98.00",
        )
    )
    b.close_until(ist(2026, 12, 4, 9, 21))
    snap = b.snapshot(ist(2026, 12, 4, 9, 21)).symbols[TOKEN]
    assert snap.day_open == D("98.00")  # exchange open beats first candle open
    assert snap.spread_pct is not None and snap.spread_pct < D("0.051")
    assert b.tick_count() == 1


def test_aggregate_to_five_minutes() -> None:
    ones = [bar(i, "100", str(101 + i), str(99 - i), "100", 10) for i in range(7)]
    fives = aggregate(ones, 5)
    assert [c.ts.minute for c in fives] == [15, 20]
    first = fives[0]
    assert first.high == D("105") and first.low == D("95") and first.volume == 50
    # Only complete buckets when asked: 09:20 bucket ends 09:25.
    assert len(aggregate(ones, 5, complete_before=ist(2026, 12, 4, 9, 22))) == 1


def test_seed_sets_volume_baseline() -> None:
    b = CandleBuilder([INFY])
    b.seed(
        TOKEN, [bar(0, "100", "101", "99", "100", 5_000), bar(1, "100", "101", "99", "100", 3_000)]
    )
    b.on_tick(tick(ist(2026, 12, 4, 9, 17, 2), "100", 8_400))  # day cum volume so far
    b.close_until(ist(2026, 12, 4, 9, 18))
    candles = b.candles(TOKEN)
    assert len(candles) == 3
    assert candles[-1].volume == 400  # not 8,400
