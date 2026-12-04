"""Synthetic market fixtures: candles, ticks, daily stats and live states."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime, timedelta
from decimal import Decimal as D

from kite_trader.data.candle_builder import LiveState, SymbolState
from kite_trader.data.daily_stats import DailyStats
from kite_trader.models import Candle, Tick
from tests.conftest import ist

DAY = date(2026, 12, 4)  # a Friday
OPEN = ist(2026, 12, 4, 9, 15)
SCAN_AT = ist(2026, 12, 4, 9, 30, 2)


def minute(i: int) -> datetime:
    return OPEN + timedelta(minutes=i)


def bar(i: int, o: str, h: str, low: str, c: str, v: int = 10_000) -> Candle:
    return Candle(minute(i), D(o), D(h), D(low), D(c), v)


def path_candles(
    open_: str, closes: Sequence[str], *, wick: str = "0.10", volume: int = 10_000
) -> list[Candle]:
    """1-min candles from 09:15: each opens at the previous close and closes at the next
    value in ``closes``; high/low extend ``wick`` beyond the body."""
    out: list[Candle] = []
    prev = D(open_)
    w = D(wick)
    for i, c in enumerate(closes):
        close = D(c)
        out.append(
            Candle(minute(i), prev, max(prev, close) + w, min(prev, close) - w, close, volume)
        )
        prev = close
    return out


def stats(
    token: int,
    symbol: str,
    prev_close: str,
    atr: str,
    *,
    avg_first15: int = 75_000,
    avg_value: str = "1000000000",
) -> DailyStats:
    pc = D(prev_close)
    return DailyStats(
        symbol=symbol,
        instrument_token=token,
        as_of=DAY,
        prev_close=pc,
        prev_high=pc + 1,
        prev_low=pc - 1,
        atr=D(atr),
        avg_volume=1_000_000,
        avg_traded_value=D(avg_value),
        avg_first15_volume=avg_first15,
        days=40,
    )


def state(
    token: int,
    symbol: str,
    candles: Sequence[Candle],
    *,
    bid: str | None = None,
    ask: str | None = None,
    day_open: str | None = None,
) -> SymbolState:
    """Zero-width spread at the last close unless bid/ask are given."""
    last = candles[-1].close
    tick = Tick(
        instrument_token=token,
        last_price=last,
        ts=SCAN_AT,
        best_bid=D(bid) if bid else last,
        best_ask=D(ask) if ask else last,
        day_open=D(day_open) if day_open else candles[0].open,
    )
    return SymbolState(token, symbol, D("0.05"), tuple(candles), tick)


def live(*states: SymbolState, as_of: datetime = SCAN_AT) -> LiveState:
    return LiveState(as_of=as_of, symbols={s.instrument_token: s for s in states})
