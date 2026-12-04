"""Aggregate live ticks into 1-minute candles (and 5-minute candles derived from them).

Ticks arrive on the KiteTicker thread; scanners read snapshots on the main thread, so
all state is guarded by a lock and snapshots are immutable copies.

Volume: Kite ticks carry the *cumulative* day volume. A candle's volume is the increase
in cumulative volume during that minute. The baseline is 0, so the first 09:15 candle
includes pre-open auction volume (Kite's historical 09:15 candle does too).
"""

from __future__ import annotations

import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from decimal import Decimal

from kite_trader.models import Candle, Instrument, Tick
from kite_trader.utils.clock import to_ist
from kite_trader.utils.ticks import DEFAULT_TICK


def bucket_start(ts: datetime, minutes: int) -> datetime:
    """Start of the ``minutes``-wide bucket containing ``ts`` (anchored at midnight IST;
    09:15 is a multiple of 5 so 5-minute buckets align with the open)."""
    t = to_ist(ts)
    since_midnight = t.hour * 60 + t.minute
    start = since_midnight - since_midnight % minutes
    return t.replace(hour=start // 60, minute=start % 60, second=0, microsecond=0)


def aggregate(
    candles: Sequence[Candle], minutes: int, *, complete_before: datetime | None = None
) -> list[Candle]:
    """Roll 1-minute candles up into ``minutes`` candles.

    With ``complete_before``, only buckets whose end is <= that time are returned.
    """
    out: list[Candle] = []
    group: list[Candle] = []
    current: datetime | None = None

    def flush() -> None:
        if not group or current is None:
            return
        if complete_before is not None and current + timedelta(minutes=minutes) > complete_before:
            return
        out.append(
            Candle(
                ts=current,
                open=group[0].open,
                high=max(c.high for c in group),
                low=min(c.low for c in group),
                close=group[-1].close,
                volume=sum(c.volume for c in group),
            )
        )

    for c in candles:
        b = bucket_start(c.ts, minutes)
        if b != current:
            flush()
            group, current = [], b
        group.append(c)
    flush()
    return out


@dataclass(slots=True)
class _Bar:
    start: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: int = 0

    def to_candle(self) -> Candle:
        return Candle(self.start, self.open, self.high, self.low, self.close, self.volume)


@dataclass(slots=True)
class _SymbolBuf:
    current: _Bar | None = None
    done: list[Candle] = field(default_factory=list)
    last_tick: Tick | None = None
    last_cum_volume: int | None = None
    ticks: int = 0


@dataclass(frozen=True, slots=True)
class SymbolState:
    """Immutable per-symbol view handed to scanners."""

    instrument_token: int
    symbol: str
    tick_size: Decimal
    candles_1m: tuple[Candle, ...]
    last_tick: Tick | None

    @property
    def last_price(self) -> Decimal | None:
        if self.last_tick is not None:
            return self.last_tick.last_price
        return self.candles_1m[-1].close if self.candles_1m else None

    @property
    def day_open(self) -> Decimal | None:
        """Exchange's official open if the ticker sent it, else the first candle's open."""
        if self.last_tick is not None and self.last_tick.day_open:
            return self.last_tick.day_open
        return self.candles_1m[0].open if self.candles_1m else None

    @property
    def spread_pct(self) -> Decimal | None:
        return self.last_tick.spread_pct if self.last_tick else None

    def candles_between(self, start: time, end: time) -> list[Candle]:
        """Completed 1-minute candles with ``start <= candle start < end``."""
        return [c for c in self.candles_1m if start <= to_ist(c.ts).time() < end]

    def candles(self, minutes: int, as_of: datetime | None = None) -> list[Candle]:
        if minutes == 1:
            return list(self.candles_1m)
        return aggregate(self.candles_1m, minutes, complete_before=as_of)


@dataclass(frozen=True, slots=True)
class LiveState:
    as_of: datetime
    symbols: Mapping[int, SymbolState]


class CandleBuilder:
    def __init__(
        self, instruments: Iterable[Instrument], session_start: time = time(9, 15)
    ) -> None:
        self._instruments = {i.instrument_token: i for i in instruments}
        self._session_start = session_start
        self._lock = threading.Lock()
        self._bufs: dict[int, _SymbolBuf] = {t: _SymbolBuf() for t in self._instruments}

    @property
    def tokens(self) -> list[int]:
        return list(self._instruments)

    def tick_count(self) -> int:
        with self._lock:
            return sum(b.ticks for b in self._bufs.values())

    def on_tick(self, tick: Tick) -> None:
        buf = self._bufs.get(tick.instrument_token)
        if buf is None:
            return
        ts = to_ist(tick.ts)
        with self._lock:
            buf.ticks += 1
            buf.last_tick = tick
            if ts.time() < self._session_start:
                return  # pre-open: keep depth/prices; volume baseline stays 0
            delta = 0
            if tick.volume is not None:
                prev = buf.last_cum_volume or 0
                delta = max(tick.volume - prev, 0)
                buf.last_cum_volume = max(tick.volume, prev)
            start = bucket_start(ts, 1)
            bar = buf.current
            if bar is None or start > bar.start:
                if bar is not None:
                    buf.done.append(bar.to_candle())
                price = tick.last_price
                buf.current = _Bar(start, price, price, price, price, delta)
                return
            bar.volume += delta
            if start < bar.start:
                return  # late, out-of-order tick: count its volume, ignore its price
            bar.high = max(bar.high, tick.last_price)
            bar.low = min(bar.low, tick.last_price)
            bar.close = tick.last_price

    def close_until(self, now: datetime) -> None:
        """Finalise building bars whose minute has ended by ``now`` (quiet symbols send
        no tick at the boundary, so call this before scanning)."""
        cutoff = to_ist(now)
        with self._lock:
            for buf in self._bufs.values():
                bar = buf.current
                if bar is not None and bar.start + timedelta(minutes=1) <= cutoff:
                    buf.done.append(bar.to_candle())
                    buf.current = None

    def seed(self, instrument_token: int, candles: Sequence[Candle]) -> None:
        """Backfill completed 1-minute candles (late start only; see run_scanner --backfill)."""
        with self._lock:
            buf = self._bufs[instrument_token]
            existing = {c.ts for c in buf.done}
            merged = [c for c in candles if c.ts not in existing] + buf.done
            buf.done = sorted(merged, key=lambda c: c.ts)
            # Cumulative day volume already accounted for, so the next live tick only
            # adds volume traded after the seeded minutes (not the whole day so far).
            seeded = sum(c.volume for c in buf.done)
            buf.last_cum_volume = max(buf.last_cum_volume or 0, seeded)

    def candles(self, instrument_token: int) -> list[Candle]:
        with self._lock:
            return list(self._bufs[instrument_token].done)

    def symbol_state(self, instrument_token: int) -> SymbolState:
        inst = self._instruments[instrument_token]
        with self._lock:
            buf = self._bufs[instrument_token]
            return SymbolState(
                instrument_token=instrument_token,
                symbol=inst.tradingsymbol,
                tick_size=inst.tick_size or DEFAULT_TICK,
                candles_1m=tuple(buf.done),
                last_tick=buf.last_tick,
            )

    def snapshot(self, as_of: datetime) -> LiveState:
        with self._lock:
            symbols = {
                token: SymbolState(
                    instrument_token=token,
                    symbol=inst.tradingsymbol,
                    tick_size=inst.tick_size or DEFAULT_TICK,
                    candles_1m=tuple(self._bufs[token].done),
                    last_tick=self._bufs[token].last_tick,
                )
                for token, inst in self._instruments.items()
            }
        return LiveState(as_of=to_ist(as_of), symbols=symbols)
