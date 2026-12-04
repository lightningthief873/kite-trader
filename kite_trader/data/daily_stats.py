"""Pre-market per-symbol statistics, computed once a day from historical candles.

Per symbol: 2 historical calls (daily candles + 15-minute candles), rate-limited to the
historical bucket (3/s): ~70 s for 100 symbols. Results are cached to
``data/cache/daily_stats_YYYY-MM-DD.json`` so reruns are instant. Run before 09:14;
nothing here touches the historical API during the 09:15-09:30 scan window.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np

from kite_trader.broker.base import Broker, BrokerError
from kite_trader.data.indicators import atr, candles_to_frame
from kite_trader.models import Candle, Instrument
from kite_trader.utils.clock import IST, now_ist, to_ist

log = logging.getLogger(__name__)

_FOUR_DP = Decimal("0.0001")


def live_atr_5m(
    seed: Decimal, prev_close: Decimal | None, today_5m: Sequence[Candle], period: int = 14
) -> Decimal | None:
    """See ``DailyStats.live_atr_5m``; ``seed`` <= 0 means no history."""
    trs: list[Decimal] = []
    for c in today_5m:
        if prev_close is None:
            trs.append(c.high - c.low)
        else:
            trs.append(max(c.high - c.low, abs(c.high - prev_close), abs(c.low - prev_close)))
        prev_close = c.close
    if seed > 0:
        n = Decimal(period)
        value = seed
        for tr in trs:
            value = (value * (n - 1) + tr) / n
        return value
    return sum(trs, Decimal(0)) / len(trs) if trs else None


@dataclass(frozen=True, slots=True)
class DailyStats:
    symbol: str
    instrument_token: int
    as_of: date  # the trading day these stats are FOR (computed from days before it)
    prev_close: Decimal
    prev_high: Decimal
    prev_low: Decimal
    atr: Decimal  # daily ATR(period), Wilder
    avg_volume: int  # mean daily volume over lookback days
    avg_traded_value: Decimal  # mean of close * volume over lookback days, Rs
    avg_first15_volume: int  # mean 09:15-09:30 volume over lookback days (0 = unknown)
    days: int  # daily candles available
    atr_5m: Decimal = Decimal(0)  # ATR(period) of previous sessions' 5-min candles (0 = unknown)

    @property
    def atr_pct(self) -> Decimal:
        return self.atr / self.prev_close * 100

    def live_atr_5m(self, today_5m: Sequence[Candle], period: int = 14) -> Decimal | None:
        """5-min ATR now: Wilder continuation from yesterday's ``atr_5m`` through today's
        completed 5-min candles (their mean true range if there is no history).
        None if neither exists: callers must not invent a stop distance."""
        return live_atr_5m(self.atr_5m, self.prev_close, today_5m, period)

    def to_json(self) -> dict[str, object]:
        d = asdict(self)
        return {k: (str(v) if isinstance(v, (Decimal, date)) else v) for k, v in d.items()}

    @classmethod
    def from_json(cls, d: dict[str, object]) -> DailyStats:
        return cls(
            symbol=str(d["symbol"]),
            instrument_token=int(str(d["instrument_token"])),
            as_of=date.fromisoformat(str(d["as_of"])),
            prev_close=Decimal(str(d["prev_close"])),
            prev_high=Decimal(str(d["prev_high"])),
            prev_low=Decimal(str(d["prev_low"])),
            atr=Decimal(str(d["atr"])),
            avg_volume=int(str(d["avg_volume"])),
            avg_traded_value=Decimal(str(d["avg_traded_value"])),
            avg_first15_volume=int(str(d["avg_first15_volume"])),
            days=int(str(d["days"])),
            atr_5m=Decimal(str(d.get("atr_5m", "0"))),
        )


def compute_daily_stats(
    symbol: str,
    instrument_token: int,
    daily: Sequence[Candle],
    intraday: Sequence[Candle],
    as_of: date,
    *,
    lookback: int = 20,
    atr_period: int = 14,
    session_open: time = time(9, 15),
) -> DailyStats | None:
    """Pure computation. Ignores any candle dated ``as_of`` or later. Returns None when
    there is not enough history (new listings).

    ``intraday`` should be 5-minute candles: they give the 5-min ATR and, summed over
    ``session_open`` .. +15 min each day, the first-15-minute volume. (15-minute candles
    also work for the volume; the ATR then describes 15-min bars.)"""
    past = sorted((c for c in daily if to_ist(c.ts).date() < as_of), key=lambda c: c.ts)
    if len(past) < max(lookback, atr_period + 1):
        return None
    prev = past[-1]
    atr_value = float(atr(candles_to_frame(past), atr_period).iloc[-1])
    if np.isnan(atr_value):
        return None
    window = past[-lookback:]
    avg_volume = sum(c.volume for c in window) // len(window)
    avg_value = sum((c.close * c.volume for c in window), Decimal(0)) / len(window)

    bars = sorted((c for c in intraday if to_ist(c.ts).date() < as_of), key=lambda c: c.ts)
    open_end = (datetime.combine(as_of, session_open) + timedelta(minutes=15)).time()
    first15: dict[date, int] = {}
    for c in bars:
        t = to_ist(c.ts)
        if session_open <= t.time() < open_end:
            first15[t.date()] = first15.get(t.date(), 0) + c.volume
    recent = [first15[d] for d in sorted(first15)[-lookback:]]
    avg_first15 = sum(recent) // len(recent) if recent else 0
    atr_5m = Decimal(0)
    if len(bars) > atr_period:
        last = float(atr(candles_to_frame(bars), atr_period).iloc[-1])
        if not np.isnan(last):
            atr_5m = Decimal(str(last)).quantize(_FOUR_DP)

    return DailyStats(
        symbol=symbol,
        instrument_token=instrument_token,
        as_of=as_of,
        prev_close=prev.close,
        prev_high=prev.high,
        prev_low=prev.low,
        atr=Decimal(str(atr_value)).quantize(_FOUR_DP),
        avg_volume=avg_volume,
        avg_traded_value=avg_value.quantize(Decimal("0.01")),
        avg_first15_volume=avg_first15,
        days=len(past),
        atr_5m=atr_5m,
    )


class DailyStatsService:
    """Fetches history, computes ``DailyStats`` and caches them per day."""

    def __init__(
        self,
        broker: Broker,
        cache_dir: Path,
        *,
        lookback: int = 20,
        atr_period: int = 14,
        daily_calendar_days: int = 60,
        intraday_calendar_days: int = 35,
        session_open: time = time(9, 15),
        clock: Callable[[], datetime] = now_ist,
    ) -> None:
        self._broker = broker
        self._dir = cache_dir
        self._lookback = lookback
        self._atr_period = atr_period
        self._daily_days = daily_calendar_days
        self._intraday_days = intraday_calendar_days
        self._session_open = session_open
        self._clock = clock

    def path_for(self, day: date) -> Path:
        return self._dir / f"daily_stats_{day.isoformat()}.json"

    def _load_cache(self, path: Path) -> dict[int, DailyStats]:
        if not path.exists():
            return {}
        rows = json.loads(path.read_text(encoding="utf-8"))
        return {int(r["instrument_token"]): DailyStats.from_json(r) for r in rows}

    def _save_cache(self, path: Path, stats: dict[int, DailyStats]) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps([s.to_json() for s in stats.values()], indent=1), "utf-8")
        tmp.replace(path)

    def load_or_build(self, instruments: Iterable[Instrument]) -> dict[int, DailyStats]:
        today = self._clock().date()
        path = self.path_for(today)
        stats = self._load_cache(path)
        todo = [i for i in instruments if i.instrument_token not in stats]
        if todo:
            log.info("building daily stats", extra={"symbols": len(todo), "cached": len(stats)})
        # The day before at 23:59 so today's partial data is never included.
        end = datetime.combine(today - timedelta(days=1), time(23, 59), tzinfo=IST)
        for n, inst in enumerate(todo, 1):
            try:
                daily = self._broker.get_historical(
                    inst.instrument_token, end - timedelta(days=self._daily_days), end, "day"
                )
                m5 = self._broker.get_historical(
                    inst.instrument_token,
                    end - timedelta(days=self._intraday_days),
                    end,
                    "5minute",
                )
            except BrokerError:
                log.exception("history fetch failed", extra={"symbol": inst.tradingsymbol})
                continue
            s = compute_daily_stats(
                inst.tradingsymbol,
                inst.instrument_token,
                daily,
                m5,
                today,
                lookback=self._lookback,
                atr_period=self._atr_period,
                session_open=self._session_open,
            )
            if s is None:
                log.warning("not enough history", extra={"symbol": inst.tradingsymbol})
                continue
            stats[inst.instrument_token] = s
            if n % 20 == 0:
                self._save_cache(path, stats)  # progress survives an interruption
        if todo:
            self._save_cache(path, stats)
        return stats
