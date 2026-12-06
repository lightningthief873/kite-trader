"""Historical candles for backtests: download via the broker, cache as Parquet.

Layout under ``backtest.history_dir`` (default data/history/):
    instruments.csv                    universe instruments used for the download
    day/<SYMBOL>.parquet               daily candles
    minute/<SYMBOL>/<YYYY-MM>.parquet  1-minute candles, one file per calendar month

Resumable: a month file written AFTER the month ended is final and never re-downloaded
(``month_file_complete``); the current month, and a month cached while it was still
running, are refetched. One month of minute data is a single request (Kite allows
60 days per minute request). Requests go through the broker's historical rate limiter
(3/s), so 100 symbols x ~5 months ~= 3 minutes the first time, seconds afterwards.
"""

from __future__ import annotations

import bisect
import csv
import logging
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd

from kite_trader.broker.base import Broker, BrokerError
from kite_trader.models import Candle, Instrument
from kite_trader.utils.clock import IST, is_trading_day, now_ist, to_ist

log = logging.getLogger(__name__)

_COLS = ["ts", "open", "high", "low", "close", "volume"]

# Kite's max span per historical request, by interval. Not in the docs; measured on
# 2026-12-05: 61 days of minute data fails with "interval exceeds max limit: 60 days",
# 2001 days of daily data with "... 2000 days". Minute history went back >= 2 years.
MAX_DAYS_PER_REQUEST = {"minute": 60, "day": 2000}


def trading_days_back(end: date, n: int, holidays: Iterable[date]) -> list[date]:
    """The ``n`` trading days ending at (and including) ``end``, oldest first."""
    hol = set(holidays)
    out: list[date] = []
    d = end
    while len(out) < n:
        if is_trading_day(d, hol):
            out.append(d)
        d -= timedelta(days=1)
    return out[::-1]


def trading_days_between(start: date, end: date, holidays: Iterable[date]) -> list[date]:
    hol = set(holidays)
    return [
        start + timedelta(days=i)
        for i in range((end - start).days + 1)
        if is_trading_day(start + timedelta(days=i), hol)
    ]


def date_chunks(start: date, end: date, max_days: int) -> list[tuple[date, date]]:
    """``start..end`` split into consecutive inclusive spans of at most ``max_days`` days."""
    if max_days < 1:
        raise ValueError("max_days must be >= 1")
    out = []
    cur = start
    while cur <= end:
        stop = min(end, cur + timedelta(days=max_days - 1))
        out.append((cur, stop))
        cur = stop + timedelta(days=1)
    return out


def months(start: date, end: date) -> list[tuple[date, date]]:
    """Calendar months overlapping ``start..end`` as (first day, last day)."""
    out = []
    cur = start.replace(day=1)
    while cur <= end:
        nxt = (cur.replace(day=28) + timedelta(days=4)).replace(day=1)
        out.append((cur, nxt - timedelta(days=1)))
        cur = nxt
    return out


def month_file_complete(path: Path, month_end: date) -> bool:
    """A cached month is complete only if it was written after the month ended. A file
    written mid-month (refreshing the current month) is partial and must be refetched
    once the month is over, even though the month itself is then in the past."""
    if not path.exists():
        return False
    written = datetime.fromtimestamp(path.stat().st_mtime, tz=IST).date()
    return written > month_end


def candles_to_df(candles: Sequence[Candle]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ts": [c.ts for c in candles],
            # Prices as strings keep exact Decimals through Parquet.
            "open": [str(c.open) for c in candles],
            "high": [str(c.high) for c in candles],
            "low": [str(c.low) for c in candles],
            "close": [str(c.close) for c in candles],
            "volume": [int(c.volume) for c in candles],
        },
        columns=_COLS,
    )


def df_to_candles(df: pd.DataFrame) -> list[Candle]:
    cols: list[list[Any]] = [df[c].tolist() for c in _COLS]
    out: list[Candle] = []
    for ts, o, h, low, c, v in zip(*cols, strict=True):
        stamp: datetime = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts
        out.append(
            Candle(
                to_ist(stamp),
                Decimal(str(o)),
                Decimal(str(h)),
                Decimal(str(low)),
                Decimal(str(c)),
                int(v),
            )
        )
    return out


class HistoryStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def minute_path(self, symbol: str, month_start: date) -> Path:
        return self.root / "minute" / symbol / f"{month_start:%Y-%m}.parquet"

    def day_path(self, symbol: str) -> Path:
        return self.root / "day" / f"{symbol}.parquet"

    @property
    def instruments_path(self) -> Path:
        return self.root / "instruments.csv"

    @staticmethod
    def write(path: Path, candles: Sequence[Candle]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        candles_to_df(candles).to_parquet(tmp, index=False)
        tmp.replace(path)

    @staticmethod
    def read(path: Path) -> list[Candle]:
        return df_to_candles(pd.read_parquet(path)) if path.exists() else []

    def save_instruments(self, instruments: Iterable[Instrument]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with self.instruments_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["instrument_token", "tradingsymbol", "exchange", "tick_size", "lot_size"])
            for i in instruments:
                w.writerow(
                    [i.instrument_token, i.tradingsymbol, i.exchange, i.tick_size, i.lot_size]
                )

    def load_instruments(self) -> dict[str, Instrument]:
        if not self.instruments_path.exists():
            raise FileNotFoundError(
                f"{self.instruments_path} missing - run the download once (needs API access)"
            )
        with self.instruments_path.open(newline="", encoding="utf-8") as fh:
            return {
                r["tradingsymbol"]: Instrument(
                    instrument_token=int(r["instrument_token"]),
                    tradingsymbol=r["tradingsymbol"],
                    exchange=r["exchange"],
                    tick_size=Decimal(r["tick_size"]),
                    lot_size=int(r["lot_size"]),
                )
                for r in csv.DictReader(fh)
            }

    def load_minute(self, symbol: str, start: date, end: date) -> list[Candle]:
        out: list[Candle] = []
        for m_start, _ in months(start, end):
            out.extend(
                c
                for c in self.read(self.minute_path(symbol, m_start))
                if start <= c.ts.date() <= end
            )
        return sorted(out, key=lambda c: c.ts)

    def load_day(self, symbol: str) -> list[Candle]:
        return self.read(self.day_path(symbol))

    def available_days(self, symbol: str, start: date, end: date) -> set[date]:
        return {c.ts.date() for c in self.load_minute(symbol, start, end)}


@dataclass
class DownloadSummary:
    requests: int = 0
    skipped_files: int = 0
    failures: list[str] = field(default_factory=list)


class HistoryDownloader:
    def __init__(
        self,
        broker: Broker,
        store: HistoryStore,
        *,
        clock: Callable[[], datetime] = now_ist,
        daily_lookback_days: int = 120,
    ) -> None:
        self.broker = broker
        self.store = store
        self._clock = clock
        self._daily_lookback = daily_lookback_days

    def download(
        self,
        instruments: Sequence[Instrument],
        start: date,
        end: date,
        *,
        progress: Callable[[str], None] | None = None,
        save_instruments: bool = True,
    ) -> DownloadSummary:
        """``save_instruments=False`` keeps instruments.csv as is: for extra series such as
        the NIFTY 50 index that are not part of the tradable universe."""
        today = self._clock().date()
        last = min(end, today - timedelta(days=1))  # never today's partial session
        summary = DownloadSummary()
        if save_instruments:
            self.store.save_instruments(instruments)
        for n, inst in enumerate(instruments, 1):
            if progress:
                progress(f"[{n}/{len(instruments)}] {inst.tradingsymbol}")
            try:
                self._symbol(inst, start, last, today, summary)
            except BrokerError as exc:
                log.error(
                    "download failed", extra={"symbol": inst.tradingsymbol, "error": str(exc)}
                )
                summary.failures.append(f"{inst.tradingsymbol}: {exc}")
        return summary

    def _symbol(
        self, inst: Instrument, start: date, last: date, today: date, summary: DownloadSummary
    ) -> None:
        for m_start, m_end in months(start, last):
            assert (m_end - m_start).days + 1 <= MAX_DAYS_PER_REQUEST["minute"]
            path = self.store.minute_path(inst.tradingsymbol, m_start)
            if m_end < today and month_file_complete(path, m_end):
                summary.skipped_files += 1
                continue
            frm = datetime.combine(m_start, time(9, 0), tzinfo=IST)
            to = datetime.combine(min(m_end, last), time(15, 30), tzinfo=IST)
            candles = self.broker.get_historical(inst.instrument_token, frm, to, "minute")
            summary.requests += 1
            self.store.write(path, candles)

        day_path = self.store.day_path(inst.tradingsymbol)
        existing = self.store.read(day_path)
        first_day = start - timedelta(days=self._daily_lookback)
        # Slack for weekends/holidays at the start. A symbol listed after first_day is
        # refetched on every run (one request): harmless, and it picks up the full history.
        covers_start = bool(existing) and existing[0].ts.date() <= first_day + timedelta(days=10)
        if existing and covers_start and existing[-1].ts.date() >= last:
            summary.skipped_files += 1
            return
        daily: list[Candle] = []
        for c_start, c_end in date_chunks(first_day, last, MAX_DAYS_PER_REQUEST["day"]):
            frm = datetime.combine(c_start, time(0), tzinfo=IST)
            to = datetime.combine(c_end, time(23, 59), tzinfo=IST)
            daily.extend(self.broker.get_historical(inst.instrument_token, frm, to, "day"))
            summary.requests += 1
        self.store.write(day_path, sorted({c.ts: c for c in daily}.values(), key=lambda c: c.ts))


class DayIndex:
    """Fast per-day slicing of a sorted candle list."""

    def __init__(self, candles: Sequence[Candle]) -> None:
        self.candles = list(candles)
        self._dates = [c.ts.date() for c in self.candles]

    def before(self, day: date, since: date | None = None) -> list[Candle]:
        hi = bisect.bisect_left(self._dates, day)
        lo = bisect.bisect_left(self._dates, since) if since else 0
        return self.candles[lo:hi]

    def on(self, day: date) -> list[Candle]:
        lo = bisect.bisect_left(self._dates, day)
        hi = bisect.bisect_right(self._dates, day)
        return self.candles[lo:hi]
