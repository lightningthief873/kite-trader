"""Battery data download: NIFTY 500 daily + 1-minute candles and benchmark indices.

* Daily: ``weekly.data.DailyDownloader`` (2000-day chunks, resumable per symbol, re-based
  histories refetched whole) into the shared daily directory. Symbols already current
  are skipped, so the weekly track's NIFTY 200 cache is reused.
* 1-minute: one request per (symbol, calendar month), always within Kite's 60-day limit
  per minute request (``MAX_DAYS_PER_REQUEST``), stored as
  ``minute/<SYMBOL>/<YYYY-MM>.parquet``. A month file written after the month ended is
  complete and skipped (``month_file_complete``); the current month, and a month cached
  while still running, are refetched.
* Requests go through ``KiteBroker``'s historical limiter (3 req/s).

``plan_*`` count the requests and estimate size and time BEFORE anything is fetched.
"""

from __future__ import annotations

import logging
import re
import time as _time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, time, timedelta
from pathlib import Path

from kite_trader.backtest.data_loader import (
    MAX_DAYS_PER_REQUEST,
    HistoryStore,
    date_chunks,
    month_file_complete,
    months,
)
from kite_trader.broker.base import Broker, BrokerError
from kite_trader.models import Instrument
from kite_trader.research.battery.config import IndexSpec
from kite_trader.research.battery.holdout import months_before
from kite_trader.utils.clock import IST, now_ist
from kite_trader.weekly.data import OVERLAP_DAYS, DailyStore

log = logging.getLogger(__name__)

REQUESTS_PER_SEC = 3.0  # the broker's historical limiter
# Fallback size estimates (measured on the existing caches, Dec 2026) used when there is
# no cached file to average over.
DEFAULT_MINUTE_FILE_BYTES = 150_000  # one symbol-month of 1-minute candles
DEFAULT_DAILY_FILE_BYTES = 120_000  # one symbol, 2010..2026 daily candles


# --------------------------------------------------------------------------- indices


def normalise(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", s.upper())


@dataclass
class IndexResolution:
    found: list[Instrument] = field(default_factory=list)  # tradingsymbol = spec key
    kite_symbols: dict[str, str] = field(default_factory=dict)  # spec key -> Kite symbol
    missing: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def resolve_indices(specs: Sequence[IndexSpec], dump: Iterable[Instrument]) -> IndexResolution:
    """Find each benchmark index in the INDICES dump: by configured token if present,
    else by the first pattern matching the normalised tradingsymbol or name."""
    rows = list(dump)
    by_token = {i.instrument_token: i for i in rows}
    out = IndexResolution()
    for spec in specs:
        hit: Instrument | None = None
        pats = [re.compile(p) for p in spec.patterns]
        matches = [
            i
            for i in rows
            if any(
                p.search(normalise(i.tradingsymbol)) or p.search(normalise(i.name)) for p in pats
            )
        ]
        if spec.instrument_token is not None and spec.instrument_token in by_token:
            hit = by_token[spec.instrument_token]
            if matches and all(m.instrument_token != hit.instrument_token for m in matches):
                out.notes.append(
                    f"{spec.key}: configured token {spec.instrument_token} is "
                    f"{hit.tradingsymbol!r} but patterns match "
                    f"{[m.tradingsymbol for m in matches]}; using the configured token"
                )
        elif matches:
            hit = matches[0]
            if spec.instrument_token is not None:
                out.notes.append(
                    f"{spec.key}: configured token {spec.instrument_token} not in the dump; "
                    f"using {hit.tradingsymbol!r} ({hit.instrument_token})"
                )
            if len(matches) > 1:
                out.notes.append(
                    f"{spec.key}: several matches {[m.tradingsymbol for m in matches]}; "
                    f"using {hit.tradingsymbol!r} (pin instrument_token to choose)"
                )
        if hit is None:
            out.missing.append(spec.key)
        else:
            out.found.append(replace(hit, tradingsymbol=spec.key))
            out.kite_symbols[spec.key] = hit.tradingsymbol
    return out


# --------------------------------------------------------------------------- plans


@dataclass(frozen=True)
class MinuteRequest:
    symbol: str
    token: int
    month_start: date
    start: date  # first day requested (month start, clipped to the range)
    end: date  # last day requested (month end, clipped to yesterday)


@dataclass
class Plan:
    requests: int = 0
    symbols_total: int = 0
    symbols_cached: int = 0  # nothing to fetch
    files_total: int = 0  # minute: symbol-months in the range
    est_bytes: int = 0

    def eta_seconds(self, rate: float = REQUESTS_PER_SEC) -> float:
        return self.requests / rate

    def describe(self, what: str) -> str:
        mins = self.eta_seconds() / 60
        cached = (
            f"{self.files_total - self.requests} of {self.files_total} symbol-months cached"
            if self.files_total
            else f"{self.symbols_cached} already current"
        )
        return (
            f"{what}: {self.symbols_total} symbols, {cached}; "
            f"{self.requests} requests, ~{self.est_bytes / 1e6:,.0f} MB to download, "
            f"ETA >= {mins:,.1f} min at {REQUESTS_PER_SEC:g} req/s"
        )


def minute_start(today: date, months_back: int) -> date:
    """First day of the month ``months_back`` months before ``today``."""
    return months_before(today, months_back).replace(day=1)


def minute_requests(
    store: HistoryStore, instruments: Sequence[Instrument], start: date, today: date
) -> list[MinuteRequest]:
    """Every (symbol, month) still to fetch, one request each (always <= 60 days)."""
    last = today - timedelta(days=1)  # never today's partial session
    out: list[MinuteRequest] = []
    for inst in instruments:
        for m_start, m_end in months(start, last):
            path = store.minute_path(inst.tradingsymbol, m_start)
            if m_end < today and month_file_complete(path, m_end):
                continue
            req = MinuteRequest(
                inst.tradingsymbol,
                inst.instrument_token,
                m_start,
                max(m_start, start),
                min(m_end, last),
            )
            assert (req.end - req.start).days + 1 <= MAX_DAYS_PER_REQUEST["minute"]
            out.append(req)
    return out


def _avg_size(files: Iterable[Path], default: int) -> int:
    sizes = [f.stat().st_size for f in files]
    return int(sum(sizes) / len(sizes)) if sizes else default


def plan_minute(
    store: HistoryStore,
    instruments: Sequence[Instrument],
    requests: Sequence[MinuteRequest],
    n_months: int = 0,
) -> Plan:
    """``n_months``: months in the range (for the cached-files count)."""
    sample = list((store.root / "minute").glob("*/*.parquet"))[:500]
    per_file = _avg_size(sample, DEFAULT_MINUTE_FILE_BYTES)
    need = {r.symbol for r in requests}
    return Plan(
        requests=len(requests),
        symbols_total=len(instruments),
        symbols_cached=len(instruments) - len(need),
        files_total=len(instruments) * n_months,
        est_bytes=per_file * len(requests),
    )


def plan_daily(
    store: DailyStore, instruments: Sequence[Instrument], history_start: date, today: date
) -> Plan:
    """Requests ``DailyDownloader`` will make (a re-based history adds a full refetch)."""
    last = today - timedelta(days=1)
    full = len(date_chunks(history_start, last, MAX_DAYS_PER_REQUEST["day"]))
    per_file = _avg_size(store.root.glob("*.parquet"), DEFAULT_DAILY_FILE_BYTES)
    plan = Plan(symbols_total=len(instruments))
    for inst in instruments:
        path = store.path(inst.tradingsymbol)
        if not path.exists():
            plan.requests += full
            plan.est_bytes += per_file
            continue
        newest = _last_date(path)
        if newest is not None and newest >= last:
            plan.symbols_cached += 1
            continue
        since = (newest or history_start) - timedelta(days=OVERLAP_DAYS)
        plan.requests += len(date_chunks(since, last, MAX_DAYS_PER_REQUEST["day"]))
    return plan


def _last_date(path: Path) -> date | None:
    from kite_trader.research.battery.fastio import read_dates  # noqa: PLC0415

    ds = read_dates(path)
    return ds[-1] if ds else None


# --------------------------------------------------------------------------- minute download


@dataclass
class MinuteSummary:
    requests: int = 0
    candles: int = 0
    failures: list[str] = field(default_factory=list)


class MinuteDownloader:
    def __init__(
        self, broker: Broker, store: HistoryStore, *, clock: Callable[[], datetime] = now_ist
    ) -> None:
        self.broker = broker
        self.store = store
        self._clock = clock

    def run(
        self,
        requests: Sequence[MinuteRequest],
        progress: Callable[[str], None] | None = None,
    ) -> MinuteSummary:
        """Fetch each request and write its month file atomically. A symbol that fails is
        skipped for the rest of the run (and retried next run)."""
        summary = MinuteSummary()
        failed: set[str] = set()
        t0 = _time.monotonic()
        for n, req in enumerate(requests, 1):
            if req.symbol in failed:
                continue
            frm = datetime.combine(req.start, time(9, 0), tzinfo=IST)
            to = datetime.combine(req.end, time(15, 30), tzinfo=IST)
            try:
                candles = self.broker.get_historical(req.token, frm, to, "minute")
            except BrokerError as exc:
                log.error("minute download failed", extra={"symbol": req.symbol})
                summary.failures.append(f"{req.symbol} {req.month_start:%Y-%m}: {exc}")
                failed.add(req.symbol)
                continue
            summary.requests += 1
            summary.candles += len(candles)
            self.store.write(self.store.minute_path(req.symbol, req.month_start), candles)
            if progress:
                rate = n / max(_time.monotonic() - t0, 1e-9)
                left = (len(requests) - n) / rate / 60
                progress(
                    f"[{n}/{len(requests)}] {req.symbol} {req.month_start:%Y-%m} "
                    f"({rate:.1f} req/s, ~{left:.0f} min left)"
                )
        return summary
