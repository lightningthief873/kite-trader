"""Daily history for the weekly track, plus the 1-minute cache for intraday ordering.

Layout: ``data.daily_dir`` (default data/history/daily/)
    <SYMBOL>.parquet     daily candles (same Parquet format as backtest.data_loader)
    instruments.csv      tokens + tick sizes of what was downloaded

Download (``DailyDownloader``): current NIFTY 200 constituents + the NIFTY 50 index, from
``data.history_start`` (2010) in chunks of ``MAX_DAYS_PER_REQUEST["day"]`` (2000 days,
measured on 2026-12-05: 2001 days fails with "interval exceeds max limit: 2000 days";
not stated in the Kite docs). Kite simply returns nothing before a listing. Resumable per
symbol: a symbol whose file is current is skipped; otherwise only the tail is fetched,
with a 10-day overlap. If the overlap no longer matches the cached closes, the history
was re-based (Kite back-adjusts after splits/bonuses), so that symbol is refetched whole.

Corporate actions. Kite's docs do not say whether history is adjusted, and no Zerodha
staff statement was found. Empirically (cached daily data, 100 large caps, Aug 2024 -
Dec 2026, 56,657 symbol-days): no split- or bonus-sized overnight gap appears, while
demergers do (SIEMENS 2025-04-07 -34.7%, VEDL 2026-04-30 -28.5%). So splits/bonuses look
adjusted and demergers do not. A forum user also reports dividend adjustment whose
method changed over time. ``overnight_gap_flags`` flags overnight moves that differ from
NIFTY's by more than ``data.max_overnight_gap_pct``; the backtester excludes that
stock-week. Note the demergers above are below the default 35% threshold.

1-minute data (``MinuteSource``) reuses the intraday cache (data/history/minute/, ~2 years,
NIFTY 100 only) to order a stop and target hit on the same day. A minute day whose range
does not match the daily bar (e.g. cached before a later adjustment) is ignored.

Survivorship bias: the universe is TODAY's NIFTY 200 applied to the whole history. Stocks
that were in the index and later dropped out, merged or were delisted are missing (and
those are disproportionately the losers), while today's members are included even for
years before they were large enough to be in the index. Recent listings only have data
from their listing date. Backtest results are therefore optimistic.
"""

from __future__ import annotations

import csv
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from kite_trader.backtest.data_loader import MAX_DAYS_PER_REQUEST, HistoryStore, date_chunks
from kite_trader.broker.base import Broker, BrokerError
from kite_trader.models import Candle, Instrument
from kite_trader.utils.clock import IST, now_ist, to_ist
from kite_trader.utils.ticks import DEFAULT_TICK

log = logging.getLogger(__name__)

FloatArr = npt.NDArray[np.float64]
OVERLAP_DAYS = 10
INDEX_KEY = "__NIFTY__"  # DailyPanel key for the benchmark index
REBASE_TOLERANCE = Decimal("0.005")  # overlap closes differing by > 0.5% = re-based history


# --------------------------------------------------------------------------- store


class DailyStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def path(self, symbol: str) -> Path:
        return self.root / f"{symbol}.parquet"

    def read(self, symbol: str) -> list[Candle]:
        return HistoryStore.read(self.path(symbol))

    def write(self, symbol: str, candles: Sequence[Candle]) -> None:
        HistoryStore.write(self.path(symbol), candles)

    @property
    def instruments_path(self) -> Path:
        return self.root / "instruments.csv"

    def save_instruments(self, instruments: Iterable[Instrument]) -> None:
        """Merge into instruments.csv (rows for other symbols are kept: the weekly and
        battery tracks share this directory with different universes)."""
        self.root.mkdir(parents=True, exist_ok=True)
        rows: dict[str, list[str]] = {}
        if self.instruments_path.exists():
            with self.instruments_path.open(newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    rows[r["tradingsymbol"]] = [
                        r["instrument_token"],
                        r["tradingsymbol"],
                        r["exchange"],
                        r["tick_size"],
                    ]
        for i in instruments:
            rows[i.tradingsymbol] = [
                str(i.instrument_token),
                i.tradingsymbol,
                i.exchange,
                str(i.tick_size),
            ]
        tmp = self.instruments_path.with_suffix(".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["instrument_token", "tradingsymbol", "exchange", "tick_size"])
            for sym in sorted(rows):
                w.writerow(rows[sym])
        tmp.replace(self.instruments_path)

    def tick_sizes(self) -> dict[str, Decimal]:
        if not self.instruments_path.exists():
            return {}
        with self.instruments_path.open(newline="", encoding="utf-8") as fh:
            return {r["tradingsymbol"]: Decimal(r["tick_size"]) for r in csv.DictReader(fh)}


# --------------------------------------------------------------------------- download


@dataclass
class DailyDownloadSummary:
    requests: int = 0
    skipped: int = 0
    refetched: list[str] = field(default_factory=list)  # history re-based: fetched whole
    failures: list[str] = field(default_factory=list)


class DailyDownloader:
    def __init__(
        self,
        broker: Broker,
        store: DailyStore,
        *,
        history_start: date = date(2010, 1, 1),
        clock: Callable[[], datetime] = now_ist,
    ) -> None:
        self.broker = broker
        self.store = store
        self.history_start = history_start
        self._clock = clock

    def download(
        self, instruments: Sequence[Instrument], progress: Callable[[str], None] | None = None
    ) -> DailyDownloadSummary:
        last = self._clock().date() - timedelta(days=1)  # never today's partial candle
        summary = DailyDownloadSummary()
        self.store.save_instruments(instruments)
        for n, inst in enumerate(instruments, 1):
            if progress:
                progress(f"[{n}/{len(instruments)}] {inst.tradingsymbol}")
            try:
                self._symbol(inst, last, summary)
            except BrokerError as exc:
                log.error("daily download failed", extra={"symbol": inst.tradingsymbol})
                summary.failures.append(f"{inst.tradingsymbol}: {exc}")
        return summary

    def _fetch(
        self, token: int, start: date, end: date, summary: DailyDownloadSummary
    ) -> list[Candle]:
        out: list[Candle] = []
        for c_start, c_end in date_chunks(start, end, MAX_DAYS_PER_REQUEST["day"]):
            frm = datetime.combine(c_start, time(0), tzinfo=IST)
            to = datetime.combine(c_end, time(23, 59), tzinfo=IST)
            out.extend(self.broker.get_historical(token, frm, to, "day"))
            summary.requests += 1
        return out

    def _symbol(self, inst: Instrument, last: date, summary: DailyDownloadSummary) -> None:
        sym = inst.tradingsymbol
        existing = self.store.read(sym)
        if existing and existing[-1].ts.date() >= last:
            summary.skipped += 1
            return
        if not existing:
            candles = self._fetch(inst.instrument_token, self.history_start, last, summary)
        else:
            since = existing[-1].ts.date() - timedelta(days=OVERLAP_DAYS)
            tail = self._fetch(inst.instrument_token, since, last, summary)
            if rebased(existing, tail):
                summary.refetched.append(sym)
                candles = self._fetch(inst.instrument_token, self.history_start, last, summary)
            else:
                candles = [*existing, *tail]
        merged = {to_ist(c.ts).date(): c for c in candles}  # later fetch wins on overlap
        self.store.write(sym, [merged[d] for d in sorted(merged)])


def rebased(existing: Sequence[Candle], tail: Sequence[Candle]) -> bool:
    """True if any overlapping day's close differs by more than 0.5% (history re-based)."""
    old = {to_ist(c.ts).date(): c.close for c in existing[-(OVERLAP_DAYS + 5) :]}
    for c in tail:
        prev = old.get(to_ist(c.ts).date())
        if prev is not None and prev > 0 and abs(c.close - prev) / prev > REBASE_TOLERANCE:
            return True
    return False


# --------------------------------------------------------------------------- panel


class Bars(NamedTuple):
    """Float arrays of one symbol's daily candles (analytics; fills convert to Decimal)."""

    dates: npt.NDArray[np.object_]
    open: FloatArr
    high: FloatArr
    low: FloatArr
    close: FloatArr
    volume: FloatArr


def bars_from_candles(candles: Sequence[Candle]) -> Bars:
    by_day = {to_ist(c.ts).date(): c for c in candles}
    days = sorted(by_day)
    cs = [by_day[d] for d in days]
    return Bars(
        np.array(days, dtype=object),
        np.array([float(c.open) for c in cs]),
        np.array([float(c.high) for c in cs]),
        np.array([float(c.low) for c in cs]),
        np.array([float(c.close) for c in cs]),
        np.array([float(c.volume) for c in cs]),
    )


@dataclass
class DailyPanel:
    stocks: dict[str, Bars]
    index: Bars  # NIFTY 50
    ticks: dict[str, Decimal] = field(default_factory=dict)
    _pos: dict[str, dict[date, int]] = field(default_factory=dict, repr=False)
    _ords: dict[str, npt.NDArray[np.int64]] = field(default_factory=dict, repr=False)
    _features: dict[tuple[str, str], FloatArr] = field(default_factory=dict, repr=False)
    _symbols: list[str] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self._pos = {s: {d: i for i, d in enumerate(b.dates)} for s, b in self.stocks.items()}
        self._symbols = sorted(self.stocks)
        self._ords = {s: _ordinals(b) for s, b in self.stocks.items()}
        self._ords[INDEX_KEY] = _ordinals(self.index)
        self._pos[INDEX_KEY] = {d: i for i, d in enumerate(self.index.dates)}

    @property
    def symbols(self) -> list[str]:
        return self._symbols  # sorted; never includes INDEX_KEY

    def row(self, symbol: str, day: date) -> int | None:
        """Index of ``symbol``'s candle on ``day`` (None if it did not trade that day);
        ``INDEX_KEY`` = NIFTY 50."""
        return self._pos.get(symbol, {}).get(day)

    def tick(self, symbol: str) -> Decimal:
        return self.ticks.get(symbol, DEFAULT_TICK)

    def count_through(self, symbol: str, day: date) -> int:
        """Number of ``symbol``'s candles dated on or before ``day`` (``INDEX_KEY`` = NIFTY)."""
        return int(np.searchsorted(self._ords[symbol], day.toordinal(), side="right"))

    def bars(self, symbol: str) -> Bars:
        return self.index if symbol == INDEX_KEY else self.stocks[symbol]

    def feature(self, symbol: str, key: str, fn: Callable[[Bars], FloatArr]) -> FloatArr:
        """``fn(bars)`` over the symbol's FULL history, cached under ``key``. Only causal
        (trailing-window) functions may be used: callers read it at the decision row."""
        k = (symbol, key)
        if k not in self._features:
            self._features[k] = fn(self.bars(symbol))
        return self._features[k]

    @property
    def feature_count(self) -> int:
        return len(self._features)

    def clear_features(self) -> None:
        self._features.clear()


def _ordinals(b: Bars) -> npt.NDArray[np.int64]:
    return np.array([d.toordinal() for d in b.dates], dtype=np.int64)


def load_panel(store: DailyStore, symbols: Iterable[str], index_symbol: str) -> DailyPanel:
    stocks: dict[str, Bars] = {}
    for sym in symbols:
        candles = store.read(sym)
        if candles:
            stocks[sym] = bars_from_candles(candles)
        else:
            log.warning("no daily data", extra={"symbol": sym})
    index_candles = store.read(index_symbol)
    if not index_candles:
        raise FileNotFoundError(f"no daily candles for {index_symbol} in {store.root}")
    return DailyPanel(stocks, bars_from_candles(index_candles), store.tick_sizes())


# --------------------------------------------------------------------------- data quality


@dataclass(frozen=True, slots=True)
class GapFlag:
    symbol: str
    day: date
    gap_pct: float  # stock open vs previous close
    index_gap_pct: float  # NIFTY open vs previous close (0 if unknown)


def index_gaps(index: Bars) -> dict[date, float]:
    """Index overnight move (open vs previous close, %) by date."""
    return {
        d: (o / pc - 1) * 100
        for d, o, pc in zip(index.dates[1:], index.open[1:], index.close[:-1], strict=True)
        if pc > 0
    }


def symbol_gap_flags(
    symbol: str, b: Bars, idx_gap: Mapping[date, float], threshold_pct: float
) -> list[GapFlag]:
    """One stock's overnight moves differing from the index's by more than ``threshold_pct``
    (the split / unadjusted-corporate-action detector)."""
    if len(b.dates) < 2:
        return []
    with np.errstate(divide="ignore", invalid="ignore"):
        gaps = (b.open[1:] / b.close[:-1] - 1) * 100
    out: list[GapFlag] = []
    for d, g in zip(b.dates[1:], gaps, strict=True):
        ig = idx_gap.get(d, 0.0)
        if np.isfinite(g) and abs(g - ig) > threshold_pct:
            out.append(GapFlag(symbol, d, round(float(g), 2), round(float(ig), 2)))
    return out


def overnight_gap_flags(panel: DailyPanel, threshold_pct: float) -> list[GapFlag]:
    """Overnight moves whose difference from NIFTY's exceeds ``threshold_pct``."""
    idx_gap = index_gaps(panel.index)
    flags = [
        f
        for sym, b in panel.stocks.items()
        for f in symbol_gap_flags(sym, b, idx_gap, threshold_pct)
    ]
    return sorted(flags, key=lambda f: (f.day, f.symbol))


# --------------------------------------------------------------------------- 1-minute


class MinuteSource:
    """Reads the intraday 1-minute cache lazily, one (symbol, month) file at a time."""

    def __init__(
        self, store: HistoryStore, *, max_range_mismatch: Decimal = Decimal("0.01")
    ) -> None:
        self.store = store
        self.max_range_mismatch = max_range_mismatch
        self._months: dict[tuple[str, date], dict[date, list[Candle]]] = {}

    def day(self, symbol: str, day: date) -> list[Candle]:
        key = (symbol, day.replace(day=1))
        if key not in self._months:
            by_day: dict[date, list[Candle]] = {}
            for c in self.store.read(self.store.minute_path(symbol, key[1])):
                by_day.setdefault(to_ist(c.ts).date(), []).append(c)
            self._months[key] = by_day
        return self._months[key].get(day, [])

    def first_touch(
        self, symbol: str, day: date, *, stop: Decimal, target: Decimal, high: Decimal, low: Decimal
    ) -> str | None:
        """'stop' or 'target', whichever 1-min candle touched first on ``day``; None if
        there is no usable minute data. A minute candle touching both counts as 'stop'.
        ``high``/``low`` are the daily bar's: minute data that does not reproduce them
        (within 1%) is not trusted (e.g. cached before a later re-basing)."""
        candles = self.day(symbol, day)
        if not candles:
            return None
        m_hi = max(c.high for c in candles)
        m_lo = min(c.low for c in candles)
        tol = self.max_range_mismatch
        if abs(m_hi - high) > high * tol or abs(m_lo - low) > low * tol:
            return None
        for c in sorted(candles, key=lambda c: c.ts):
            if c.low <= stop:
                return "stop"
            if c.high >= target:
                return "target"
        return None


def trading_dates(panel: DailyPanel) -> list[date]:
    """The master calendar: every date NIFTY 50 has a daily candle."""
    return list(panel.index.dates)


def index_by_date(bars: Bars) -> Mapping[date, int]:
    return {d: i for i, d in enumerate(bars.dates)}
