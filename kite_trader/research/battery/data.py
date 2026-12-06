"""The ONLY way battery and tournament code reads market data.

Wraps the existing caches (weekly track's daily Parquet store, the intraday 1-minute
HistoryStore) and passes every request through the ``HoldoutGuard``. Ranges default to
the in-sample period; asking for a holdout date raises ``HoldoutLockedError`` unless the
guard was unlocked by the final evaluation script.

Prices, volumes and anything derived from them (returns, indicators, eligibility, split
flags) are guarded. The only unguarded accessors are ``daily_dates`` and
``minute_day_counts``: METADATA (which dates exist, minutes per date) for the data QA
report's coverage tables. They never return a price or a volume.

Data cleaning (pre-results amendment 2): every daily read keeps only the stock's LAST
contiguous segment (``universe.last_segment``: everything before its most recent gap of
>= ``data.universe.trim_gap_days`` missing calendar-index days is dropped), so eligibility
counts history from the trimmed start. Excluded symbols are removed when the universe is
resolved (``universe.resolve_universe``).
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from kite_trader.backtest.data_loader import HistoryStore
from kite_trader.models import Candle
from kite_trader.research.battery import fastio
from kite_trader.research.battery.config import BatterySettings
from kite_trader.research.battery.holdout import DataKind, HoldoutGuard
from kite_trader.research.battery.universe import (
    StockEligibility,
    UniverseMatrix,
    assemble,
    last_segment,
    stock_eligibility,
)
from kite_trader.utils.clock import to_ist
from kite_trader.weekly.data import Bars, DailyPanel, DailyStore, index_gaps


def slice_bars(b: Bars, start: date, end: date) -> Bars:
    keep = np.array([start <= d <= end for d in b.dates], dtype=bool)
    return Bars(*(a[keep] for a in b))


def latest_minute_overall(store: HistoryStore, symbols: Iterable[str]) -> date | None:
    """Latest minute date across symbols (sets the intraday holdout start)."""
    found = [d for s in symbols if (d := latest_minute_date(store, s))]
    return max(found) if found else None


def latest_minute_date(store: HistoryStore, symbol: str) -> date | None:
    """Latest date in a symbol's minute cache (file names are YYYY-MM)."""
    folder = store.root / "minute" / symbol
    files = sorted(folder.glob("*.parquet"))
    if not files:
        return None
    candles = store.read(files[-1])
    return max(to_ist(c.ts).date() for c in candles) if candles else None


class BatteryData:
    def __init__(
        self,
        guard: HoldoutGuard,
        *,
        daily_store: DailyStore,
        minute_store: HistoryStore | None = None,
    ) -> None:
        self.guard = guard
        self.daily_store = daily_store
        self.minute_store = minute_store
        self._calendar: list[date] | None = None

    def calendar(self) -> list[date]:
        """Trading dates of the calendar index (metadata: dates only)."""
        if self._calendar is None:
            self._calendar = fastio.read_dates(
                self.daily_store.path(self.guard.cfg.data.calendar_index)
            )
        return self._calendar

    @property
    def trim_gap(self) -> int:
        return self.guard.cfg.data.universe.trim_gap_days

    # ------------------------------------------------------------------ daily (guarded)

    def daily_range(self, start: date | None, end: date | None) -> tuple[date, date]:
        """``start..end`` defaulted to the in-sample period and checked by the guard."""
        start = start or self.guard.cfg.periods.daily.in_sample_start
        end = end or self.guard.in_sample_end(DataKind.DAILY)
        self.guard.check(DataKind.DAILY, start, end)
        return start, end

    def daily_bars(
        self,
        symbols: Iterable[str],
        start: date | None = None,
        end: date | None = None,
        *,
        workers: int = 1,
    ) -> dict[str, Bars]:
        """Float bars per symbol cut to ``start..end`` (default in-sample); symbols with
        no data in the range are left out. Raises ``HoldoutLockedError`` for the holdout."""
        start, end = self.daily_range(start, end)
        syms = list(dict.fromkeys(symbols))
        cal = self.calendar() if self.trim_gap else []
        jobs = [(self.daily_store.path(s), start, end, cal, self.trim_gap) for s in syms]
        bars = fastio.parallel_map(_read_bars_job, jobs, workers)
        return {s: b for s, b in zip(syms, bars, strict=True) if len(b.dates)}

    def daily_panel(
        self,
        symbols: Iterable[str],
        index_symbol: str,
        start: date | None = None,
        end: date | None = None,
        *,
        workers: int = 1,
    ) -> DailyPanel:
        """Daily candles for ``symbols`` + an index, cut to ``start..end`` (default: the
        in-sample period). Raises ``HoldoutLockedError`` if ``end`` is in the holdout."""
        start, end = self.daily_range(start, end)
        stocks = self.daily_bars(symbols, start, end, workers=workers)
        index = fastio.read_daily_bars(self.daily_store.path(index_symbol), start, end)  # no gaps
        return DailyPanel(stocks, index, self.daily_store.tick_sizes())

    def universe(
        self,
        symbols: Iterable[str],
        start: date | None = None,
        end: date | None = None,
        *,
        workers: int = 0,
    ) -> UniverseMatrix:
        """Point-in-time eligibility on the calendar index's trading dates (guarded)."""
        start, end = self.daily_range(start, end)
        d = self.guard.cfg.data
        index = fastio.read_daily_bars(self.daily_store.path(d.calendar_index), start, end)
        if not len(index.dates):
            raise FileNotFoundError(
                f"no {d.calendar_index} candles for {start}..{end}: download the indices first"
            )
        gaps = index_gaps(index)
        cal = self.calendar() if self.trim_gap else []
        jobs = [
            _EligJob(s, self.daily_store.path(s), start, end, gaps, self.guard.cfg, cal)
            for s in dict.fromkeys(symbols)
        ]
        stocks = [e for e in fastio.parallel_map(_eligibility_job, jobs, workers) if e]
        return assemble(list(index.dates), stocks, d.universe.top_liquid_n)

    # ------------------------------------------------------------------ intraday (guarded)

    def intraday_range(self, start: date, end: date | None) -> tuple[date, date]:
        end = end or self.guard.in_sample_end(DataKind.INTRADAY)
        self.guard.check(DataKind.INTRADAY, start, end)
        return start, end

    def minute(self, symbol: str, start: date, end: date | None = None) -> list[Candle]:
        """1-minute candles ``start..end`` (default: the intraday in-sample end)."""
        if self.minute_store is None:
            raise FileNotFoundError("no minute store configured")
        start, end = self.intraday_range(start, end)
        return self.minute_store.load_minute(symbol, start, end)

    def minute_frame(self, symbol: str, start: date, end: date | None = None) -> pl.DataFrame:
        """1-minute bars as a float polars frame (fast path)."""
        if self.minute_store is None:
            raise FileNotFoundError("no minute store configured")
        start, end = self.intraday_range(start, end)
        return fastio.read_minute_frame(self.minute_store.root, symbol, start, end)

    def intraday_bars(
        self, symbol: str, start: date, end: date | None = None, *, minutes: int = 5
    ) -> pl.DataFrame:
        """``minutes``-minute bars (default 5, the intraday battery's timeframe)."""
        return fastio.resample(self.minute_frame(symbol, start, end), minutes)

    # ------------------------------------------------------------------ metadata (unguarded)

    def daily_dates(self, symbol: str) -> list[date]:
        """Dates present in a symbol's daily cache. Metadata only: no prices."""
        return fastio.read_dates(self.daily_store.path(symbol))

    def daily_dates_many(
        self, symbols: Iterable[str], *, workers: int = 1
    ) -> dict[str, list[date]]:
        syms = list(dict.fromkeys(symbols))
        paths = [self.daily_store.path(s) for s in syms]
        return dict(zip(syms, fastio.parallel_map(fastio.read_dates, paths, workers), strict=True))

    def minute_day_counts(
        self, symbols: Iterable[str], *, workers: int = 1
    ) -> dict[str, dict[date, int]]:
        """Minutes per date in each symbol's 1-minute cache. Metadata only: no prices."""
        syms = list(dict.fromkeys(symbols))
        if self.minute_store is None:
            return {s: {} for s in syms}
        jobs = [(self.minute_store.root, s) for s in syms]
        counts = fastio.parallel_map(_minute_counts_job, jobs, workers)
        return dict(zip(syms, counts, strict=True))


def _minute_counts_job(job: tuple[Path, str]) -> dict[date, int]:
    return fastio.minute_day_counts(*job)


def _read_bars_job(job: tuple[Path, date, date, list[date], int]) -> Bars:
    path, start, end, cal, gap = job
    return last_segment(fastio.read_daily_bars(path, start, end), cal, gap)


@dataclass(frozen=True)
class _EligJob:
    symbol: str
    path: Path
    start: date
    end: date
    index_gap: dict[date, float]
    cfg: BatterySettings
    calendar: list[date]


def _eligibility_job(job: _EligJob) -> StockEligibility | None:
    bars = last_segment(
        fastio.read_daily_bars(job.path, job.start, job.end),
        job.calendar,
        job.cfg.data.universe.trim_gap_days,
    )
    if not len(bars.dates):
        return None
    return stock_eligibility(
        job.symbol, bars, job.index_gap, job.cfg.data.universe, job.cfg.slippage
    )


def build_data(cfg: BatterySettings, guard: HoldoutGuard) -> BatteryData:
    """``BatteryData`` over the caches named in ``battery.yaml``."""
    from kite_trader.config import resolve_path  # noqa: PLC0415

    return BatteryData(
        guard,
        daily_store=DailyStore(resolve_path(cfg.data.daily_dir)),
        minute_store=HistoryStore(resolve_path(cfg.data.history_dir)),
    )


def add_holdout_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--unlock-holdout",
        action="store_true",
        help="read holdout data (only the final evaluation script is allowed; audit-logged)",
    )


def guard_from_args(
    args: argparse.Namespace,
    cfg: BatterySettings,
    script: str | Path,
    *,
    intraday_latest: date | None = None,
    reason: str = "",
) -> HoldoutGuard:
    """Build the guard for a CLI run; ``--unlock-holdout`` unlocks (or raises)."""
    guard = HoldoutGuard(cfg, intraday_latest=intraday_latest)
    if getattr(args, "unlock_holdout", False):
        guard.unlock(script, reason or "--unlock-holdout")
    return guard
