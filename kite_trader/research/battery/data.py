"""The ONLY way battery and tournament code reads market data.

Wraps the existing caches (weekly track's daily Parquet store, the intraday 1-minute
HistoryStore) and passes every request through the ``HoldoutGuard``. Ranges default to
the in-sample period; asking for a holdout date raises ``HoldoutLockedError`` unless the
guard was unlocked by the final evaluation script.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from datetime import date
from pathlib import Path

import numpy as np

from kite_trader.backtest.data_loader import HistoryStore
from kite_trader.models import Candle
from kite_trader.research.battery.config import BatterySettings
from kite_trader.research.battery.holdout import DataKind, HoldoutGuard
from kite_trader.utils.clock import to_ist
from kite_trader.weekly.data import Bars, DailyPanel, DailyStore, load_panel


def slice_bars(b: Bars, start: date, end: date) -> Bars:
    keep = np.array([start <= d <= end for d in b.dates], dtype=bool)
    return Bars(*(a[keep] for a in b))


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

    def daily_panel(
        self,
        symbols: Iterable[str],
        index_symbol: str,
        start: date | None = None,
        end: date | None = None,
    ) -> DailyPanel:
        """Daily candles for ``symbols`` + an index, cut to ``start..end`` (default: the
        in-sample period). Raises ``HoldoutLockedError`` if ``end`` is in the holdout."""
        p = self.guard.cfg.periods.daily
        start = start or p.in_sample_start
        end = end or self.guard.in_sample_end(DataKind.DAILY)
        self.guard.check(DataKind.DAILY, start, end)
        full = load_panel(self.daily_store, symbols, index_symbol)
        stocks = {s: slice_bars(b, start, end) for s, b in full.stocks.items()}
        return DailyPanel(
            {s: b for s, b in stocks.items() if len(b.dates)},
            slice_bars(full.index, start, end),
            full.ticks,
        )

    def minute(self, symbol: str, start: date, end: date | None = None) -> list[Candle]:
        """1-minute candles ``start..end`` (default: the intraday in-sample end)."""
        if self.minute_store is None:
            raise FileNotFoundError("no minute store configured")
        end = end or self.guard.in_sample_end(DataKind.INTRADAY)
        self.guard.check(DataKind.INTRADAY, start, end)
        return self.minute_store.load_minute(symbol, start, end)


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
