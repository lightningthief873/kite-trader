"""What a weekly strategy is: a decision at one day's close, filled at the next day's open.

Every ``EntrySignal`` carries the three exits' rules:

* entry price rule: ``next_open`` (the backtester fills at open x (1 + slippage));
* stop price: ``stop_distance`` rupees below the entry fill;
* target price: ``target_distance`` rupees above the fill and/or an absolute
  ``target_level``; with both, the nearer one; a level closer than
  ``min_target_distance`` above the fill means "skip the trade";
* the time exit is never the strategy's choice: the week's last session (15:15).

The stop and target are rupee distances fixed at the decision (from ATR etc.), turned into
tick-rounded prices once the fill is known (``EntrySignal.levels``); trades.csv records
the exact prices.

Strategies read data only through a ``DecisionView`` truncated at the decision day, which
records the latest date it handed out (the backtester's look-ahead check).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Literal, Protocol

import numpy as np

from kite_trader.utils.ticks import Rounding, round_to_tick
from kite_trader.weekly.calendar import TradingWeek
from kite_trader.weekly.data import INDEX_KEY, Bars, DailyPanel, FloatArr
from kite_trader.weekly.strategies.indicators import sma


def _dec(x: float) -> Decimal:
    return Decimal(repr(float(x)))


@dataclass(frozen=True, slots=True)
class EntrySignal:
    symbol: str
    score: float  # higher = preferred when slots are scarce
    stop_distance: float  # Rs below the entry fill
    target_distance: float | None = None  # Rs above the entry fill
    target_level: float | None = None  # absolute target price
    min_target_distance: float = 0.0  # a target_level nearer than this above the fill: skip
    entry_rule: Literal["next_open"] = "next_open"
    reason: str = ""

    def levels(self, entry: Decimal, tick: Decimal) -> tuple[Decimal, Decimal] | None:
        """(stop, target) for a fill at ``entry``, on tick (stop rounded down, target up);
        None if the rules give no valid long trade (skip it)."""
        if not self.stop_distance > 0 or not np.isfinite(self.stop_distance):
            return None
        stop = round_to_tick(entry - _dec(self.stop_distance), tick, Rounding.DOWN)
        targets: list[Decimal] = []
        if self.target_distance is not None:
            targets.append(entry + _dec(self.target_distance))
        if self.target_level is not None:
            level = _dec(self.target_level)
            if level - entry < max(_dec(self.min_target_distance), tick):
                return None
            targets.append(level)
        if not targets:
            return None
        target = round_to_tick(min(targets), tick, Rounding.UP)
        if not Decimal(0) < stop < entry < target:
            return None
        return stop, target


class DecisionView:
    """Read-only access to daily data through ``as_of`` (inclusive), never beyond."""

    def __init__(self, panel: DailyPanel, as_of: date) -> None:
        self._panel = panel
        self.as_of = as_of
        self.max_seen: date | None = None  # latest bar date handed to the strategy

    @property
    def symbols(self) -> list[str]:
        return self._panel.symbols

    def row(self, symbol: str, *, fresh: bool = False) -> int | None:
        """Index of ``symbol``'s last bar on/before ``as_of`` (``INDEX_KEY`` = NIFTY 50);
        None if none, or with ``fresh`` if it did not trade on ``as_of`` itself."""
        if fresh:  # O(1): a bar dated exactly as_of
            r = self._panel.row(symbol, self.as_of)
            if r is not None and (self.max_seen is None or self.as_of > self.max_seen):
                self.max_seen = self.as_of
            return r
        n = self._panel.count_through(symbol, self.as_of)
        if n == 0:
            return None
        day: date = self._panel.bars(symbol).dates[n - 1]
        if self.max_seen is None or day > self.max_seen:
            self.max_seen = day
        return n - 1

    def feature(self, symbol: str, row: int, key: str, fn: Callable[[Bars], FloatArr]) -> float:
        """Causal indicator ``fn`` of ``symbol`` at ``row`` (a row from ``self.row``)."""
        return float(self._panel.feature(symbol, key, fn)[row])

    def close(self, symbol: str, row: int) -> float:
        return float(self._panel.bars(symbol).close[row])

    def bars(self, symbol: str) -> Bars | None:
        """``symbol``'s bars through ``as_of`` (a copy-free slice); None if none."""
        r = self.row(symbol)
        if r is None:
            return None
        b = self._panel.bars(symbol)
        n = r + 1
        return Bars(b.dates[:n], b.open[:n], b.high[:n], b.low[:n], b.close[:n], b.volume[:n])

    def index_row(self) -> int | None:
        return self.row(INDEX_KEY)


class Strategy(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def entry_on(self) -> Literal["first_day", "any"]:  # Monday-open only, or any entry day
        ...

    def decide(
        self, view: DecisionView, fill_day: date, week: TradingWeek
    ) -> list[EntrySignal]: ...


def market_ok(view: DecisionView, sma_days: int) -> bool:
    """NIFTY 50's close on the decision day above its ``sma_days`` SMA."""
    r = view.row(INDEX_KEY, fresh=True)
    if r is None:
        return False
    close = view.close(INDEX_KEY, r)
    avg = view.feature(INDEX_KEY, r, f"sma{sma_days}", lambda b: sma(b.close, sma_days))
    return bool(np.isfinite(avg) and close > avg)
