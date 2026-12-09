"""Strategy base: candle-driven signals, then a sized and cost-checked TradePlan.

Lifecycle per day:
  prepare(scan_results)            watchlist = this strategy's scanner shortlist
  on_candle(symbol, candle, ctx)   every completed 1-min candle from scan time -> Signal?
  build_plan(signal)               size (risk/position_sizer) + net-edge check -> TradePlan?
Params come from ``strategies.<name>.params`` and are validated by ``Params``.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict

from kite_trader.config import Settings, StrategyConfig
from kite_trader.data.candle_builder import SymbolState
from kite_trader.data.daily_stats import DailyStats, live_atr_5m
from kite_trader.intraday.risk.position_sizer import PositionSizer
from kite_trader.intraday.scanners.base import ScanResult
from kite_trader.models import Candle, Signal, TradePlan
from kite_trader.utils.clock import to_ist
from kite_trader.utils.ticks import Rounding, round_to_tick

log = logging.getLogger(__name__)


class StrategyParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


@dataclass(frozen=True, slots=True)
class StrategyContext:
    state: SymbolState
    scan: ScanResult
    stats: DailyStats | None
    now: datetime
    atr_period: int = 14

    @property
    def tick(self) -> Decimal:
        return self.state.tick_size

    def previous_candle(self, candle: Candle) -> Candle | None:
        earlier = [c for c in self.state.candles_1m if c.ts < candle.ts]
        return earlier[-1] if earlier else None

    def atr_5m(self) -> Decimal | None:
        """5-min ATR: Wilder continuation from yesterday's ``stats.atr_5m`` through today's
        completed 5-min candles (or their mean true range if no history)."""
        today = self.state.candles(5, as_of=self.now)
        if self.stats is None:
            return live_atr_5m(Decimal(0), None, today, self.atr_period)
        return self.stats.live_atr_5m(today, self.atr_period)


def toward(price: Decimal, entry: Decimal, tick: Decimal) -> Decimal:
    """Round ``price`` to tick in the direction of ``entry`` (tighter stop/nearer target)."""
    return round_to_tick(price, tick, Rounding.UP if price < entry else Rounding.DOWN)


def away(price: Decimal, entry: Decimal, tick: Decimal) -> Decimal:
    """Round ``price`` to tick away from ``entry``."""
    return round_to_tick(price, tick, Rounding.DOWN if price < entry else Rounding.UP)


class Strategy(ABC):
    name: ClassVar[str]
    Params: ClassVar[type[StrategyParams]] = StrategyParams

    def __init__(
        self, settings: Settings, config: StrategyConfig | None, sizer: PositionSizer
    ) -> None:
        cfg = config or settings.strategies.get(self.name) or StrategyConfig()
        self.settings = settings
        self.config = cfg
        self.params: Any = self.Params.model_validate(cfg.params)
        self.sizer = sizer
        self.watch: dict[str, ScanResult] = {}
        self.fired: set[str] = set()  # symbols that already produced a signal today
        self.last_skip: dict[str, str] = {}
        self._details: dict[str, dict[str, Any]] = {}

    def prepare(self, results: Sequence[ScanResult]) -> None:
        self.watch = {r.symbol: r for r in results}
        log.info("watchlist", extra={"strategy": self.name, "symbols": sorted(self.watch)})

    @property
    def symbols(self) -> list[str]:
        return list(self.watch)

    def skip(self, symbol: str, reason: str) -> None:
        self.last_skip[symbol] = reason
        log.info("plan skipped", extra={"strategy": self.name, "symbol": symbol, "why": reason})

    def entry_window_ok(self, candle: Candle) -> bool:
        """Candle starts at/after entry_start and closes by entry_end (10:14 closes 10:15)."""
        sess = self.settings.session
        closes_at = (to_ist(candle.ts) + timedelta(minutes=1)).time()
        return sess.entry_start <= to_ist(candle.ts).time() and closes_at <= sess.entry_end

    @abstractmethod
    def on_candle(self, symbol: str, candle: Candle, ctx: StrategyContext) -> Signal | None: ...

    def execution_details(self, signal: Signal) -> dict[str, Any]:
        """Extra TradePlan fields (entry limit, time stop...). Override per strategy."""
        return self._details.get(signal.tradingsymbol, {})

    def build_plan(self, signal: Signal) -> TradePlan | None:
        sym = signal.tradingsymbol
        size = self.sizer.size(signal.entry, signal.stop)
        if size.quantity < 1:
            self.skip(sym, size.reason)
            return None
        qty = size.quantity
        edge = self.sizer.net_edge(signal.side, signal.entry, signal.target, qty)
        if not edge.ok:
            self.skip(sym, f"net edge too small: gross {edge.gross} vs charges {edge.charges}")
            return None
        return TradePlan(
            signal=signal,
            quantity=qty,
            entry_price=signal.entry,
            stop_price=signal.stop,
            target_price=signal.target,
            risk_rupees=abs(signal.entry - signal.stop) * qty,
            est_charges=edge.charges,
            est_net_at_target=edge.net,
            **self.execution_details(signal),
        )
