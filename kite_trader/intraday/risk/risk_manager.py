"""Pre-trade checks, the daily target lock, and kill-switch triggers.

Entry gate (``can_enter``): not halted, target not locked, inside the entry window,
below max_positions, symbol not already active, symbol not used today by another
strategy, strategy below its symbols-per-day limit, and the trade's risk fits in what is
left of the daily loss budget.

Kill switch (``check_kill``) on any of: net P&L (after charges, incl. unrealised) <=
-daily_max_loss; hard stop at square_off (10:30); ticker disconnected longer than
``ws_disconnect_kill_s`` with open positions; ``max_consecutive_rejections`` in a row.
The engine executes the kill: cancel everything, exit everything, no more entries.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

from kite_trader.config import Settings
from kite_trader.intraday.execution.position_tracker import PnL
from kite_trader.intraday.execution.trade import Trade
from kite_trader.models import TradePlan
from kite_trader.utils.clock import SessionPhase, session_phase, to_ist

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RiskDecision:
    ok: bool
    reason: str = ""


class RiskManager:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.halted = False
        self.halt_reason = ""
        self.target_locked = False
        self.consecutive_rejections = 0

    # ---- events --------------------------------------------------------------
    def record_rejection(self, message: str) -> None:
        self.consecutive_rejections += 1
        log.warning(
            "order rejection", extra={"count": self.consecutive_rejections, "detail": message}
        )

    def record_accept(self) -> None:
        self.consecutive_rejections = 0

    def halt(self, reason: str) -> None:
        if not self.halted:
            self.halted = True
            self.halt_reason = reason
            if reason.startswith("hard stop"):  # the routine daily square-off
                log.warning("scheduled square-off: exiting everything", extra={"reason": reason})
            else:
                log.critical("KILL SWITCH", extra={"reason": reason})

    # ---- entry gate ------------------------------------------------------------
    def _symbol_limit(self, strategy: str) -> int:
        cfg = self.settings.strategies.get(strategy)
        return cfg.max_symbols_per_day if cfg else self.settings.max_symbols_per_strategy

    def can_enter(  # noqa: PLR0911 - one return per rule reads clearest
        self, plan: TradePlan, trades: Iterable[Trade], pnl: PnL, now: datetime
    ) -> RiskDecision:
        s = self.settings
        if self.halted:
            return RiskDecision(False, f"halted: {self.halt_reason}")
        if self.target_locked:
            return RiskDecision(False, "daily net target reached")
        if session_phase(to_ist(now), s.session, s.market_holidays) is not SessionPhase.ENTRY:
            return RiskDecision(False, "outside the entry window")
        all_trades = list(trades)
        active = [t for t in all_trades if t.is_active]
        if len(active) >= s.max_positions:
            return RiskDecision(False, f"max_positions ({s.max_positions}) reached")
        if any(t.symbol == plan.symbol for t in active):
            return RiskDecision(False, f"{plan.symbol} already has an active trade")
        used = [t for t in all_trades if t.entry_filled > 0 or t.is_active]
        if any(t.symbol == plan.symbol and t.strategy != plan.strategy for t in used):
            return RiskDecision(False, f"{plan.symbol} already traded by another strategy")
        mine = {t.symbol for t in used if t.strategy == plan.strategy}
        limit = self._symbol_limit(plan.strategy)
        if plan.symbol not in mine and len(mine) >= limit:
            return RiskDecision(False, f"{plan.strategy} reached {limit} symbols today")
        if pnl.net - plan.risk_rupees < -s.daily_max_loss:
            return RiskDecision(False, "trade risk exceeds the remaining daily loss budget")
        return RiskDecision(True)

    # ---- continuous checks -----------------------------------------------------
    def update_target_lock(self, pnl: PnL) -> bool:
        """True exactly once: when net P&L first reaches daily_net_target."""
        if not self.target_locked and pnl.net >= self.settings.daily_net_target:
            self.target_locked = True
            log.info("daily net target reached: no new entries, trailing", extra={"net": pnl.net})
            return True
        return False

    def check_kill(
        self, pnl: PnL, now: datetime, ws_down_s: float, has_open_positions: bool
    ) -> str | None:
        if self.halted:
            return None
        s = self.settings
        if pnl.net <= -s.daily_max_loss:
            return f"daily max loss breached (net {pnl.net:.2f})"
        if to_ist(now).time() >= s.session.square_off:
            return f"hard stop {s.session.square_off:%H:%M}"
        if has_open_positions and ws_down_s >= s.risk.ws_disconnect_kill_s:
            return f"ticker disconnected {ws_down_s:.0f}s with open positions"
        if self.consecutive_rejections >= s.risk.max_consecutive_rejections:
            return f"{self.consecutive_rejections} consecutive order rejections"
        return None
