"""Weekly-track hard rules as pure, testable objects (no broker, no I/O).

* ``ExitPlan``: every position carries a stop-loss, a target and the week's time exit from
  the moment it is opened. Long-only, so stop < entry < target.
* ``WeeklyRiskGate``: the weekly target / max-loss / max-positions / entry-window gates.
  Mirrors the intraday ``RiskManager``: the loss limit counts unrealised P&L (net of
  estimated exit charges) and an entry is refused if its stop-out would breach the limit;
  the target counts realised net only, as the rule says.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum

from kite_trader.utils.clock import to_ist
from kite_trader.weekly.calendar import TradingWeek, entry_window_open
from kite_trader.weekly.config import WeeklySettings

_ZERO = Decimal(0)


class WeeklyRuleError(ValueError):
    """A plan or action would break a weekly-track hard rule."""


def _on_tick(price: Decimal, tick: Decimal) -> bool:
    return price % tick == 0


@dataclass(frozen=True, slots=True)
class ExitPlan:
    """The three exits of one long position, fixed when it is opened."""

    symbol: str
    entry: Decimal
    stop: Decimal
    target: Decimal
    time_exit: datetime  # the week's last trading day at session.time_exit
    opened_at: datetime

    @classmethod
    def build(
        cls,
        symbol: str,
        *,
        entry: Decimal,
        stop: Decimal,
        target: Decimal,
        opened_at: datetime,
        week: TradingWeek,
        cfg: WeeklySettings,
        tick: Decimal | None = None,
    ) -> ExitPlan:
        """Validate and fix the exits. Raises ``WeeklyRuleError`` on any violation.
        ``tick`` = the instrument's tick size (default ``cfg.tick_size``; some NSE stocks
        trade in 0.01 ticks)."""
        if not (Decimal(0) < stop < entry < target):
            raise WeeklyRuleError(
                f"{symbol}: long-only needs 0 < stop < entry < target "
                f"(stop {stop}, entry {entry}, target {target})"
            )
        tick = tick or cfg.tick_size
        for name, price in (("entry", entry), ("stop", stop), ("target", target)):
            if not _on_tick(price, tick):
                raise WeeklyRuleError(f"{symbol}: {name} {price} is not a multiple of {tick}")
        exit_at = week.time_exit(cfg.session.time_exit)
        opened = to_ist(opened_at)
        if opened.date() not in week.days or opened >= exit_at:
            raise WeeklyRuleError(f"{symbol}: opened {opened} outside week of {week.monday}")
        return cls(symbol, entry, stop, target, exit_at, opened)

    def due_exit(self, price: Decimal, now: datetime) -> str | None:
        """Which exit fires at ``price`` / ``now``, if any (stop checked first)."""
        if price <= self.stop:
            return "stop"
        if price >= self.target:
            return "target"
        if to_ist(now) >= self.time_exit:
            return "time"
        return None


class GateState(StrEnum):
    OPEN = "OPEN"  # entries allowed (subject to the window and position limit)
    TARGET_REACHED = "TARGET_REACHED"  # no new entries; open positions keep their exits
    HALTED = "HALTED"  # weekly max loss breached: exit everything, no entries this week


@dataclass(slots=True)
class WeeklyRiskGate:
    cfg: WeeklySettings
    week: TradingWeek
    realised_net: Decimal = _ZERO  # sum of closed positions' net P&L this week
    state: GateState = GateState.OPEN
    reason: str = ""
    lock_on_target: bool = True  # the hard rule; False only for research backtests
    _closed: list[str] = field(default_factory=list)

    def record_close(self, symbol: str, net: Decimal) -> None:
        """A position closed with ``net`` P&L after all charges."""
        self.realised_net += Decimal(net)
        self._closed.append(symbol)
        if (
            self.lock_on_target
            and self.state is GateState.OPEN
            and self.realised_net >= self.cfg.weekly_net_target
        ):
            self.state = GateState.TARGET_REACHED
            self.reason = (
                f"weekly net Rs {self.realised_net} >= target Rs {self.cfg.weekly_net_target}"
            )

    def check_loss(self, unrealised_net: Decimal = _ZERO) -> bool:
        """True (and halts) once realised + unrealised net <= -weekly_max_loss. The caller
        must then exit every position."""
        if self.state is GateState.HALTED:
            return True
        total = self.realised_net + Decimal(unrealised_net)
        if total <= -self.cfg.weekly_max_loss:
            self.state = GateState.HALTED
            self.reason = f"weekly net Rs {total} <= -Rs {self.cfg.weekly_max_loss}"
            return True
        return False

    def can_enter(
        self,
        now: datetime,
        *,
        open_positions: int,
        unrealised_net: Decimal = _ZERO,
        risk_rupees: Decimal = _ZERO,
    ) -> tuple[bool, str]:
        """May a new position open now? ``risk_rupees`` = its loss at the stop, charges
        included: refused if that loss would breach the weekly max loss."""
        s = self.cfg.session
        if self.state is not GateState.OPEN:
            return False, f"{self.state.value}: {self.reason}"
        if not entry_window_open(
            now,
            self.week,
            market_open=s.market_open,
            market_close=s.market_close,
            last_entry_weekday=s.last_entry_weekday,
            entry_end=s.entry_end,
        ):
            return False, "outside the weekly entry window"
        if open_positions >= self.cfg.max_positions:
            return False, f"max {self.cfg.max_positions} positions open"
        worst = self.realised_net + Decimal(unrealised_net) - Decimal(risk_rupees)
        if worst <= -self.cfg.weekly_max_loss:
            return False, f"a stop-out would take weekly net to Rs {worst}"
        return True, "ok"

    @property
    def week_of(self) -> date:
        return self.week.monday
