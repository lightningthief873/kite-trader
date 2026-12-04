"""Position sizing by risk (never by available margin) plus the net-edge check.

qty = floor(risk_per_trade / |entry - stop|)
    then capped so qty x entry <= capital x mis_leverage / max_positions
    then checked against broker margins (MIS needs ~ notional / leverage).
A trade is skipped when qty < 1, or when the profit at target after round-trip charges
is below ``risk.min_net_edge_multiple`` x those charges.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal

from kite_trader.broker.base import Broker, BrokerError
from kite_trader.config import Settings
from kite_trader.costs.charges import round_trip_cost
from kite_trader.models import Side

log = logging.getLogger(__name__)


def _floor(x: Decimal) -> int:
    return int(x.to_integral_value(ROUND_FLOOR))


def risk_quantity(entry: Decimal, stop: Decimal, settings: Settings) -> int:
    """Pure risk-based size, capped by the per-position notional limit (no broker call)."""
    distance = abs(entry - stop)
    if distance <= 0 or entry <= 0:
        return 0
    by_risk = _floor(settings.risk_per_trade_rupees / distance)
    by_notional = _floor(settings.max_notional_per_trade / entry)
    return max(0, min(by_risk, by_notional))


@dataclass(frozen=True, slots=True)
class SizeResult:
    quantity: int
    reason: str = ""  # why it is 0 (or was reduced)


@dataclass(frozen=True, slots=True)
class EdgeResult:
    ok: bool
    gross: Decimal
    charges: Decimal

    @property
    def net(self) -> Decimal:
        return self.gross - self.charges


class PositionSizer:
    def __init__(self, settings: Settings, broker: Broker | None = None) -> None:
        self.settings = settings
        self._broker = broker

    def size(self, entry: Decimal, stop: Decimal) -> SizeResult:
        qty = risk_quantity(entry, stop, self.settings)
        if qty < 1:
            return SizeResult(0, "stop too wide for risk_per_trade or notional cap")
        if self._broker is None:
            return SizeResult(qty)
        try:
            available = self._broker.get_margins().available
        except BrokerError as exc:
            return SizeResult(0, f"margin check failed: {exc}")
        margin_per_share = entry / self.settings.mis_leverage
        affordable = _floor(available / margin_per_share) if margin_per_share > 0 else 0
        if affordable < qty:
            log.warning(
                "quantity reduced by available margin",
                extra={"wanted": qty, "affordable": affordable, "available": available},
            )
            qty = affordable
        if qty < 1:
            return SizeResult(0, f"insufficient margin (available Rs {available})")
        return SizeResult(qty)

    def net_edge(self, side: Side, entry: Decimal, target: Decimal, qty: int) -> EdgeResult:
        """Is (gross at target - round-trip charges) >= k x charges?"""
        entry_value, target_value = entry * qty, target * qty
        if side is Side.BUY:
            charges = round_trip_cost(entry_value, target_value, self.settings.charges).total
        else:
            charges = round_trip_cost(target_value, entry_value, self.settings.charges).total
        gross = (target - entry) * side.sign * qty
        ok = gross - charges >= self.settings.risk.min_net_edge_multiple * charges
        return EdgeResult(ok=ok, gross=gross, charges=charges)
