"""Trade state, legs and fills, plus JSON (de)serialisation for the SQLite journal.

State machine:  PENDING_ENTRY -> OPEN -> EXITING -> CLOSED
                PENDING_ENTRY -> CANCELLED   (entry never filled / rejected)
                any           -> ERROR       (needs attention; may still hold a position)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any

from kite_trader.costs.charges import ChargeBreakdown
from kite_trader.models import ZERO, OrderStatus, Side, TradePlan


class TradeState(StrEnum):
    PENDING_ENTRY = "PENDING_ENTRY"
    OPEN = "OPEN"
    EXITING = "EXITING"
    CLOSED = "CLOSED"
    CANCELLED = "CANCELLED"
    ERROR = "ERROR"


class Leg(StrEnum):
    ENTRY = "ENTRY"
    STOP = "STOP"
    TARGET = "TARGET"
    PARTIAL = "PARTIAL"  # partial-profit target (e.g. gap fill at 50%)
    EXIT = "EXIT"  # discretionary / time-stop / kill-switch exit

    @property
    def is_exit(self) -> bool:
        return self is not Leg.ENTRY


@dataclass(slots=True)
class LegOrder:
    order_id: str
    leg: Leg
    quantity: int  # total ordered (Kite semantics: includes already-filled qty)
    status: OrderStatus = OrderStatus.PENDING
    filled: int = 0
    avg_price: Decimal | None = None

    @property
    def remaining(self) -> int:
        return max(self.quantity - self.filled, 0)


@dataclass(frozen=True, slots=True)
class TradeFill:
    leg: Leg
    order_id: str
    side: Side
    quantity: int
    price: Decimal
    ts: datetime
    charges: ChargeBreakdown


@dataclass(slots=True)
class Trade:
    trade_id: str
    strategy: str
    symbol: str
    exchange: str
    side: Side
    planned_qty: int
    entry_limit: Decimal
    initial_stop: Decimal
    stop_price: Decimal  # current SL trigger (moves on breakeven)
    target_price: Decimal
    created_at: datetime
    instrument_token: int | None = None
    partial_target_price: Decimal | None = None
    partial_qty: int = 0
    breakeven_after_r: Decimal | None = None
    time_stop_minutes: int | None = None
    entry_valid_until: datetime | None = None
    risk_rupees: Decimal = ZERO
    mode: str = "PAPER"  # PAPER | LIVE | BACKTEST
    state: TradeState = TradeState.PENDING_ENTRY
    opened_at: datetime | None = None
    closed_at: datetime | None = None
    exit_reason: str = ""
    note: str = ""
    breakeven_done: bool = False
    legs: dict[str, LegOrder] = field(default_factory=dict)
    fills: list[TradeFill] = field(default_factory=list)

    @classmethod
    def from_plan(
        cls, trade_id: str, plan: TradePlan, entry_limit: Decimal, now: datetime
    ) -> Trade:
        sig = plan.signal
        return cls(
            trade_id=trade_id,
            strategy=sig.strategy,
            symbol=sig.tradingsymbol,
            exchange=sig.exchange,
            side=sig.side,
            planned_qty=plan.quantity,
            entry_limit=entry_limit,
            initial_stop=plan.stop_price,
            stop_price=plan.stop_price,
            target_price=plan.target_price,
            created_at=now,
            instrument_token=sig.instrument_token,
            partial_target_price=plan.partial_target_price,
            partial_qty=plan.partial_quantity,
            breakeven_after_r=plan.breakeven_after_r,
            time_stop_minutes=plan.time_stop_minutes,
            entry_valid_until=plan.entry_valid_until,
            risk_rupees=plan.risk_rupees,
        )

    # ---- derived quantities ------------------------------------------------
    @property
    def entry_filled(self) -> int:
        return sum(f.quantity for f in self.fills if f.leg is Leg.ENTRY)

    @property
    def exited_qty(self) -> int:
        return sum(f.quantity for f in self.fills if f.leg.is_exit)

    @property
    def open_qty(self) -> int:
        return self.entry_filled - self.exited_qty

    @property
    def avg_entry(self) -> Decimal | None:
        q = self.entry_filled
        if q == 0:
            return None
        return sum((f.price * f.quantity for f in self.fills if f.leg is Leg.ENTRY), ZERO) / q

    @property
    def avg_exit(self) -> Decimal | None:
        q = self.exited_qty
        if q == 0:
            return None
        return sum((f.price * f.quantity for f in self.fills if f.leg.is_exit), ZERO) / q

    @property
    def realised_gross(self) -> Decimal:
        avg = self.avg_entry
        if avg is None:
            return ZERO
        return sum(
            ((f.price - avg) * f.quantity * self.side.sign for f in self.fills if f.leg.is_exit),
            ZERO,
        )

    @property
    def charges(self) -> ChargeBreakdown:
        total = ChargeBreakdown.zero()
        for f in self.fills:
            total = total + f.charges
        return total

    @property
    def is_active(self) -> bool:
        """Holds a position or has a working entry (counts toward max_positions)."""
        if self.state is TradeState.ERROR:
            return self.open_qty != 0
        return self.state in (TradeState.PENDING_ENTRY, TradeState.OPEN, TradeState.EXITING)

    def live_leg(self, leg: Leg) -> LegOrder | None:
        for lo in reversed(list(self.legs.values())):
            if lo.leg is leg and lo.status.is_open:
                return lo
        return None

    # ---- serialisation -----------------------------------------------------
    def to_json(self) -> dict[str, Any]:
        def dec(v: Decimal | None) -> str | None:
            return None if v is None else str(v)

        def dt(v: datetime | None) -> str | None:
            return None if v is None else v.isoformat()

        return {
            "trade_id": self.trade_id,
            "strategy": self.strategy,
            "symbol": self.symbol,
            "exchange": self.exchange,
            "side": self.side.value,
            "planned_qty": self.planned_qty,
            "entry_limit": str(self.entry_limit),
            "initial_stop": str(self.initial_stop),
            "stop_price": str(self.stop_price),
            "target_price": str(self.target_price),
            "created_at": self.created_at.isoformat(),
            "instrument_token": self.instrument_token,
            "partial_target_price": dec(self.partial_target_price),
            "partial_qty": self.partial_qty,
            "breakeven_after_r": dec(self.breakeven_after_r),
            "time_stop_minutes": self.time_stop_minutes,
            "entry_valid_until": dt(self.entry_valid_until),
            "risk_rupees": str(self.risk_rupees),
            "mode": self.mode,
            "state": self.state.value,
            "opened_at": dt(self.opened_at),
            "closed_at": dt(self.closed_at),
            "exit_reason": self.exit_reason,
            "note": self.note,
            "breakeven_done": self.breakeven_done,
            "legs": [
                {
                    "order_id": lo.order_id,
                    "leg": lo.leg.value,
                    "quantity": lo.quantity,
                    "status": lo.status.value,
                    "filled": lo.filled,
                    "avg_price": dec(lo.avg_price),
                }
                for lo in self.legs.values()
            ],
            "fills": [
                {
                    "leg": f.leg.value,
                    "order_id": f.order_id,
                    "side": f.side.value,
                    "quantity": f.quantity,
                    "price": str(f.price),
                    "ts": f.ts.isoformat(),
                    "charges": f.charges.as_dict(),
                }
                for f in self.fills
            ],
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Trade:
        def dec(v: str | None) -> Decimal | None:
            return None if v is None else Decimal(v)

        def dt(v: str | None) -> datetime | None:
            return None if v is None else datetime.fromisoformat(v)

        t = cls(
            trade_id=d["trade_id"],
            strategy=d["strategy"],
            symbol=d["symbol"],
            exchange=d["exchange"],
            side=Side(d["side"]),
            planned_qty=d["planned_qty"],
            entry_limit=Decimal(d["entry_limit"]),
            initial_stop=Decimal(d["initial_stop"]),
            stop_price=Decimal(d["stop_price"]),
            target_price=Decimal(d["target_price"]),
            created_at=datetime.fromisoformat(d["created_at"]),
            instrument_token=d["instrument_token"],
            partial_target_price=dec(d["partial_target_price"]),
            partial_qty=d["partial_qty"],
            breakeven_after_r=dec(d["breakeven_after_r"]),
            time_stop_minutes=d["time_stop_minutes"],
            entry_valid_until=dt(d["entry_valid_until"]),
            risk_rupees=Decimal(d["risk_rupees"]),
            mode=d.get("mode", "PAPER"),
            state=TradeState(d["state"]),
            opened_at=dt(d["opened_at"]),
            closed_at=dt(d["closed_at"]),
            exit_reason=d["exit_reason"],
            note=d["note"],
            breakeven_done=d["breakeven_done"],
        )
        for lo in d["legs"]:
            t.legs[lo["order_id"]] = LegOrder(
                order_id=lo["order_id"],
                leg=Leg(lo["leg"]),
                quantity=lo["quantity"],
                status=OrderStatus(lo["status"]),
                filled=lo["filled"],
                avg_price=dec(lo["avg_price"]),
            )
        for f in d["fills"]:
            t.fills.append(
                TradeFill(
                    leg=Leg(f["leg"]),
                    order_id=f["order_id"],
                    side=Side(f["side"]),
                    quantity=f["quantity"],
                    price=Decimal(f["price"]),
                    ts=datetime.fromisoformat(f["ts"]),
                    charges=ChargeBreakdown.from_dict(f["charges"]),
                )
            )
        return t
