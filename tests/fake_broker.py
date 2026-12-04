"""A scripted broker for lifecycle tests: orders never fill by themselves; the test fills,
partially fills, rejects or cancels them explicitly. Updates are queued and delivered on
``deliver()`` (like the websocket, asynchronously)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import datetime
from decimal import Decimal

from kite_trader.broker.base import (
    Broker,
    OrderCallback,
    OrderRejectedError,
    TickCallback,
    make_tag,
)
from kite_trader.config import Settings
from kite_trader.models import (
    Candle,
    Instrument,
    Margins,
    Order,
    OrderRequest,
    OrderStatus,
    OrderType,
    Position,
    Product,
    Quote,
)
from tests.market import SCAN_AT


class ScriptedBroker(Broker):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.orders: dict[str, Order] = {}
        self.placed: list[OrderRequest] = []
        self.modifications: list[tuple[str, dict[str, object]]] = []
        self.cancelled: list[str] = []
        self.queue: list[Order] = []
        self.callbacks: list[OrderCallback] = []
        self.reject_next = 0
        self.ltp: dict[str, Decimal] = {}
        self.connected = True
        self.available = Decimal("100000")
        self._n = 0

    # ---- test controls ------------------------------------------------------
    def _emit(self, order: Order) -> None:
        self.queue.append(replace(order))

    def deliver(self, sink: Callable[[Order], None] | None = None) -> None:
        while self.queue:
            o = self.queue.pop(0)
            if sink is not None:
                sink(o)
            for cb in self.callbacks:
                cb(o)

    def fill(self, order_id: str, qty: int, price: str) -> None:
        """Fill ``qty`` more shares at ``price`` (cumulative average kept, Kite-style)."""
        o = self.orders[order_id]
        p = Decimal(price)
        new = o.filled_quantity + qty
        prev_value = (o.average_price or Decimal(0)) * o.filled_quantity
        o.average_price = (prev_value + p * qty) / new
        o.filled_quantity = new
        o.status = OrderStatus.COMPLETE if new >= o.quantity else OrderStatus.OPEN
        self._emit(o)

    def reject(self, order_id: str, msg: str = "RMS: rejected") -> None:
        o = self.orders[order_id]
        o.status = OrderStatus.REJECTED
        o.status_message = msg
        self._emit(o)

    def by_type(self, order_type: OrderType, *, open_only: bool = True) -> list[Order]:
        return [
            o
            for o in self.orders.values()
            if o.order_type is order_type and (o.status.is_open or not open_only)
        ]

    # ---- Broker interface ---------------------------------------------------
    def place_order(self, request: OrderRequest) -> str:
        if self.reject_next > 0:
            self.reject_next -= 1
            raise OrderRejectedError("RMS: margin exceeds")
        self._n += 1
        oid = f"O{self._n}"
        status = (
            OrderStatus.TRIGGER_PENDING
            if request.order_type in (OrderType.SL, OrderType.SLM)
            else OrderStatus.OPEN
        )
        self.orders[oid] = Order(
            order_id=oid,
            tradingsymbol=request.tradingsymbol,
            exchange=request.exchange,
            side=request.side,
            order_type=request.order_type,
            product=request.product,
            quantity=request.quantity,
            status=status,
            price=request.price,
            trigger_price=request.trigger_price,
            tag=request.tag or make_tag(request.strategy),
            placed_at=SCAN_AT,
            instrument_token=request.instrument_token,
        )
        self.placed.append(request)
        self._emit(self.orders[oid])
        return oid

    def modify_order(
        self,
        order_id: str,
        *,
        quantity: int | None = None,
        price: Decimal | None = None,
        trigger_price: Decimal | None = None,
        order_type: OrderType | None = None,
    ) -> str:
        o = self.orders[order_id]
        if not o.status.is_open:
            raise OrderRejectedError(f"order {order_id} is {o.status.value}")
        changes: dict[str, object] = {
            k: v
            for k, v in {
                "quantity": quantity,
                "price": price,
                "trigger_price": trigger_price,
                "order_type": order_type,
            }.items()
            if v is not None
        }
        self.modifications.append((order_id, changes))
        if quantity is not None:
            o.quantity = quantity
        if price is not None:
            o.price = price
        if trigger_price is not None:
            o.trigger_price = trigger_price
        if order_type is not None:
            o.order_type = order_type
            if order_type is OrderType.MARKET:
                o.price = None
                o.status = OrderStatus.OPEN
        self._emit(o)
        return order_id

    def cancel_order(self, order_id: str) -> str:
        o = self.orders[order_id]
        if not o.status.is_open:
            raise OrderRejectedError(f"order {order_id} is {o.status.value}")
        o.status = OrderStatus.CANCELLED
        self.cancelled.append(order_id)
        self._emit(o)
        return order_id

    def get_orders(self) -> list[Order]:
        return [replace(o) for o in self.orders.values()]

    def get_positions(self) -> list[Position]:
        net: dict[str, int] = {}
        for o in self.orders.values():
            net[o.tradingsymbol] = net.get(o.tradingsymbol, 0) + o.side.sign * o.filled_quantity
        return [
            Position(sym, "NSE", Product.MIS, q, Decimal(0), self.ltp.get(f"NSE:{sym}", Decimal(0)))
            for sym, q in net.items()
        ]

    def get_margins(self) -> Margins:
        return Margins(available=self.available, utilised=Decimal(0), total=self.available)

    def get_ltp(self, symbols: Sequence[str]) -> dict[str, Decimal]:
        return {s: self.ltp[s] for s in symbols if s in self.ltp}

    def get_quote(self, symbols: Sequence[str]) -> dict[str, Quote]:
        return {}

    def get_historical(
        self, instrument_token: int, from_dt: datetime, to_dt: datetime, interval: str
    ) -> list[Candle]:
        return []

    def get_instruments(self, exchange: str = "NSE") -> list[Instrument]:
        return []

    def subscribe_ticks(self, tokens: Sequence[int], on_tick: TickCallback) -> None:
        pass

    def on_order_update(self, callback: OrderCallback) -> None:
        self.callbacks.append(callback)

    def is_ticker_connected(self) -> bool:
        return self.connected


def net_qty(broker: ScriptedBroker, symbol: str) -> int:
    """Signed net position in ``symbol`` from all fills (+long / -short)."""
    return sum(
        o.side.sign * o.filled_quantity for o in broker.orders.values() if o.tradingsymbol == symbol
    )
