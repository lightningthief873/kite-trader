"""PAPER broker: live market data, simulated orders. Never sends an order anywhere.

Market data is delegated to a read-only ``KiteBroker`` (or any ``Broker``). Orders live
in memory, are persisted to SQLite and are matched against every price we see
(ticks, ``get_ltp``/``get_quote`` results, or ``poll_once``).

Fill model (all fills are full fills):
* LIMIT BUY fills when LTP <= limit, LIMIT SELL when LTP >= limit. If marketable on
  arrival it fills at the LTP (plus slippage, capped at the limit, when
  ``paper.marketable_limit_slippage``); once resting it fills at the limit price, and
  with ``paper.limit_trade_through_ticks`` = n only after price trades n ticks through.
* SL / SL-M BUY triggers when LTP >= trigger, SELL when LTP <= trigger. Fills at the
  worse of trigger and LTP (gaps hurt), plus ``slippage_pct`` against us, rounded to
  tick against us. The SL limit price is ignored (treated like SL-M: conservative).
* MARKET fills at LTP plus slippage against us.
* An SL whose trigger is already crossed on arrival is rejected, as Kite does.
* Charges from ``costs.charges.leg_charges`` are applied to every fill.
"""

from __future__ import annotations

import logging
import secrets
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from kite_trader.broker.base import (
    Broker,
    BrokerError,
    OrderCallback,
    OrderRejectedError,
    TickCallback,
    make_tag,
)
from kite_trader.broker.paper_journal import PaperJournal
from kite_trader.config import Settings, resolve_path
from kite_trader.costs.charges import leg_charges
from kite_trader.models import (
    ZERO,
    Candle,
    Fill,
    Instrument,
    Margins,
    Order,
    OrderRequest,
    OrderStatus,
    OrderType,
    Position,
    Product,
    Quote,
    Side,
    Tick,
)
from kite_trader.utils.clock import now_ist
from kite_trader.utils.ticks import DEFAULT_TICK, Rounding, round_to_tick

log = logging.getLogger(__name__)

_STOP_TYPES = (OrderType.SL, OrderType.SLM)


@dataclass(slots=True)
class _Book:
    """Running position for one symbol."""

    exchange: str
    tradingsymbol: str
    instrument_token: int | None = None
    quantity: int = 0
    average_price: Decimal = ZERO
    realised: Decimal = ZERO
    charges: Decimal = ZERO

    def apply(self, side: Side, qty: int, price: Decimal) -> None:
        signed = side.sign * qty
        if self.quantity == 0 or (self.quantity > 0) == (signed > 0):
            total = abs(self.quantity) + qty
            self.average_price = (abs(self.quantity) * self.average_price + qty * price) / total
            self.quantity += signed
            return
        closing = min(qty, abs(self.quantity))
        direction = 1 if self.quantity > 0 else -1
        self.realised += closing * (price - self.average_price) * direction
        self.quantity += signed
        if self.quantity == 0:
            self.average_price = ZERO
        elif (self.quantity > 0) != (direction > 0):  # flipped through zero
            self.average_price = price


class PaperBroker(Broker):
    def __init__(
        self,
        settings: Settings,
        data_broker: Broker,
        *,
        db_path: Path | None = None,
        clock: Callable[[], datetime] = now_ist,
        restore: bool = True,
    ) -> None:
        super().__init__(settings)
        self._data = data_broker
        self._clock = clock
        self._lock = threading.RLock()
        self._journal = PaperJournal(db_path or resolve_path(settings.paper.db_path))
        self._orders: dict[str, Order] = {}
        self._strategies: dict[str, str] = {}
        self._books: dict[str, _Book] = {}
        self._fills: list[Fill] = []
        self._ltp: dict[str, Decimal] = {}
        self._token_to_key: dict[int, str] = {}
        self._callbacks: list[OrderCallback] = []
        if restore:
            self._restore_today()

    # ---- restore after restart ---------------------------------------------
    def _restore_today(self) -> None:
        today = self._clock().date()
        for order, strategy in self._journal.orders_for(today):
            self._orders[order.order_id] = order
            self._strategies[order.order_id] = strategy
            if order.instrument_token is not None:
                self._token_to_key[order.instrument_token] = order.key
        for fill in self._journal.fills_for(today):
            book = self._book(fill.exchange, fill.tradingsymbol, None)
            book.apply(fill.side, fill.quantity, fill.price)
            book.charges += fill.charges
            self._fills.append(fill)
        if self._orders:
            log.info(
                "paper state restored",
                extra={"orders": len(self._orders), "fills": len(self._fills)},
            )

    def _book(self, exchange: str, symbol: str, token: int | None) -> _Book:
        key = f"{exchange}:{symbol}"
        book = self._books.get(key)
        if book is None:
            book = self._books[key] = _Book(exchange, symbol, token)
        if token is not None:
            book.instrument_token = token
        return book

    # ---- market data (delegated) -------------------------------------------
    def get_ltp(self, symbols: Sequence[str]) -> dict[str, Decimal]:
        prices = self._data.get_ltp(symbols)
        for key, ltp in prices.items():
            self.on_price(key, ltp)
        return prices

    def get_quote(self, symbols: Sequence[str]) -> dict[str, Quote]:
        quotes = self._data.get_quote(symbols)
        for key, q in quotes.items():
            self._token_to_key.setdefault(q.instrument_token, key)
            self.on_price(key, q.last_price)
        return quotes

    def get_historical(
        self, instrument_token: int, from_dt: datetime, to_dt: datetime, interval: str
    ) -> list[Candle]:
        return self._data.get_historical(instrument_token, from_dt, to_dt, interval)

    def get_instruments(self, exchange: str = "NSE") -> list[Instrument]:
        return self._data.get_instruments(exchange)

    def register_instrument(self, instrument_token: int, key: str) -> None:
        """Map a tick's instrument_token to ``EXCHANGE:SYMBOL`` so ticks can fill orders."""
        self._token_to_key[instrument_token] = key

    def subscribe_ticks(self, tokens: Sequence[int], on_tick: TickCallback) -> None:
        def wrapped(tick: Tick) -> None:
            self.process_tick(tick)  # fills first, so the strategy sees updated state
            on_tick(tick)

        self._data.subscribe_ticks(tokens, wrapped)

    def process_tick(self, tick: Tick) -> None:
        key = self._token_to_key.get(tick.instrument_token)
        if key is not None:
            self.on_price(key, tick.last_price)

    def poll_once(self) -> None:
        """Fetch LTPs for symbols with open orders (fallback when not using ticks)."""
        with self._lock:
            keys = sorted({o.key for o in self._orders.values() if o.status.is_open})
        if keys:
            self.get_ltp(keys)

    def on_price(self, key: str, ltp: Decimal) -> None:
        """Feed one price; fills any open order it crosses."""
        notify: list[Order] = []
        with self._lock:
            self._ltp[key] = ltp
            for order in list(self._orders.values()):
                if order.key == key and order.status.is_open:
                    price = self._match(order, ltp, arriving=False)
                    if price is not None:
                        notify.append(self._execute(order, price))
        self._notify(notify)

    # ---- matching ----------------------------------------------------------
    def _slip(self, price: Decimal, side: Side) -> Decimal:
        f = self.settings.paper.slippage_pct / Decimal(100)
        if side is Side.BUY:
            return round_to_tick(price * (1 + f), direction=Rounding.UP)
        return round_to_tick(price * (1 - f), direction=Rounding.DOWN)

    @staticmethod
    def _triggered(order: Order, ltp: Decimal) -> bool:
        assert order.trigger_price is not None
        if order.side is Side.BUY:
            return ltp >= order.trigger_price
        return ltp <= order.trigger_price

    def _match(  # noqa: PLR0911 - one return per order type / outcome
        self, order: Order, ltp: Decimal, *, arriving: bool
    ) -> Decimal | None:
        """Fill price if ``order`` executes at ``ltp``, else None."""
        side = order.side
        if order.order_type is OrderType.MARKET:
            return self._slip(ltp, side)
        if order.order_type is OrderType.LIMIT:
            assert order.price is not None
            if arriving:  # marketable on arrival: fills at LTP (plus slippage if enabled)
                if (ltp - order.price) * side.sign > 0:
                    return None
                if not self.settings.paper.marketable_limit_slippage:
                    return ltp
                slipped = self._slip(ltp, side)
                return min(slipped, order.price) if side is Side.BUY else max(slipped, order.price)
            # Resting: needs price to trade `limit_trade_through_ticks` through the limit
            # (queue position); then fills at the limit.
            through = DEFAULT_TICK * self.settings.paper.limit_trade_through_ticks
            needed = order.price - side.sign * through
            crosses = ltp <= needed if side is Side.BUY else ltp >= needed
            return order.price if crosses else None
        if not self._triggered(order, ltp):
            return None
        assert order.trigger_price is not None
        base = max(order.trigger_price, ltp) if side is Side.BUY else min(order.trigger_price, ltp)
        return self._slip(base, side)

    def _execute(self, order: Order, price: Decimal) -> Order:
        now = self._clock()
        strategy = self._strategies.get(order.order_id, "")
        charges = leg_charges(price * order.quantity, order.side, self.settings.charges)
        fill = Fill(
            order_id=order.order_id,
            tradingsymbol=order.tradingsymbol,
            exchange=order.exchange,
            side=order.side,
            quantity=order.quantity,
            price=price,
            ts=now,
            charges=charges.total,
        )
        book = self._book(order.exchange, order.tradingsymbol, order.instrument_token)
        book.apply(order.side, order.quantity, price)
        book.charges += charges.total
        self._fills.append(fill)

        order.status = OrderStatus.COMPLETE
        order.filled_quantity = order.quantity
        order.average_price = price
        order.updated_at = now
        self._journal.upsert_order(order, strategy)
        self._journal.insert_fill(fill, strategy, charges)
        log.info(
            "paper fill",
            extra={
                "order_id": order.order_id,
                "symbol": order.tradingsymbol,
                "side": order.side.value,
                "qty": order.quantity,
                "price": price,
                "charges": charges.total,
            },
        )
        return replace(order)

    def _notify(self, orders: list[Order]) -> None:
        for order in orders:
            for cb in list(self._callbacks):
                try:
                    cb(order)
                except Exception:
                    log.exception("order callback failed")

    def _known_ltp(self, key: str) -> Decimal | None:
        if key in self._ltp:
            return self._ltp[key]
        try:
            return self._data.get_ltp([key]).get(key)
        except BrokerError:
            log.warning("no LTP for paper order; it will rest", extra={"key": key})
            return None

    # ---- orders ------------------------------------------------------------
    def place_order(self, request: OrderRequest) -> str:
        now = self._clock()
        order_id = f"PAPER{now:%y%m%d%H%M%S}{secrets.token_hex(3)}"
        status = (
            OrderStatus.TRIGGER_PENDING if request.order_type in _STOP_TYPES else OrderStatus.OPEN
        )
        order = Order(
            order_id=order_id,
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
            placed_at=now,
            updated_at=now,
            instrument_token=request.instrument_token,
        )
        if request.instrument_token is not None:
            self._token_to_key[request.instrument_token] = request.key

        ltp = self._known_ltp(request.key)
        notify: list[Order] = []
        with self._lock:
            self._orders[order_id] = order
            self._strategies[order_id] = request.strategy
            if ltp is not None and order.order_type in _STOP_TYPES and self._triggered(order, ltp):
                order.status = OrderStatus.REJECTED
                order.status_message = f"trigger {order.trigger_price} already crossed (LTP {ltp})"
            self._journal.upsert_order(order, request.strategy)
            notify.append(replace(order))
            log.info(
                "paper order",
                extra={
                    "order_id": order_id,
                    "strategy": request.strategy,
                    "symbol": order.tradingsymbol,
                    "side": order.side.value,
                    "type": order.order_type.value,
                    "qty": order.quantity,
                    "price": order.price,
                    "trigger": order.trigger_price,
                    "status": order.status.value,
                },
            )
            if order.status.is_open and ltp is not None:
                self._ltp[request.key] = ltp
                price = self._match(order, ltp, arriving=True)
                if price is not None:
                    notify.append(self._execute(order, price))
        self._notify(notify)
        if order.status is OrderStatus.REJECTED:
            raise OrderRejectedError(order.status_message or "rejected")
        return order_id

    def modify_order(
        self,
        order_id: str,
        *,
        quantity: int | None = None,
        price: Decimal | None = None,
        trigger_price: Decimal | None = None,
        order_type: OrderType | None = None,
    ) -> str:
        notify: list[Order] = []
        with self._lock:
            order = self._open_order(order_id)
            new_type = order_type or order.order_type
            new_price = price if price is not None else order.price
            new_trigger = trigger_price if trigger_price is not None else order.trigger_price
            if new_type in (OrderType.MARKET, OrderType.SLM):
                new_price = None
            if new_type not in _STOP_TYPES:
                new_trigger = None
            try:  # reuse OrderRequest validation for the resulting order
                OrderRequest(
                    tradingsymbol=order.tradingsymbol,
                    side=order.side,
                    quantity=quantity or order.quantity,
                    strategy=self._strategies.get(order_id, "x") or "x",
                    order_type=new_type,
                    price=new_price,
                    trigger_price=new_trigger,
                    exchange=order.exchange,
                )
            except ValueError as exc:
                raise OrderRejectedError(f"modify {order_id}: {exc}") from exc
            order.quantity = quantity or order.quantity
            order.order_type = new_type
            order.price = new_price
            order.trigger_price = new_trigger
            order.status = (
                OrderStatus.TRIGGER_PENDING if new_type in _STOP_TYPES else OrderStatus.OPEN
            )
            order.updated_at = self._clock()
            self._journal.upsert_order(order, self._strategies.get(order_id, ""))
            notify.append(replace(order))
            ltp = self._ltp.get(order.key)
            if ltp is not None:
                fill_price = self._match(order, ltp, arriving=True)
                if fill_price is not None:
                    notify.append(self._execute(order, fill_price))
        self._notify(notify)
        return order_id

    def cancel_order(self, order_id: str) -> str:
        with self._lock:
            order = self._open_order(order_id)
            order.status = OrderStatus.CANCELLED
            order.updated_at = self._clock()
            self._journal.upsert_order(order, self._strategies.get(order_id, ""))
            snapshot = replace(order)
        log.info("paper cancel", extra={"order_id": order_id})
        self._notify([snapshot])
        return order_id

    def _open_order(self, order_id: str) -> Order:
        order = self._orders.get(order_id)
        if order is None:
            raise OrderRejectedError(f"unknown order {order_id}")
        if not order.status.is_open:
            raise OrderRejectedError(f"order {order_id} is {order.status.value}")
        return order

    def get_orders(self) -> list[Order]:
        with self._lock:
            return [replace(o) for o in self._orders.values()]

    def get_fills(self) -> list[Fill]:
        with self._lock:
            return list(self._fills)

    def get_positions(self) -> list[Position]:
        with self._lock:
            out: list[Position] = []
            for key, b in self._books.items():
                ltp = self._ltp.get(key, b.average_price)
                out.append(
                    Position(
                        tradingsymbol=b.tradingsymbol,
                        exchange=b.exchange,
                        product=Product.MIS,
                        quantity=b.quantity,
                        average_price=b.average_price,
                        last_price=ltp,
                        realised=b.realised,
                        unrealised=b.quantity * (ltp - b.average_price) if b.quantity else ZERO,
                        charges=b.charges,
                        instrument_token=b.instrument_token,
                    )
                )
            return out

    def get_margins(self) -> Margins:
        with self._lock:
            realised_net = sum((b.realised - b.charges for b in self._books.values()), ZERO)
            exposure = sum((abs(b.quantity) * b.average_price for b in self._books.values()), ZERO)
        total = self.settings.capital + realised_net
        utilised = exposure / self.settings.paper.leverage
        return Margins(available=total - utilised, utilised=utilised, total=total)

    def on_order_update(self, callback: OrderCallback) -> None:
        self._callbacks.append(callback)

    def is_ticker_connected(self) -> bool:
        return self._data.is_ticker_connected()

    def close(self) -> None:
        self._journal.close()
        self._data.close()
