"""LIVE broker on top of ``kiteconnect`` (KiteConnect REST + KiteTicker WebSocket).

* Every REST call passes through the per-endpoint rate limiter (orders <= 3/sec).
* Network errors are retried with exponential backoff. Rejections never are.
* A retry of ``place_order`` first looks the order up by its unique tag, so a request
  that timed out *after* reaching Kite is never sent twice.
* Order placement is disabled unless ``mode: LIVE`` AND ``enable_live_orders=True``
  (set only by the ``--live`` CLI flag via ``broker.factory``).
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence
from datetime import datetime
from decimal import Decimal
from functools import partial
from typing import Any, TypeVar

import requests
from kiteconnect import KiteConnect, KiteTicker
from kiteconnect import exceptions as kex

from kite_trader.broker.base import (
    HISTORICAL_INTERVALS,
    Broker,
    BrokerAuthError,
    BrokerError,
    BrokerNetworkError,
    OrderCallback,
    OrderRejectedError,
    OrdersDisabledError,
    TickCallback,
    make_tag,
)
from kite_trader.broker.rate_limiter import EndpointType, RateLimiter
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
    Side,
    Tick,
    Variety,
)
from kite_trader.utils.clock import now_ist, to_ist

log = logging.getLogger(__name__)
T = TypeVar("T")

NETWORK_ERRORS: tuple[type[BaseException], ...] = (
    requests.ConnectionError,
    requests.Timeout,
    kex.NetworkException,
)
_QUOTE_BATCH = 500  # Kite allows up to 500 instruments per /quote call
_MARKET_PROTECTED = (OrderType.MARKET, OrderType.SLM)
_KNOWN_STATUSES = {s.value: s for s in OrderStatus}


def _dec(v: Any) -> Decimal | None:
    return None if v is None else Decimal(str(v))


def _dt(v: Any) -> datetime | None:
    if v is None or v == "":
        return None
    if isinstance(v, datetime):
        return to_ist(v)
    return to_ist(datetime.fromisoformat(str(v)))


def parse_status(raw: str | None) -> OrderStatus:
    s = (raw or "").upper()
    if s in _KNOWN_STATUSES:
        return _KNOWN_STATUSES[s]
    if s.startswith("CANCELLED"):
        return OrderStatus.CANCELLED
    if s.startswith("REJECTED"):
        return OrderStatus.REJECTED
    return OrderStatus.PENDING  # VALIDATION PENDING, OPEN PENDING, MODIFY PENDING, ...


def order_from_kite(d: dict[str, Any]) -> Order:
    return Order(
        order_id=str(d["order_id"]),
        tradingsymbol=d["tradingsymbol"],
        exchange=d["exchange"],
        side=Side(d["transaction_type"]),
        order_type=OrderType(d["order_type"]),
        product=Product(d["product"]),
        quantity=int(d.get("quantity") or 0),
        status=parse_status(d.get("status")),
        price=_dec(d.get("price")) or None,  # Kite reports 0 for MARKET orders
        trigger_price=_dec(d.get("trigger_price")) or None,
        filled_quantity=int(d.get("filled_quantity") or 0),
        average_price=_dec(d.get("average_price")) or None,
        tag=d.get("tag"),
        status_message=d.get("status_message"),
        placed_at=_dt(d.get("order_timestamp")),
        updated_at=_dt(d.get("exchange_update_timestamp") or d.get("exchange_timestamp")),
        instrument_token=d.get("instrument_token"),
    )


def position_from_kite(d: dict[str, Any]) -> Position:
    return Position(
        tradingsymbol=d["tradingsymbol"],
        exchange=d["exchange"],
        product=Product(d["product"]),
        quantity=int(d["quantity"]),
        average_price=Decimal(str(d["average_price"])),
        last_price=Decimal(str(d["last_price"])),
        realised=Decimal(str(d.get("realised", 0))),
        unrealised=Decimal(str(d.get("unrealised", 0))),
        instrument_token=d.get("instrument_token"),
    )


def tick_from_kite(d: dict[str, Any]) -> Tick:
    ts = _dt(d.get("exchange_timestamp") or d.get("last_trade_time")) or now_ist()
    depth = d.get("depth") or {}
    bids, asks = depth.get("buy") or [], depth.get("sell") or []
    ohlc = d.get("ohlc") or {}
    return Tick(
        instrument_token=int(d["instrument_token"]),
        last_price=Decimal(str(d["last_price"])),
        ts=ts,
        volume=d.get("volume_traded"),
        # Kite pads empty depth levels with price 0; treat those as missing.
        best_bid=_dec(bids[0]["price"]) or None if bids else None,
        best_ask=_dec(asks[0]["price"]) or None if asks else None,
        day_open=_dec(ohlc.get("open")) or None,
        day_high=_dec(ohlc.get("high")) or None,
        day_low=_dec(ohlc.get("low")) or None,
        prev_close=_dec(ohlc.get("close")) or None,
    )


def quote_from_kite(d: dict[str, Any]) -> Quote:
    ohlc = d.get("ohlc") or {}
    depth = d.get("depth") or {}
    bids, asks = depth.get("buy") or [], depth.get("sell") or []
    return Quote(
        instrument_token=int(d["instrument_token"]),
        last_price=Decimal(str(d["last_price"])),
        ts=_dt(d.get("timestamp")),
        volume=int(d.get("volume") or 0),
        open=_dec(ohlc.get("open")),
        high=_dec(ohlc.get("high")),
        low=_dec(ohlc.get("low")),
        prev_close=_dec(ohlc.get("close")),
        best_bid=_dec(bids[0]["price"]) if bids else None,
        best_ask=_dec(asks[0]["price"]) if asks else None,
    )


class KiteBroker(Broker):
    def __init__(
        self,
        settings: Settings,
        access_token: str,
        *,
        enable_live_orders: bool = False,
        kite: Any | None = None,
        ticker_factory: Callable[[str, str], Any] | None = None,
        limiter: RateLimiter | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(settings)
        api_key, _ = settings.credentials.require()
        self._api_key = api_key
        self._access_token = access_token
        self._kite: Any = kite or KiteConnect(
            api_key=api_key, timeout=settings.broker.request_timeout_s
        )
        self._kite.set_access_token(access_token)
        self._ticker_factory = ticker_factory or KiteTicker
        self._limiter = limiter or RateLimiter.from_settings(settings.broker.rate_limits)
        self._sleep = sleep
        self._orders_enabled = enable_live_orders and settings.is_live

        self._ticker: Any | None = None
        self._ticker_lock = threading.Lock()
        self._subscribed: set[int] = set()
        self._tick_callbacks: list[TickCallback] = []
        self._order_callbacks: list[OrderCallback] = []

    @property
    def orders_enabled(self) -> bool:
        return self._orders_enabled

    # ---- retry / error translation -----------------------------------------
    def _call(
        self,
        endpoint: EndpointType,
        op: str,
        fn: Callable[[], T],
        *,
        already_done: Callable[[], T | None] | None = None,
    ) -> T:
        """Rate-limit, call, retry on network errors only, translate Kite exceptions.

        ``already_done`` runs before each retry; if it returns a value the earlier attempt
        evidently succeeded and that value is returned instead of re-sending.
        """
        policy = self.settings.broker.retry
        attempt = 1
        while True:
            self._limiter.acquire(endpoint)
            try:
                return fn()
            except NETWORK_ERRORS as exc:
                if attempt >= policy.max_attempts:
                    log.error("network error, giving up", extra={"op": op, "attempt": attempt})
                    raise BrokerNetworkError(f"{op} failed after {attempt} attempts") from exc
                delay = min(policy.max_delay_s, policy.base_delay_s * 2 ** (attempt - 1))
                log.warning(
                    "network error, retrying",
                    extra={"op": op, "attempt": attempt, "delay_s": delay, "error": str(exc)},
                )
                self._sleep(delay)
                attempt += 1
                if already_done is not None:
                    done = already_done()
                    if done is not None:
                        log.warning("earlier attempt had succeeded", extra={"op": op})
                        return done
            except kex.TokenException as exc:
                raise BrokerAuthError(f"{op}: {exc} - run scripts/login.py") from exc
            except (kex.OrderException, kex.InputException) as exc:
                if endpoint is EndpointType.ORDER:
                    raise OrderRejectedError(f"{op}: {exc}") from exc
                raise BrokerError(f"{op}: {exc}") from exc
            except kex.KiteException as exc:
                raise BrokerError(f"{op}: {exc}") from exc

    def _ensure_orders_enabled(self) -> None:
        if not self._orders_enabled:
            raise OrdersDisabledError(
                "live orders disabled: requires mode LIVE in settings.yaml AND the --live flag"
            )

    # ---- market data -------------------------------------------------------
    def get_ltp(self, symbols: Sequence[str]) -> dict[str, Decimal]:
        out: dict[str, Decimal] = {}
        for i in range(0, len(symbols), _QUOTE_BATCH):
            batch = list(symbols[i : i + _QUOTE_BATCH])
            data: dict[str, Any] = self._call(
                EndpointType.QUOTE, "ltp", partial(self._kite.ltp, *batch)
            )
            out.update({k: Decimal(str(v["last_price"])) for k, v in data.items()})
        return out

    def get_quote(self, symbols: Sequence[str]) -> dict[str, Quote]:
        out: dict[str, Quote] = {}
        for i in range(0, len(symbols), _QUOTE_BATCH):
            batch = list(symbols[i : i + _QUOTE_BATCH])
            data: dict[str, Any] = self._call(
                EndpointType.QUOTE, "quote", partial(self._kite.quote, *batch)
            )
            out.update({k: quote_from_kite(v) for k, v in data.items()})
        return out

    def get_instruments(self, exchange: str = "NSE") -> list[Instrument]:
        rows: list[dict[str, Any]] = self._call(
            EndpointType.OTHER, "instruments", lambda: self._kite.instruments(exchange)
        )
        return [
            Instrument(
                instrument_token=int(r["instrument_token"]),
                tradingsymbol=r["tradingsymbol"],
                exchange=r["exchange"],
                tick_size=Decimal(str(r["tick_size"])),
                lot_size=int(r["lot_size"]),
                name=r.get("name") or "",
            )
            for r in rows
            if r.get("instrument_type") == "EQ" and r.get("segment") == exchange
        ]

    def get_index_instruments(self, exchange: str = "NSE") -> list[Instrument]:
        rows: list[dict[str, Any]] = self._call(
            EndpointType.OTHER, "instruments", lambda: self._kite.instruments(exchange)
        )
        return [
            Instrument(
                instrument_token=int(r["instrument_token"]),
                tradingsymbol=r["tradingsymbol"],
                exchange=r["exchange"],
                tick_size=Decimal(str(r["tick_size"])),
                lot_size=int(r["lot_size"]) or 1,
                name=r.get("name") or "",
            )
            for r in rows
            if r.get("segment") == "INDICES"
        ]

    def get_historical(
        self, instrument_token: int, from_dt: datetime, to_dt: datetime, interval: str
    ) -> list[Candle]:
        if interval not in HISTORICAL_INTERVALS:
            raise ValueError(f"interval must be one of {sorted(HISTORICAL_INTERVALS)}")
        rows: list[dict[str, Any]] = self._call(
            EndpointType.HISTORICAL,
            "historical",
            lambda: self._kite.historical_data(instrument_token, from_dt, to_dt, interval),
        )
        return [
            Candle(
                ts=to_ist(r["date"]),
                open=Decimal(str(r["open"])),
                high=Decimal(str(r["high"])),
                low=Decimal(str(r["low"])),
                close=Decimal(str(r["close"])),
                volume=int(r["volume"]),
            )
            for r in rows
        ]

    # ---- orders ------------------------------------------------------------
    def _order_params(self, req: OrderRequest, tag: str) -> dict[str, Any]:
        params: dict[str, Any] = {
            "variety": req.variety.value,
            "exchange": req.exchange,
            "tradingsymbol": req.tradingsymbol,
            "transaction_type": req.side.value,
            "quantity": req.quantity,
            "product": req.product.value,
            "order_type": req.order_type.value,
            "validity": req.validity.value,
            "tag": tag,
        }
        if req.price is not None:
            params["price"] = float(req.price)
        if req.trigger_price is not None:
            params["trigger_price"] = float(req.trigger_price)
        if req.order_type in _MARKET_PROTECTED:
            params["market_protection"] = self.settings.broker.market_protection
        return params

    def _find_order_id_by_tag(self, tag: str) -> str | None:
        for o in self.get_orders():
            if o.tag == tag:
                return o.order_id
        return None

    def place_order(self, request: OrderRequest) -> str:
        self._ensure_orders_enabled()
        tag = request.tag or make_tag(request.strategy)
        params = self._order_params(request, tag)
        order_id = self._call(
            EndpointType.ORDER,
            "place_order",
            lambda: str(self._kite.place_order(**params)),
            already_done=lambda: self._find_order_id_by_tag(tag),
        )
        log.info(
            "order placed",
            extra={
                "order_id": order_id,
                "tag": tag,
                "strategy": request.strategy,
                **{k: v for k, v in params.items() if k != "variety"},
            },
        )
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
        self._ensure_orders_enabled()
        params: dict[str, Any] = {"variety": Variety.REGULAR.value, "order_id": order_id}
        if quantity is not None:
            params["quantity"] = quantity
        if price is not None:
            params["price"] = float(price)
        if trigger_price is not None:
            params["trigger_price"] = float(trigger_price)
        if order_type is not None:
            params["order_type"] = order_type.value
            if order_type in _MARKET_PROTECTED:
                params["market_protection"] = self.settings.broker.market_protection
        # A modify with identical values is idempotent, so plain retries are safe.
        result = self._call(
            EndpointType.ORDER, "modify_order", lambda: str(self._kite.modify_order(**params))
        )
        log.info("order modified", extra=params)
        return result

    def _cancelled_already(self, order_id: str) -> str | None:
        for o in self.get_orders():
            if o.order_id == order_id and o.status is OrderStatus.CANCELLED:
                return order_id
        return None

    def cancel_order(self, order_id: str) -> str:
        self._ensure_orders_enabled()
        result = self._call(
            EndpointType.ORDER,
            "cancel_order",
            lambda: str(self._kite.cancel_order(variety=Variety.REGULAR.value, order_id=order_id)),
            already_done=lambda: self._cancelled_already(order_id),
        )
        log.info("order cancelled", extra={"order_id": order_id})
        return result

    def get_orders(self) -> list[Order]:
        rows: list[dict[str, Any]] = self._call(EndpointType.OTHER, "orders", self._kite.orders)
        return [order_from_kite(r) for r in rows]

    def get_positions(self) -> list[Position]:
        data: dict[str, Any] = self._call(EndpointType.OTHER, "positions", self._kite.positions)
        return [position_from_kite(r) for r in data.get("net", [])]

    def get_margins(self) -> Margins:
        d: dict[str, Any] = self._call(
            EndpointType.OTHER, "margins", lambda: self._kite.margins("equity")
        )
        available = Decimal(str(d.get("net", 0)))
        utilised = Decimal(str((d.get("utilised") or {}).get("debits", 0)))
        return Margins(available=available, utilised=utilised, total=available + utilised)

    # ---- websocket ---------------------------------------------------------
    def _ensure_ticker(self) -> Any:
        with self._ticker_lock:
            if self._ticker is not None:
                return self._ticker
            ticker = self._ticker_factory(self._api_key, self._access_token)
            ticker.on_ticks = self._handle_ticks
            ticker.on_connect = self._handle_connect
            ticker.on_order_update = self._handle_order_update
            ticker.on_close = lambda ws, code, reason: log.warning(
                "ticker closed", extra={"code": code, "reason": reason}
            )
            ticker.on_error = lambda ws, code, reason: log.error(
                "ticker error", extra={"code": code, "reason": reason}
            )
            ticker.on_reconnect = lambda ws, n: log.warning("ticker reconnecting", extra={"n": n})
            ticker.on_noreconnect = lambda ws: log.critical("ticker gave up reconnecting")
            ticker.connect(threaded=True)
            self._ticker = ticker
            return ticker

    def _mode(self, ticker: Any) -> str:
        modes = {"ltp": ticker.MODE_LTP, "quote": ticker.MODE_QUOTE, "full": ticker.MODE_FULL}
        return str(modes[self.settings.broker.ticker_mode])

    def _handle_connect(self, ws: Any, response: Any) -> None:
        tokens = sorted(self._subscribed)
        log.info("ticker connected", extra={"tokens": len(tokens)})
        if tokens:
            ws.subscribe(tokens)
            ws.set_mode(self._mode(ws), tokens)

    def _handle_ticks(self, ws: Any, ticks: list[dict[str, Any]]) -> None:
        for raw in ticks:
            try:
                tick = tick_from_kite(raw)
            except (KeyError, ValueError, TypeError):
                log.exception("bad tick", extra={"raw": raw})
                continue
            for cb in list(self._tick_callbacks):
                try:
                    cb(tick)
                except Exception:
                    log.exception("tick callback failed")

    def _handle_order_update(self, ws: Any, data: dict[str, Any]) -> None:
        try:
            order = order_from_kite(data)
        except (KeyError, ValueError, TypeError):
            log.exception("bad order update", extra={"raw": data})
            return
        for cb in list(self._order_callbacks):
            try:
                cb(order)
            except Exception:
                log.exception("order callback failed")

    def subscribe_ticks(self, tokens: Sequence[int], on_tick: TickCallback) -> None:
        new = [t for t in tokens if t not in self._subscribed]
        self._subscribed.update(tokens)
        if on_tick not in self._tick_callbacks:
            self._tick_callbacks.append(on_tick)
        ticker = self._ensure_ticker()
        if new and ticker.is_connected():
            ticker.subscribe(new)
            ticker.set_mode(self._mode(ticker), new)

    def on_order_update(self, callback: OrderCallback) -> None:
        self._order_callbacks.append(callback)
        self._ensure_ticker()

    def is_ticker_connected(self) -> bool:
        with self._ticker_lock:
            return self._ticker is not None and bool(self._ticker.is_connected())

    def close(self) -> None:
        with self._ticker_lock:
            if self._ticker is not None:
                self._ticker.close()
                self._ticker = None
