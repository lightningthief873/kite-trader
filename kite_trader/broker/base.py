"""Abstract broker interface shared by the LIVE and PAPER implementations."""

from __future__ import annotations

import logging
import re
import secrets
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from datetime import datetime
from decimal import Decimal

from kite_trader.config import Settings
from kite_trader.models import (
    Candle,
    Instrument,
    Margins,
    Order,
    OrderRequest,
    OrderType,
    Position,
    Product,
    Quote,
    Side,
    Tick,
)
from kite_trader.utils.ticks import Rounding, round_to_tick

log = logging.getLogger(__name__)

TickCallback = Callable[[Tick], None]
OrderCallback = Callable[[Order], None]

HISTORICAL_INTERVALS = frozenset(
    {"minute", "3minute", "5minute", "10minute", "15minute", "30minute", "60minute", "day"}
)
EXIT_ALL_STRATEGY = "exitall"
_TAG_MAX = 20  # Kite tag limit
_NONCE_LEN = 6


class BrokerError(Exception):
    """Base class for broker failures that strategy code may handle."""


class OrderRejectedError(BrokerError):
    """The broker refused the order or modification. Never retried."""


class OrdersDisabledError(BrokerError):
    """Order placement attempted on a broker that is not allowed to place orders."""


class BrokerNetworkError(BrokerError):
    """Network failure that persisted after retries."""


class BrokerAuthError(BrokerError):
    """Access token invalid or expired: run the daily login again."""


def make_tag(strategy: str) -> str:
    """Order tag: alphanumeric strategy name + random nonce, at most 20 chars.

    The strategy prefix gives traceability; the nonce makes each order's tag unique,
    which lets the live broker detect whether an order that timed out actually went in.
    """
    clean = re.sub(r"[^A-Za-z0-9]", "", strategy) or "order"
    return clean[: _TAG_MAX - _NONCE_LEN] + secrets.token_hex(_NONCE_LEN // 2)


class Broker(ABC):
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    # ---- market data -------------------------------------------------------
    @abstractmethod
    def get_ltp(self, symbols: Sequence[str]) -> dict[str, Decimal]:
        """Last traded price keyed by ``EXCHANGE:SYMBOL``."""

    @abstractmethod
    def get_quote(self, symbols: Sequence[str]) -> dict[str, Quote]:
        """Full quote keyed by ``EXCHANGE:SYMBOL``."""

    @abstractmethod
    def get_historical(
        self, instrument_token: int, from_dt: datetime, to_dt: datetime, interval: str
    ) -> list[Candle]: ...

    @abstractmethod
    def subscribe_ticks(self, tokens: Sequence[int], on_tick: TickCallback) -> None: ...

    @abstractmethod
    def get_instruments(self, exchange: str = "NSE") -> list[Instrument]:
        """Tradable cash-equity (EQ) instruments of ``exchange``."""

    # ---- orders ------------------------------------------------------------
    def get_index_instruments(self, exchange: str = "NSE") -> list[Instrument]:
        """Index instruments (segment INDICES) of ``exchange``: data only, not tradable."""
        raise NotImplementedError(f"{type(self).__name__} has no index instrument list")

    @abstractmethod
    def place_order(self, request: OrderRequest) -> str:
        """Place an order and return its order id."""

    @abstractmethod
    def modify_order(
        self,
        order_id: str,
        *,
        quantity: int | None = None,
        price: Decimal | None = None,
        trigger_price: Decimal | None = None,
        order_type: OrderType | None = None,
    ) -> str: ...

    @abstractmethod
    def cancel_order(self, order_id: str) -> str: ...

    @abstractmethod
    def get_orders(self) -> list[Order]: ...

    @abstractmethod
    def get_positions(self) -> list[Position]: ...

    @abstractmethod
    def get_margins(self) -> Margins: ...

    @abstractmethod
    def on_order_update(self, callback: OrderCallback) -> None: ...

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release connections (ticker etc.)."""

    def is_ticker_connected(self) -> bool:
        """Live-data websocket status (used by the disconnect kill switch)."""
        return True

    # ---- shared emergency helpers -----------------------------------------
    def cancel_all_open_orders(self) -> list[str]:
        """Best effort: cancel every open order; failures are logged, not raised."""
        cancelled: list[str] = []
        for order in self.get_orders():
            if not order.status.is_open:
                continue
            try:
                cancelled.append(self.cancel_order(order.order_id))
            except Exception:
                log.exception("cancel failed during cancel_all", extra={"order_id": order.order_id})
        return cancelled

    def exit_all_positions(self) -> list[str]:
        """Cancel all open orders, then flatten every open MIS position.

        Orders are cancelled FIRST so a resting stop-loss cannot fire after the exit
        and open a reverse position. Exits use marketable LIMIT orders priced
        ``exit_limit_buffer_pct`` through the LTP. Returns the exit order ids.
        """
        self.cancel_all_open_orders()
        open_positions = [
            p for p in self.get_positions() if p.quantity != 0 and p.product is Product.MIS
        ]
        if not open_positions:
            return []
        ltps = self.get_ltp([p.key for p in open_positions])
        buffer = self.settings.broker.exit_limit_buffer_pct / Decimal(100)
        order_ids: list[str] = []
        for pos in open_positions:
            side = Side.SELL if pos.quantity > 0 else Side.BUY
            ltp = ltps.get(pos.key, pos.last_price)
            if side is Side.SELL:
                price = round_to_tick(ltp * (1 - buffer), direction=Rounding.DOWN)
            else:
                price = round_to_tick(ltp * (1 + buffer), direction=Rounding.UP)
            request = OrderRequest(
                tradingsymbol=pos.tradingsymbol,
                exchange=pos.exchange,
                side=side,
                quantity=abs(pos.quantity),
                strategy=EXIT_ALL_STRATEGY,
                price=price,
                instrument_token=pos.instrument_token,
            )
            try:
                order_ids.append(self.place_order(request))
            except Exception:
                log.exception("exit order failed", extra={"symbol": pos.tradingsymbol})
        return order_ids
