"""KiteBroker against a mocked KiteConnect: no network."""

from __future__ import annotations

from decimal import Decimal as D
from typing import Any
from unittest.mock import MagicMock

import pytest
import requests
from kiteconnect import exceptions as kex

from kite_trader.broker.base import (
    BrokerAuthError,
    BrokerNetworkError,
    OrderRejectedError,
    OrdersDisabledError,
)
from kite_trader.broker.factory import create_broker
from kite_trader.broker.kite_broker import KiteBroker, parse_status
from kite_trader.broker.paper_broker import PaperBroker
from kite_trader.broker.rate_limiter import RateLimiter
from kite_trader.config import ConfigError, Settings
from kite_trader.models import Order, OrderRequest, OrderStatus, OrderType, Side


def kite_order(**over: Any) -> dict[str, Any]:
    base = {
        "order_id": "OID1",
        "tradingsymbol": "INFY",
        "exchange": "NSE",
        "transaction_type": "BUY",
        "order_type": "LIMIT",
        "product": "MIS",
        "quantity": 5,
        "status": "OPEN",
        "price": 1500.0,
        "trigger_price": 0,
        "filled_quantity": 0,
        "average_price": 0,
        "tag": "s1abc123",
        "order_timestamp": "2026-12-04 09:31:00",
        "instrument_token": 408065,
    }
    base.update(over)
    return base


class Harness:
    def __init__(self, settings: Settings, enable: bool = True) -> None:
        self.kite = MagicMock()
        self.sleeps: list[float] = []
        self.ticker = MagicMock()
        self.ticker.is_connected.return_value = False
        limiter = RateLimiter.from_settings(
            settings.broker.rate_limits, clock=lambda: 0.0, sleep=lambda s: None
        )
        self.broker = KiteBroker(
            settings,
            "access",
            enable_live_orders=enable,
            kite=self.kite,
            ticker_factory=lambda k, t: self.ticker,
            limiter=limiter,
            sleep=self.sleeps.append,
        )


def limit_buy(**over: Any) -> OrderRequest:
    kw: dict[str, Any] = {
        "tradingsymbol": "INFY",
        "side": Side.BUY,
        "quantity": 5,
        "strategy": "orb_v1",
        "price": D("1500.05"),
    }
    kw.update(over)
    return OrderRequest(**kw)


def test_limit_order_params_and_tag(live_settings: Settings) -> None:
    h = Harness(live_settings)
    h.kite.place_order.return_value = "OID1"
    assert h.broker.place_order(limit_buy()) == "OID1"
    kw = h.kite.place_order.call_args.kwargs
    assert kw["order_type"] == "LIMIT"
    assert kw["product"] == "MIS"
    assert kw["price"] == 1500.05
    assert "market_protection" not in kw
    assert kw["tag"].startswith("orbv1") and len(kw["tag"]) <= 20


def test_market_order_gets_market_protection(live_settings: Settings) -> None:
    h = Harness(live_settings)
    h.kite.place_order.return_value = "OID2"
    h.broker.place_order(limit_buy(order_type=OrderType.MARKET, price=None))
    assert h.kite.place_order.call_args.kwargs["market_protection"] == -1


def test_retries_network_error_then_succeeds(live_settings: Settings) -> None:
    h = Harness(live_settings)
    h.kite.place_order.side_effect = [requests.ConnectionError("down"), "OID3"]
    h.kite.orders.return_value = []  # first attempt did not reach Kite
    assert h.broker.place_order(limit_buy()) == "OID3"
    assert h.kite.place_order.call_count == 2
    assert h.sleeps == [0.5]


def test_timeout_after_order_reached_kite_is_not_resent(live_settings: Settings) -> None:
    h = Harness(live_settings)
    sent: dict[str, str] = {}

    def place(**kw: Any) -> str:
        sent["tag"] = kw["tag"]
        raise requests.ReadTimeout("slow")

    h.kite.place_order.side_effect = place
    h.kite.orders.side_effect = lambda: [kite_order(order_id="OID9", tag=sent["tag"])]
    assert h.broker.place_order(limit_buy()) == "OID9"
    assert h.kite.place_order.call_count == 1


def test_rejection_is_never_retried(live_settings: Settings) -> None:
    h = Harness(live_settings)
    h.kite.place_order.side_effect = kex.OrderException("Insufficient funds")
    with pytest.raises(OrderRejectedError, match="Insufficient"):
        h.broker.place_order(limit_buy())
    assert h.kite.place_order.call_count == 1
    assert h.sleeps == []


def test_network_retries_exhausted(live_settings: Settings) -> None:
    h = Harness(live_settings)
    h.kite.place_order.side_effect = kex.NetworkException("OMS down")
    h.kite.orders.return_value = []
    with pytest.raises(BrokerNetworkError):
        h.broker.place_order(limit_buy())
    assert h.kite.place_order.call_count == 3
    assert h.sleeps == [0.5, 1.0]


def test_token_error_maps_to_auth_error(live_settings: Settings) -> None:
    h = Harness(live_settings)
    h.kite.positions.side_effect = kex.TokenException("expired")
    with pytest.raises(BrokerAuthError):
        h.broker.get_positions()


def test_orders_disabled_without_live_mode_or_flag(
    settings: Settings, live_settings: Settings
) -> None:
    for s, enable in ((settings, True), (live_settings, False)):
        h = Harness(s, enable=enable)
        with pytest.raises(OrdersDisabledError):
            h.broker.place_order(limit_buy())
        with pytest.raises(OrdersDisabledError):
            h.broker.cancel_order("x")
        h.kite.place_order.assert_not_called()


def test_cancel_retry_detects_already_cancelled(live_settings: Settings) -> None:
    h = Harness(live_settings)
    h.kite.cancel_order.side_effect = requests.ReadTimeout("slow")
    h.kite.orders.return_value = [kite_order(status="CANCELLED")]
    assert h.broker.cancel_order("OID1") == "OID1"
    assert h.kite.cancel_order.call_count == 1


def test_read_mappings(settings: Settings) -> None:
    h = Harness(settings, enable=False)
    h.kite.ltp.return_value = {"NSE:INFY": {"instrument_token": 408065, "last_price": 1500.1}}
    assert h.broker.get_ltp(["NSE:INFY"]) == {"NSE:INFY": D("1500.1")}
    h.kite.positions.return_value = {
        "net": [
            {
                "tradingsymbol": "INFY",
                "exchange": "NSE",
                "product": "MIS",
                "quantity": -5,
                "average_price": 1500.0,
                "last_price": 1490.0,
                "realised": 0,
                "unrealised": 50.0,
            }
        ]
    }
    (pos,) = h.broker.get_positions()
    assert pos.quantity == -5 and pos.unrealised == D("50.0")
    h.kite.margins.return_value = {"net": 9500.5, "utilised": {"debits": 499.5}}
    m = h.broker.get_margins()
    assert m.available == D("9500.5") and m.total == D("10000.0")
    h.kite.orders.return_value = [kite_order(status="TRIGGER PENDING", order_type="SL")]
    (o,) = h.broker.get_orders()
    assert o.status is OrderStatus.TRIGGER_PENDING and o.placed_at is not None


def test_parse_status() -> None:
    assert parse_status("VALIDATION PENDING") is OrderStatus.PENDING
    assert parse_status("CANCELLED AMO") is OrderStatus.CANCELLED
    assert parse_status("COMPLETE") is OrderStatus.COMPLETE


def test_ticks_and_order_updates_via_ticker(settings: Settings) -> None:
    h = Harness(settings, enable=False)
    ticks: list[Any] = []
    updates: list[Order] = []
    h.broker.subscribe_ticks([408065], ticks.append)
    h.broker.on_order_update(updates.append)
    h.ticker.connect.assert_called_once_with(threaded=True)

    h.ticker.on_connect(h.ticker, {})
    h.ticker.subscribe.assert_called_with([408065])
    h.ticker.on_ticks(h.ticker, [{"instrument_token": 408065, "last_price": 1501.25}])
    assert ticks[0].last_price == D("1501.25")
    h.ticker.on_order_update(h.ticker, kite_order(status="COMPLETE"))
    assert updates[0].status is OrderStatus.COMPLETE


def test_factory_mode_rules(settings: Settings, live_settings: Settings, tmp_path: Any) -> None:
    with pytest.raises(ConfigError, match="--live"):
        create_broker(live_settings, "tok", live_flag=False)
    s = settings.model_copy(
        update={"paper": settings.paper.model_copy(update={"db_path": tmp_path / "p.db"})}
    )
    broker = create_broker(s, "tok", live_flag=True)  # PAPER wins over the flag
    assert isinstance(broker, PaperBroker)
    broker.close()
    live = create_broker(live_settings, "tok", live_flag=True)
    assert isinstance(live, KiteBroker) and live.orders_enabled
