"""PaperBroker fill model, charges, persistence and emergency exit."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Sequence
from datetime import datetime
from decimal import Decimal as D
from pathlib import Path

import pytest

from kite_trader.broker.base import (
    Broker,
    OrderCallback,
    OrderRejectedError,
    TickCallback,
)
from kite_trader.broker.paper_broker import PaperBroker
from kite_trader.config import Settings
from kite_trader.costs.charges import leg_charges
from kite_trader.models import (
    Candle,
    Instrument,
    Margins,
    Order,
    OrderRequest,
    OrderStatus,
    OrderType,
    Position,
    Quote,
    Side,
    Tick,
)
from tests.conftest import ist

KEY = "NSE:INFY"
TOKEN = 408065


class FakeData(Broker):
    """Read-only market data. Any order call fails the test."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.ltp: dict[str, D] = {}
        self.tick_cb: TickCallback | None = None

    def get_ltp(self, symbols: Sequence[str]) -> dict[str, D]:
        return {s: self.ltp[s] for s in symbols if s in self.ltp}

    def get_quote(self, symbols: Sequence[str]) -> dict[str, Quote]:
        return {}

    def get_historical(
        self, instrument_token: int, from_dt: datetime, to_dt: datetime, interval: str
    ) -> list[Candle]:
        return []

    def subscribe_ticks(self, tokens: Sequence[int], on_tick: TickCallback) -> None:
        self.tick_cb = on_tick

    def get_instruments(self, exchange: str = "NSE") -> list[Instrument]:
        return []

    def place_order(self, request: OrderRequest) -> str:
        raise AssertionError("paper broker must never send orders")

    def modify_order(self, order_id: str, **kw: object) -> str:
        raise AssertionError("paper broker must never send orders")

    def cancel_order(self, order_id: str) -> str:
        raise AssertionError("paper broker must never send orders")

    def get_orders(self) -> list[Order]:
        return []

    def get_positions(self) -> list[Position]:
        return []

    def get_margins(self) -> Margins:
        raise NotImplementedError

    def on_order_update(self, callback: OrderCallback) -> None:
        raise AssertionError("paper must not listen to live order updates")


NOW = ist(2026, 12, 4, 9, 35)


@pytest.fixture
def data(settings: Settings) -> FakeData:
    return FakeData(settings)


@pytest.fixture
def paper(settings: Settings, data: FakeData, tmp_path: Path) -> Iterator[PaperBroker]:
    b = PaperBroker(settings, data, db_path=tmp_path / "paper.db", clock=lambda: NOW)
    yield b
    b.close()


def buy_limit(price: str, qty: int = 10) -> OrderRequest:
    return OrderRequest("INFY", Side.BUY, qty, "orb", price=D(price), instrument_token=TOKEN)


def test_resting_limit_buy_fills_at_limit_when_ltp_crosses(
    paper: PaperBroker, data: FakeData
) -> None:
    data.ltp[KEY] = D("101")
    oid = paper.place_order(buy_limit("100"))
    assert paper.get_orders()[0].status is OrderStatus.OPEN
    paper.on_price(KEY, D("100.05"))
    assert paper.get_orders()[0].status is OrderStatus.OPEN
    paper.on_price(KEY, D("99.90"))
    (o,) = paper.get_orders()
    assert o.order_id == oid and o.status is OrderStatus.COMPLETE
    assert o.average_price == D("100")


def test_marketable_limit_fills_at_ltp(paper: PaperBroker, data: FakeData) -> None:
    data.ltp[KEY] = D("99.50")
    paper.place_order(buy_limit("100"))
    assert paper.get_orders()[0].average_price == D("99.50")


def test_sl_sell_triggers_with_slippage(paper: PaperBroker, data: FakeData) -> None:
    data.ltp[KEY] = D("99.50")
    paper.place_order(buy_limit("100"))  # long 10 @ 99.50
    sl = OrderRequest(
        "INFY", Side.SELL, 10, "orb", OrderType.SL, price=D("94.50"), trigger_price=D("95")
    )
    paper.place_order(sl)
    paper.on_price(KEY, D("95.05"))
    assert paper.get_orders()[1].status is OrderStatus.TRIGGER_PENDING
    paper.on_price(KEY, D("95.00"))
    o = paper.get_orders()[1]
    # 95 * (1 - 0.05%) = 94.9525 -> rounded down to tick (against us) = 94.95
    assert o.status is OrderStatus.COMPLETE and o.average_price == D("94.95")


def test_sl_gap_fills_at_worse_ltp(paper: PaperBroker, data: FakeData) -> None:
    data.ltp[KEY] = D("100")
    paper.place_order(
        OrderRequest("INFY", Side.SELL, 10, "orb", OrderType.SLM, trigger_price=D("95"))
    )
    paper.on_price(KEY, D("94.00"))  # gapped through the trigger
    # 94 * 0.9995 = 93.953 -> 93.95
    assert paper.get_orders()[0].average_price == D("93.95")


def test_sl_already_crossed_is_rejected(paper: PaperBroker, data: FakeData) -> None:
    data.ltp[KEY] = D("94")
    with pytest.raises(OrderRejectedError, match="already crossed"):
        paper.place_order(
            OrderRequest("INFY", Side.SELL, 10, "orb", OrderType.SLM, trigger_price=D("95"))
        )
    assert paper.get_orders()[0].status is OrderStatus.REJECTED


def test_charges_applied_and_pnl(settings: Settings, paper: PaperBroker, data: FakeData) -> None:
    data.ltp[KEY] = D("100")
    paper.place_order(buy_limit("100"))
    paper.place_order(OrderRequest("INFY", Side.SELL, 10, "orb", price=D("102")))  # rests
    paper.on_price(KEY, D("102.10"))  # crosses: resting sell fills at its limit, 102
    buy_c = leg_charges(D("1000"), Side.BUY, settings.charges).total
    sell_c = leg_charges(D("1020"), Side.SELL, settings.charges).total
    fills = paper.get_fills()
    assert [f.charges for f in fills] == [buy_c, sell_c]
    (pos,) = paper.get_positions()
    assert pos.quantity == 0
    assert pos.realised == D("20")
    assert pos.net_pnl == D("20") - buy_c - sell_c
    m = paper.get_margins()
    assert m.total == settings.capital + pos.net_pnl and m.utilised == 0


def test_persisted_and_restored(
    settings: Settings, paper: PaperBroker, data: FakeData, tmp_path: Path
) -> None:
    data.ltp[KEY] = D("100")
    paper.place_order(buy_limit("100"))
    paper.place_order(
        OrderRequest("INFY", Side.SELL, 10, "orb", OrderType.SLM, trigger_price=D("95"))
    )
    db = tmp_path / "paper.db"
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 2
        price, charges = conn.execute("SELECT price, charges_total FROM fills").fetchone()
    assert D(price) == D("100") and D(charges) > 0

    restored = PaperBroker(settings, data, db_path=db, clock=lambda: NOW)
    (pos,) = restored.get_positions()
    assert pos.quantity == 10 and pos.average_price == D("100")
    open_orders = [o for o in restored.get_orders() if o.status.is_open]
    assert len(open_orders) == 1 and open_orders[0].order_type is OrderType.SLM
    restored.close()


def test_exit_all_cancels_stops_then_flattens(paper: PaperBroker, data: FakeData) -> None:
    data.ltp[KEY] = D("100")
    paper.place_order(buy_limit("100"))
    paper.place_order(
        OrderRequest("INFY", Side.SELL, 10, "orb", OrderType.SLM, trigger_price=D("95"))
    )
    data.ltp[KEY] = D("101")
    exit_ids = paper.exit_all_positions()
    assert len(exit_ids) == 1
    orders = {o.order_id: o for o in paper.get_orders()}
    assert [o.status for o in orders.values()].count(OrderStatus.CANCELLED) == 1
    exit_order = orders[exit_ids[0]]
    # Sell limit 0.3% through LTP: 101 * 0.997 = 100.697 -> 100.65; marketable so fills at LTP.
    assert exit_order.price == D("100.65")
    assert exit_order.average_price == D("101")
    assert paper.get_positions()[0].quantity == 0


def test_ticks_fill_orders_and_callbacks_fire(paper: PaperBroker, data: FakeData) -> None:
    data.ltp[KEY] = D("101")
    updates: list[Order] = []
    seen: list[Tick] = []
    paper.on_order_update(updates.append)
    paper.subscribe_ticks([TOKEN], seen.append)
    paper.place_order(buy_limit("100"))
    assert data.tick_cb is not None
    data.tick_cb(Tick(TOKEN, D("99.95"), NOW))
    assert seen and [u.status for u in updates] == [OrderStatus.OPEN, OrderStatus.COMPLETE]


def test_modify_and_cancel(paper: PaperBroker, data: FakeData) -> None:
    data.ltp[KEY] = D("101")
    oid = paper.place_order(buy_limit("100"))
    paper.modify_order(oid, price=D("101.00"))  # now marketable -> fills
    assert paper.get_orders()[0].status is OrderStatus.COMPLETE
    with pytest.raises(OrderRejectedError, match="COMPLETE"):
        paper.cancel_order(oid)
    oid2 = paper.place_order(buy_limit("90"))
    paper.cancel_order(oid2)
    assert paper.get_orders()[1].status is OrderStatus.CANCELLED
