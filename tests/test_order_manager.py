"""Trade lifecycles through the order manager with a scripted broker."""

from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal as D
from pathlib import Path
from typing import Any

import pytest

from kite_trader.config import Settings
from kite_trader.intraday.execution.journal import TradeJournal
from kite_trader.intraday.execution.order_manager import OrderManager
from kite_trader.intraday.execution.position_tracker import PositionTracker
from kite_trader.intraday.execution.trade import Leg, TradeState
from kite_trader.intraday.risk.risk_manager import RiskManager
from kite_trader.models import Order, OrderStatus, OrderType, Product, Side, Signal, TradePlan
from tests.conftest import ist
from tests.fake_broker import ScriptedBroker, net_qty

NOW = ist(2026, 12, 4, 9, 35)


class Clock:
    def __init__(self, t: datetime) -> None:
        self.t = t

    def __call__(self) -> datetime:
        return self.t


def make_plan(
    side: Side = Side.BUY,
    qty: int = 10,
    entry: str = "500",
    stop: str = "497",
    target: str = "504.5",
    symbol: str = "INFY",
    **kw: Any,
) -> TradePlan:
    sig = Signal("orb", symbol, side, D(entry), D(stop), D(target), NOW, instrument_token=1)
    return TradePlan(
        signal=sig,
        quantity=qty,
        entry_price=D(entry),
        stop_price=D(stop),
        target_price=D(target),
        risk_rupees=abs(D(entry) - D(stop)) * qty,
        est_charges=D("3"),
        est_net_at_target=D("40"),
        **kw,
    )


class Rig:
    def __init__(self, settings: Settings, tmp_path: Path) -> None:
        self.settings = settings
        self.broker = ScriptedBroker(settings)
        self.clock = Clock(NOW)
        self.journal = TradeJournal(tmp_path / "trades.db")
        self.risk = RiskManager(settings)
        self.om = self.new_om()

    def new_om(self) -> OrderManager:
        return OrderManager(
            self.settings,
            self.broker,
            self.journal,
            clock=self.clock,
            on_rejection=self.risk.record_rejection,
            on_accepted=self.risk.record_accept,
        )

    def sync(self) -> None:
        self.broker.deliver(self.om.on_order_update)

    def open_long(self, **kw: Any) -> Any:
        t = self.om.submit(make_plan(**kw))
        self.sync()
        self.broker.fill("O1", t.planned_qty, kw.get("entry", "500"))
        self.sync()
        return t


@pytest.fixture
def rig(settings: Settings, tmp_path: Path) -> Rig:
    return Rig(settings, tmp_path)


def test_entry_fill_places_stop_and_target(rig: Rig) -> None:
    t = rig.om.submit(make_plan())
    rig.sync()
    assert t.state is TradeState.PENDING_ENTRY
    entry = rig.broker.placed[0]
    assert (entry.order_type, entry.side, entry.price, entry.quantity) == (
        OrderType.LIMIT,
        Side.BUY,
        D("500"),
        10,
    )
    assert entry.product is Product.MIS and entry.strategy == "orb"

    rig.broker.fill("O1", 10, "500")
    rig.sync()
    assert t.state is TradeState.OPEN
    sl, tgt = rig.broker.orders["O2"], rig.broker.orders["O3"]
    assert sl.order_type is OrderType.SL and sl.side is Side.SELL and sl.quantity == 10
    assert sl.trigger_price == D("497")
    assert sl.price == D("495.50")  # 497 x (1 - 0.3%) = 495.509 -> down to tick
    assert tgt.order_type is OrderType.LIMIT and tgt.price == D("504.5") and tgt.quantity == 10


def test_target_hit_closes_and_cancels_stop(rig: Rig, settings: Settings) -> None:
    t = rig.open_long()
    rig.broker.fill("O3", 10, "504.5")
    rig.sync()
    assert t.state is TradeState.CLOSED and t.exit_reason == "target"
    assert "O2" in rig.broker.cancelled
    assert t.realised_gross == D("45")
    pnl = PositionTracker(settings).trade_pnl(t, None)
    assert pnl.charges.total > 0 and pnl.net == D("45") - pnl.charges.total
    assert net_qty(rig.broker, "INFY") == 0


def test_stop_hit_closes_and_cancels_target(rig: Rig) -> None:
    t = rig.open_long()
    rig.broker.fill("O2", 10, "496.9")
    rig.sync()
    assert t.state is TradeState.CLOSED and t.exit_reason == "stop-loss"
    assert "O3" in rig.broker.cancelled
    assert t.realised_gross == D("-31.0")


def test_partial_entry_fill_resizes_protection(rig: Rig) -> None:
    t = rig.om.submit(make_plan())
    rig.sync()
    rig.broker.fill("O1", 4, "500")
    rig.sync()
    assert t.state is TradeState.OPEN and t.open_qty == 4
    assert rig.broker.orders["O2"].quantity == 4 and rig.broker.orders["O3"].quantity == 4
    rig.broker.fill("O1", 6, "500.05")
    rig.sync()
    assert rig.broker.orders["O2"].quantity == 10 and rig.broker.orders["O3"].quantity == 10
    assert t.avg_entry == D("500.03")


def test_partial_target_fill_resizes_stop_then_stop_closes(rig: Rig) -> None:
    t = rig.open_long()
    rig.broker.fill("O3", 6, "504.5")
    rig.sync()
    assert t.state is TradeState.OPEN and t.open_qty == 4
    assert rig.broker.orders["O2"].quantity == 4  # SL shrunk to what is still open
    rig.broker.fill("O2", 4, "496.9")
    rig.sync()
    assert t.state is TradeState.CLOSED
    assert "O3" in rig.broker.cancelled  # unfilled rest of the target
    assert t.realised_gross == D("14.6")  # 6 x 4.5 - 4 x 3.1


def test_entry_rejected_on_place(rig: Rig) -> None:
    rig.broker.reject_next = 1
    t = rig.om.submit(make_plan())
    assert t.state is TradeState.CANCELLED
    assert rig.risk.consecutive_rejections == 1


def test_entry_rejected_by_update(rig: Rig) -> None:
    t = rig.om.submit(make_plan())
    rig.sync()
    assert rig.risk.consecutive_rejections == 0
    rig.broker.reject("O1")
    rig.sync()
    assert t.state is TradeState.CANCELLED and "rejected" in t.note
    assert rig.risk.consecutive_rejections == 1


def test_stop_rejected_exits_immediately_via_target(rig: Rig) -> None:
    t = rig.open_long()
    rig.broker.reject("O2", "trigger price already crossed")
    rig.sync()
    assert t.state is TradeState.EXITING
    assert ("O3", {"quantity": 10, "order_type": OrderType.MARKET}) in rig.broker.modifications
    rig.broker.fill("O3", 10, "499")
    rig.sync()
    assert t.state is TradeState.CLOSED and "stop-loss rejected" in t.exit_reason


def test_breakeven_after_one_r(rig: Rig) -> None:
    t = rig.open_long(breakeven_after_r=D("1"))
    rig.om.on_price("INFY", D("502.5"))  # 0.83R: nothing yet
    assert not t.breakeven_done
    rig.om.on_price("INFY", D("503"))  # 1R
    be = rig.om.breakeven_price(t)
    assert be is not None and D("500") < be < D("501")
    assert t.breakeven_done and t.stop_price == be
    oid, changes = rig.broker.modifications[-1]
    assert oid == "O2" and changes["trigger_price"] == be
    assert rig.broker.orders["O3"].status.is_open  # target untouched: both legs stay live


def test_time_stop(rig: Rig) -> None:
    t = rig.open_long(time_stop_minutes=20)
    rig.om.tick(NOW + timedelta(minutes=19))
    assert t.state is TradeState.OPEN
    rig.om.tick(NOW + timedelta(minutes=20))
    assert t.state is TradeState.EXITING and t.exit_reason == "time stop 20m"
    assert rig.broker.orders["O3"].order_type is OrderType.MARKET
    assert rig.broker.orders["O2"].status.is_open  # SL protects until the exit fills


def test_unfilled_entry_expires(rig: Rig) -> None:
    t = rig.om.submit(make_plan(entry_valid_until=NOW + timedelta(minutes=2)))
    rig.sync()
    rig.om.tick(NOW + timedelta(minutes=2))
    rig.sync()
    assert t.state is TradeState.CANCELLED and "O1" in rig.broker.cancelled


def test_overfill_is_corrected(rig: Rig) -> None:
    t = rig.open_long()
    rig.broker.fill("O3", 10, "504.5")  # target and stop both fill before
    rig.broker.fill("O2", 10, "497")  # either update arrives
    rig.sync()
    fix = rig.broker.placed[-1]
    assert fix.order_type is OrderType.MARKET and fix.side is Side.BUY and fix.quantity == 10
    fix_id = f"O{len(rig.broker.placed)}"
    rig.broker.fill(fix_id, 10, "497.5")
    rig.sync()
    assert t.state is TradeState.CLOSED and net_qty(rig.broker, "INFY") == 0


def test_update_before_place_returns_is_not_lost(rig: Rig) -> None:
    early = Order(
        "O1",
        "INFY",
        "NSE",
        Side.BUY,
        OrderType.LIMIT,
        Product.MIS,
        10,
        OrderStatus.COMPLETE,
        price=D("500"),
        filled_quantity=10,
        average_price=D("500"),
    )
    rig.om.on_order_update(early)  # e.g. paper fill notified inside place_order
    t = rig.om.submit(make_plan())
    assert t.state is TradeState.OPEN and t.entry_filled == 10
    rig.sync()  # the broker's own (stale) OPEN update changes nothing
    assert t.entry_filled == 10 and rig.broker.orders["O2"].order_type is OrderType.SL


def test_restart_recovers_and_reconciles(rig: Rig) -> None:
    t = rig.open_long()
    rig.broker.fill("O3", 10, "504.5")  # target fills while we are down
    rig.broker.queue.clear()
    om2 = rig.new_om()
    om2.restore(rig.journal.load_day(NOW.date()))
    restored = om2.trades[t.trade_id]
    assert restored.state is TradeState.OPEN and restored.open_qty == 10
    om2.poll()
    assert restored.state is TradeState.CLOSED and restored.realised_gross == D("45")
    assert "O2" in rig.broker.cancelled


def test_flatten_all_exits_open_and_cancels_pending(rig: Rig) -> None:
    t_open = rig.open_long()
    t_pending = rig.om.submit(make_plan(symbol="TCS"))
    rig.sync()
    rig.om.flatten_all("kill: test")
    rig.sync()
    assert t_open.state is TradeState.EXITING
    assert rig.broker.orders["O3"].order_type is OrderType.MARKET
    assert t_pending.state is TradeState.CANCELLED


def test_partial_profit_leg(rig: Rig) -> None:
    t = rig.open_long(partial_target_price=D("502"), partial_fraction=D("0.5"))
    legs = {lo.leg: rig.broker.orders[oid] for oid, lo in t.legs.items()}
    assert legs[Leg.STOP].quantity == 10
    assert legs[Leg.PARTIAL].price == D("502") and legs[Leg.PARTIAL].quantity == 5
    assert legs[Leg.TARGET].price == D("504.5") and legs[Leg.TARGET].quantity == 5
    rig.broker.fill(legs[Leg.PARTIAL].order_id, 5, "502")
    rig.sync()
    assert t.open_qty == 5 and rig.broker.orders[legs[Leg.STOP].order_id].quantity == 5
    assert rig.broker.orders[legs[Leg.TARGET].order_id].quantity == 5


def test_journal_round_trip(rig: Rig) -> None:
    t = rig.open_long(breakeven_after_r=D("1"), time_stop_minutes=5)
    (loaded,) = rig.journal.load_day(NOW.date())
    assert loaded.to_json() == t.to_json()
