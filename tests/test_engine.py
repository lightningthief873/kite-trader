"""Engine timeline, kill switches, target lock and a full PAPER day end to end."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from datetime import datetime, timedelta
from decimal import Decimal as D
from pathlib import Path
from typing import Any

import pytest

from kite_trader.broker.paper_broker import PaperBroker
from kite_trader.config import Settings
from kite_trader.data.universe import Universe, UniverseMember
from kite_trader.intraday.engine import Engine
from kite_trader.intraday.execution.journal import TradeJournal
from kite_trader.intraday.execution.trade import Leg, TradeState
from kite_trader.models import Instrument, OrderType, Tick
from tests.conftest import ist
from tests.fake_broker import ScriptedBroker, net_qty
from tests.market import stats
from tests.test_order_manager import Clock, make_plan
from tests.test_paper_broker import FakeData

TOKEN = 1
INFY = Instrument(TOKEN, "INFY")


def tmp_settings(settings: Settings, tmp_path: Path, **top: Any) -> Settings:
    return settings.model_copy(
        update={
            "execution": settings.execution.model_copy(
                update={"report_dir": tmp_path / "reports", "journal_db": tmp_path / "t.db"}
            ),
            "scan": settings.scan.model_copy(update={"output_dir": tmp_path / "scans"}),
            "paper": settings.paper.model_copy(update={"db_path": tmp_path / "paper.db"}),
            **top,
        }
    )


def universe(atr5: str = "1.5") -> Universe:
    st = replace(stats(TOKEN, "INFY", "500", "10"), atr_5m=D(atr5))
    return Universe(members=[UniverseMember(INFY, st)])


class Rig:
    def __init__(self, settings: Settings, tmp_path: Path, t: datetime) -> None:
        self.broker = ScriptedBroker(settings)
        self.clock = Clock(t)
        self.engine = Engine(
            settings,
            self.broker,
            universe(),
            scanners=[],
            strategies=[],
            journal=TradeJournal(tmp_path / "t.db"),
            clock=self.clock,
        )
        self.engine.subscribe()

    def pump(self) -> None:
        self.broker.deliver()
        self.engine.drain()

    def step(self, t: datetime) -> None:
        self.clock.t = t
        self.pump()
        self.engine.step(t)
        self.pump()

    def price(self, p: str) -> None:
        self.engine.handle_tick(Tick(TOKEN, D(p), self.clock.t))

    def open_long(self, **kw: Any) -> Any:
        t = self.engine.om.submit(make_plan(**kw))
        self.pump()
        self.broker.fill("O1", t.planned_qty, "500")
        self.pump()
        self.price("500")
        return t


@pytest.fixture
def rig(settings: Settings, tmp_path: Path) -> Rig:
    return Rig(tmp_settings(settings, tmp_path), tmp_path, ist(2026, 12, 4, 9, 40))


def test_kill_switch_at_1030(rig: Rig) -> None:
    t = rig.open_long()
    rig.step(ist(2026, 12, 4, 10, 29, 59))
    assert not rig.engine.risk.halted
    rig.step(ist(2026, 12, 4, 10, 30))
    assert rig.engine.risk.halted and "hard stop" in rig.engine.risk.halt_reason
    assert rig.broker.orders["O3"].order_type is OrderType.MARKET  # exit with protection
    rig.broker.fill("O3", 10, "500.5")
    rig.step(ist(2026, 12, 4, 10, 30, 1))
    assert t.state is TradeState.CLOSED and rig.engine.is_done(rig.clock.t)
    report = rig.engine.finish()
    assert "hard stop" in report["halt_reason"] and report["open_positions"] == 0
    assert report["trades"][0]["exit_reason"].startswith("kill: hard stop")


def test_daily_loss_breach_kills(settings: Settings, tmp_path: Path) -> None:
    s = tmp_settings(settings, tmp_path, daily_max_loss=D("20"), risk_per_trade_rupees=D("10"))
    rig = Rig(s, tmp_path, ist(2026, 12, 4, 9, 40))
    rig.open_long()
    rig.price("499")  # -10 gross, ~-5.3 charges (paid + est. exit) -> ~-15.3 net: OK
    rig.step(ist(2026, 12, 4, 9, 41))
    assert not rig.engine.risk.halted
    rig.price("498.5")  # -15 gross -> ~-20.3 net: breach
    rig.step(ist(2026, 12, 4, 9, 42))
    assert rig.engine.risk.halted and "daily max loss" in rig.engine.risk.halt_reason
    assert rig.broker.orders["O3"].order_type is OrderType.MARKET


def test_net_target_lock_trails_and_blocks_entries(settings: Settings, tmp_path: Path) -> None:
    s = tmp_settings(settings, tmp_path, daily_net_target=D("10"))
    rig = Rig(s, tmp_path, ist(2026, 12, 4, 9, 40))
    t = rig.open_long()
    rig.price("502.5")  # +25 gross, ~+20 net
    rig.step(ist(2026, 12, 4, 9, 41))
    assert rig.engine.risk.target_locked
    assert t.breakeven_done and t.stop_price > D("500")  # trailed to breakeven + costs
    decision = rig.engine.risk.can_enter(
        make_plan(symbol="TCS"), rig.engine.om.trades.values(), rig.engine.pnl().total, rig.clock.t
    )
    assert not decision.ok and "target" in decision.reason
    assert not rig.engine.risk.halted  # open winner keeps running with its stop


def test_entries_cancelled_at_1025(rig: Rig) -> None:
    t = rig.engine.om.submit(make_plan())
    rig.pump()
    rig.step(ist(2026, 12, 4, 10, 24, 59))
    assert t.state is TradeState.PENDING_ENTRY
    rig.step(ist(2026, 12, 4, 10, 25))
    assert t.state is TradeState.CANCELLED


def test_websocket_down_with_open_position_kills(rig: Rig) -> None:
    rig.open_long()
    rig.broker.connected = False
    rig.step(ist(2026, 12, 4, 9, 41))
    rig.step(ist(2026, 12, 4, 9, 41, 29))
    assert not rig.engine.risk.halted
    rig.step(ist(2026, 12, 4, 9, 41, 30))
    assert rig.engine.risk.halted and "disconnected" in rig.engine.risk.halt_reason


def test_three_rejections_kill(rig: Rig) -> None:
    rig.broker.reject_next = 3
    for sym in ("A", "B", "C"):
        assert rig.engine.om.submit(make_plan(symbol=sym)).state is TradeState.CANCELLED
    rig.step(ist(2026, 12, 4, 9, 41))
    assert rig.engine.risk.halted and "rejections" in rig.engine.risk.halt_reason


def test_kill_backstop_flattens_at_broker_level(rig: Rig) -> None:
    t = rig.open_long()
    rig.broker.ltp["NSE:INFY"] = D("500")
    rig.engine.kill("test", rig.clock.t)
    rig.pump()
    # The MARKET exit never fills (e.g. exchange issue)...
    rig.step(rig.clock.t + timedelta(seconds=16))
    exit_req = rig.broker.placed[-1]
    assert exit_req.strategy == "exitall" and exit_req.side.value == "SELL"
    exit_id = f"O{len(rig.broker.placed)}"
    assert t.legs[exit_id].leg is Leg.EXIT  # adopted by the order manager
    rig.broker.fill(exit_id, 10, "499.5")
    rig.pump()
    assert t.state is TradeState.CLOSED and net_qty(rig.broker, "INFY") == 0


def test_eod_report_contents(rig: Rig) -> None:
    rig.open_long()
    rig.broker.fill("O3", 10, "504.5")
    rig.pump()
    r = rig.engine.finish()
    assert r["gross_pnl"] == "45.00"
    assert set(r["charges"]) == {"brokerage", "stt", "txn", "sebi", "gst", "stamp"}
    assert D(r["net_pnl"]) == D("45") - D(r["charges_total"])
    assert r["daily_net_target"] == "60.00" and r["target_met"] is False
    assert (Path(rig.engine.settings.execution.report_dir) / "2026-12-04.json").exists()


# ------------------------------------------------------------------ full PAPER day


class TickFeed:
    """Drives a PaperBroker + Engine with ticks: OR 498-502 from 09:15, then a breakout."""

    def __init__(self, settings: Settings, tmp_path: Path) -> None:
        self.data = FakeData(settings)
        self.paper = PaperBroker(
            settings, self.data, db_path=tmp_path / "paper.db", clock=self.now, restore=False
        )
        self.paper.register_instrument(TOKEN, "NSE:INFY")
        self.t = ist(2026, 12, 4, 9, 14)
        self.vol = 0
        self.engine = Engine(
            settings,
            self.paper,
            universe(),
            names=["orb"],
            journal=TradeJournal(tmp_path / "t.db"),
            clock=self.now,
        )
        self.engine.subscribe()

    def now(self) -> datetime:
        return self.t

    def tick(self, t: datetime, price: str, vol: int = 5_000) -> None:
        self.t = t
        self.vol += vol
        p = D(price)
        self.data.ltp["NSE:INFY"] = p
        assert self.data.tick_cb is not None
        self.data.tick_cb(
            Tick(
                TOKEN, p, t, volume=self.vol, best_bid=p - D("0.05"), best_ask=p, day_open=D("500")
            )
        )
        self.engine.drain()

    def step(self, t: datetime) -> None:
        self.t = t
        self.engine.drain()
        self.engine.step(t)
        self.engine.drain()


@pytest.fixture
def feed(settings: Settings, tmp_path: Path) -> Iterator[TickFeed]:
    f = TickFeed(tmp_settings(settings, tmp_path), tmp_path)
    yield f
    f.paper.close()


def test_full_paper_day_orb_target(feed: TickFeed) -> None:
    for i in range(15):  # opening range 498..502, 10k volume a minute
        m = ist(2026, 12, 4, 9, 15 + i)
        feed.tick(m + timedelta(seconds=5), "502" if i % 2 == 0 else "498")
        feed.tick(m + timedelta(seconds=35), "500")
    feed.tick(ist(2026, 12, 4, 9, 30, 1), "501")
    feed.step(ist(2026, 12, 4, 9, 30, 2))  # scan
    (result,) = feed.engine.scan_results["orb"]
    assert result.levels["or_high"] == D("502") and result.levels["or_low"] == D("498")

    feed.tick(ist(2026, 12, 4, 9, 30, 30), "502.8")
    feed.tick(ist(2026, 12, 4, 9, 30, 55), "503")
    feed.tick(ist(2026, 12, 4, 9, 31, 1), "503.1")  # closes the 09:30 candle at 503
    feed.step(ist(2026, 12, 4, 9, 31, 2))  # breakout -> signal -> entry -> paper fill

    (trade,) = feed.engine.om.trades.values()
    assert trade.side.value == "BUY" and trade.state is TradeState.OPEN
    assert trade.avg_entry == D("503.1")  # marketable limit filled at LTP
    assert trade.stop_price < D("503") and trade.target_price > D("503")
    legs = {lo.leg for lo in trade.legs.values() if lo.status.is_open}
    assert legs == {Leg.STOP, Leg.TARGET}  # protected immediately

    feed.tick(ist(2026, 12, 4, 9, 40), str(trade.target_price + D("0.1")))
    feed.step(ist(2026, 12, 4, 9, 40, 1))
    assert trade.state is TradeState.CLOSED and trade.exit_reason == "target"
    assert all(not lo.status.is_open for lo in trade.legs.values())

    feed.step(ist(2026, 12, 4, 10, 30))
    assert feed.engine.is_done(feed.t)
    report = feed.engine.finish()
    assert report["trades"][0]["symbol"] == "INFY" and D(report["net_pnl"]) > 0
    assert report["open_positions"] == 0
