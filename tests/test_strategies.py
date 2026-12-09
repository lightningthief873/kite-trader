"""Strategy signal rules, plan building, position sizing and risk-manager rules."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from decimal import Decimal as D
from typing import Any

import pytest

from kite_trader.config import Settings
from kite_trader.costs.charges import ChargeBreakdown
from kite_trader.data.daily_stats import DailyStats
from kite_trader.intraday.execution.position_tracker import PnL
from kite_trader.intraday.execution.trade import Leg, Trade, TradeFill, TradeState
from kite_trader.intraday.risk.position_sizer import PositionSizer
from kite_trader.intraday.risk.risk_manager import RiskManager
from kite_trader.intraday.scanners.base import ScanResult
from kite_trader.intraday.strategies.base import StrategyContext
from kite_trader.intraday.strategies.gap import GapStrategy
from kite_trader.intraday.strategies.orb import OrbStrategy
from kite_trader.intraday.strategies.registry import build_strategies
from kite_trader.intraday.strategies.vwap_reversion import VwapReversionStrategy
from kite_trader.models import Candle, Side
from tests.conftest import ist
from tests.fake_broker import ScriptedBroker
from tests.market import bar, minute, path_candles, state, stats
from tests.test_order_manager import make_plan
from tests.test_scanners import or_candles, stretched_down

AT_0931 = ist(2026, 12, 4, 9, 31, 2)


def scan(
    strategy: str,
    levels: dict[str, str],
    *,
    side: Side | None = None,
    entry: str = "0",
    meta: dict[str, Any] | None = None,
) -> ScanResult:
    return ScanResult(
        strategy,
        "A",
        1,
        side,
        1.0,
        D(entry or "0"),
        D(0),
        D(0),
        1,
        D(0),
        D(0),
        {k: D(v) for k, v in levels.items()},
        meta or {},
    )


def with_atr5(s: DailyStats, atr5: str) -> DailyStats:
    return replace(s, atr_5m=D(atr5))


def ctx_for(
    candles: list[Candle], sc: ScanResult, st: DailyStats, now: Any = AT_0931
) -> StrategyContext:
    return StrategyContext(state=state(1, "A", candles), scan=sc, stats=st, now=now)


ORB_LEVELS = {"or_high": "502", "or_low": "498", "or_mid": "500"}


def orb_setup(
    settings: Settings, close: str, *, atr5: str = "10", minute_idx: int = 15, **params: Any
) -> tuple[OrbStrategy, Candle, StrategyContext]:
    cfg = settings.strategies["orb"]
    cfg = cfg.model_copy(update={"params": {**cfg.params, **params}})
    strat = OrbStrategy(settings, cfg, PositionSizer(settings))
    candles = or_candles("500", "2")
    breakout = bar(minute_idx, "501", max(close, "501"), min(close, "501"), close, 20_000)
    candles.append(breakout)
    ctx = ctx_for(
        candles,
        scan("orb", ORB_LEVELS),
        with_atr5(stats(1, "A", "500", "10"), atr5),
        now=minute(minute_idx + 1) + timedelta(seconds=2),
    )
    return strat, breakout, ctx


# ------------------------------------------------------------------ ORB


def test_orb_long_breakout(settings: Settings) -> None:
    strat, candle, ctx = orb_setup(settings, "503")
    sig = strat.on_candle("A", candle, ctx)
    assert sig is not None and sig.side is Side.BUY
    # tightest stop: OR mid 500 (risk 3) beats OR low 498 (risk 5); target 1.5R
    assert (sig.entry, sig.stop, sig.target) == (D("503"), D("500"), D("507.50"))
    plan = strat.build_plan(sig)
    assert plan is not None
    assert plan.quantity == 5  # floor(15 / 3)
    assert plan.entry_limit == D("503.55")  # marketable: 503 x 1.001 up to tick
    assert plan.breakeven_after_r == D("1.0")
    assert plan.entry_valid_until == ist(2026, 12, 4, 9, 33)
    assert strat.on_candle("A", candle, ctx) is None  # first breakout only


def test_orb_short_and_buffer(settings: Settings) -> None:
    strat, candle, ctx = orb_setup(settings, "502.2")  # below 502 x 1.0005 = 502.251
    assert strat.on_candle("A", candle, ctx) is None
    strat, candle, ctx = orb_setup(settings, "497.6")
    sig = strat.on_candle("A", candle, ctx)
    assert sig is not None and sig.side is Side.SELL
    assert sig.stop == D("500") and sig.target == D("494.00")  # 497.6 - 1.5 x 2.4


def test_orb_stop_modes_and_atr_cap(settings: Settings) -> None:
    strat, candle, ctx = orb_setup(settings, "503", stop_mode="opposite")
    sig = strat.on_candle("A", candle, ctx)
    assert sig is not None and sig.stop == D("498")
    # Small 5-min ATR caps the stop distance (Wilder-updated with today's ~4-point bars).
    strat, candle, ctx = orb_setup(settings, "503", atr5="1")
    atr = ctx.atr_5m()
    assert atr is not None and D("1") < atr < D("2")
    sig = strat.on_candle("A", candle, ctx)
    assert sig is not None and sig.entry - sig.stop <= atr


def test_orb_no_entries_after_cutoff(settings: Settings) -> None:
    strat, candle, ctx = orb_setup(settings, "503", minute_idx=60)  # 10:15 candle closes 10:16
    assert strat.on_candle("A", candle, ctx) is None
    strat, candle, ctx = orb_setup(settings, "503", minute_idx=59)  # 10:14 closes at 10:15
    assert strat.on_candle("A", candle, ctx) is not None


def test_build_plan_skips(settings: Settings) -> None:
    strat, candle, ctx = orb_setup(settings, "503")
    sig = strat.on_candle("A", candle, ctx)
    assert sig is not None
    picky = settings.model_copy(
        update={"risk": settings.risk.model_copy(update={"min_net_edge_multiple": D("100")})}
    )
    strat.sizer = PositionSizer(picky)
    assert strat.build_plan(sig) is None and "net edge" in strat.last_skip["A"]
    broke = ScriptedBroker(settings)
    broke.available = D("50")  # < margin for one share (503 / 5)
    strat.sizer = PositionSizer(settings, broke)
    assert strat.build_plan(sig) is None and "margin" in strat.last_skip["A"]


def test_sizer_margin_reduces_quantity(settings: Settings) -> None:
    broker = ScriptedBroker(settings)
    broker.available = D("300")  # 300 / (500 / 5) = 3 shares of margin
    res = PositionSizer(settings, broker).size(D("500"), D("498"))
    assert res.quantity == 3  # risk alone would allow 7


# ------------------------------------------------------------------ VWAP reversion


def test_vwap_reversion_plan(settings: Settings) -> None:
    strat = VwapReversionStrategy(settings, None, PositionSizer(settings))
    candles = stretched_down(bar(8, "99.5", "99.6", "97.0", "98.8", 3000))
    sc = scan(
        "vwap_reversion",
        {"candle_low": "97.0", "candle_high": "99.6", "vwap": "99.6"},
        side=Side.BUY,
        entry="98.8",
    )
    ctx = ctx_for(
        candles, sc, with_atr5(stats(1, "A", "100", "2"), "0.5"), now=ist(2026, 12, 4, 9, 30, 2)
    )
    sig = strat.on_candle("A", candles[-1], ctx)
    assert sig is not None and sig.side is Side.BUY and sig.entry == D("98.8")
    atr5 = ctx.atr_5m()
    assert atr5 is not None and atr5 > D("0.5")  # seed 0.5 pulled up by today's bars
    assert D("97.0") - sig.stop >= D("0.2") * atr5  # 0.2 x ATR5 beyond, not 1 tick
    assert D("97.0") - sig.stop < D("0.2") * atr5 + D("0.05")
    risk = sig.entry - sig.stop
    assert sig.target - sig.entry <= D("1.2") * risk + D("0.05")  # closer of VWAP / 1.2R
    plan = strat.build_plan(sig)
    assert plan is not None
    assert plan.entry_limit == D("98.8") and plan.time_stop_minutes == 20
    assert strat.on_candle("A", candles[-1], ctx) is None


def test_vwap_no_atr_no_trade(settings: Settings) -> None:
    """Without any 5-min ATR the old code fell back to a 1-tick stop; now it skips."""
    strat = VwapReversionStrategy(settings, None, PositionSizer(settings))
    candles = stretched_down(bar(8, "99.5", "99.6", "97.0", "98.8", 3000))
    sc = scan(
        "vwap_reversion", {"candle_low": "97.0", "candle_high": "99.6"}, side=Side.BUY, entry="98.8"
    )
    # 09:19: no completed 5-min candle today, and no history seed (atr_5m = 0)
    ctx = ctx_for(candles, sc, stats(1, "A", "100", "2"), now=ist(2026, 12, 4, 9, 19, 30))
    assert ctx.atr_5m() is None
    assert strat.on_candle("A", candles[-1], ctx) is None
    assert "ATR" in strat.last_skip["A"]


def test_vwap_skips_if_stretch_continued(settings: Settings) -> None:
    strat = VwapReversionStrategy(settings, None, PositionSizer(settings))
    candles = stretched_down(bar(8, "99.5", "99.6", "96.5", "96.8", 3000))
    sc = scan(
        "vwap_reversion", {"candle_low": "97.0", "candle_high": "99.6"}, side=Side.BUY, entry="98.8"
    )
    assert (
        strat.on_candle("A", candles[-1], ctx_for(candles, sc, stats(1, "A", "100", "2"))) is None
    )


# ------------------------------------------------------------------ Gap

GAP_LEVELS = {
    "prev_close": "100",
    "day_open": "102",
    "first15_high": "103.2",
    "first15_low": "101.8",
}


def test_gap_go_long(settings: Settings) -> None:
    strat = GapStrategy(settings, None, PositionSizer(settings))
    candles = path_candles("102", ["102.5", "103", "103.1"] * 5)
    brk = bar(15, "103.1", "103.5", "103.0", "103.4")
    candles.append(brk)
    sc = scan("gap", GAP_LEVELS, meta={"classification": "GO"})
    sig = strat.on_candle("A", brk, ctx_for(candles, sc, stats(1, "A", "100", "3")))
    assert sig is not None and sig.side is Side.BUY
    assert sig.stop == D("102") and sig.target == D("105.50")  # 103.4 + 1.5 x 1.4


def test_gap_fill_short_with_partial(settings: Settings) -> None:
    strat = GapStrategy(settings, None, PositionSizer(settings))
    candles = path_candles("102", ["102.3", "102.1", "101.9"] * 5)  # high 102.4
    prev = bar(15, "101.9", "101.95", "101.5", "101.6")
    confirm = bar(16, "101.6", "101.65", "101.2", "101.3")  # closes below prev low & open
    candles += [prev, confirm]
    sc = scan("gap", GAP_LEVELS, meta={"classification": "FILL"})
    ctx = ctx_for(candles, sc, stats(1, "A", "100", "3"), now=ist(2026, 12, 4, 9, 32, 2))
    sig = strat.on_candle("A", confirm, ctx)
    assert sig is not None and sig.side is Side.SELL
    assert sig.target == D("100") and sig.stop == D("102.50")  # 102.4 x 1.0005 up to tick
    plan = strat.build_plan(sig)
    assert plan is not None
    assert plan.partial_target_price == D("101.00")  # 50% of the gap
    assert plan.partial_quantity == plan.quantity // 2


def test_strategy_registry(settings: Settings) -> None:
    names = sorted(s.name for s in build_strategies(settings, PositionSizer(settings)))
    assert names == ["gap", "orb", "vwap_reversion"]


# ------------------------------------------------------------------ risk manager


def _trade(
    sym: str, strategy: str = "orb", st: TradeState = TradeState.OPEN, filled: bool = False
) -> Trade:
    t = Trade.from_plan(sym, make_plan(symbol=sym), D("500"), IN_WINDOW)
    t.strategy = strategy
    t.state = st
    if filled:
        t.fills.append(
            TradeFill(Leg.ENTRY, "x", Side.BUY, 1, D("500"), IN_WINDOW, ChargeBreakdown.zero())
        )
    return t


IN_WINDOW = ist(2026, 12, 4, 9, 40)


def test_risk_entry_rules(settings: Settings) -> None:
    rm = RiskManager(settings)
    plan = make_plan()  # orb, INFY, risk Rs 30
    assert rm.can_enter(plan, [], PnL(), IN_WINDOW).ok
    assert "entry window" in rm.can_enter(plan, [], PnL(), ist(2026, 12, 4, 10, 16)).reason
    big_loss = PnL(gross_realised=D("-20"))  # -20 net, then 30 more risk > 45 budget
    assert "loss budget" in rm.can_enter(plan, [], big_loss, IN_WINDOW).reason
    rm.target_locked = True
    assert "target" in rm.can_enter(plan, [], PnL(), IN_WINDOW).reason
    rm.target_locked = False
    rm.halt("test")
    assert "halted" in rm.can_enter(plan, [], PnL(), IN_WINDOW).reason


def test_risk_portfolio_rules(settings: Settings) -> None:
    rm = RiskManager(settings)
    plan = make_plan()

    def why(trades: list[Trade]) -> str:
        return rm.can_enter(plan, trades, PnL(), IN_WINDOW).reason

    assert "already has an active" in why([_trade("INFY")])
    assert "max_positions" in why([_trade(f"S{i}") for i in range(6)])
    closed_by_gap = _trade("INFY", "gap", TradeState.CLOSED, filled=True)
    assert "another strategy" in why([closed_by_gap])
    assert "4 symbols" in why([_trade(f"S{i}") for i in range(4)])  # orb limit is 4
    unfilled_cancel = _trade("INFY", "gap", TradeState.CANCELLED)
    assert rm.can_enter(plan, [unfilled_cancel], PnL(), IN_WINDOW).ok


def test_risk_kill_triggers(settings: Settings) -> None:
    rm = RiskManager(settings)
    t = ist(2026, 12, 4, 9, 45)
    assert rm.check_kill(PnL(), t, 0, False) is None
    assert "daily max loss" in (rm.check_kill(PnL(gross_realised=D("-45")), t, 0, False) or "")
    assert "hard stop" in (rm.check_kill(PnL(), ist(2026, 12, 4, 10, 30), 0, False) or "")
    assert rm.check_kill(PnL(), t, 31, False) is None  # disconnected but flat: fine
    assert "disconnected" in (rm.check_kill(PnL(), t, 31, True) or "")
    for _ in range(3):
        rm.record_rejection("x")
    assert "rejections" in (rm.check_kill(PnL(), t, 0, False) or "")
    rm.record_accept()
    assert rm.check_kill(PnL(), t, 0, False) is None


def test_target_lock_fires_once(settings: Settings) -> None:
    rm = RiskManager(settings)
    assert not rm.update_target_lock(PnL(gross_realised=D("59")))
    assert rm.update_target_lock(PnL(gross_realised=D("60")))
    assert not rm.update_target_lock(PnL(gross_realised=D("80")))


@pytest.mark.parametrize("side", [Side.BUY, Side.SELL])
def test_net_edge(settings: Settings, side: Side) -> None:
    sizer = PositionSizer(settings)
    target = D("504.5") if side is Side.BUY else D("495.5")
    edge = sizer.net_edge(side, D("500"), target, 10)
    assert edge.gross == D("45") and edge.ok and edge.net == edge.gross - edge.charges
    tiny = sizer.net_edge(side, D("500"), D("500.1") if side is Side.BUY else D("499.9"), 10)
    assert not tiny.ok
