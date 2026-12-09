"""Trading engine: scanners -> strategies -> risk -> orders, driven by ticks and a clock.

Threading: KiteTicker callbacks (ticks, order updates) only enqueue events. Everything
else (candles, strategies, risk, orders) runs on one thread in ``run()``, so there are no
races between fills and our own order logic.

Timeline (settings): 09:10 preflight (token + margins) -> 09:14 subscribe -> 09:30 scan
-> 09:30-10:15 entries -> 10:25 cancel unfilled entries -> 10:30 hard stop (kill switch:
everything exited at MARKET with protection) -> end-of-day report.
Works the same with PaperBroker and KiteBroker.
"""

from __future__ import annotations

import logging
import queue
import time
from collections.abc import Callable, Iterable
from datetime import datetime, timedelta
from datetime import time as dtime
from typing import Any

from kite_trader.broker.base import Broker, BrokerError
from kite_trader.config import Settings, resolve_path
from kite_trader.data.candle_builder import CandleBuilder
from kite_trader.data.universe import Universe
from kite_trader.intraday.execution.eod_report import build_eod_report, format_eod, save_eod
from kite_trader.intraday.execution.journal import TradeJournal
from kite_trader.intraday.execution.order_manager import OrderManager
from kite_trader.intraday.execution.position_tracker import PnLReport, PositionTracker
from kite_trader.intraday.risk.position_sizer import PositionSizer
from kite_trader.intraday.risk.risk_manager import RiskManager
from kite_trader.intraday.scanners.base import Scanner, ScanResult
from kite_trader.intraday.scanners.registry import build_scanners
from kite_trader.intraday.scanners.report import format_table, load_scan, save_scan, scan_path
from kite_trader.intraday.strategies.base import Strategy, StrategyContext
from kite_trader.intraday.strategies.registry import build_strategies
from kite_trader.models import Candle, Margins, Order, Product, Tick
from kite_trader.utils.clock import IST, now_ist

log = logging.getLogger(__name__)

_LOOP_SLEEP_S = 0.25


class Engine:
    def __init__(
        self,
        settings: Settings,
        broker: Broker,
        universe: Universe,
        *,
        names: Iterable[str] | None = None,
        scanners: list[Scanner] | None = None,
        strategies: list[Strategy] | None = None,
        journal: TradeJournal | None = None,
        clock: Callable[[], datetime] = now_ist,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self.broker = broker
        self.universe = universe
        self.clock = clock
        self._sleep = sleep
        self.journal = journal or TradeJournal(resolve_path(settings.execution.journal_db))
        self.risk = RiskManager(settings)
        self.sizer = PositionSizer(settings, broker)
        self.tracker = PositionTracker(settings)
        self.om = OrderManager(
            settings,
            broker,
            self.journal,
            clock=clock,
            on_rejection=self.risk.record_rejection,
            on_accepted=self.risk.record_accept,
        )
        wanted = list(names) if names is not None else None
        self.scanners = scanners if scanners is not None else build_scanners(settings, wanted)
        self.strategies = (
            strategies if strategies is not None else build_strategies(settings, self.sizer, wanted)
        )
        for sc in self.scanners:
            sc.prepare(universe.stats)
        self.builder = CandleBuilder(universe.instruments, settings.session.market_open)
        self._token_of = {m.symbol: m.instrument_token for m in universe.members}
        self._symbol_of = {t: s for s, t in self._token_of.items()}
        self.events: queue.Queue[tuple[str, Any]] = queue.Queue()

        self.today = clock().date()
        self.scan_at = self.at(settings.session.scanner_end) + timedelta(
            seconds=settings.scan.finalize_delay_s
        )
        self.scan_results: dict[str, list[ScanResult]] = {}
        self.scanned = False
        self.subscribed = False
        self.entries_cancelled = False
        self.killed_at: datetime | None = None
        self.backstop_done = False
        self.ws_down_since: datetime | None = None
        self._last_poll: datetime | None = None
        self._cursor: dict[tuple[str, int], int] = {}

    def at(self, t: dtime) -> datetime:
        return datetime.combine(self.today, t, tzinfo=IST)

    # ------------------------------------------------------------------ setup
    def preflight(self) -> Margins:
        """Token check (any authenticated call fails on a bad token) + margin check."""
        margins = self.broker.get_margins()
        log.info("preflight ok", extra={"available": margins.available, "total": margins.total})
        if margins.available <= 0:
            raise BrokerError(f"no margin available (Rs {margins.available})")
        return margins

    def restore(self) -> None:
        """Resume after a restart: today's trades from the journal, scan results from disk."""
        trades = self.journal.load_day(self.today)
        if trades:
            self.om.restore(trades)
            self.om.poll()
        path = scan_path(self.settings, self.scan_at)
        if self.clock() >= self.scan_at and path.exists():
            self.scan_results = load_scan(path)
            self.scanned = True
            self._prepare_strategies()
            log.warning("resumed after the scan: strategies use saved scan results")

    def subscribe(self) -> None:
        self.broker.on_order_update(self._enqueue_order)
        self.broker.subscribe_ticks(self.builder.tokens, self._enqueue_tick)
        self.subscribed = True
        log.info("subscribed", extra={"tokens": len(self.builder.tokens)})

    def _enqueue_tick(self, tick: Tick) -> None:
        self.events.put(("tick", tick))

    def _enqueue_order(self, order: Order) -> None:
        self.events.put(("order", order))

    # ------------------------------------------------------------------ events
    def drain(self) -> int:
        n = 0
        while True:
            try:
                kind, payload = self.events.get_nowait()
            except queue.Empty:
                return n
            n += 1
            try:
                if kind == "tick":
                    self.handle_tick(payload)
                else:
                    self.handle_order(payload)
            except Exception:
                log.exception("event handling failed", extra={"kind": kind})

    def handle_tick(self, tick: Tick) -> None:
        self.builder.on_tick(tick)
        symbol = self._symbol_of.get(tick.instrument_token)
        if symbol is not None:
            self.om.on_price(symbol, tick.last_price)

    def handle_order(self, order: Order) -> None:
        self.om.on_order_update(order)

    # ------------------------------------------------------------------ clock
    def pnl(self) -> PnLReport:
        return self.tracker.snapshot(self.om.trades.values(), self.om.ltps)

    def step(self, now: datetime | None = None) -> None:
        now = now or self.clock()
        self.builder.close_until(now)
        if not self.scanned and now >= self.scan_at:
            self.run_scan(now)
        if self.scanned:
            self.dispatch_candles(now)
        self.om.tick(now)
        if not self.entries_cancelled and now.time() >= self.settings.execution.cancel_entries_at:
            self.entries_cancelled = True
            self.om.cancel_pending_entries("entry cutoff")
        poll_every = timedelta(seconds=self.settings.execution.poll_interval_s)
        if self._last_poll is None or now - self._last_poll >= poll_every:
            self._last_poll = now
            self.om.poll()

        pnl = self.pnl().total
        if self.risk.update_target_lock(pnl):
            self.om.cancel_pending_entries("daily net target reached")
            self.om.trail_to_breakeven()
        ws_down = 0.0
        if self.subscribed:
            if self.broker.is_ticker_connected():
                self.ws_down_since = None
            else:
                self.ws_down_since = self.ws_down_since or now
                ws_down = (now - self.ws_down_since).total_seconds()
        has_open = any(t.open_qty != 0 for t in self.om.trades.values())
        reason = self.risk.check_kill(pnl, now, ws_down, has_open)
        if reason:
            self.kill(reason, now)
        self._backstop(now)

    def kill(self, reason: str, now: datetime | None = None) -> None:
        """KILL SWITCH: no more entries, cancel all entries, exit everything."""
        if self.killed_at is not None:
            return
        self.killed_at = now or self.clock()
        self.risk.halt(reason)
        self.om.cancel_pending_entries(f"kill: {reason}")
        self.om.flatten_all(f"kill: {reason}")

    def _backstop(self, now: datetime) -> None:
        """If anything is still open a while after the kill, flatten at broker level."""
        if self.killed_at is None or self.backstop_done:
            return
        if now < self.killed_at + timedelta(seconds=self.settings.risk.kill_backstop_s):
            return
        self.backstop_done = True
        try:
            open_pos = [
                p
                for p in self.broker.get_positions()
                if p.quantity != 0 and p.product is Product.MIS
            ]
        except BrokerError:
            log.exception("backstop position check failed")
            open_pos = []
        if open_pos or any(t.open_qty != 0 for t in self.om.trades.values()):
            log.critical("kill backstop: broker-level exit_all_positions")
            self.broker.exit_all_positions()
            self.om.poll()

    # ------------------------------------------------------------------ scan & signals
    def run_scan(self, now: datetime) -> None:
        live = self.builder.snapshot(now)
        self.scan_results = {s.name: s.scan(live) for s in self.scanners}
        self.scanned = True
        try:
            save_scan(self.settings, now, self.universe, self.scanners, self.scan_results)
        except OSError:
            log.exception("could not save scan results")
        for s in self.scanners:
            log.info(format_table(s.name, self.scan_results[s.name], len(s.rejections)))
        self._prepare_strategies()

    def _prepare_strategies(self) -> None:
        for strat in self.strategies:
            strat.prepare(self.scan_results.get(strat.name, []))
            strat.fired |= {t.symbol for t in self.om.trades.values() if t.strategy == strat.name}

    def dispatch_candles(self, now: datetime) -> None:
        for strat in self.strategies:
            for symbol, scan in strat.watch.items():
                token = self._token_of.get(symbol, scan.instrument_token)
                if token not in self._symbol_of:
                    continue
                candles = self.builder.candles(token)
                key = (strat.name, token)
                # From scan time: the latest completed candle first, then each new one.
                start = self._cursor.get(key, max(len(candles) - 1, 0))
                self._cursor[key] = len(candles)
                for candle in candles[start:]:
                    self._on_candle(strat, symbol, token, candle, scan, now)

    def _on_candle(  # noqa: PLR0917 - private, called from one place
        self,
        strat: Strategy,
        symbol: str,
        token: int,
        candle: Candle,
        scan: ScanResult,
        now: datetime,
    ) -> None:
        if self.risk.halted or self.risk.target_locked:
            return
        ctx = StrategyContext(
            state=self.builder.symbol_state(token),
            scan=scan,
            stats=self.universe.stats.get(token),
            now=now,
            atr_period=self.settings.data.atr_period,
        )
        signal = strat.on_candle(symbol, candle, ctx)
        if signal is None:
            return
        log.info(
            "signal",
            extra={
                "strategy": strat.name,
                "symbol": symbol,
                "side": signal.side.value,
                "entry": signal.entry,
                "stop": signal.stop,
                "target": signal.target,
                "reason": signal.reason,
            },
        )
        plan = strat.build_plan(signal)
        if plan is None:
            return
        decision = self.risk.can_enter(plan, self.om.trades.values(), self.pnl().total, now)
        if not decision.ok:
            log.info("entry blocked by risk", extra={"symbol": symbol, "why": decision.reason})
            return
        self.om.submit(plan)

    # ------------------------------------------------------------------ main loop
    def is_done(self, now: datetime) -> bool:
        square_off = self.at(self.settings.session.square_off)
        if now < square_off:
            return False
        if not self.om.active_trades():
            return True
        return now >= square_off + timedelta(seconds=self.settings.execution.eod_wait_s)

    def _wait_until(self, target: datetime) -> None:
        while self.clock() < target:
            self.drain()
            self._sleep(min(1.0, (target - self.clock()).total_seconds() or _LOOP_SLEEP_S))

    def run(self) -> dict[str, Any]:
        self._wait_until(self.at(self.settings.execution.preflight_at))
        self.preflight()
        self.restore()
        self._wait_until(self.at(self.settings.scan.subscribe_at))
        self.subscribe()
        while True:
            now = self.clock()
            self.drain()
            self.step(now)
            if self.is_done(now):
                break
            self._sleep(_LOOP_SLEEP_S)
        return self.finish()

    def shutdown(self, reason: str, max_wait_s: float = 30) -> dict[str, Any]:
        """Emergency stop (e.g. Ctrl+C): kill, keep processing until flat, then report."""
        self.kill(reason)
        deadline = self.clock() + timedelta(seconds=max_wait_s)
        while self.clock() < deadline and self.om.active_trades():
            self.drain()
            self.step()
            self._sleep(_LOOP_SLEEP_S)
        return self.finish()

    def finish(self) -> dict[str, Any]:
        self.drain()
        report = build_eod_report(
            self.settings,
            self.om.trades.values(),
            self.om.ltps,
            self.today,
            halt_reason=self.risk.halt_reason,
        )
        try:
            path = save_eod(self.settings, report)
            log.info("end-of-day report saved", extra={"path": str(path)})
        except OSError:
            log.exception("could not save the end-of-day report")
        log.info(format_eod(report))
        return report
