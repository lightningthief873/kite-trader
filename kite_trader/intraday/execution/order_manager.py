"""Entry -> stop-loss + target (OCO) lifecycle for intraday MIS trades.

GTT is not available for MIS, so protection is two ordinary orders managed here:
* after (any part of) the entry fills: a stop-loss LIMIT order (trigger + limit buffer)
  and a target LIMIT order, each sized to the open quantity;
* when one exit leg fills (fully or partly) the other is resized to what is still open,
  and cancelled once the position is flat (OCO);
* a discretionary exit (time stop, square-off, kill switch) converts the TARGET order into
  a MARKET order (Kite applies market protection), so the stop stays live until we are
  flat: an open position never has both legs missing.

Order updates arrive from the websocket and from a 5 s poll. Processing is idempotent:
fills are the increase in ``filled_quantity`` since the last update seen for that order.
Every change is journalled to SQLite so a restart can resume the day's trades.
"""

from __future__ import annotations

import logging
import secrets
from collections.abc import Callable, Iterable
from datetime import datetime, timedelta
from decimal import Decimal

from kite_trader.broker.base import EXIT_ALL_STRATEGY, Broker, BrokerError, OrderRejectedError
from kite_trader.config import Settings
from kite_trader.costs.charges import leg_charges, round_trip_cost
from kite_trader.intraday.execution.journal import TradeJournal
from kite_trader.intraday.execution.trade import Leg, LegOrder, Trade, TradeFill, TradeState
from kite_trader.models import Order, OrderRequest, OrderStatus, OrderType, Side, TradePlan
from kite_trader.utils.clock import now_ist
from kite_trader.utils.ticks import Rounding, round_to_tick

log = logging.getLogger(__name__)

_EXIT_LEGS = (Leg.STOP, Leg.TARGET, Leg.PARTIAL, Leg.EXIT)


class OrderManager:
    def __init__(
        self,
        settings: Settings,
        broker: Broker,
        journal: TradeJournal,
        *,
        clock: Callable[[], datetime] = now_ist,
        on_rejection: Callable[[str], None] | None = None,
        on_accepted: Callable[[], None] | None = None,
    ) -> None:
        self.settings = settings
        self.broker = broker
        self.journal = journal
        self._clock = clock
        self._on_rejection = on_rejection or (lambda msg: None)
        self._on_accepted = on_accepted or (lambda: None)
        self.mode = settings.mode.value  # backtests override with "BACKTEST"
        self.trades: dict[str, Trade] = {}
        self.ltps: dict[str, Decimal] = {}
        self._by_order: dict[str, str] = {}
        self._orphans: dict[str, Order] = {}  # updates that beat place_order's return
        self._cancelling: set[str] = set()
        self._exit_attempts: dict[str, int] = {}

    # ------------------------------------------------------------------ queries
    def active_trades(self) -> list[Trade]:
        return [t for t in self.trades.values() if t.is_active]

    def trade_for_symbol(self, symbol: str) -> Trade | None:
        for t in self.trades.values():
            if t.symbol == symbol and t.is_active:
                return t
        return None

    # ------------------------------------------------------------------ plumbing
    def _save(self, trade: Trade) -> None:
        self.journal.save(trade, self._clock().isoformat())

    def _request(
        self,
        trade: Trade,
        side: Side,
        qty: int,
        order_type: OrderType,
        *,
        price: Decimal | None = None,
        trigger: Decimal | None = None,
    ) -> OrderRequest:
        return OrderRequest(
            tradingsymbol=trade.symbol,
            exchange=trade.exchange,
            side=side,
            quantity=qty,
            strategy=trade.strategy,
            order_type=order_type,
            price=price,
            trigger_price=trigger,
            instrument_token=trade.instrument_token,
        )

    def _place(self, trade: Trade, leg: Leg, req: OrderRequest) -> LegOrder | None:
        try:
            order_id = self.broker.place_order(req)
        except OrderRejectedError as exc:
            log.error(
                "order rejected",
                extra={"trade": trade.trade_id, "leg": leg.value, "error": str(exc)},
            )
            self._on_rejection(f"{trade.symbol} {leg.value}: {exc}")
            return None
        except BrokerError as exc:
            log.error(
                "order failed", extra={"trade": trade.trade_id, "leg": leg.value, "error": str(exc)}
            )
            return None
        self._on_accepted()
        lo = LegOrder(order_id=order_id, leg=leg, quantity=req.quantity)
        trade.legs[order_id] = lo
        self._by_order[order_id] = trade.trade_id
        log.info(
            "leg placed",
            extra={
                "trade": trade.trade_id,
                "leg": leg.value,
                "order_id": order_id,
                "qty": req.quantity,
                "type": req.order_type.value,
                "price": req.price,
                "trigger": req.trigger_price,
            },
        )
        early = self._orphans.pop(order_id, None)
        if early is not None:
            self._apply(trade, lo, early)
        return lo

    def _cancel(self, lo: LegOrder) -> None:
        if not lo.status.is_open:
            return
        self._cancelling.add(lo.order_id)
        try:
            self.broker.cancel_order(lo.order_id)
        except BrokerError as exc:  # usually: it just filled; the next update tells us
            log.warning("cancel failed", extra={"order_id": lo.order_id, "error": str(exc)})

    def _modify(self, lo: LegOrder, **kw: object) -> bool:
        try:
            self.broker.modify_order(lo.order_id, **kw)  # type: ignore[arg-type]
        except BrokerError as exc:
            log.warning("modify failed", extra={"order_id": lo.order_id, "error": str(exc)})
            return False
        return True

    def _stop_limit(self, side: Side, trigger: Decimal) -> Decimal:
        """Limit price for the SL order of a ``side`` position (exit side is opposite)."""
        buf = self.settings.execution.sl_limit_buffer_pct / Decimal(100)
        if side is Side.BUY:  # SELL stop: limit below trigger
            return round_to_tick(trigger * (1 - buf), direction=Rounding.DOWN)
        return round_to_tick(trigger * (1 + buf), direction=Rounding.UP)

    # ------------------------------------------------------------------ entry
    def submit(self, plan: TradePlan) -> Trade:
        now = self._clock()
        trade_id = f"T{now:%H%M%S}{secrets.token_hex(2)}"
        entry_limit = plan.entry_limit or plan.entry_price
        trade = Trade.from_plan(trade_id, plan, entry_limit, now)
        trade.mode = self.mode
        self.trades[trade_id] = trade
        req = self._request(trade, trade.side, plan.quantity, OrderType.LIMIT, price=entry_limit)
        if self._place(trade, Leg.ENTRY, req) is None:
            trade.state = TradeState.CANCELLED
            trade.note = "entry order rejected/failed"
        log.info(
            "trade submitted",
            extra={
                "trade": trade_id,
                "strategy": trade.strategy,
                "symbol": trade.symbol,
                "side": trade.side.value,
                "qty": plan.quantity,
                "entry": entry_limit,
                "stop": plan.stop_price,
                "target": plan.target_price,
                "state": trade.state.value,
            },
        )
        self._save(trade)
        return trade

    # ------------------------------------------------------------------ updates
    def on_order_update(self, order: Order) -> None:
        trade_id = self._by_order.get(order.order_id)
        if trade_id is None:
            if not self._adopt(order):
                self._orphans[order.order_id] = order
            return
        trade = self.trades[trade_id]
        self._apply(trade, trade.legs[order.order_id], order)

    def _adopt(self, order: Order) -> bool:
        """Attach broker-level kill-switch exits (``exit_all_positions``) to their trade.
        One active trade per symbol is a risk rule, so the symbol identifies it."""
        if not (order.tag or "").startswith(EXIT_ALL_STRATEGY):
            return False
        trade = self.trade_for_symbol(order.tradingsymbol)
        if trade is None or order.side is trade.side:
            return False
        lo = LegOrder(order.order_id, Leg.EXIT, order.quantity)
        trade.legs[order.order_id] = lo
        self._by_order[order.order_id] = trade.trade_id
        if trade.state is TradeState.OPEN:
            trade.state = TradeState.EXITING
        self._apply(trade, lo, order)
        return True

    def _apply(self, trade: Trade, lo: LegOrder, order: Order) -> None:
        delta = order.filled_quantity - lo.filled
        if delta > 0:
            new_avg = order.average_price or order.price or lo.avg_price
            if new_avg is None:
                log.error("fill without a price", extra={"order_id": order.order_id})
                return
            if lo.filled and lo.avg_price is not None:
                price = (new_avg * order.filled_quantity - lo.avg_price * lo.filled) / delta
            else:
                price = new_avg
            lo.filled = order.filled_quantity
            lo.avg_price = new_avg
            self._record_fill(trade, lo, delta, price)

        old_status = lo.status
        if not old_status.is_terminal:  # ignore stale updates after a terminal state
            lo.status = order.status
            if order.quantity:
                lo.quantity = order.quantity
        if delta > 0:
            self._after_fill(trade, lo)
        if lo.status is not old_status and not old_status.is_terminal:
            if lo.status is OrderStatus.REJECTED:
                self._on_rejected(trade, lo, order.status_message or "rejected")
            elif lo.status is OrderStatus.CANCELLED:
                self._on_cancelled(trade, lo)
        self._save(trade)

    def _record_fill(self, trade: Trade, lo: LegOrder, qty: int, price: Decimal) -> None:
        side = trade.side if lo.leg is Leg.ENTRY else trade.side.opposite
        charges = leg_charges(price * qty, side, self.settings.charges)
        trade.fills.append(TradeFill(lo.leg, lo.order_id, side, qty, price, self._clock(), charges))
        log.info(
            "fill",
            extra={
                "trade": trade.trade_id,
                "leg": lo.leg.value,
                "side": side.value,
                "qty": qty,
                "price": price,
                "charges": charges.total,
                "open_qty": trade.open_qty,
            },
        )

    def _after_fill(self, trade: Trade, lo: LegOrder) -> None:
        if lo.leg is Leg.ENTRY and trade.state is TradeState.PENDING_ENTRY:
            trade.state = TradeState.OPEN
            trade.opened_at = self._clock()
        qty = trade.open_qty
        if qty < 0:
            self._correct_overfill(trade)
        elif qty == 0:
            entry = trade.live_leg(Leg.ENTRY)
            if entry is not None:
                self._cancel(entry)
            self._close(trade, lo.leg)
        elif trade.state is TradeState.OPEN:
            self._sync_protection(trade)
        elif lo.leg is Leg.ENTRY and trade.live_leg(Leg.EXIT) is None:
            # EXITING / CLOSED / ERROR and more entry filled late: get out of it too
            self._exit_now(trade, trade.exit_reason or "late entry fill during exit")

    # ------------------------------------------------------------------ protection
    def _rejected_before(self, trade: Trade, leg: Leg) -> bool:
        return any(
            lo.leg is leg and lo.status is OrderStatus.REJECTED for lo in trade.legs.values()
        )

    def _resize(self, lo: LegOrder, need: int) -> None:
        if need <= 0:
            self._cancel(lo)
            return
        total = lo.filled + need
        if total != lo.quantity and self._modify(lo, quantity=total):
            lo.quantity = total

    def _sync_protection(self, trade: Trade) -> None:
        """Make the SL cover the open quantity and the target(s) cover it too."""
        need = trade.open_qty
        if need <= 0:
            return
        sl = trade.live_leg(Leg.STOP)
        if sl is None:
            req = self._request(
                trade,
                trade.side.opposite,
                need,
                OrderType.SL,
                price=self._stop_limit(trade.side, trade.stop_price),
                trigger=trade.stop_price,
            )
            if self._place(trade, Leg.STOP, req) is None:
                self._exit_now(trade, "stop-loss order failed")
                return
        else:
            self._resize(sl, need)

        partial_need = 0
        if trade.partial_target_price is not None:
            done = sum(f.quantity for f in trade.fills if f.leg is Leg.PARTIAL)
            live_partial = trade.live_leg(Leg.PARTIAL)
            placed_before = any(lo.leg is Leg.PARTIAL for lo in trade.legs.values())
            if done < trade.partial_qty and (live_partial is not None or not placed_before):
                partial_need = min(trade.partial_qty - done, need)
            if live_partial is not None:
                self._resize(live_partial, partial_need)
            elif partial_need > 0:
                req = self._request(
                    trade,
                    trade.side.opposite,
                    partial_need,
                    OrderType.LIMIT,
                    price=trade.partial_target_price,
                )
                if self._place(trade, Leg.PARTIAL, req) is None:
                    partial_need = 0
        main_need = need - partial_need
        tgt = trade.live_leg(Leg.TARGET)
        if tgt is not None:
            self._resize(tgt, main_need)
        elif main_need > 0 and not self._rejected_before(trade, Leg.TARGET):
            req = self._request(
                trade, trade.side.opposite, main_need, OrderType.LIMIT, price=trade.target_price
            )
            self._place(trade, Leg.TARGET, req)  # on failure the SL still protects

    # ------------------------------------------------------------------ terminal events
    def _on_rejected(self, trade: Trade, lo: LegOrder, msg: str) -> None:
        self._on_rejection(f"{trade.symbol} {lo.leg.value}: {msg}")
        log.error(
            "leg rejected", extra={"trade": trade.trade_id, "leg": lo.leg.value, "detail": msg}
        )
        if lo.leg is Leg.ENTRY:
            if trade.entry_filled == 0:
                trade.state = TradeState.CANCELLED
                trade.note = f"entry rejected: {msg}"
        elif lo.leg is Leg.STOP:
            if trade.open_qty > 0:
                self._exit_now(trade, f"stop-loss rejected: {msg}")
        elif lo.leg is Leg.EXIT:
            attempts = self._exit_attempts.get(trade.trade_id, 0)
            if attempts < 2 and trade.open_qty > 0:
                self._exit_now(trade, trade.exit_reason or "exit retry")
            else:
                trade.state = TradeState.ERROR
                trade.note = f"exit rejected: {msg}; kill-switch backstop will flatten"
        elif trade.open_qty > 0 and trade.live_leg(Leg.STOP) is None:
            self._exit_now(trade, "target rejected and no stop")

    def _on_cancelled(self, trade: Trade, lo: LegOrder) -> None:
        ours = lo.order_id in self._cancelling
        self._cancelling.discard(lo.order_id)
        if lo.leg is Leg.ENTRY:
            if trade.entry_filled == 0 and trade.state is TradeState.PENDING_ENTRY:
                trade.state = TradeState.CANCELLED
                trade.note = trade.note or "entry not filled"
            return
        if not ours and trade.state is TradeState.OPEN and trade.open_qty > 0:
            log.warning(
                "protective leg cancelled externally; re-placing",
                extra={"trade": trade.trade_id, "leg": lo.leg.value},
            )
            self._sync_protection(trade)

    def _close(self, trade: Trade, by: Leg) -> None:
        for lo in trade.legs.values():
            if lo.status.is_open:
                self._cancel(lo)
        if trade.state is not TradeState.CLOSED:
            trade.state = TradeState.CLOSED
            trade.closed_at = self._clock()
            if not trade.exit_reason:
                trade.exit_reason = {Leg.STOP: "stop-loss", Leg.TARGET: "target"}.get(
                    by, by.value.lower()
                )
            log.info(
                "trade closed",
                extra={
                    "trade": trade.trade_id,
                    "reason": trade.exit_reason,
                    "gross": trade.realised_gross,
                    "charges": trade.charges.total,
                },
            )

    def _correct_overfill(self, trade: Trade) -> None:
        """Both exit legs filled: we are now the other way round. Flatten it."""
        qty = -trade.open_qty
        log.critical("over-filled exit; correcting", extra={"trade": trade.trade_id, "qty": qty})
        for lo in trade.legs.values():
            if lo.leg in _EXIT_LEGS and lo.status.is_open:
                self._cancel(lo)
        trade.state = TradeState.EXITING
        trade.note = "over-fill corrected"
        req = self._request(trade, trade.side, qty, OrderType.MARKET)
        if self._place(trade, Leg.ENTRY, req) is None:
            trade.state = TradeState.ERROR

    # ------------------------------------------------------------------ exits
    def exit_trade(self, trade: Trade, reason: str) -> None:
        if trade.state in (TradeState.CLOSED, TradeState.CANCELLED):
            return
        self._exit_now(trade, reason)
        self._save(trade)

    def _exit_now(self, trade: Trade, reason: str) -> None:
        trade.exit_reason = trade.exit_reason or reason
        entry = trade.live_leg(Leg.ENTRY)
        if entry is not None:
            self._cancel(entry)
        qty = trade.open_qty
        if qty <= 0:
            if trade.entry_filled == 0:
                trade.state = TradeState.CANCELLED
                trade.note = trade.note or reason
            return
        trade.state = TradeState.EXITING
        if trade.live_leg(Leg.EXIT) is not None:
            return
        self._exit_attempts[trade.trade_id] = self._exit_attempts.get(trade.trade_id, 0) + 1
        partial = trade.live_leg(Leg.PARTIAL)
        if partial is not None:
            self._cancel(partial)
        tgt = trade.live_leg(Leg.TARGET)
        if tgt is not None and self._modify(
            tgt, order_type=OrderType.MARKET, quantity=tgt.filled + qty
        ):
            tgt.quantity = tgt.filled + qty
            log.warning(
                "exit via target -> MARKET", extra={"trade": trade.trade_id, "reason": reason}
            )
            return
        sl = trade.live_leg(Leg.STOP)
        if sl is not None:
            self._cancel(sl)
        if tgt is not None:
            self._cancel(tgt)
        req = self._request(trade, trade.side.opposite, qty, OrderType.MARKET)
        if self._place(trade, Leg.EXIT, req) is None:
            trade.state = TradeState.ERROR
            trade.note = f"exit order failed ({reason}); kill-switch backstop will flatten"
        log.warning("exit order placed", extra={"trade": trade.trade_id, "reason": reason})

    def flatten_all(self, reason: str) -> None:
        for trade in self.active_trades():
            self.exit_trade(trade, reason)

    def cancel_pending_entries(self, reason: str) -> None:
        for trade in self.active_trades():
            entry = trade.live_leg(Leg.ENTRY)
            if entry is not None:
                trade.note = trade.note or reason
                self._cancel(entry)
                if trade.entry_filled == 0:
                    trade.state = TradeState.CANCELLED
                self._save(trade)

    # ------------------------------------------------------------------ price & time
    def breakeven_price(self, trade: Trade) -> Decimal | None:
        avg, qty = trade.avg_entry, trade.open_qty
        if avg is None or qty <= 0:
            return None
        per_share = round_trip_cost(avg * qty, avg * qty, self.settings.charges).total / qty
        if trade.side is Side.BUY:
            return round_to_tick(avg + per_share, direction=Rounding.UP)
        return round_to_tick(avg - per_share, direction=Rounding.DOWN)

    def move_stop_to_breakeven(self, trade: Trade, ltp: Decimal) -> bool:
        be = self.breakeven_price(trade)
        sl = trade.live_leg(Leg.STOP)
        if be is None or sl is None or trade.state is not TradeState.OPEN:
            return False
        sign = trade.side.sign
        if (ltp - be) * sign <= 0 or (be - trade.stop_price) * sign <= 0:
            return False  # price not past breakeven, or stop already tighter
        if not self._modify(sl, trigger_price=be, price=self._stop_limit(trade.side, be)):
            return False
        trade.stop_price = be
        trade.breakeven_done = True
        log.info("stop moved to breakeven", extra={"trade": trade.trade_id, "stop": be})
        self._save(trade)
        return True

    def on_price(self, symbol: str, ltp: Decimal) -> None:
        self.ltps[symbol] = ltp
        trade = self.trade_for_symbol(symbol)
        if trade is None or trade.state is not TradeState.OPEN or trade.breakeven_done:
            return
        if trade.breakeven_after_r is None or trade.avg_entry is None:
            return
        r = abs(trade.avg_entry - trade.initial_stop)
        if (ltp - trade.avg_entry) * trade.side.sign >= trade.breakeven_after_r * r:
            self.move_stop_to_breakeven(trade, ltp)

    def trail_to_breakeven(self) -> None:
        """Daily target reached: lock in open winners."""
        for trade in self.active_trades():
            ltp = self.ltps.get(trade.symbol)
            if ltp is not None and not trade.breakeven_done:
                self.move_stop_to_breakeven(trade, ltp)

    def tick(self, now: datetime) -> None:
        """Entry expiry and time stops."""
        for trade in self.active_trades():
            entry = trade.live_leg(Leg.ENTRY)
            if entry is not None and trade.entry_valid_until and now >= trade.entry_valid_until:
                log.info("entry expired", extra={"trade": trade.trade_id})
                self._cancel(entry)
                if trade.entry_filled == 0:
                    trade.state = TradeState.CANCELLED
                    trade.note = "entry expired"
                self._save(trade)
            if (
                trade.state is TradeState.OPEN
                and trade.time_stop_minutes
                and trade.opened_at
                and now >= trade.opened_at + timedelta(minutes=trade.time_stop_minutes)
            ):
                self.exit_trade(trade, f"time stop {trade.time_stop_minutes}m")

    # ------------------------------------------------------------------ recovery / poll
    def restore(self, trades: Iterable[Trade]) -> None:
        for t in trades:
            self.trades[t.trade_id] = t
            for oid in t.legs:
                self._by_order[oid] = t.trade_id
        log.info(
            "trades restored",
            extra={"count": len(self.trades), "active": len(self.active_trades())},
        )

    def poll(self) -> None:
        """Fallback for missed websocket updates."""
        try:
            orders = self.broker.get_orders()
        except BrokerError as exc:
            log.warning("order poll failed", extra={"error": str(exc)})
            return
        for o in orders:
            if o.order_id in self._by_order or o.order_id in self._orphans:
                self._orphans.pop(o.order_id, None)
                if o.order_id in self._by_order:
                    self.on_order_update(o)
            elif (o.tag or "").startswith(EXIT_ALL_STRATEGY):
                self._adopt(o)
