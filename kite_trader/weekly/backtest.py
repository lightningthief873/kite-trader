"""Weekly-cycle backtester on daily bars (CNC, long-only, flat every week).

Timeline, per trading week (``calendar.weeks_from_dates``):

* Decisions are made at a day's CLOSE and filled at the NEXT trading day's OPEN. Monday's
  entries are decided at the previous week's last close; Thursday's close decides nothing
  (Friday, the last day, takes no entries). Strategies see data only through a
  ``DecisionView`` truncated at the decision day; ``LookAheadError`` is raised if a
  strategy ever saw a bar dated on or after the fill day.
* Entry fill = open x (1 + slippage), rounded UP to the instrument's tick. Stop (rounded
  down) and target (rounded up) are fixed from the fill. Sizing: equal slots of
  capital / max_positions in whole shares, or risk-based (risk_per_trade / stop
  distance) capped by the slot.
* Each day, per open position: an open at/through the stop fills at the open (minus
  slippage), an open at/through the target fills at the open; otherwise low <= stop or
  high >= target fill at the level (stops pay slippage, the target is a resting limit).
  If both are touched the same day the 1-minute cache decides which came first; without
  usable minute data the stop is assumed first (conservative).
* Weekly max loss: at each close, realised + mark-to-market net (after exit charges) <=
  -max_loss exits everything at that close (minus slippage) and halts the week. Daily
  resolution: an intraday breach is only seen at the close, so the loss can overshoot.
* Weekly target: once REALISED net >= target, no new entries; open positions keep their
  stop/target/time exits (CLAUDE.md), so the "weekly_lock" exit reason stays at zero.
  ``backtest.target_lock: false`` switches the lock off (research only, to measure it).
* Stop and target prices come from the signal's rules applied to the fill
  (``EntrySignal.levels``); a signal whose rules give no valid long trade is skipped.
* Time exit: the week's last trading day at its close minus slippage (the rule says 15:15;
  daily bars only have the close). ``WeekNotFlatError`` if anything survives the week.
* Charges: full delivery round trip per position (``costs.delivery``), one DP charge
  per position (one position per symbol per week, sold on one day).
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import ROUND_FLOOR, Decimal

from kite_trader.costs.delivery import round_trip_cost
from kite_trader.utils.clock import IST
from kite_trader.utils.ticks import Rounding, quantize_paise, round_to_tick
from kite_trader.weekly.calendar import TradingWeek, week_monday, weeks_from_dates
from kite_trader.weekly.config import WeeklySettings
from kite_trader.weekly.data import DailyPanel, GapFlag, MinuteSource, trading_dates
from kite_trader.weekly.rules import ExitPlan, GateState, WeeklyRiskGate
from kite_trader.weekly.strategies import DecisionView, EntrySignal, Strategy

log = logging.getLogger(__name__)

_ZERO = Decimal(0)
_HUNDRED = Decimal(100)

EXIT_REASONS = ("stop", "target", "time_exit", "weekly_lock", "weekly_loss")


class LookAheadError(AssertionError):
    """A decision used data dated on or after the day it is filled."""


class WeekNotFlatError(AssertionError):
    """A position survived its trading week (the hard rule says never)."""


def _d(x: float) -> Decimal:
    return Decimal(repr(float(x)))  # float repr of a Parquet decimal string is exact


@dataclass(frozen=True, slots=True)
class Trade:
    strategy: str
    symbol: str
    week: date  # the week's Monday
    decided_on: date
    entry_day: date
    entry_price: Decimal
    qty: int
    stop: Decimal
    target: Decimal
    exit_day: date
    exit_price: Decimal
    exit_reason: str  # one of EXIT_REASONS
    resolution: str  # "" | "gap" | "minute" | "assumed_stop" (how the exit was decided)
    buy_value: Decimal
    sell_value: Decimal
    charges: Decimal
    holding_days: int  # trading days from entry to exit, both included
    signal: str = ""

    @property
    def gross(self) -> Decimal:
        return self.sell_value - self.buy_value

    @property
    def net(self) -> Decimal:
        return self.gross - self.charges


@dataclass(slots=True)
class WeekResult:
    monday: date
    first_day: date
    last_day: date
    trades: int = 0
    gross: Decimal = _ZERO
    charges: Decimal = _ZERO
    net: Decimal = _ZERO
    state: str = GateState.OPEN.value
    lock_day: date | None = None  # realised net reached the weekly target
    halt_day: date | None = None  # weekly max loss breached
    skipped: Counter[str] = field(default_factory=Counter)  # signals not taken, by reason
    bench_ret_pct: Decimal | None = None  # NIFTY first open -> last close, gross
    bench_gross: Decimal | None = None  # Rs on `capital`, gross
    bench_net: Decimal | None = None  # Rs on `capital`, after a delivery round trip


@dataclass
class BacktestResult:
    trades: list[Trade]
    weeks: list[WeekResult]
    strategies: list[str]
    excluded: list[GapFlag] = field(default_factory=list)

    def by_strategy(self, name: str) -> list[Trade]:
        return [t for t in self.trades if t.strategy == name]


@dataclass(slots=True)
class _Open:
    strategy: str
    signal: EntrySignal
    decided_on: date
    entry_day: date
    plan: ExitPlan
    qty: int
    tick: Decimal

    @property
    def buy_value(self) -> Decimal:
        return self.plan.entry * self.qty


def excluded_weeks(flags: Iterable[GapFlag]) -> set[tuple[str, date]]:
    """(symbol, week Monday) pairs to skip because of a data-quality gap flag."""
    return {(f.symbol, week_monday(f.day)) for f in flags}


def interleave(
    per_strategy: Sequence[tuple[str, list[EntrySignal]]],
) -> list[tuple[str, EntrySignal]]:
    """Round-robin across strategies (each list already best-first)."""
    out: list[tuple[str, EntrySignal]] = []
    depth = max((len(s) for _, s in per_strategy), default=0)
    for i in range(depth):
        out.extend((name, sigs[i]) for name, sigs in per_strategy if i < len(sigs))
    return out


class WeeklyBacktester:
    def __init__(
        self,
        panel: DailyPanel,
        strategies: Sequence[Strategy],
        cfg: WeeklySettings,
        *,
        minute: MinuteSource | None = None,
        excluded: set[tuple[str, date]] | None = None,
    ) -> None:
        if not strategies:
            raise ValueError("at least one strategy")
        self.panel = panel
        self.strategies = list(strategies)
        self.cfg = cfg
        self.minute = minute
        self.excluded = excluded or set()
        self.slip = cfg.backtest.slippage_pct / _HUNDRED
        all_weeks = weeks_from_dates(trading_dates(panel), cfg.holidays)
        self.all_weeks = all_weeks
        flat = [d for w in all_weeks for d in w.days]
        self.prev_day: dict[date, date] = dict(zip(flat[1:], flat[:-1], strict=True))
        self._idx_pos = {d: i for i, d in enumerate(panel.index.dates)}

    # ------------------------------------------------------------------ run

    def run(
        self,
        start: date | None = None,
        end: date | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> BacktestResult:
        weeks = [
            w
            for w in self.all_weeks
            if (start is None or w.first >= start) and (end is None or w.last <= end)
        ]
        trades: list[Trade] = []
        results: list[WeekResult] = []
        for n, week in enumerate(weeks, 1):
            if progress and n % 25 == 0:
                progress(f"week {n}/{len(weeks)} ({week.monday})")
            res, wk_trades = self.run_week(week)
            results.append(res)
            trades.extend(wk_trades)
        return BacktestResult(trades, results, [s.name for s in self.strategies])

    def run_week(self, week: TradingWeek) -> tuple[WeekResult, list[Trade]]:
        cfg = self.cfg
        gate = WeeklyRiskGate(cfg, week, lock_on_target=cfg.backtest.target_lock)
        res = WeekResult(week.monday, week.first, week.last)
        opens: list[_Open] = []
        trades: list[Trade] = []
        taken: set[str] = set()
        entry_days = set(week.entry_days(cfg.session.last_entry_weekday))

        def close(p: _Open, day: date, price: Decimal, reason: str, how: str = "") -> None:
            t = self._trade(p, week, day, price, reason, how)
            trades.append(t)
            opens.remove(p)
            gate.record_close(p.plan.symbol, t.net)
            if gate.state is GateState.TARGET_REACHED and res.lock_day is None:
                res.lock_day = day

        for day in week.days:
            decided_on = self.prev_day.get(day)
            if day in entry_days and decided_on is not None:
                self._enter(week, day, decided_on, gate, opens, taken, res.skipped)
            for p in list(opens):
                hit = self._intraday_exit(p, day)
                if hit:
                    close(p, day, *hit)
            if gate.state is not GateState.HALTED:
                mtm = sum((self._mtm_net(p, day) for p in opens), _ZERO)
                if gate.check_loss(mtm):
                    res.halt_day = day
            if gate.state is GateState.HALTED:
                for p in list(opens):
                    close(p, day, self._exit_at_close(p, day), "weekly_loss")
            if day == week.last:
                for p in list(opens):
                    close(p, day, self._exit_at_close(p, day), "time_exit")
        if opens:
            raise WeekNotFlatError(
                f"week {week.monday}: {[p.plan.symbol for p in opens]} still open"
            )

        res.trades = len(trades)
        res.gross = sum((t.gross for t in trades), _ZERO)
        res.charges = sum((t.charges for t in trades), _ZERO)
        res.net = sum((t.net for t in trades), _ZERO)
        res.state = gate.state.value
        self._benchmark(week, res)
        return res, trades

    # ------------------------------------------------------------------ entries

    def decide(
        self, as_of: date, fill_day: date, week: TradingWeek
    ) -> list[tuple[str, EntrySignal]]:
        if as_of >= fill_day:
            raise LookAheadError(f"decision on {as_of} filled on {fill_day}")
        per: list[tuple[str, list[EntrySignal]]] = []
        for s in self.strategies:
            if s.entry_on == "first_day" and fill_day != week.first:
                continue
            view = DecisionView(self.panel, as_of)
            sigs = s.decide(view, fill_day, week)
            if view.max_seen is not None and view.max_seen > as_of:
                raise LookAheadError(
                    f"{s.name} saw {view.max_seen} deciding at {as_of} for {fill_day}"
                )
            per.append((s.name, list(sigs)))
        return interleave(per)

    def _enter(  # noqa: PLR0917 - internal, one call site
        self,
        week: TradingWeek,
        day: date,
        decided_on: date,
        gate: WeeklyRiskGate,
        opens: list[_Open],
        taken: set[str],
        skipped: Counter[str],
    ) -> None:
        if gate.state is not GateState.OPEN:
            return  # nothing is even decided once the week is locked or halted
        signals = self.decide(decided_on, day, week)
        cfg = self.cfg
        now = datetime.combine(day, cfg.session.market_open, tzinfo=IST)
        for strategy, sig in signals:
            sym = sig.symbol
            if sym in taken or any(p.plan.symbol == sym for p in opens):
                skipped["symbol_taken"] += 1
                continue
            if (sym, week.monday) in self.excluded:
                skipped["data_flag"] += 1
                continue
            if len(opens) >= cfg.max_positions:
                skipped["max_positions"] += 1
                continue
            row = self.panel.row(sym, day)
            if row is None:
                skipped["no_bar"] += 1
                continue
            tick = self.panel.tick(sym)
            open_px = _d(self.panel.stocks[sym].open[row])
            entry = round_to_tick(open_px * (1 + self.slip), tick, Rounding.UP)
            levels = sig.levels(entry, tick)
            if levels is None:  # e.g. the open is already past a level target
                skipped["no_valid_levels"] += 1
                continue
            stop, target = levels
            qty = self._size(entry, stop)
            if qty < 1:
                skipped["too_expensive"] += 1
                continue
            buy = entry * qty
            stop_sell = self._slipped_down(stop, tick) * qty
            risk = buy - stop_sell + round_trip_cost(buy, stop_sell, cfg.charges).total
            unreal = sum((self._mtm_net(p, day, at_open=True) for p in opens), _ZERO)
            ok, _why = gate.can_enter(
                now, open_positions=len(opens), unrealised_net=unreal, risk_rupees=risk
            )
            if not ok:
                skipped["risk_gate"] += 1
                continue
            plan = ExitPlan.build(
                sym,
                entry=entry,
                stop=stop,
                target=target,
                opened_at=now,
                week=week,
                cfg=cfg,
                tick=tick,
            )
            opens.append(_Open(strategy, sig, decided_on, day, plan, qty, tick))
            taken.add(sym)

    def _size(self, entry: Decimal, stop: Decimal) -> int:
        cfg = self.cfg
        slot = cfg.capital / cfg.max_positions
        qty = int((slot / entry).to_integral_value(ROUND_FLOOR))
        if cfg.backtest.sizing == "risk":
            by_risk = int(
                (cfg.backtest.risk_per_trade_rupees / (entry - stop)).to_integral_value(ROUND_FLOOR)
            )
            qty = min(qty, by_risk)
        return qty

    # ------------------------------------------------------------------ exits

    def _slipped_down(self, price: Decimal, tick: Decimal) -> Decimal:
        return round_to_tick(price * (1 - self.slip), tick, Rounding.DOWN)

    def _ohlc(self, sym: str, day: date) -> tuple[Decimal, Decimal, Decimal, Decimal] | None:
        row = self.panel.row(sym, day)
        if row is None:
            return None
        b = self.panel.stocks[sym]
        return _d(b.open[row]), _d(b.high[row]), _d(b.low[row]), _d(b.close[row])

    def _intraday_exit(  # noqa: PLR0911 - one return per exit case reads clearest
        self, p: _Open, day: date
    ) -> tuple[Decimal, str, str] | None:
        """(fill price, reason, resolution) if the stop or target is hit on ``day``."""
        bar = self._ohlc(p.plan.symbol, day)
        if bar is None:
            return None  # no trade that day (suspension): nothing can fill
        o, h, low, _c = bar
        stop, target = p.plan.stop, p.plan.target
        if o <= stop:  # gapped through the stop: fills at the open (never on entry day)
            return self._slipped_down(o, p.tick), "stop", "gap"
        if o >= target:  # gapped through the target: the limit fills at the open
            return o, "target", "gap"
        hit_stop, hit_target = low <= stop, h >= target
        if hit_stop and hit_target:
            first = None
            if self.minute is not None:
                first = self.minute.first_touch(
                    p.plan.symbol, day, stop=stop, target=target, high=h, low=low
                )
            if first == "target":
                return target, "target", "minute"
            return self._slipped_down(stop, p.tick), "stop", "minute" if first else "assumed_stop"
        if hit_stop:
            return self._slipped_down(stop, p.tick), "stop", ""
        if hit_target:
            return target, "target", ""
        return None

    def _last_close(self, sym: str, day: date) -> Decimal:
        n = self.panel.count_through(sym, day)
        return _d(self.panel.stocks[sym].close[n - 1])

    def _exit_at_close(self, p: _Open, day: date) -> Decimal:
        # A suspended stock (no bar today) is marked at its last close: the best estimate.
        return self._slipped_down(self._last_close(p.plan.symbol, day), p.tick)

    def _mtm_net(self, p: _Open, day: date, *, at_open: bool = False) -> Decimal:
        """Net P&L if sold now (close, or today's open) minus slippage and all charges."""
        if at_open and (bar := self._ohlc(p.plan.symbol, day)) is not None:
            px = bar[0]
        else:
            px = self._last_close(p.plan.symbol, day)
        sell = self._slipped_down(px, p.tick) * p.qty
        return sell - p.buy_value - round_trip_cost(p.buy_value, sell, self.cfg.charges).total

    def _trade(  # noqa: PLR0917 - internal
        self, p: _Open, week: TradingWeek, day: date, price: Decimal, reason: str, how: str
    ) -> Trade:
        sell = price * p.qty
        charges = round_trip_cost(p.buy_value, sell, self.cfg.charges).total
        held = week.days.index(day) - week.days.index(p.entry_day) + 1
        return Trade(
            strategy=p.strategy,
            symbol=p.plan.symbol,
            week=week.monday,
            decided_on=p.decided_on,
            entry_day=p.entry_day,
            entry_price=p.plan.entry,
            qty=p.qty,
            stop=p.plan.stop,
            target=p.plan.target,
            exit_day=day,
            exit_price=price,
            exit_reason=reason,
            resolution=how,
            buy_value=p.buy_value,
            sell_value=sell,
            charges=charges,
            holding_days=held,
            signal=p.signal.reason,
        )

    # ------------------------------------------------------------------ benchmark

    def _benchmark(self, week: TradingWeek, res: WeekResult) -> None:
        """NIFTY 50 bought at the week's first open, sold at its last close."""
        idx = self.panel.index
        first, last = self._idx_pos.get(week.first), self._idx_pos.get(week.last)
        if first is None or last is None:
            return
        o, c = _d(idx.open[first]), _d(idx.close[last])
        if o <= 0:
            return
        ret = c / o - 1
        cap = self.cfg.capital
        sell = cap * (1 + ret)
        res.bench_ret_pct = (ret * _HUNDRED).quantize(Decimal("0.0001"))
        res.bench_gross = quantize_paise(cap * ret)
        res.bench_net = quantize_paise(
            sell - cap - round_trip_cost(cap, sell, self.cfg.charges).total
        )
