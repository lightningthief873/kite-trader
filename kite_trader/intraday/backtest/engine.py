"""Event-driven backtest: historical 1-minute candles replayed through the LIVE engine.

Per trading day D:
1. Daily stats (prev close, ATRs, average volumes) from data strictly BEFORE D; universe
   filters as live.
2. A real ``Engine`` (same scanners, strategies, risk manager, order manager) runs on a
   simulated clock against a real ``PaperBroker`` (same fill model, slippage, charges).
3. Each 1-minute candle becomes four ticks inside its minute: open, then low/high in the
   order implied by the candle (up candle: O-L-H-C, down candle: O-H-L-C), then close.
   The candle builder rebuilds the identical candle, and the engine only sees it at
   minute end + 2 s: no look-ahead. Orders placed then fill on later ticks.

Known approximations (state them when reading results):
* Intra-minute path is assumed. With ``backtest.pessimistic_intrabar`` (default true),
  a candle whose range holds both the stop and a target of an OPEN position is replayed
  with the stop's extreme first, so the stop fills. Off, the candle colour decides.
  Not covered: the candle in which the entry itself fills (the position opens mid-bar).
* History has no bid/ask: spread = ``backtest.assumed_spread_ticks`` ticks.
* The universe is today's NIFTY 100 list applied to the past (survivorship bias).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol

from kite_trader.broker.base import Broker, OrderCallback, TickCallback
from kite_trader.broker.paper_broker import PaperBroker
from kite_trader.config import Settings, StrategyConfig, resolve_path
from kite_trader.data.candle_builder import aggregate
from kite_trader.data.daily_stats import DailyStats, compute_daily_stats
from kite_trader.data.history_store import DayIndex, HistoryStore
from kite_trader.data.universe import (
    Universe,
    build_universe,
    load_constituents,
    select_instruments,
)
from kite_trader.intraday.engine import Engine
from kite_trader.intraday.execution.journal import TradeJournal
from kite_trader.models import (
    Candle,
    Instrument,
    Margins,
    Order,
    OrderRequest,
    Position,
    Quote,
    Tick,
)
from kite_trader.utils.clock import IST

log = logging.getLogger(__name__)

Overrides = Mapping[str, Mapping[str, Any]]  # {strategy: {"params": {...}, "scanner": {...}}}
_MEMORY = Path(":memory:")


@dataclass(frozen=True, slots=True)
class TradeRecord:
    day: date
    strategy: str
    symbol: str
    side: str
    qty: int
    entry: Decimal
    exit: Decimal | None
    gross: Decimal
    charges: Decimal
    exit_reason: str
    opened_at: datetime | None
    closed_at: datetime | None

    @property
    def net(self) -> Decimal:
        return self.gross - self.charges


@dataclass(slots=True)
class DayResult:
    day: date
    trades: list[TradeRecord] = field(default_factory=list)
    universe_size: int = 0
    watch: dict[str, list[str]] = field(default_factory=dict)
    halt_reason: str = ""
    note: str = ""
    pessimistic_bars: int = 0  # candles whose path was flipped so the stop fills first


@dataclass(slots=True)
class BacktestResult:
    strategies: list[str]
    days: list[DayResult]
    overrides: dict[str, Any] = field(default_factory=dict)

    @property
    def trades(self) -> list[TradeRecord]:
        return [t for d in self.days for t in d.trades]


class SimClock:
    def __init__(self, t: datetime) -> None:
        self.t = t

    def __call__(self) -> datetime:
        return self.t


class ReplayDataBroker(Broker):
    """Market data only. Never accepts orders (the PaperBroker on top simulates them)."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.prices: dict[str, Decimal] = {}
        self._tick_cb: TickCallback | None = None

    def emit(self, key: str, tick: Tick) -> None:
        self.prices[key] = tick.last_price
        if self._tick_cb is not None:
            self._tick_cb(tick)

    def get_ltp(self, symbols: Sequence[str]) -> dict[str, Decimal]:
        return {s: self.prices[s] for s in symbols if s in self.prices}

    def get_quote(self, symbols: Sequence[str]) -> dict[str, Quote]:
        return {}

    def get_historical(
        self, instrument_token: int, from_dt: datetime, to_dt: datetime, interval: str
    ) -> list[Candle]:
        raise RuntimeError("no historical API inside a backtest (it would be look-ahead)")

    def get_instruments(self, exchange: str = "NSE") -> list[Instrument]:
        return []

    def subscribe_ticks(self, tokens: Sequence[int], on_tick: TickCallback) -> None:
        self._tick_cb = on_tick

    def _no_orders(self) -> None:
        raise RuntimeError("the replay data broker never takes orders")

    def place_order(self, request: OrderRequest) -> str:
        self._no_orders()
        return ""

    def modify_order(self, order_id: str, **kw: Any) -> str:
        self._no_orders()
        return ""

    def cancel_order(self, order_id: str) -> str:
        self._no_orders()
        return ""

    def get_orders(self) -> list[Order]:
        return []

    def get_positions(self) -> list[Position]:
        return []

    def get_margins(self) -> Margins:
        raise RuntimeError("margins come from the PaperBroker")

    def on_order_update(self, callback: OrderCallback) -> None:
        pass


def apply_overrides(settings: Settings, overrides: Overrides | None) -> Settings:
    """Merge ``{strategy: {"params": {...}, "scanner": {...}, ...}}`` into settings."""
    if not overrides:
        return settings
    strategies = dict(settings.strategies)
    for name, blocks in overrides.items():
        cfg = strategies.get(name) or StrategyConfig(enabled=True)
        update: dict[str, Any] = {}
        for key, value in blocks.items():
            if key in ("params", "scanner"):
                update[key] = {**getattr(cfg, key), **value}
            else:
                update[key] = value
        strategies[name] = cfg.model_copy(update=update)
    return settings.model_copy(update={"strategies": strategies})


def backtest_settings(settings: Settings, out_dir: Path) -> Settings:
    """Settings for replay: backtest fill realism, outputs under ``out_dir``, PAPER mode."""
    bt = settings.backtest
    return settings.model_copy(
        update={
            "paper": settings.paper.model_copy(
                update={
                    "marketable_limit_slippage": bt.marketable_limit_slippage,
                    "limit_trade_through_ticks": bt.limit_trade_through_ticks,
                }
            ),
            "scan": settings.scan.model_copy(update={"output_dir": out_dir / "scans"}),
            "execution": settings.execution.model_copy(update={"report_dir": out_dir / "days"}),
        }
    )


def tick_path(c: Candle, low_first: bool | None = None) -> list[tuple[int, Decimal]]:
    """(second, price) points inside the candle's minute. ``low_first`` forces the order of
    the two extremes; None = implied by the candle (up: O-L-H-C, down: O-H-L-C)."""
    if low_first is None:
        low_first = c.close >= c.open
    if low_first:
        return [(0, c.open), (20, c.low), (40, c.high), (59, c.close)]
    return [(0, c.open), (20, c.high), (40, c.low), (59, c.close)]


class Bracket(Protocol):
    """What the intrabar rule needs from a trade (``execution.trade.Trade`` fits)."""

    @property
    def open_qty(self) -> int: ...
    @property
    def stop_price(self) -> Decimal: ...
    @property
    def target_price(self) -> Decimal: ...
    @property
    def partial_target_price(self) -> Decimal | None: ...


def stop_first_order(c: Candle, trades: Iterable[Bracket]) -> bool | None:
    """Pessimistic intrabar rule: if the candle's range holds both the stop and a profit
    target (final or partial) of an open position, visit the stop's side first.
    Returns ``low_first`` for ``tick_path``, or None when no open trade is ambiguous."""
    for t in trades:
        if t.open_qty == 0:
            continue
        targets = [t.target_price]
        if t.partial_target_price is not None:
            targets.append(t.partial_target_price)
        if c.low <= t.stop_price <= c.high and any(c.low <= p <= c.high for p in targets):
            return t.stop_price < t.target_price  # long: stop below -> low first
    return None


class BacktestRunner:
    def __init__(
        self,
        settings: Settings,
        store: HistoryStore,
        *,
        out_dir: Path,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        self.base_settings = backtest_settings(settings, out_dir)
        self.store = store
        self.out_dir = out_dir
        self._progress = progress
        s = self.base_settings
        instruments = store.load_instruments()
        constituents = load_constituents(resolve_path(s.universe.constituents_csv))
        self.instruments, self.rejected = select_instruments(
            constituents, instruments, s.universe.exclude_symbols
        )
        self._minute: dict[str, DayIndex] = {}
        self._five: dict[str, DayIndex] = {}
        self._daily: dict[str, list[Candle]] = {}
        self._universes: dict[date, Universe] = {}

    # ------------------------------------------------------------------ data
    def load(self, start: date, end: date) -> None:
        """Load minute (+ derived 5-min) and daily candles for ``start..end`` once."""
        for inst in self.instruments:
            sym = inst.tradingsymbol
            minute = self.store.load_minute(sym, start, end)
            self._minute[sym] = DayIndex(minute)
            self._five[sym] = DayIndex(aggregate(minute, 5))
            daily = self.store.load_day(sym)
            self._daily[sym] = daily or _daily_from_minute(minute)

    def days_with_data(self, days: Iterable[date]) -> list[date]:
        have = {c.ts.date() for idx in self._minute.values() for c in idx.candles}
        return [d for d in days if d in have]

    def universe_for(self, day: date) -> Universe:
        if day in self._universes:
            return self._universes[day]
        s = self.base_settings
        since = day - timedelta(days=s.data.intraday_history_calendar_days)
        stats: dict[int, DailyStats] = {}
        for inst in self.instruments:
            sym = inst.tradingsymbol
            idx = self._five.get(sym)
            five = idx.before(day, since) if idx else []
            st = compute_daily_stats(
                sym,
                inst.instrument_token,
                self._daily.get(sym, []),
                five,
                day,
                lookback=s.data.lookback_days,
                atr_period=s.data.atr_period,
                session_open=s.session.market_open,
            )
            if st is not None:
                stats[inst.instrument_token] = st
        uni = build_universe(self.instruments, stats, s.universe, self.rejected)
        self._universes[day] = uni
        return uni

    # ------------------------------------------------------------------ replay
    def run(
        self,
        days: Sequence[date],
        overrides: Overrides | None = None,
        names: Sequence[str] | None = None,
    ) -> BacktestResult:
        settings = apply_overrides(self.base_settings, overrides)
        wanted = (
            list(names) if names else [n for n, cfg in settings.strategies.items() if cfg.enabled]
        )
        out = BacktestResult(
            strategies=wanted, days=[], overrides={k: dict(v) for k, v in (overrides or {}).items()}
        )
        for n, day in enumerate(days, 1):
            if self._progress:
                self._progress(f"[{n}/{len(days)}] {day}")
            out.days.append(self.run_day(day, settings, wanted))
        return out

    def run_day(self, day: date, settings: Settings, names: Sequence[str]) -> DayResult:
        result = DayResult(day=day)
        universe = self.universe_for(day)
        result.universe_size = len(universe.members)
        if not universe.members:
            result.note = "empty universe"
            return result

        sess = settings.session
        clock = SimClock(datetime.combine(day, time(9, 14), tzinfo=IST))
        data = ReplayDataBroker(settings)
        paper = PaperBroker(settings, data, db_path=_MEMORY, clock=clock, restore=False)
        for m in universe.members:
            paper.register_instrument(m.instrument_token, m.instrument.key)
        engine = Engine(
            settings,
            paper,
            universe,
            names=names,
            journal=TradeJournal(_MEMORY),
            clock=clock,
            sleep=lambda _: None,
        )
        engine.om.mode = "BACKTEST"
        engine.subscribe()

        by_minute = self._candles_by_minute(universe, day, sess.market_open, sess.square_off)
        spread = settings.backtest.assumed_spread_ticks
        cum_vol: dict[int, int] = {}
        day_open: dict[int, Decimal] = {}
        last_minute = datetime.combine(day, sess.square_off, tzinfo=IST) + timedelta(minutes=5)
        minute = datetime.combine(day, sess.market_open, tzinfo=IST)
        while minute <= last_minute:
            batch = by_minute.get(minute, [])
            if engine.scanned:  # after the scan only watched / traded symbols matter
                keep = {s for st in engine.strategies for s in st.watch}
                keep |= {t.symbol for t in engine.om.trades.values() if t.is_active}
                batch = [(i, c) for i, c in batch if i.tradingsymbol in keep]
            paths = self._paths(batch, engine, result, settings.backtest.pessimistic_intrabar)
            for sec_idx in range(4):
                for inst, c in batch:
                    sec, price = paths[inst.instrument_token][sec_idx]
                    tok = inst.instrument_token
                    day_open.setdefault(tok, c.open)
                    if sec_idx == 3:
                        cum_vol[tok] = cum_vol.get(tok, 0) + c.volume
                    clock.t = minute + timedelta(seconds=sec)
                    tick_size = inst.tick_size
                    data.emit(
                        inst.key,
                        Tick(
                            instrument_token=tok,
                            last_price=price,
                            ts=clock.t,
                            volume=cum_vol.get(tok, 0),
                            best_bid=price - tick_size * spread,
                            best_ask=price,
                            day_open=day_open[tok],
                        ),
                    )
                engine.drain()
            clock.t = minute + timedelta(minutes=1, seconds=2)
            engine.step(clock.t)
            engine.drain()
            if engine.is_done(clock.t):
                break
            minute += timedelta(minutes=1)

        result.halt_reason = engine.risk.halt_reason
        result.watch = {st.name: sorted(st.watch) for st in engine.strategies}
        for t in engine.om.trades.values():
            if t.entry_filled == 0:
                continue
            if t.open_qty != 0:
                result.note = "position still open at end of replay"
            result.trades.append(
                TradeRecord(
                    day=day,
                    strategy=t.strategy,
                    symbol=t.symbol,
                    side=t.side.value,
                    qty=t.entry_filled,
                    entry=t.avg_entry or Decimal(0),
                    exit=t.avg_exit,
                    gross=t.realised_gross,
                    charges=t.charges.total,
                    exit_reason=t.exit_reason,
                    opened_at=t.opened_at,
                    closed_at=t.closed_at,
                )
            )
        paper.close()
        engine.journal.close()
        return result

    @staticmethod
    def _paths(
        batch: Sequence[tuple[Instrument, Candle]],
        engine: Engine,
        result: DayResult,
        pessimistic: bool,
    ) -> dict[int, list[tuple[int, Decimal]]]:
        """Tick path per instrument for this minute (stop first when ambiguous)."""
        paths: dict[int, list[tuple[int, Decimal]]] = {}
        for inst, c in batch:
            low_first: bool | None = None
            if pessimistic:
                mine = [t for t in engine.om.trades.values() if t.symbol == inst.tradingsymbol]
                low_first = stop_first_order(c, mine)
                if low_first is not None and low_first != (c.close >= c.open):
                    result.pessimistic_bars += 1  # the default path would have hit the target
            paths[inst.instrument_token] = tick_path(c, low_first)
        return paths

    def _candles_by_minute(
        self, universe: Universe, day: date, start: time, end: time
    ) -> dict[datetime, list[tuple[Instrument, Candle]]]:
        out: dict[datetime, list[tuple[Instrument, Candle]]] = {}
        stop = (datetime.combine(day, end) + timedelta(minutes=6)).time()
        for m in universe.members:
            idx = self._minute.get(m.symbol)
            if idx is None:
                continue
            for c in idx.on(day):
                if start <= c.ts.time() < stop:
                    out.setdefault(c.ts.replace(second=0, microsecond=0), []).append(
                        (m.instrument, c)
                    )
        return out


def _daily_from_minute(minute: Sequence[Candle]) -> list[Candle]:
    """Fallback daily candles when the day file is missing."""
    by_day: dict[date, list[Candle]] = {}
    for c in minute:
        by_day.setdefault(c.ts.date(), []).append(c)
    return [
        Candle(
            datetime.combine(d, time(0), tzinfo=IST),
            cs[0].open,
            max(c.high for c in cs),
            min(c.low for c in cs),
            cs[-1].close,
            sum(c.volume for c in cs),
        )
        for d, cs in sorted(by_day.items())
    ]
