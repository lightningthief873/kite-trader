"""Live P&L per strategy and in total, after every charge.

net = realised gross + unrealised (at LTP) - charges already incurred
      - estimated charges to exit what is still open
This conservative net is what the daily loss limit and the net target are checked on.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal

from kite_trader.config import Settings
from kite_trader.costs.charges import ChargeBreakdown, leg_charges
from kite_trader.intraday.execution.trade import Trade
from kite_trader.models import ZERO


@dataclass(slots=True)
class PnL:
    gross_realised: Decimal = ZERO
    unrealised: Decimal = ZERO
    charges: ChargeBreakdown = field(default_factory=ChargeBreakdown.zero)
    est_exit_charges: Decimal = ZERO
    trades: int = 0  # trades with at least one fill
    open_positions: int = 0

    @property
    def gross(self) -> Decimal:
        return self.gross_realised + self.unrealised

    @property
    def net(self) -> Decimal:
        return self.gross - self.charges.total - self.est_exit_charges

    def add(self, other: PnL) -> None:
        self.gross_realised += other.gross_realised
        self.unrealised += other.unrealised
        self.charges = self.charges + other.charges
        self.est_exit_charges += other.est_exit_charges
        self.trades += other.trades
        self.open_positions += other.open_positions


@dataclass(slots=True)
class PnLReport:
    total: PnL
    by_strategy: dict[str, PnL]


class PositionTracker:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def trade_pnl(self, trade: Trade, ltp: Decimal | None) -> PnL:
        p = PnL(gross_realised=trade.realised_gross, charges=trade.charges)
        if trade.entry_filled:
            p.trades = 1
        qty, avg = trade.open_qty, trade.avg_entry
        if qty > 0 and avg is not None:
            mark = ltp if ltp is not None else avg
            p.unrealised = qty * (mark - avg) * trade.side.sign
            p.est_exit_charges = leg_charges(
                mark * qty, trade.side.opposite, self.settings.charges
            ).total
            p.open_positions = 1
        return p

    def snapshot(self, trades: Iterable[Trade], ltps: Mapping[str, Decimal]) -> PnLReport:
        total = PnL()
        by: dict[str, PnL] = {}
        for t in trades:
            p = self.trade_pnl(t, ltps.get(t.symbol))
            total.add(p)
            by.setdefault(t.strategy, PnL()).add(p)
        return PnLReport(total=total, by_strategy=by)
