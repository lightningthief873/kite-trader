"""Scanner base class: subclasses find candidates; the base applies shared filters.

``scan()`` pipeline for every scanner:
1. ``find_candidates(live)``: strategy-specific filters and levels (subclass).
2. Spread filter: drop if bid-ask spread > ``scan.max_spread_pct`` (or no depth).
3. Risk sizing: qty = floor(risk_per_trade / |entry - stop|), capped by notional.
4. Charge filter: expected move (Rs, planned qty) must be >= ratio x round-trip cost.
5. Rank by score (desc) and keep the top ``max_symbols_per_day``.
"""

from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict

from kite_trader.config import Settings, StrategyConfig
from kite_trader.costs.charges import round_trip_cost
from kite_trader.data.candle_builder import LiveState
from kite_trader.data.daily_stats import DailyStats
from kite_trader.intraday.risk.position_sizer import risk_quantity
from kite_trader.models import Side

log = logging.getLogger(__name__)


class ScannerParams(BaseModel):
    """Base for each scanner's thresholds (``strategies.<name>.scanner`` in settings)."""

    model_config = ConfigDict(extra="forbid", frozen=True)


@dataclass(frozen=True, slots=True)
class Candidate:
    """What a scanner proposes; the base class sizes and cost-checks it."""

    symbol: str
    instrument_token: int
    side: Side | None  # None = either direction (e.g. ORB before the breakout)
    score: float
    entry: Decimal
    stop: Decimal
    target: Decimal
    levels: dict[str, Decimal] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ScanResult:
    strategy: str
    symbol: str
    instrument_token: int
    side: Side | None
    score: float
    entry: Decimal
    stop: Decimal
    target: Decimal
    quantity: int  # planned, risk-based
    expected_move_rupees: Decimal  # |target - entry| * quantity
    round_trip_cost: Decimal
    levels: dict[str, Decimal]
    meta: dict[str, Any]

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> ScanResult:
        side = d["side"]
        return cls(
            strategy=d["strategy"],
            symbol=d["symbol"],
            instrument_token=int(d["instrument_token"]),
            side=None if side == "EITHER" else Side(side),
            score=float(d["score"]),
            entry=Decimal(d["entry"]),
            stop=Decimal(d["stop"]),
            target=Decimal(d["target"]),
            quantity=int(d["quantity"]),
            expected_move_rupees=Decimal(d["expected_move_rupees"]),
            round_trip_cost=Decimal(d["round_trip_cost"]),
            levels={k: Decimal(v) for k, v in d["levels"].items()},
            meta=dict(d["meta"]),
        )

    def to_json(self) -> dict[str, Any]:
        def conv(v: Any) -> Any:
            if isinstance(v, Decimal):
                return str(v)
            if isinstance(v, float):
                return round(v, 4) if math.isfinite(v) else None  # JSON has no NaN
            return v

        return {
            "strategy": self.strategy,
            "symbol": self.symbol,
            "instrument_token": self.instrument_token,
            "side": self.side.value if self.side else "EITHER",
            "score": round(self.score, 4),
            "entry": str(self.entry),
            "stop": str(self.stop),
            "target": str(self.target),
            "quantity": self.quantity,
            "expected_move_rupees": str(self.expected_move_rupees),
            "round_trip_cost": str(self.round_trip_cost),
            "levels": {k: str(v) for k, v in self.levels.items()},
            "meta": {k: conv(v) for k, v in self.meta.items()},
        }


def planned_quantity(entry: Decimal, stop: Decimal, settings: Settings) -> int:
    """Risk-based size (same formula the trader uses), without the live margin check."""
    return risk_quantity(entry, stop, settings)


class Scanner(ABC):
    name: ClassVar[str]
    Params: ClassVar[type[ScannerParams]] = ScannerParams

    def __init__(self, settings: Settings, strategy: StrategyConfig | None = None) -> None:
        cfg = strategy or settings.strategies.get(self.name) or StrategyConfig()
        self.settings = settings
        self.params: Any = self.Params.model_validate(cfg.scanner)
        self.top_n = cfg.max_symbols_per_day
        self.stats: dict[int, DailyStats] = {}
        self.rejections: dict[str, str] = {}

    def prepare(self, daily_stats: Mapping[int, DailyStats]) -> None:
        """Called pre-market with the universe's daily stats."""
        self.stats = dict(daily_stats)

    def reject(self, symbol: str, reason: str) -> None:
        self.rejections[symbol] = reason

    @abstractmethod
    def find_candidates(self, live: LiveState) -> list[Candidate]:
        """Strategy-specific filters. Call ``self.reject`` for every symbol dropped."""

    def scan(self, live: LiveState) -> list[ScanResult]:
        self.rejections = {}
        max_spread = self.settings.scan.max_spread_pct
        ratio = self.settings.scan.min_reward_cost_ratio
        results: list[ScanResult] = []
        for c in self.find_candidates(live):
            state = live.symbols.get(c.instrument_token)
            spread = state.spread_pct if state else None
            if spread is None:
                self.reject(c.symbol, "no bid/ask depth at scan time")
                continue
            if spread > max_spread:
                self.reject(c.symbol, f"spread {spread:.3f}% > {max_spread}%")
                continue
            qty = planned_quantity(c.entry, c.stop, self.settings)
            if qty < 1:
                self.reject(c.symbol, "stop too wide for risk_per_trade (qty < 1)")
                continue
            entry_value, target_value = c.entry * qty, c.target * qty
            if c.side is Side.SELL:
                cost = round_trip_cost(target_value, entry_value, self.settings.charges).total
            else:  # BUY, or EITHER (costed as long; near-symmetric)
                cost = round_trip_cost(entry_value, target_value, self.settings.charges).total
            move = abs(c.target - c.entry) * qty
            if move < ratio * cost:
                self.reject(c.symbol, f"expected move Rs {move} < {ratio}x cost Rs {cost}")
                continue
            results.append(
                ScanResult(
                    strategy=self.name,
                    symbol=c.symbol,
                    instrument_token=c.instrument_token,
                    side=c.side,
                    score=c.score,
                    entry=c.entry,
                    stop=c.stop,
                    target=c.target,
                    quantity=qty,
                    expected_move_rupees=move,
                    round_trip_cost=cost,
                    levels=c.levels,
                    meta=c.meta,
                )
            )
        results.sort(key=lambda r: r.score, reverse=True)
        for dropped in results[self.top_n :]:
            self.reject(dropped.symbol, f"ranked below top {self.top_n}")
        return results[: self.top_n]
