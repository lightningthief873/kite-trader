"""Weekly-track strategies and their registry.

Defaults live on each strategy's dataclass; ``config/weekly.yaml`` (``strategies:``)
overrides them, and ``--params`` overrides that. Unknown parameter names raise.

* ``weekly_momentum``  (A) Monday open, risk-adjusted 4-week momentum, market filter.
* ``weekly_reversal``  (B) Monday open, last week's worst losers still in an uptrend.
* ``midweek_pullback`` (C) Mon-Thu, RSI(2) dip in an uptrend, target the 5-day SMA.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import fields, replace
from typing import Any

from kite_trader.weekly.strategies.base import DecisionView, EntrySignal, Strategy, market_ok
from kite_trader.weekly.strategies.midweek_pullback import MidweekPullback
from kite_trader.weekly.strategies.weekly_momentum import WeeklyMomentum
from kite_trader.weekly.strategies.weekly_reversal import WeeklyReversal

__all__ = [
    "REGISTRY",
    "DecisionView",
    "EntrySignal",
    "MidweekPullback",
    "Strategy",
    "WeeklyMomentum",
    "WeeklyReversal",
    "build_strategy",
    "market_ok",
    "strategy_params",
]

REGISTRY: dict[str, Callable[[], Strategy]] = {
    "weekly_momentum": WeeklyMomentum,
    "weekly_reversal": WeeklyReversal,
    "midweek_pullback": MidweekPullback,
}

_FIXED = {"name", "entry_on"}


def _coerce(current: Any, value: Any) -> Any:
    if isinstance(current, bool):
        if isinstance(value, str):
            if value.lower() not in {"true", "false"}:
                raise ValueError(f"expected true/false, got {value!r}")
            return value.lower() == "true"
        return bool(value)
    if isinstance(current, int):
        f = float(value)
        if f != int(f):
            raise ValueError(f"expected a whole number, got {value!r}")
        return int(f)
    return type(current)(value)


def build_strategy(name: str, *overrides: Mapping[str, Any] | None) -> Strategy:
    """A registered strategy; each mapping in ``overrides`` (e.g. weekly.yaml, then
    --params) replaces matching defaults. Unknown keys raise ``ValueError``."""
    if name not in REGISTRY:
        raise ValueError(f"unknown strategy {name!r}; known: {', '.join(sorted(REGISTRY))}")
    s = REGISTRY[name]()
    allowed = {f.name for f in fields(s)} - _FIXED  # type: ignore[arg-type]
    for params in overrides:
        if not params:
            continue
        bad = set(params) - allowed
        if bad:
            raise ValueError(f"{name}: unknown params {sorted(bad)}; allowed: {sorted(allowed)}")
        typed = {k: _coerce(getattr(s, k), v) for k, v in params.items()}
        s = replace(s, **typed)  # type: ignore[type-var]
    return s


def strategy_params(s: Strategy) -> dict[str, Any]:
    return {f.name: getattr(s, f.name) for f in fields(s)}  # type: ignore[arg-type]
