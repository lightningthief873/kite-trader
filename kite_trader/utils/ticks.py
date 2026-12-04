"""Exact Decimal helpers for prices and tick-size rounding."""

from __future__ import annotations

from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal
from enum import StrEnum

DEFAULT_TICK = Decimal("0.05")

Number = Decimal | int | str | float


class Rounding(StrEnum):
    NEAREST = "nearest"
    UP = "up"
    DOWN = "down"


_MODES = {
    Rounding.NEAREST: ROUND_HALF_UP,
    Rounding.UP: ROUND_CEILING,
    Rounding.DOWN: ROUND_FLOOR,
}


def to_decimal(value: Number) -> Decimal:
    """Convert to Decimal. Floats go via ``str`` so 0.1 becomes Decimal('0.1')."""
    if isinstance(value, Decimal):
        return value
    if isinstance(value, float):
        return Decimal(str(value))
    return Decimal(value)


def round_to_tick(
    price: Number,
    tick: Number = DEFAULT_TICK,
    direction: Rounding | str = Rounding.NEAREST,
) -> Decimal:
    """Round ``price`` to a multiple of ``tick``.

    ``direction`` is ``nearest`` (half-up), ``up`` (ceiling) or ``down`` (floor).
    The result carries the tick's decimal places, e.g. ``Decimal('101.35')``.
    """
    p = to_decimal(price)
    t = to_decimal(tick)
    if t <= 0:
        raise ValueError(f"tick must be positive, got {t}")
    units = (p / t).quantize(Decimal(1), rounding=_MODES[Rounding(direction)])
    return (units * t).quantize(t)


def quantize_paise(value: Decimal) -> Decimal:
    """Round a rupee amount to 2 decimal places, half-up."""
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
