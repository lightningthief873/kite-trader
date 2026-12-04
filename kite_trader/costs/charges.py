"""Zerodha NSE equity-intraday charge calculator.

Every component is computed exactly in ``Decimal`` and rounded to paise (half-up) only
for display; GST is computed on the *unrounded* brokerage + SEBI + exchange charges,
matching Zerodha's brokerage calculator. Rates come from ``settings.yaml``.

Note: on the real contract note STT and stamp duty are rounded per contract note
(whole day), so per-trade figures here can differ by a few paise from the bill.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from decimal import Decimal
from functools import lru_cache

from kite_trader.config import ChargeRates, load_settings
from kite_trader.models import Side
from kite_trader.utils.ticks import DEFAULT_TICK, Rounding, quantize_paise, round_to_tick

_HUNDRED = Decimal(100)
_CRORE = Decimal(10_000_000)
_ZERO = Decimal(0)
_MAX_ITER = 100


@dataclass(frozen=True, slots=True)
class ChargeBreakdown:
    brokerage: Decimal
    stt: Decimal
    txn: Decimal
    sebi: Decimal
    gst: Decimal
    stamp: Decimal
    total: Decimal

    def as_dict(self) -> dict[str, str]:
        return {f.name: str(getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def zero(cls) -> ChargeBreakdown:
        return cls(_ZERO, _ZERO, _ZERO, _ZERO, _ZERO, _ZERO, _ZERO)

    @classmethod
    def from_dict(cls, d: dict[str, str]) -> ChargeBreakdown:
        return cls(**{f.name: Decimal(d[f.name]) for f in fields(cls)})

    def __add__(self, other: ChargeBreakdown) -> ChargeBreakdown:
        return ChargeBreakdown(
            *(getattr(self, f.name) + getattr(other, f.name) for f in fields(self))
        )


@lru_cache(maxsize=1)
def default_rates() -> ChargeRates:
    """Charge rates from config/settings.yaml (credentials not required)."""
    return load_settings(env_path=None).charges


def _brokerage(value: Decimal, r: ChargeRates) -> Decimal:
    if value <= 0:
        return _ZERO
    return min(value * r.brokerage_pct / _HUNDRED, r.brokerage_cap_per_order)


def _exact(buy_value: Decimal, sell_value: Decimal, r: ChargeRates) -> dict[str, Decimal]:
    turnover = buy_value + sell_value
    brokerage = _brokerage(buy_value, r) + _brokerage(sell_value, r)
    txn = turnover * r.exchange_txn_pct / _HUNDRED
    sebi = turnover * r.sebi_per_crore / _CRORE
    return {
        "brokerage": brokerage,
        "stt": sell_value * r.stt_sell_pct / _HUNDRED,
        "txn": txn,
        "sebi": sebi,
        "gst": (brokerage + txn + sebi) * r.gst_pct / _HUNDRED,
        "stamp": buy_value * r.stamp_buy_pct / _HUNDRED,
    }


def _breakdown(exact: dict[str, Decimal]) -> ChargeBreakdown:
    parts = {k: quantize_paise(v) for k, v in exact.items()}
    return ChargeBreakdown(**parts, total=sum(parts.values(), _ZERO))


def round_trip_cost(
    buy_value: Decimal, sell_value: Decimal, rates: ChargeRates | None = None
) -> ChargeBreakdown:
    """All charges for one buy order worth ``buy_value`` and one sell worth ``sell_value``."""
    return _breakdown(_exact(Decimal(buy_value), Decimal(sell_value), rates or default_rates()))


def leg_charges(value: Decimal, side: Side, rates: ChargeRates | None = None) -> ChargeBreakdown:
    """Charges attributable to a single executed order (used per fill by the paper broker)."""
    v = Decimal(value)
    buy, sell = (v, _ZERO) if side is Side.BUY else (_ZERO, v)
    return _breakdown(_exact(buy, sell, rates or default_rates()))


def _exit_price_for_net(
    net: Decimal, price: Decimal, qty: int, side: Side, rates: ChargeRates
) -> Decimal:
    """Exact (unrounded) exit price where gross P&L - charges == net. Fixed-point iteration;
    charges grow ~0.06% per rupee of exit value so this contracts in a few steps."""
    entry_value = price * qty
    exit_price = price
    for _ in range(_MAX_ITER):
        exit_value = exit_price * qty
        buy, sell = (entry_value, exit_value) if side is Side.BUY else (exit_value, entry_value)
        cost = sum(_exact(buy, sell, rates).values(), _ZERO)
        nxt = price + side.sign * (net + cost) / qty
        if abs(nxt - exit_price) < Decimal("1e-9"):
            return nxt
        exit_price = nxt
    return exit_price


def breakeven_move_pct(
    price: Decimal, qty: int, side: Side = Side.BUY, rates: ChargeRates | None = None
) -> Decimal:
    """Percent move from ``price`` needed for gross profit to cover all charges.

    Rounded up to 4 decimal places (so 0.1067 means 0.1067%).
    """
    if qty <= 0 or price <= 0:
        raise ValueError("price and qty must be positive")
    p = Decimal(price)
    exit_price = _exit_price_for_net(_ZERO, p, qty, side, rates or default_rates())
    pct = abs(exit_price - p) / p * _HUNDRED
    return pct.quantize(Decimal("0.0001"), rounding="ROUND_CEILING")


def min_target_for_net(
    net_rupees: Decimal,
    price: Decimal,
    qty: int,
    side: Side = Side.BUY,
    *,
    tick: Decimal = DEFAULT_TICK,
    rates: ChargeRates | None = None,
) -> Decimal:
    """Nearest tick-valid exit price that yields at least ``net_rupees`` after all charges."""
    if qty <= 0 or price <= 0:
        raise ValueError("price and qty must be positive")
    r = rates or default_rates()
    p = Decimal(price)
    net = Decimal(net_rupees)
    exact = _exit_price_for_net(net, p, qty, side, r)
    direction = Rounding.UP if side is Side.BUY else Rounding.DOWN
    target = round_to_tick(exact, tick, direction)

    # Confirm with paise-rounded charges; step one tick further if rounding ate the margin.
    for _ in range(_MAX_ITER):
        entry_value, exit_value = p * qty, target * qty
        buy, sell = (entry_value, exit_value) if side is Side.BUY else (exit_value, entry_value)
        if (sell - buy) - round_trip_cost(buy, sell, r).total >= net:
            return target
        target += side.sign * Decimal(tick)
    raise ArithmeticError("could not find a target price")  # pragma: no cover
