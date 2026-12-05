"""Zerodha NSE equity-DELIVERY (CNC) charge calculator, for the weekly track.

Same conventions as ``costs.charges`` (intraday): every component is computed exactly in
``Decimal`` and rounded to paise (half-up) per component; GST is computed on the
*unrounded* brokerage + SEBI + exchange charges. Rates come from ``config/weekly.yaml``
(verify them at https://zerodha.com/charges before trading).

Delivery differs from intraday:
* brokerage 0;
* STT 0.1% on BOTH buy and sell (intraday: 0.025% on sell only);
* stamp duty 0.015% on buy (intraday: 0.003%);
* DP charge: a flat fee per scrip per day on which it is SOLD from the demat account,
  whatever the quantity. A round trip here is one buy and one sell day, so one DP
  charge. That fixed fee dominates small positions: on Rs 3,333 it is ~0.46% alone.

On the real contract note STT and stamp duty are rounded per contract note, so per-trade
figures here can differ by a few paise (STT by up to a rupee) from the bill.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from decimal import ROUND_CEILING, Decimal
from functools import lru_cache

from pydantic import BaseModel, ConfigDict, Field

from kite_trader.utils.ticks import quantize_paise

_HUNDRED = Decimal(100)
_CRORE = Decimal(10_000_000)
_ZERO = Decimal(0)
_MAX_ITER = 100
_EPS = Decimal("1e-9")


class DeliveryChargeRates(BaseModel):
    """``*_pct`` fields are percentages (0.1 == 0.1%)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    brokerage_pct: Decimal = Field(default=Decimal("0"), ge=0)  # Zerodha: free for delivery
    stt_pct: Decimal = Field(default=Decimal("0.1"), ge=0)  # on buy AND sell
    exchange_txn_pct: Decimal = Field(default=Decimal("0.00322"), ge=0)  # each side
    sebi_per_crore: Decimal = Field(default=Decimal("10"), ge=0)
    gst_pct: Decimal = Field(default=Decimal("18"), ge=0)  # on brokerage + SEBI + txn
    stamp_buy_pct: Decimal = Field(default=Decimal("0.015"), ge=0)
    dp_per_scrip_sell_day: Decimal = Field(default=Decimal("15.34"), ge=0)  # flat, Rs


@dataclass(frozen=True, slots=True)
class DeliveryBreakdown:
    brokerage: Decimal
    stt: Decimal
    txn: Decimal
    sebi: Decimal
    gst: Decimal
    stamp: Decimal
    dp: Decimal
    total: Decimal

    def as_dict(self) -> dict[str, str]:
        return {f.name: str(getattr(self, f.name)) for f in fields(self)}


@lru_cache(maxsize=1)
def default_rates() -> DeliveryChargeRates:
    """Delivery rates from config/weekly.yaml."""
    from kite_trader.weekly.config import load_weekly_settings  # noqa: PLC0415 - avoids a cycle

    return load_weekly_settings().charges


def _exact(buy_value: Decimal, sell_value: Decimal, r: DeliveryChargeRates) -> dict[str, Decimal]:
    turnover = buy_value + sell_value
    brokerage = turnover * r.brokerage_pct / _HUNDRED
    txn = turnover * r.exchange_txn_pct / _HUNDRED
    sebi = turnover * r.sebi_per_crore / _CRORE
    return {
        "brokerage": brokerage,
        "stt": turnover * r.stt_pct / _HUNDRED,
        "txn": txn,
        "sebi": sebi,
        "gst": (brokerage + txn + sebi) * r.gst_pct / _HUNDRED,
        "stamp": buy_value * r.stamp_buy_pct / _HUNDRED,
        "dp": r.dp_per_scrip_sell_day if sell_value > 0 else _ZERO,
    }


def round_trip_cost(
    buy_value: Decimal, sell_value: Decimal, rates: DeliveryChargeRates | None = None
) -> DeliveryBreakdown:
    """All charges for buying ``buy_value`` and selling ``sell_value`` of one scrip, sold on
    one day (one DP charge). ``sell_value`` 0 = buy leg only (no DP charge)."""
    b, s = Decimal(buy_value), Decimal(sell_value)
    if b < 0 or s < 0:
        raise ValueError("values must be >= 0")
    parts = {k: quantize_paise(v) for k, v in _exact(b, s, rates or default_rates()).items()}
    return DeliveryBreakdown(**parts, total=sum(parts.values(), _ZERO))


def required_gross_pct(
    position_value: Decimal, net_target_rupees: Decimal, rates: DeliveryChargeRates | None = None
) -> Decimal:
    """Percent price rise on a long position worth ``position_value`` needed to net
    ``net_target_rupees`` after all delivery charges (0 = break-even). Rounded UP to 4
    decimal places (1.3777 means 1.3777%).

    Solves ``S - V - cost(V, S) = net`` for the sell value ``S`` by fixed-point iteration
    (cost grows ~0.1% per rupee of ``S``, so it contracts in a few steps)."""
    v = Decimal(position_value)
    net = Decimal(net_target_rupees)
    if v <= 0:
        raise ValueError("position_value must be positive")
    r = rates or default_rates()
    sell = v + net
    for _ in range(_MAX_ITER):
        nxt = v + net + sum(_exact(v, sell, r).values(), _ZERO)
        if abs(nxt - sell) < _EPS:
            sell = nxt
            break
        sell = nxt
    pct = (sell - v) / v * _HUNDRED
    return pct.quantize(Decimal("0.0001"), rounding=ROUND_CEILING)
