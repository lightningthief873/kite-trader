"""One charge entry point for both products.

* ``MIS`` (intraday): ``costs.charges`` with ``ChargeRates`` from settings.yaml. Brokerage
  is the lower of 0.03% and Rs 20 PER EXECUTED ORDER, so above ~Rs 66,667 an order pays
  the flat Rs 20 and brokerage stops growing with size.
* ``CNC`` (delivery): ``costs.delivery`` with ``DeliveryChargeRates`` from weekly.yaml.
  Brokerage 0 at any size; a flat Rs 15.34 DP charge per scrip per sell day, which weighs
  heavily on small positions and is negligible on large ones.

Both return a ``CostBreakdown`` with the same fields (``dp`` is 0 for MIS).
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from decimal import Decimal
from typing import Literal

from kite_trader.config import ChargeRates
from kite_trader.costs import charges, delivery
from kite_trader.costs.delivery import DeliveryChargeRates

ProductName = Literal["MIS", "CNC"]
_ZERO = Decimal(0)


@dataclass(frozen=True, slots=True)
class CostBreakdown:
    product: str
    brokerage: Decimal
    stt: Decimal
    txn: Decimal
    sebi: Decimal
    gst: Decimal
    stamp: Decimal
    dp: Decimal
    total: Decimal

    def pct_of(self, value: Decimal) -> Decimal:
        """Total as a percentage of ``value`` (e.g. the buy value)."""
        return self.total / value * 100 if value else _ZERO

    def as_dict(self) -> dict[str, str]:
        return {f.name: str(getattr(self, f.name)) for f in fields(self)}


def round_trip(
    product: ProductName | str,
    buy_value: Decimal,
    sell_value: Decimal,
    *,
    intraday_rates: ChargeRates | None = None,
    delivery_rates: DeliveryChargeRates | None = None,
) -> CostBreakdown:
    """All charges for one buy order and one sell order of a single scrip.

    MIS: one executed order per leg (each leg's brokerage capped separately). CNC: sold on
    one day (one DP charge). Rates default to settings.yaml / weekly.yaml."""
    p = str(product).upper()
    if p == "MIS":
        c = charges.round_trip_cost(buy_value, sell_value, intraday_rates)
        return CostBreakdown(
            "MIS", c.brokerage, c.stt, c.txn, c.sebi, c.gst, c.stamp, _ZERO, c.total
        )
    if p == "CNC":
        d = delivery.round_trip_cost(buy_value, sell_value, delivery_rates)
        return CostBreakdown(
            "CNC", d.brokerage, d.stt, d.txn, d.sebi, d.gst, d.stamp, d.dp, d.total
        )
    raise ValueError(f"unknown product {product!r}; expected MIS or CNC")
