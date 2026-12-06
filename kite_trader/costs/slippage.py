"""Slippage = half-spread + market impact, per order, with a liquidity cap.

* Liquidity tier from the stock's 60-day MEDIAN daily traded value (close x volume, Rs):
  tiers are (minimum median traded value, half-spread %) pairs, most liquid first.
* Impact (square-root law) = ``impact_k`` x sqrt(order value / median daily traded
  value), as a FRACTION of price. With k = 0.1: an order of 0.1% of a day's value costs
  0.1 x 0.0316 = 0.32%; 1% of a day's value costs 1.0%.
* An order above ``max_adv_fraction`` (2%) of the median daily traded value is not
  allowed: ``quote`` returns None and the caller skips (and counts) it.

Slippage applies to EACH order (entry and exit), against the trader: a buy fills higher,
a sell lower.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

FloatArr = npt.NDArray[np.float64]
_HUNDRED = Decimal(100)


class SpreadTier(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    min_median_traded_value: Decimal = Field(ge=0)  # Rs/day, 60-day median
    half_spread_pct: Decimal = Field(ge=0)  # % of price, per order


def _default_tiers() -> list[SpreadTier]:
    return [
        SpreadTier(min_median_traded_value=Decimal("2000000000"), half_spread_pct=Decimal("0.02")),
        SpreadTier(min_median_traded_value=Decimal("500000000"), half_spread_pct=Decimal("0.05")),
        SpreadTier(min_median_traded_value=Decimal("100000000"), half_spread_pct=Decimal("0.10")),
        SpreadTier(min_median_traded_value=Decimal("0"), half_spread_pct=Decimal("0.20")),
    ]


class SlippageSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tiers: list[SpreadTier] = Field(default_factory=_default_tiers)
    impact_k: Decimal = Field(default=Decimal("0.1"), ge=0)
    max_adv_fraction: Decimal = Field(default=Decimal("0.02"), gt=0, le=1)
    median_window_days: int = Field(default=60, ge=5)

    @model_validator(mode="after")
    def _ordered(self) -> SlippageSettings:
        mins = [t.min_median_traded_value for t in self.tiers]
        if not mins or mins != sorted(mins, reverse=True) or mins[-1] != 0:
            raise ValueError("tiers: most liquid first, descending minimums, last minimum 0")
        return self


@dataclass(frozen=True, slots=True)
class SlippageQuote:
    tier: int  # 1 = most liquid
    half_spread_pct: Decimal
    impact_pct: Decimal
    adv_fraction: Decimal  # order value / median daily traded value

    @property
    def total_pct(self) -> Decimal:
        return self.half_spread_pct + self.impact_pct

    def buy_price(self, price: Decimal) -> Decimal:
        return price * (1 + self.total_pct / _HUNDRED)

    def sell_price(self, price: Decimal) -> Decimal:
        return price * (1 - self.total_pct / _HUNDRED)


class SlippageModel:
    def __init__(self, settings: SlippageSettings | None = None) -> None:
        self.s = settings or SlippageSettings()

    def tier(self, median_traded_value: Decimal) -> int:
        for i, t in enumerate(self.s.tiers, 1):
            if median_traded_value >= t.min_median_traded_value:
                return i
        return len(self.s.tiers)

    def quote(self, order_value: Decimal, median_traded_value: Decimal) -> SlippageQuote | None:
        """Slippage for one order, or None if it exceeds the liquidity cap (skip it)."""
        if median_traded_value <= 0:
            return None
        frac = Decimal(order_value) / Decimal(median_traded_value)
        if frac > self.s.max_adv_fraction:
            return None
        tier = self.tier(Decimal(median_traded_value))
        impact = self.s.impact_k * Decimal(repr(math.sqrt(float(frac)))) * _HUNDRED
        return SlippageQuote(tier, self.s.tiers[tier - 1].half_spread_pct, impact, frac)


def median_traded_value(
    close: Sequence[float] | FloatArr, volume: Sequence[float] | FloatArr, window: int = 60
) -> FloatArr:
    """Causal rolling median of close x volume over ``window`` days (NaN until full).
    Read it at the PREVIOUS day for an order placed today (no same-day volume)."""
    tv = pd.Series(np.asarray(close, dtype=float) * np.asarray(volume, dtype=float))
    return np.array(tv.rolling(window, min_periods=window).median().to_numpy(dtype=float))
