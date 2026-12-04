"""Hand-computed checks of the Zerodha intraday charge maths.

Rates (settings.yaml): brokerage 0.03% capped Rs20/order, STT 0.025% sell,
NSE txn 0.00322%, SEBI Rs10/crore, GST 18% on (brokerage+txn+SEBI), stamp 0.003% buy.
"""

from __future__ import annotations

from decimal import Decimal as D

import pytest

from kite_trader.config import ChargeRates, Settings
from kite_trader.costs.charges import (
    breakeven_move_pct,
    leg_charges,
    min_target_for_net,
    round_trip_cost,
)
from kite_trader.models import Side


@pytest.fixture
def rates() -> ChargeRates:
    # Pinned to the rates the hand calculations below use, independent of whatever is
    # currently in settings.yaml (which the user updates as Zerodha/NSE change them).
    return ChargeRates(exchange_txn_pct=D("0.00322"))


def test_settings_rates_load(settings: Settings) -> None:
    assert settings.charges.brokerage_cap_per_order == D("20")
    assert settings.charges.exchange_txn_pct > 0


def test_buy_10000_sell_10050(rates: ChargeRates) -> None:
    # brokerage 3.00 + 3.015          = 6.015    -> 6.02
    # STT       10050 * 0.025%        = 2.5125   -> 2.51
    # txn       20050 * 0.00322%      = 0.64561  -> 0.65
    # SEBI      20050 * 10 / 1e7      = 0.02005  -> 0.02
    # GST       18% * (6.015 + 0.64561 + 0.02005) = 1.2025188 -> 1.20
    # stamp     10000 * 0.003%        = 0.30
    c = round_trip_cost(D("10000"), D("10050"), rates)
    assert (c.brokerage, c.stt, c.txn, c.sebi, c.gst, c.stamp) == (
        D("6.02"),
        D("2.51"),
        D("0.65"),
        D("0.02"),
        D("1.20"),
        D("0.30"),
    )
    assert c.total == D("10.70")
    assert D("50") - c.total == D("39.30")  # net on a Rs 50 gross move


def test_buy_50000_sell_50250(rates: ChargeRates) -> None:
    # brokerage 15.00 + 15.075 (both under the Rs20 cap) = 30.075 -> 30.08
    # STT       50250 * 0.025%        = 12.5625  -> 12.56
    # txn       100250 * 0.00322%     = 3.22805  -> 3.23
    # SEBI      100250 * 10 / 1e7     = 0.10025  -> 0.10
    # GST       18% * (30.075 + 3.22805 + 0.10025) = 6.012594 -> 6.01
    # stamp     50000 * 0.003%        = 1.50
    c = round_trip_cost(D("50000"), D("50250"), rates)
    assert (c.brokerage, c.stt, c.txn, c.sebi, c.gst, c.stamp) == (
        D("30.08"),
        D("12.56"),
        D("3.23"),
        D("0.10"),
        D("6.01"),
        D("1.50"),
    )
    assert c.total == D("53.48")
    assert D("250") - c.total == D("196.52")


def test_brokerage_cap_applies_per_order(rates: ChargeRates) -> None:
    # 0.03% of 100,000 = 30 -> capped at 20 per order, 40 for the round trip
    c = round_trip_cost(D("100000"), D("100000"), rates)
    assert c.brokerage == D("40.00")


def test_leg_charges_are_one_sided(rates: ChargeRates) -> None:
    buy = leg_charges(D("10000"), Side.BUY, rates)
    sell = leg_charges(D("10000"), Side.SELL, rates)
    assert buy.stt == 0 and buy.stamp == D("0.30")
    assert sell.stamp == 0 and sell.stt == D("2.50")


def test_breakeven_move_pct(rates: ChargeRates) -> None:
    pct = breakeven_move_pct(D("500"), 20, rates=rates)
    # ~Rs 10.67 of charges on Rs 10,000 -> about 0.107%
    assert D("0.106") < pct < D("0.108")
    # At the breakeven exit, gross profit covers charges (to within per-component paise rounding).
    exit_value = D("10000") * (1 + pct / 100)
    gross = exit_value - D("10000")
    assert abs(gross - round_trip_cost(D("10000"), exit_value, rates).total) <= D("0.03")


def test_breakeven_short_is_symmetric_enough(rates: ChargeRates) -> None:
    long_pct = breakeven_move_pct(D("500"), 20, Side.BUY, rates)
    short_pct = breakeven_move_pct(D("500"), 20, Side.SELL, rates)
    assert abs(long_pct - short_pct) < D("0.005")


def test_min_target_for_net_long(rates: ChargeRates) -> None:
    # Need Rs 60 net on 20 @ 500. At 503.50 (sell 10,070) charges are 10.71 -> net 59.29.
    # At 503.55 (sell 10,071): charges 10.71 -> net 60.29. So 503.55 is the answer.
    target = min_target_for_net(D("60"), D("500"), 20, rates=rates)
    assert target == D("503.55")
    assert D("71") - round_trip_cost(D("10000"), D("10071"), rates).total >= 60
    assert D("70") - round_trip_cost(D("10000"), D("10070"), rates).total < 60


def test_min_target_for_net_short(rates: ChargeRates) -> None:
    target = min_target_for_net(D("60"), D("500"), 20, Side.SELL, rates=rates)
    assert target % D("0.05") == 0
    buy_value = target * 20
    net = D("10000") - buy_value - round_trip_cost(buy_value, D("10000"), rates).total
    assert net >= 60
    worse = (target + D("0.05")) * 20
    assert D("10000") - worse - round_trip_cost(worse, D("10000"), rates).total < 60


def test_invalid_inputs(rates: ChargeRates) -> None:
    with pytest.raises(ValueError, match="positive"):
        breakeven_move_pct(D("500"), 0, rates=rates)
