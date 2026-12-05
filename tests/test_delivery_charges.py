"""Hand-computed checks of the Zerodha equity-DELIVERY charge maths (weekly track).

Rates (weekly.yaml): brokerage 0, STT 0.1% buy AND sell, NSE txn 0.00322% each side,
SEBI Rs 10/crore, GST 18% on (brokerage + SEBI + txn), stamp 0.015% buy,
DP Rs 15.34 per scrip per sell day. Components rounded to paise (half-up); GST on the
unrounded parts.

required_gross_pct closed form (to check the solver independently). With turnover
T = V + S, the cost is k*T + 0.00015*V + DP where
    k = STT 0.001 + 1.18 * (txn 0.0000322 + SEBI 0.000001) = 0.001039176.
Net = S - V - cost  =>  S = (V * (1 + k + 0.00015) + DP + net) / (1 - k)
                        = (V * 1.001189176 + 15.34 + net) / 0.998960824
"""

from __future__ import annotations

from decimal import Decimal as D

import pytest

from kite_trader.costs.delivery import (
    DeliveryChargeRates,
    default_rates,
    required_gross_pct,
    round_trip_cost,
)


@pytest.fixture
def rates() -> DeliveryChargeRates:
    # Pinned to the rates used by the hand calculations, independent of weekly.yaml.
    return DeliveryChargeRates()


def parts(c: object) -> tuple[D, ...]:
    return tuple(getattr(c, k) for k in ("brokerage", "stt", "txn", "sebi", "gst", "stamp", "dp"))


def test_weekly_yaml_rates_match_the_rule_book() -> None:
    assert default_rates() == DeliveryChargeRates()


# ------------------------------------------------------------------ flat round trips


def test_round_trip_3333_flat(rates: DeliveryChargeRates) -> None:
    # turnover 6666
    # STT    6666 * 0.1%       = 6.666     -> 6.67
    # txn    6666 * 0.00322%   = 0.2146452 -> 0.21
    # SEBI   6666 * 10 / 1e7   = 0.006666  -> 0.01
    # GST    18% * (0 + 0.2146452 + 0.006666) = 0.039836016 -> 0.04
    # stamp  3333 * 0.015%     = 0.49995   -> 0.50
    # DP     15.34
    c = round_trip_cost(D("3333"), D("3333"), rates)
    assert parts(c) == (
        D("0.00"),
        D("6.67"),
        D("0.21"),
        D("0.01"),
        D("0.04"),
        D("0.50"),
        D("15.34"),
    )
    assert c.total == D("22.77")  # 0.68% of the position just to buy and sell flat


def test_round_trip_5000_flat(rates: DeliveryChargeRates) -> None:
    # turnover 10000: STT 10.00, txn 0.322 -> 0.32, SEBI 0.01, GST 18% * 0.332 = 0.05976
    # -> 0.06, stamp 0.75, DP 15.34
    c = round_trip_cost(D("5000"), D("5000"), rates)
    assert parts(c) == (
        D("0.00"),
        D("10.00"),
        D("0.32"),
        D("0.01"),
        D("0.06"),
        D("0.75"),
        D("15.34"),
    )
    assert c.total == D("26.48")


def test_round_trip_10000_flat(rates: DeliveryChargeRates) -> None:
    # turnover 20000: STT 20.00, txn 0.644 -> 0.64, SEBI 0.02, GST 18% * 0.664 = 0.11952
    # -> 0.12, stamp 1.50, DP 15.34
    c = round_trip_cost(D("10000"), D("10000"), rates)
    assert parts(c) == (
        D("0.00"),
        D("20.00"),
        D("0.64"),
        D("0.02"),
        D("0.12"),
        D("1.50"),
        D("15.34"),
    )
    assert c.total == D("37.62")


# ------------------------------------------------------------------ winning round trips


def test_round_trip_3333_to_3383(rates: DeliveryChargeRates) -> None:
    # turnover 6716: STT 6.716 -> 6.72, txn 0.2162552 -> 0.22, SEBI 0.006716 -> 0.01,
    # GST 18% * 0.2229712 = 0.040134816 -> 0.04, stamp 0.49995 -> 0.50, DP 15.34
    c = round_trip_cost(D("3333"), D("3383"), rates)
    assert parts(c) == (
        D("0.00"),
        D("6.72"),
        D("0.22"),
        D("0.01"),
        D("0.04"),
        D("0.50"),
        D("15.34"),
    )
    assert c.total == D("22.83")
    assert D("50") - c.total == D("27.17")  # a 1.5% move nets only Rs 27


def test_round_trip_5000_to_5075(rates: DeliveryChargeRates) -> None:
    # turnover 10075: STT 10.075 -> 10.08, txn 0.324415 -> 0.32, SEBI 0.010075 -> 0.01,
    # GST 18% * 0.33449 = 0.0602082 -> 0.06, stamp 0.75, DP 15.34
    c = round_trip_cost(D("5000"), D("5075"), rates)
    assert c.total == D("26.56")
    assert D("75") - c.total == D("48.44")


def test_round_trip_10000_to_10150(rates: DeliveryChargeRates) -> None:
    # turnover 20150: STT 20.15, txn 0.648830 -> 0.65, SEBI 0.02015 -> 0.02,
    # GST 18% * 0.66898 = 0.1204164 -> 0.12, stamp 1.50, DP 15.34
    c = round_trip_cost(D("10000"), D("10150"), rates)
    assert parts(c) == (
        D("0.00"),
        D("20.15"),
        D("0.65"),
        D("0.02"),
        D("0.12"),
        D("1.50"),
        D("15.34"),
    )
    assert c.total == D("37.78")
    assert D("150") - c.total == D("112.22")


def test_dp_charge_is_flat_and_only_on_a_sell(rates: DeliveryChargeRates) -> None:
    small = round_trip_cost(D("1000"), D("1000"), rates)
    big = round_trip_cost(D("100000"), D("100000"), rates)
    assert small.dp == big.dp == D("15.34")
    buy_only = round_trip_cost(D("10000"), D("0"), rates)
    assert buy_only.dp == D("0.00") and buy_only.stt == D("10.00") and buy_only.stamp == D("1.50")
    with pytest.raises(ValueError, match=">= 0"):
        round_trip_cost(D("-1"), D("0"), rates)


def test_brokerage_rate_flows_into_gst() -> None:
    # 0.03% brokerage on turnover 20000 = 6.00; GST 18% * (6 + 0.644 + 0.02) = 1.19952
    c = round_trip_cost(D("10000"), D("10000"), DeliveryChargeRates(brokerage_pct=D("0.03")))
    assert c.brokerage == D("6.00") and c.gst == D("1.20")


# ------------------------------------------------------------------ required gross %


@pytest.mark.parametrize(
    ("value", "net", "expected"),
    [
        # weekly Rs 100 split over 3 / 2 / 1 positions
        # 3333: S = (3333*1.001189176 + 15.34 + 33.33) / 0.998960824 = 3389.15545 -> 1.684832%
        ("3333", "33.33", "1.6849"),
        # 5000: S = (5005.94588 + 15.34 + 50) / 0.998960824 = 5076.56132 -> 1.531226%
        ("5000", "50", "1.5313"),
        # 10000: S = (10011.89176 + 15.34 + 100) / 0.998960824 = 10137.76668 -> 1.377667%
        ("10000", "100", "1.3777"),
        # break-even (net 0)
        ("3333", "0", "0.6838"),  # S = 3355.79078
        ("5000", "0", "0.5302"),  # S = 5026.50931
        ("10000", "0", "0.3767"),  # S = 10037.66266
    ],
)
def test_required_gross_pct(
    rates: DeliveryChargeRates, value: str, net: str, expected: str
) -> None:
    assert required_gross_pct(D(value), D(net), rates) == D(expected)


def test_required_gross_pct_round_trips_with_paise_rounding(rates: DeliveryChargeRates) -> None:
    """Selling at the required move really nets at least the target (within a paisa)."""
    for value, net in (("3333", "33.33"), ("5000", "50"), ("10000", "100")):
        v = D(value)
        sell = v * (1 + required_gross_pct(v, D(net), rates) / 100)
        got = sell - v - round_trip_cost(v, sell, rates).total
        assert got >= D(net) - D("0.01")


def test_required_gross_pct_validation(rates: DeliveryChargeRates) -> None:
    with pytest.raises(ValueError, match="positive"):
        required_gross_pct(D("0"), D("100"), rates)
