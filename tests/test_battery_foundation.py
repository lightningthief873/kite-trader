"""Battery track foundation: product-generic charges (incl. the MIS brokerage cap at size),
slippage (half-spread tiers, sqrt impact, liquidity cap), battery.yaml, the holdout guard
and the guarded data layer."""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, time, timedelta
from decimal import Decimal as D
from pathlib import Path

import numpy as np
import pytest

from kite_trader.backtest.data_loader import HistoryStore
from kite_trader.config import ChargeRates
from kite_trader.costs.delivery import DeliveryChargeRates
from kite_trader.costs.products import round_trip
from kite_trader.costs.slippage import SlippageModel, SlippageSettings, median_traded_value
from kite_trader.models import Candle
from kite_trader.research.battery.config import (
    PREREGISTERED_GATES,
    BatterySettings,
    HoldoutSettings,
    load_battery_settings,
)
from kite_trader.research.battery.data import (
    BatteryData,
    add_holdout_flag,
    guard_from_args,
    latest_minute_date,
)
from kite_trader.research.battery.holdout import (
    DataKind,
    HoldoutGuard,
    HoldoutLockedError,
    months_before,
)
from kite_trader.utils.clock import IST
from kite_trader.weekly.data import DailyStore

ROOT = Path(__file__).resolve().parents[1]
MIS = ChargeRates()
CNC = DeliveryChargeRates()


# ------------------------------------------------------------------ charges by product


def test_mis_brokerage_is_capped_per_order_at_large_sizes() -> None:
    # 0.03% of 50,000 = 15.00 (below the cap); of 10 lakh = 300 -> capped at 20 per order
    small = round_trip("MIS", D("50000"), D("50000"), intraday_rates=MIS)
    assert small.brokerage == D("30.00")
    big = round_trip("MIS", D("1000000"), D("1000000"), intraday_rates=MIS)
    assert big.brokerage == D("40.00")  # Rs 20 buy + Rs 20 sell
    huge = round_trip("MIS", D("25000000"), D("25000000"), intraday_rates=MIS)
    assert huge.brokerage == D("40.00")  # still flat at 2.5 crore
    # cap crossover: 0.03% x V = 20 at V = 66,666.67
    at = round_trip("MIS", D("66666"), D("0"), intraday_rates=MIS)
    over = round_trip("MIS", D("70000"), D("0"), intraday_rates=MIS)
    assert at.brokerage == D("20.00") and over.brokerage == D("20.00")
    # GST follows the capped brokerage: 18% x (40 + txn 64.40 + SEBI 2.00) = 19.152
    assert big.gst == D("19.15") and big.dp == D("0")
    # brokerage share shrinks with size
    assert big.pct_of(D("1000000")) < small.pct_of(D("50000"))


def test_cnc_has_no_brokerage_and_a_flat_dp_charge_at_any_size() -> None:
    small = round_trip("CNC", D("3333"), D("3333"), delivery_rates=CNC)
    big = round_trip("cnc", D("2500000"), D("2500000"), delivery_rates=CNC)
    assert small.brokerage == big.brokerage == D("0.00")
    assert small.dp == big.dp == D("15.34")
    assert small.total == D("22.77")  # matches tests/test_delivery_charges.py
    assert small.pct_of(D("3333")) > 10 * (big.dp / D("2500000") * 100)  # DP fades with size
    with pytest.raises(ValueError, match="MIS or CNC"):
        round_trip("NRML", D("1"), D("1"))


# ------------------------------------------------------------------ slippage


def test_slippage_tiers_impact_and_cap() -> None:
    m = SlippageModel()
    assert [m.tier(D(x)) for x in ("5e9", "2e9", "6e8", "2e8", "5e7", "0")] == [1, 1, 2, 3, 4, 4]
    # Rs 1 lakh order into Rs 100 cr/day: frac 0.0001 -> impact 0.1 x 0.01 = 0.1%
    q = m.quote(D("100000"), D("1000000000"))
    assert q is not None and q.tier == 2 and q.half_spread_pct == D("0.05")
    assert float(q.impact_pct) == pytest.approx(0.1)
    assert float(q.total_pct) == pytest.approx(0.15)
    assert float(q.buy_price(D("100"))) == pytest.approx(100.15)
    assert float(q.sell_price(D("100"))) == pytest.approx(99.85)
    # exactly 2% of ADV is allowed, above is skipped
    assert m.quote(D("2000000"), D("100000000")) is not None
    assert m.quote(D("2000001"), D("100000000")) is None
    assert m.quote(D("1"), D("0")) is None
    with pytest.raises(ValueError, match="tiers"):
        SlippageSettings.model_validate(
            {"tiers": [{"min_median_traded_value": 5, "half_spread_pct": 1}]}
        )


def test_median_traded_value_is_causal() -> None:
    rng = np.random.default_rng(1)
    close, vol = rng.uniform(90, 110, 200), rng.uniform(1e5, 1e6, 200)
    full = median_traded_value(close, vol, 60)
    assert np.isnan(full[58]) and not np.isnan(full[59])
    assert full[100] == pytest.approx(np.median(close[41:101] * vol[41:101]))
    assert np.allclose(full[:150], median_traded_value(close[:150], vol[:150], 60), equal_nan=True)


# ------------------------------------------------------------------ config


def test_battery_yaml_matches_the_preregistered_gates() -> None:
    cfg = load_battery_settings(ROOT / "config" / "battery.yaml")
    assert cfg.periods.daily.in_sample_end == date(2024, 12, 31)
    assert cfg.periods.daily.holdout_start == date(2025, 1, 1)
    assert cfg.periods.intraday.holdout_months == 9
    assert [(t.capital, t.max_positions) for t in cfg.capital_tiers] == [
        (D("10000"), 3),
        (D("100000"), 10),
        (D("500000"), 20),
        (D("2500000"), 30),
    ]
    assert [t.half_spread_pct for t in cfg.slippage.tiers] == [
        D("0.02"),
        D("0.05"),
        D("0.10"),
        D("0.20"),
    ]
    assert cfg.slippage.impact_k == D("0.1") and cfg.slippage.max_adv_fraction == D("0.02")
    g = cfg.gates
    assert {
        "fdr_alpha": g.signal.fdr_alpha,
        "min_positive_period_pct": g.signal.min_positive_period_pct,
        "min_excess_cagr_pct": g.strategy.min_excess_cagr_pct,
        "random_percentile": g.strategy.random_percentile,
        "n_random_strategies": cfg.random_baseline.n_strategies,
    } == PREREGISTERED_GATES
    # only the final evaluation script (Prompt 4) may unlock
    assert cfg.holdout.unlock_scripts == ["scripts/run_battery_holdout.py"]


def test_battery_settings_validation() -> None:
    with pytest.raises(ValueError, match="holdout_start"):
        BatterySettings.model_validate(
            {"periods": {"daily": {"in_sample_end": "2025-06-30", "holdout_start": "2025-01-01"}}}
        )
    with pytest.raises(ValueError, match="ascending"):
        BatterySettings.model_validate(
            {
                "capital_tiers": [
                    {"capital": 5, "max_positions": 1},
                    {"capital": 1, "max_positions": 1},
                ]
            }
        )


# ------------------------------------------------------------------ holdout guard


def at() -> datetime:
    return datetime(2026, 12, 6, 12, 0, tzinfo=IST)


def test_guard_blocks_daily_and_intraday_holdout() -> None:
    g = HoldoutGuard(BatterySettings(), intraday_latest=date(2026, 12, 4), clock=at)
    g.check(DataKind.DAILY, date(2010, 1, 1), date(2024, 12, 31))  # in-sample: fine
    with pytest.raises(HoldoutLockedError, match="holdout"):
        g.check(DataKind.DAILY, date(2024, 6, 1), date(2025, 1, 1))
    assert g.holdout_start(DataKind.INTRADAY) == date(2026, 3, 4)  # 9 months back
    g.check(DataKind.INTRADAY, date(2025, 1, 1), date(2026, 3, 3))
    with pytest.raises(HoldoutLockedError):
        g.check(DataKind.INTRADAY, date(2026, 3, 1), date(2026, 3, 4))
    with pytest.raises(HoldoutLockedError, match="unknown"):
        HoldoutGuard(BatterySettings()).check(DataKind.INTRADAY, date(2025, 1, 1), date(2025, 2, 1))


def test_months_before_clips_the_day() -> None:
    assert months_before(date(2026, 11, 30), 9) == date(2026, 2, 28)
    assert months_before(date(2026, 1, 15), 1) == date(2025, 12, 15)


def test_unlock_only_for_allowed_script_and_is_audited(tmp_path: Path) -> None:
    log = tmp_path / "unlocks.log"
    cfg = BatterySettings(holdout=HoldoutSettings(audit_log=log))
    g = HoldoutGuard(cfg, clock=at)
    with pytest.raises(HoldoutLockedError, match="none yet"):
        g.unlock("scripts/run_battery.py")
    assert not log.exists() and not g.unlocked

    allowed = BatterySettings(
        holdout=HoldoutSettings(unlock_scripts=["scripts/final_holdout.py"], audit_log=log)
    )
    g = HoldoutGuard(allowed, clock=at)
    g.unlock(ROOT / "scripts" / "final_holdout.py", "final evaluation")
    g.check(DataKind.DAILY, date(2025, 1, 1), date(2026, 12, 4))  # now allowed
    entry = json.loads(log.read_text(encoding="utf-8").strip())
    assert entry["ts"] == "2026-12-06T12:00:00+05:30" and entry["event"] == "holdout_unlocked"
    assert entry["script"] == "scripts/final_holdout.py" and entry["reason"] == "final evaluation"
    assert entry["git_commit"]  # a hash (possibly -dirty) or "unknown" outside git


def test_cli_flag_unlocks_only_through_the_guard(tmp_path: Path) -> None:
    p = argparse.ArgumentParser()
    add_holdout_flag(p)
    cfg = BatterySettings(holdout=HoldoutSettings(audit_log=tmp_path / "u.log"))
    assert not guard_from_args(p.parse_args([]), cfg, "scripts/x.py").unlocked
    with pytest.raises(HoldoutLockedError):
        guard_from_args(p.parse_args(["--unlock-holdout"]), cfg, "scripts/x.py")


# ------------------------------------------------------------------ data layer


def candle(d: date, px: str = "100") -> Candle:
    v = D(px)
    return Candle(datetime.combine(d, time(9, 15), tzinfo=IST), v, v, v, v, 1000)


def test_data_layer_defaults_to_in_sample_and_refuses_holdout(tmp_path: Path) -> None:
    days = [date(2024, 12, 26) + timedelta(days=i) for i in range(14)]
    days = [d for d in days if d.weekday() < 5]
    store = DailyStore(tmp_path / "daily")
    store.write("AAA", [candle(d) for d in days])
    store.write("NIFTY 500", [candle(d) for d in days])
    minute = HistoryStore(tmp_path / "hist")
    minute.write(minute.minute_path("AAA", date(2025, 1, 1)), [candle(d) for d in days[4:]])
    assert latest_minute_date(minute, "AAA") == days[-1]

    guard = HoldoutGuard(BatterySettings(), intraday_latest=date(2025, 1, 8))
    data = BatteryData(guard, daily_store=store, minute_store=minute)
    panel = data.daily_panel(["AAA"], "NIFTY 500", start=date(2024, 12, 1))
    assert max(panel.stocks["AAA"].dates) == date(2024, 12, 31)  # cut at in-sample end
    assert max(panel.index.dates) == date(2024, 12, 31)
    with pytest.raises(HoldoutLockedError):
        data.daily_panel(["AAA"], "NIFTY 500", end=date(2025, 1, 3))
    with pytest.raises(HoldoutLockedError):
        data.minute("AAA", date(2025, 1, 1), date(2025, 1, 8))
