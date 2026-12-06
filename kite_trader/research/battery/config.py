"""Typed ``config/battery.yaml``: periods (in-sample / holdout), capital tiers, slippage,
benchmark, random baselines and the pre-registered pass gates.

The gates mirror docs/PREREGISTRATION.md. Changing a gate after the pre-registration
commit makes every later result post-hoc; ``PREREGISTERED_GATES`` pins the values so a
test fails if the yaml drifts from the document.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from kite_trader.config import PROJECT_ROOT, ConfigError, yaml_load_decimal
from kite_trader.costs.slippage import SlippageSettings

DEFAULT_BATTERY_PATH = PROJECT_ROOT / "config" / "battery.yaml"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DailyPeriods(_Model):
    in_sample_start: date = date(2010, 1, 1)
    in_sample_end: date = date(2024, 12, 31)
    holdout_start: date = date(2025, 1, 1)  # .. latest data

    @model_validator(mode="after")
    def _order(self) -> DailyPeriods:
        if not self.in_sample_start <= self.in_sample_end < self.holdout_start:
            raise ValueError("need in_sample_start <= in_sample_end < holdout_start")
        return self


class IntradayPeriods(_Model):
    holdout_months: int = Field(default=9, ge=1)  # the last N months of minute data


class Periods(_Model):
    daily: DailyPeriods = DailyPeriods()
    intraday: IntradayPeriods = IntradayPeriods()


class HoldoutSettings(_Model):
    # Scripts allowed to pass --unlock-holdout (project-relative paths). Empty until the
    # final holdout-evaluation script (Prompt 4) exists; every other caller is refused.
    unlock_scripts: list[str] = Field(default_factory=list)
    audit_log: Path = Path("logs/holdout_unlocks.log")


class CapitalTier(_Model):
    capital: Decimal = Field(gt=0)
    max_positions: int = Field(ge=1)


def _default_tiers() -> list[CapitalTier]:
    return [
        CapitalTier(capital=Decimal("10000"), max_positions=3),
        CapitalTier(capital=Decimal("100000"), max_positions=10),
        CapitalTier(capital=Decimal("500000"), max_positions=20),
        CapitalTier(capital=Decimal("2500000"), max_positions=30),
    ]


class BenchmarkSettings(_Model):
    symbol: str = "NIFTY 500"
    instrument_token: int = 268041  # verify against the Kite instrument dump


class RandomBaseline(_Model):
    n_strategies: int = Field(default=200, ge=20)  # strategy-level gate (c)
    seed: int = 20261206  # fixed so the baseline is reproducible


class SignalGate(_Model):
    fdr_alpha: Decimal = Field(default=Decimal("0.05"), gt=0, lt=1)  # Benjamini-Hochberg
    min_positive_period_pct: Decimal = Field(default=Decimal("60"), gt=0, le=100)


class StrategyGate(_Model):
    min_excess_cagr_pct: Decimal = Decimal("2")  # vs the benchmark, after all costs
    random_percentile: Decimal = Field(default=Decimal("95"), gt=0, lt=100)


class Gates(_Model):
    signal: SignalGate = SignalGate()
    strategy: StrategyGate = StrategyGate()


class BatterySettings(_Model):
    periods: Periods = Periods()
    holdout: HoldoutSettings = HoldoutSettings()
    capital_tiers: list[CapitalTier] = Field(default_factory=_default_tiers)
    slippage: SlippageSettings = SlippageSettings()
    benchmark: BenchmarkSettings = BenchmarkSettings()
    random_baseline: RandomBaseline = RandomBaseline()
    gates: Gates = Gates()
    output_dir: Path = Path("journal/battery")

    @model_validator(mode="after")
    def _tiers(self) -> BatterySettings:
        caps = [t.capital for t in self.capital_tiers]
        if not caps or caps != sorted(caps) or len(set(caps)) != len(caps):
            raise ValueError("capital_tiers must be non-empty and strictly ascending")
        return self


# The pass-gate values written into docs/PREREGISTRATION.md.
PREREGISTERED_GATES: dict[str, Any] = {
    "fdr_alpha": Decimal("0.05"),
    "min_positive_period_pct": Decimal("60"),
    "min_excess_cagr_pct": Decimal("2"),
    "random_percentile": Decimal("95"),
    "n_random_strategies": 200,
}


def load_battery_settings(path: Path | str | None = None) -> BatterySettings:
    p = Path(path) if path else DEFAULT_BATTERY_PATH
    if not p.exists():
        raise ConfigError(f"battery settings file not found: {p}")
    raw = yaml_load_decimal(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ConfigError(f"{p} must contain a YAML mapping")
    try:
        return BatterySettings.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"invalid battery settings in {p}:\n{exc}") from exc
