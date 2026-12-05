"""Typed weekly-track settings from ``config/weekly.yaml``.

Separate from ``settings.yaml`` on purpose: the weekly track has its own trading rules
(CNC, long-only, weekly target / max loss) and charge table (delivery). Infrastructure
settings it reuses (broker, rate limits, auth/tokens, logging, holidays CSVs) still come
from ``settings.yaml`` via ``kite_trader.config.load_settings``; this file only holds
what is specific to the weekly track. Money values load as exact ``Decimal``.
"""

from __future__ import annotations

from datetime import date, time
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from kite_trader.config import (
    PROJECT_ROOT,
    ConfigError,
    load_holidays_csv,
    resolve_path,
    yaml_load_decimal,
)
from kite_trader.costs.delivery import DeliveryChargeRates

DEFAULT_WEEKLY_PATH = PROJECT_ROOT / "config" / "weekly.yaml"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _no_sexagesimal(v: Any) -> Any:
    if isinstance(v, int):
        raise ValueError("quote times in YAML (unquoted 15:15 is read as the integer 915)")
    return v


class WeeklySession(_Model):
    """NSE cash-market hours, Asia/Kolkata."""

    market_open: time = time(9, 15)
    market_close: time = time(15, 30)
    # Last entry day of the week (0 = Monday ... 3 = Thursday). Never the week's last
    # trading day, whatever this says (CLAUDE.md hard rule).
    last_entry_weekday: int = Field(default=3, ge=0, le=3)
    entry_end: time = time(15, 30)  # entry cut-off on the last entry day ("Thursday close")
    time_exit: time = time(15, 15)  # every position exits by this on the week's last day

    _times = field_validator(
        "market_open", "market_close", "entry_end", "time_exit", mode="before"
    )(_no_sexagesimal)

    @model_validator(mode="after")
    def _order(self) -> WeeklySession:
        if not self.market_open < self.time_exit < self.market_close:
            raise ValueError("time_exit must be inside market hours (before the close)")
        if not self.market_open < self.entry_end <= self.market_close:
            raise ValueError("entry_end must be after market_open and by market_close")
        return self


class BenchmarkConfig(_Model):
    symbol: str = "NIFTY 50"
    instrument_token: int = 256265  # NSE index token; verify against the instrument dump


class WeeklyDataSettings(_Model):
    constituents_csv: Path = Path("data/static/nifty200.csv")  # official niftyindices CSV
    daily_dir: Path = Path("data/history/daily")  # weekly track's daily Parquet cache
    minute_history_dir: Path = Path("data/history")  # existing 1-minute cache (HistoryStore)
    history_start: date = date(2010, 1, 1)  # requested from here; Kite returns what it has
    # Data-quality flag: an overnight move (open vs previous close) that differs from
    # NIFTY's by more than this is treated as an unadjusted corporate action (demerger,
    # bad print) and that stock-week is excluded.
    max_overnight_gap_pct: Decimal = Field(default=Decimal("35"), gt=0)


class WeeklyBacktestSettings(_Model):
    slippage_pct: Decimal = Field(default=Decimal("0.1"), ge=0)  # entries, stops, time exits
    sizing: Literal["equal", "risk"] = "equal"  # equal slots, or risk-based capped by slot
    risk_per_trade_rupees: Decimal = Field(default=Decimal("50"), gt=0)  # sizing: risk
    output_dir: Path = Path("journal/weekly_backtests")
    # Research switch: False lets a backtest keep entering after the weekly target is
    # reached, to measure what the lock does. Live trading always locks (CLAUDE.md).
    target_lock: bool = True


class WeeklySettings(_Model):
    product: Literal["CNC"] = "CNC"  # delivery only: hard rule
    long_only: Literal[True] = True  # hard rule
    capital: Decimal = Field(default=Decimal("10000"), gt=0)  # notional, reset every week
    weekly_net_target: Decimal = Field(default=Decimal("100"), gt=0)  # Rs NET, realised
    weekly_max_loss: Decimal = Field(default=Decimal("150"), gt=0)  # Rs NET
    max_positions: int = Field(default=3, ge=2, le=3)  # DP charge makes small positions dear
    tick_size: Decimal = Field(default=Decimal("0.05"), gt=0)
    session: WeeklySession = WeeklySession()
    holiday_files: list[Path] = Field(default_factory=list)
    market_holidays: list[date] = Field(default_factory=list)  # merged with holiday_files
    benchmark: BenchmarkConfig = BenchmarkConfig()
    charges: DeliveryChargeRates = DeliveryChargeRates()
    data: WeeklyDataSettings = WeeklyDataSettings()
    backtest: WeeklyBacktestSettings = WeeklyBacktestSettings()
    # Per-strategy parameter overrides, validated by weekly.strategies.build_strategy.
    strategies: dict[str, dict[str, Any]] = Field(default_factory=dict)
    journal_db: Path = Path("journal/weekly.db")
    report_dir: Path = Path("journal/weekly/reports")

    @property
    def holidays(self) -> frozenset[date]:
        return frozenset(self.market_holidays)


def load_weekly_settings(path: Path | str | None = None) -> WeeklySettings:
    """Load ``config/weekly.yaml``; holiday CSVs are merged into ``market_holidays``."""
    p = Path(path) if path else DEFAULT_WEEKLY_PATH
    if not p.exists():
        raise ConfigError(f"weekly settings file not found: {p}")
    raw = yaml_load_decimal(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ConfigError(f"{p} must contain a YAML mapping")
    holidays = {date.fromisoformat(str(d)) for d in raw.get("market_holidays") or []}
    for f in raw.get("holiday_files") or []:
        holidays |= load_holidays_csv(resolve_path(f))
    raw["market_holidays"] = sorted(holidays)
    try:
        return WeeklySettings.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"invalid weekly settings in {p}:\n{exc}") from exc
