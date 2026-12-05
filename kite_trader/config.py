"""Typed settings loaded from ``config/settings.yaml`` plus secrets from ``.env``.

YAML floats are parsed straight into ``Decimal`` (from their source text) so money
and charge rates are exact.
"""

from __future__ import annotations

import csv
import os
from datetime import date, time
from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.yaml"
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"

ENV_API_KEY = "KITE_API_KEY"
ENV_API_SECRET = "KITE_API_SECRET"  # noqa: S105 - env var name, not a secret


class ConfigError(Exception):
    """Settings are missing or invalid."""


class Mode(StrEnum):
    PAPER = "PAPER"
    LIVE = "LIVE"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SessionTimes(_Model):
    """Intraday session boundaries, all Asia/Kolkata wall-clock times."""

    pre_open: time = time(9, 0)
    market_open: time = time(9, 15)
    scanner_end: time = time(9, 30)
    entry_start: time = time(9, 30)
    entry_end: time = time(10, 15)
    square_off: time = time(10, 30)
    market_close: time = time(15, 30)

    @field_validator("*", mode="before")
    @classmethod
    def _reject_sexagesimal(cls, v: Any) -> Any:
        if isinstance(v, int):
            raise ValueError("session times must be quoted strings in YAML, e.g. '10:15'")
        return v

    @model_validator(mode="after")
    def _check_order(self) -> SessionTimes:
        seq = [
            self.pre_open,
            self.market_open,
            self.scanner_end,
            self.entry_start,
            self.entry_end,
            self.square_off,
            self.market_close,
        ]
        if seq != sorted(seq) or self.entry_start >= self.entry_end:
            raise ValueError(
                "session times must satisfy pre_open <= market_open <= scanner_end <= "
                "entry_start < entry_end <= square_off <= market_close"
            )
        return self


class ChargeRates(_Model):
    """Zerodha equity-intraday charges. ``*_pct`` fields are percentages (0.03 == 0.03%)."""

    brokerage_pct: Decimal = Field(default=Decimal("0.03"), ge=0)
    brokerage_cap_per_order: Decimal = Field(default=Decimal("20"), ge=0)
    stt_sell_pct: Decimal = Field(default=Decimal("0.025"), ge=0)
    exchange_txn_pct: Decimal = Field(default=Decimal("0.00322"), ge=0)
    sebi_per_crore: Decimal = Field(default=Decimal("10"), ge=0)
    gst_pct: Decimal = Field(default=Decimal("18"), ge=0)
    stamp_buy_pct: Decimal = Field(default=Decimal("0.003"), ge=0)


class RateLimits(_Model):
    orders_per_sec: float = Field(default=3.0, gt=0, le=3.0)  # hard cap from CLAUDE.md
    quote_per_sec: float = Field(default=1.0, gt=0)
    historical_per_sec: float = Field(default=3.0, gt=0)
    other_per_sec: float = Field(default=5.0, gt=0)


class RetryPolicy(_Model):
    max_attempts: int = Field(default=3, ge=1, le=10)
    base_delay_s: float = Field(default=0.5, ge=0)
    max_delay_s: float = Field(default=4.0, ge=0)


class BrokerSettings(_Model):
    exchange: str = "NSE"
    request_timeout_s: int = Field(default=7, gt=0)
    market_protection: int = -1
    exit_limit_buffer_pct: Decimal = Field(default=Decimal("0.3"), gt=0, lt=5)
    ticker_mode: Literal["ltp", "quote", "full"] = "quote"
    rate_limits: RateLimits = RateLimits()
    retry: RetryPolicy = RetryPolicy()

    @field_validator("market_protection")
    @classmethod
    def _check_protection(cls, v: int) -> int:
        if v != -1 and not 0 < v <= 100:
            raise ValueError("market_protection must be -1 (automatic) or 1..100 (percent)")
        return v


class PaperSettings(_Model):
    slippage_pct: Decimal = Field(default=Decimal("0.05"), ge=0, lt=5)
    leverage: Decimal = Field(default=Decimal("5"), gt=0)
    db_path: Path = Path("journal/paper.db")
    marketable_limit_slippage: bool = False  # marketable LIMIT fills pay slippage too
    limit_trade_through_ticks: int = Field(default=0, ge=0)  # resting LIMIT needs a trade-through


class AuthSettings(_Model):
    redirect_url: str = "http://127.0.0.1:5000/callback"
    tokens_dir: Path = Path(".tokens")
    login_timeout_s: int = Field(default=300, gt=0)


class LoggingSettings(_Model):
    dir: Path = Path("logs")
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


class StrategyConfig(_Model):
    enabled: bool = False
    max_symbols_per_day: int = Field(default=3, ge=1, le=4)  # also the scanner's top-N
    # Scanner thresholds; validated by the scanner class's own ``Params`` model so new
    # scanners can add keys without touching this file.
    scanner: dict[str, Any] = Field(default_factory=dict)
    params: dict[str, Any] = Field(default_factory=dict)  # strategy (entry/exit) params


class UniverseSettings(_Model):
    constituents_csv: Path = Path("data/static/nifty100.csv")
    exclude_symbols: list[str] = Field(default_factory=list)  # not MIS-eligible etc.
    min_price: Decimal = Field(default=Decimal("50"), gt=0)
    max_price: Decimal = Field(default=Decimal("5000"), gt=0)
    min_avg_traded_value_cr: Decimal = Field(default=Decimal("50"), ge=0)

    @model_validator(mode="after")
    def _check_prices(self) -> UniverseSettings:
        if self.min_price >= self.max_price:
            raise ValueError("universe.min_price must be below max_price")
        return self


class DataSettings(_Model):
    cache_dir: Path = Path("data/cache")
    lookback_days: int = Field(default=20, ge=5)  # trading days for averages
    atr_period: int = Field(default=14, ge=2)
    daily_history_calendar_days: int = Field(default=60, ge=30)
    intraday_history_calendar_days: int = Field(default=35, ge=10)
    keep_cache_days: int = Field(default=5, ge=1)


class ScanSettings(_Model):
    subscribe_at: time = time(9, 14)
    max_spread_pct: Decimal = Field(default=Decimal("0.05"), gt=0)
    min_reward_cost_ratio: Decimal = Field(default=Decimal("3"), ge=0)
    finalize_delay_s: float = Field(default=2.0, ge=0, le=30)
    output_dir: Path = Path("journal/scans")
    # Extra modules to import so their scanners self-register (plugins outside the package).
    extra_modules: list[str] = Field(default_factory=list)

    @field_validator("subscribe_at", mode="before")
    @classmethod
    def _reject_sexagesimal(cls, v: Any) -> Any:
        if isinstance(v, int):
            raise ValueError("scan.subscribe_at must be a quoted string, e.g. '09:14'")
        return v


class RiskSettings(_Model):
    min_net_edge_multiple: Decimal = Field(default=Decimal("2"), ge=0)  # net >= k x charges
    ws_disconnect_kill_s: float = Field(default=30, gt=0)
    max_consecutive_rejections: int = Field(default=3, ge=1)
    kill_backstop_s: float = Field(default=15, gt=0)  # then broker.exit_all_positions()


class ExecutionSettings(_Model):
    preflight_at: time = time(9, 10)
    cancel_entries_at: time = time(10, 25)
    entry_limit_buffer_pct: Decimal = Field(default=Decimal("0.1"), ge=0, lt=2)
    sl_limit_buffer_pct: Decimal = Field(default=Decimal("0.3"), gt=0, lt=5)
    poll_interval_s: float = Field(default=5, gt=0)
    eod_wait_s: float = Field(default=120, ge=0)  # max wait for exits to confirm after 10:30
    journal_db: Path = Path("journal/trades.db")
    report_dir: Path = Path("journal/reports")

    @field_validator("preflight_at", "cancel_entries_at", mode="before")
    @classmethod
    def _reject_sexagesimal(cls, v: Any) -> Any:
        if isinstance(v, int):
            raise ValueError("execution times must be quoted strings, e.g. '10:25'")
        return v


class BacktestSettings(_Model):
    history_dir: Path = Path("data/history")
    default_days: int = Field(default=60, ge=1)
    warmup_days: int = Field(default=30, ge=20)
    assumed_spread_ticks: int = Field(default=1, ge=0)
    pessimistic_intrabar: bool = True  # stop and target in one candle -> stop fills first
    output_dir: Path = Path("journal/backtests")
    in_sample_days: int = Field(default=40, ge=1)
    out_of_sample_days: int = Field(default=20, ge=1)
    min_trades_in_sample: int = Field(default=10, ge=1)
    marketable_limit_slippage: bool = True
    limit_trade_through_ticks: int = Field(default=1, ge=0)


class Credentials(_Model):
    api_key: SecretStr | None = None
    api_secret: SecretStr | None = None

    def require(self) -> tuple[str, str]:
        """Return ``(api_key, api_secret)`` or raise if either is missing."""
        if not self.api_key or not self.api_secret:
            raise ConfigError(
                f"{ENV_API_KEY} and {ENV_API_SECRET} must be set in .env (see .env.example)"
            )
        return self.api_key.get_secret_value(), self.api_secret.get_secret_value()


class Settings(_Model):
    mode: Mode = Mode.PAPER
    capital: Decimal = Field(gt=0)
    daily_net_target: Decimal = Field(gt=0)
    daily_max_loss: Decimal = Field(gt=0)
    report_day_target: Decimal = Field(default=Decimal("20"), ge=0)  # hit-rate threshold
    max_positions: int = Field(default=6, ge=1)
    max_symbols_per_strategy: int = Field(default=3, ge=1, le=4)
    risk_per_trade_rupees: Decimal = Field(default=Decimal("15"), gt=0)
    # MIS leverage. Notional cap per position = capital x mis_leverage / max_positions.
    mis_leverage: Decimal = Field(default=Decimal("5"), gt=0, le=5)
    session: SessionTimes = SessionTimes()
    holiday_files: list[Path] = Field(default_factory=list)
    market_holidays: list[date] = Field(default_factory=list)  # merged with holiday_files
    charges: ChargeRates = ChargeRates()
    broker: BrokerSettings = BrokerSettings()
    paper: PaperSettings = PaperSettings()
    auth: AuthSettings = AuthSettings()
    logging: LoggingSettings = LoggingSettings()
    universe: UniverseSettings = UniverseSettings()
    data: DataSettings = DataSettings()
    scan: ScanSettings = ScanSettings()
    risk: RiskSettings = RiskSettings()
    execution: ExecutionSettings = ExecutionSettings()
    backtest: BacktestSettings = BacktestSettings()
    strategies: dict[str, StrategyConfig] = Field(default_factory=dict)
    credentials: Credentials = Credentials()

    @model_validator(mode="after")
    def _check_risk(self) -> Settings:
        if self.risk_per_trade_rupees > self.daily_max_loss:
            raise ValueError("risk_per_trade_rupees cannot exceed daily_max_loss")
        return self

    @property
    def max_notional_per_trade(self) -> Decimal:
        return self.capital * self.mis_leverage / self.max_positions

    @property
    def is_live(self) -> bool:
        return self.mode is Mode.LIVE


def resolve_path(p: Path | str) -> Path:
    """Resolve a settings path relative to the project root."""
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_holidays_csv(path: Path) -> set[date]:
    """Dates from a ``date,description`` CSV; ``#`` lines ignored; missing file -> empty."""
    if not path.exists():
        return set()
    out: set[date] = set()
    lines = [
        ln
        for ln in path.read_text(encoding="utf-8-sig").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    for row in csv.DictReader(lines):
        value = (row.get("date") or "").strip()
        if value:
            try:
                out.add(date.fromisoformat(value))
            except ValueError as exc:
                raise ConfigError(f"bad date {value!r} in {path}") from exc
    return out


class _DecimalSafeLoader(yaml.SafeLoader):
    """SafeLoader that turns YAML floats into exact Decimals."""


def _construct_decimal(loader: yaml.SafeLoader, node: yaml.ScalarNode) -> Decimal:
    return Decimal(str(loader.construct_scalar(node)).replace("_", ""))


_DecimalSafeLoader.add_constructor("tag:yaml.org,2002:float", _construct_decimal)


def yaml_load_decimal(text: str) -> Any:
    """Safe YAML load with floats parsed as exact ``Decimal`` (for any money config file)."""
    return yaml.load(text, Loader=_DecimalSafeLoader)  # noqa: S506 - SafeLoader subclass


def load_settings(
    settings_path: Path | str | None = None,
    env_path: Path | str | None = DEFAULT_ENV_PATH,
) -> Settings:
    """Load settings YAML and credentials (from ``.env`` or the process environment)."""
    path = Path(settings_path) if settings_path else DEFAULT_SETTINGS_PATH
    if not path.exists():
        raise ConfigError(f"settings file not found: {path}")
    if env_path is not None and Path(env_path).exists():
        load_dotenv(env_path, override=False)

    raw = yaml_load_decimal(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must contain a YAML mapping")
    if "credentials" in raw:
        raise ConfigError("API credentials belong in .env, not settings.yaml")

    files = raw.get("holiday_files") or []
    holidays = {date.fromisoformat(str(d)) for d in raw.get("market_holidays") or []}
    for f in files:
        holidays |= load_holidays_csv(resolve_path(f))
    raw["market_holidays"] = sorted(holidays)

    raw["credentials"] = {
        "api_key": os.environ.get(ENV_API_KEY) or None,
        "api_secret": os.environ.get(ENV_API_SECRET) or None,
    }
    try:
        return Settings.model_validate(raw)
    except ValueError as exc:
        raise ConfigError(f"invalid settings in {path}:\n{exc}") from exc
