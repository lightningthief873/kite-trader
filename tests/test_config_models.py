from __future__ import annotations

from datetime import time
from decimal import Decimal as D
from pathlib import Path

import pytest

from kite_trader.config import ConfigError, Mode, Settings, load_settings
from kite_trader.models import OrderRequest, OrderType, Product, Side, Signal
from tests.conftest import ist


def test_repo_settings_load(settings: Settings) -> None:
    assert settings.mode is Mode.PAPER
    assert settings.capital == D("10000")
    assert settings.daily_net_target == D("60")
    assert settings.daily_max_loss == D("45")
    assert settings.max_positions == 6
    assert settings.risk_per_trade_rupees == D("15")
    assert settings.session.square_off == time(10, 30)
    assert settings.charges.stt_sell_pct == D("0.025")  # exact Decimal, not float
    assert settings.broker.rate_limits.orders_per_sec == 3
    assert settings.credentials.require() == ("test_key", "test_secret")


def _write(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "s.yaml"
    p.write_text(body, encoding="utf-8")
    return p


BASE = "capital: 10000\ndaily_net_target: 60\ndaily_max_loss: 45\n"


def test_unquoted_time_rejected(tmp_path: Path) -> None:
    p = _write(tmp_path, BASE + "session:\n  entry_end: 10:15\n")  # YAML -> int 615
    with pytest.raises(ConfigError, match="quoted"):
        load_settings(p, env_path=None)


def test_order_cap_enforced(tmp_path: Path) -> None:
    p = _write(tmp_path, BASE + "broker:\n  rate_limits:\n    orders_per_sec: 5\n")
    with pytest.raises(ConfigError):
        load_settings(p, env_path=None)


def test_credentials_not_allowed_in_yaml(tmp_path: Path) -> None:
    p = _write(tmp_path, BASE + "credentials:\n  api_key: x\n")
    with pytest.raises(ConfigError, match=r"\.env"):
        load_settings(p, env_path=None)


def test_missing_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KITE_API_KEY", raising=False)
    monkeypatch.delenv("KITE_API_SECRET", raising=False)
    s = load_settings(_write(tmp_path, BASE), env_path=None)
    with pytest.raises(ConfigError, match="KITE_API_KEY"):
        s.credentials.require()


def test_order_request_validation() -> None:
    ok = OrderRequest("INFY", Side.BUY, 10, "s1", price=D("1500"))
    assert ok.order_type is OrderType.LIMIT and ok.product is Product.MIS
    with pytest.raises(ValueError, match="price"):
        OrderRequest("INFY", Side.BUY, 10, "s1")
    with pytest.raises(ValueError, match="MIS"):
        OrderRequest("INFY", Side.BUY, 10, "s1", price=D("1"), product=Product.CNC)
    with pytest.raises(ValueError, match="trigger"):
        OrderRequest("INFY", Side.SELL, 10, "s1", OrderType.SL, price=D("99"))
    with pytest.raises(ValueError, match="must not carry a price"):
        OrderRequest("INFY", Side.BUY, 10, "s1", OrderType.MARKET, price=D("1"))
    with pytest.raises(ValueError, match="quantity"):
        OrderRequest("INFY", Side.BUY, 0, "s1", price=D("1"))


def test_signal_validation() -> None:
    Signal("s", "INFY", Side.BUY, D("100"), D("99"), D("102"), ist(2026, 12, 4, 9, 31))
    with pytest.raises(ValueError, match="BUY"):
        Signal("s", "INFY", Side.BUY, D("100"), D("101"), D("102"), ist(2026, 12, 4, 9, 31))
