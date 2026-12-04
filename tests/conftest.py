from __future__ import annotations

from datetime import datetime

import pytest

from kite_trader.config import DEFAULT_SETTINGS_PATH, Mode, Settings, load_settings
from kite_trader.utils.clock import IST


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    """The repo's real settings.yaml with fake credentials; never reads .env."""
    monkeypatch.setenv("KITE_API_KEY", "test_key")
    monkeypatch.setenv("KITE_API_SECRET", "test_secret")
    return load_settings(DEFAULT_SETTINGS_PATH, env_path=None)


@pytest.fixture
def live_settings(settings: Settings) -> Settings:
    return settings.model_copy(update={"mode": Mode.LIVE})


def ist(y: int, mo: int, d: int, h: int = 0, mi: int = 0, s: int = 0) -> datetime:
    return datetime(y, mo, d, h, mi, s, tzinfo=IST)
