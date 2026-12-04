from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from kite_trader.auth.token_store import StaleTokenError, TokenNotFoundError, TokenStore
from tests.conftest import ist


class Clock:
    def __init__(self, t: datetime) -> None:
        self.t = t

    def __call__(self) -> datetime:
        return self.t


def test_save_and_load_today(tmp_path: Path) -> None:
    clk = Clock(ist(2026, 12, 4, 8, 45))
    store = TokenStore(tmp_path, clock=clk)
    path = store.save("abc123", "AB1234")
    assert path.name == "2026-12-04.json"
    clk.t = ist(2026, 12, 4, 10, 0)
    tok = store.load_today()
    assert tok.access_token == "abc123"
    assert tok.user_id == "AB1234"
    assert tok.expires_at == ist(2026, 12, 5, 6, 0)


def test_missing_token(tmp_path: Path) -> None:
    with pytest.raises(TokenNotFoundError):
        TokenStore(tmp_path, clock=Clock(ist(2026, 12, 4, 9, 0))).load_today()


def test_yesterdays_token_rejected(tmp_path: Path) -> None:
    clk = Clock(ist(2026, 12, 3, 9, 0))
    store = TokenStore(tmp_path, clock=clk)
    store.save("old")
    clk.t = ist(2026, 12, 4, 9, 0)
    with pytest.raises(TokenNotFoundError):  # no file for today
        store.load_today()
    # Even a file renamed to today's date is rejected by its created_at.
    (tmp_path / "2026-12-03.json").rename(tmp_path / "2026-12-04.json")
    with pytest.raises(StaleTokenError, match="created"):
        store.load_today()


def test_token_created_before_6am_expires_same_morning(tmp_path: Path) -> None:
    clk = Clock(ist(2026, 12, 4, 5, 30))
    store = TokenStore(tmp_path, clock=clk)
    store.save("early")
    clk.t = ist(2026, 12, 4, 9, 15)
    with pytest.raises(StaleTokenError, match="expired"):
        store.load_today()


def test_corrupt_file(tmp_path: Path) -> None:
    (tmp_path / "2026-12-04.json").write_text(json.dumps({"nope": 1}), encoding="utf-8")
    with pytest.raises(StaleTokenError, match="unreadable"):
        TokenStore(tmp_path, clock=Clock(ist(2026, 12, 4, 9, 0))).load_today()
