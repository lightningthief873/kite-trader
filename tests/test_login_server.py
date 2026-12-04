"""Local login callback flow against a mocked KiteConnect (loopback HTTP only)."""

from __future__ import annotations

import socket
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from kite_trader.auth.login_server import (
    LoginError,
    RedirectTarget,
    parse_redirect_url,
    run_login,
)
from kite_trader.auth.token_store import TokenStore
from kite_trader.config import ConfigError, Settings
from tests.conftest import ist


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def hit_when_up(url: str) -> None:
    """Retry until the server is listening, then GET the callback URL."""
    for _ in range(100):
        try:
            urllib.request.urlopen(url, timeout=2).read()  # noqa: S310 - loopback test URL
            return
        except urllib.error.HTTPError:
            return
        except OSError:
            threading.Event().wait(0.05)


def test_parse_redirect_url() -> None:
    t = parse_redirect_url("http://127.0.0.1:5000/callback")
    assert (t.host, t.port, t.path) == ("127.0.0.1", 5000, "/callback")
    with pytest.raises(ConfigError):
        parse_redirect_url("https://example.com/cb")


def _run(settings: Settings, tmp_path: Path, query: str) -> tuple[Any, MagicMock, TokenStore]:
    port = free_port()
    kite = MagicMock()
    kite.login_url.return_value = "https://kite.zerodha.com/connect/login?api_key=k&v=3"
    kite.generate_session.return_value = {"access_token": "ACCESS", "user_id": "AB1234"}
    store = TokenStore(tmp_path, clock=lambda: ist(2026, 12, 4, 8, 50))
    url = f"http://127.0.0.1:{port}/callback?{query}"
    t = threading.Thread(target=hit_when_up, args=(url,), daemon=True)
    t.start()
    result = run_login(
        settings,
        token_store=store,
        kite=kite,
        open_browser=False,
        target=RedirectTarget("127.0.0.1", port, "/callback"),
    )
    t.join(timeout=5)
    return result, kite, store


def test_successful_login_saves_token(settings: Settings, tmp_path: Path) -> None:
    result, kite, store = _run(
        settings, tmp_path, "action=login&type=login&status=success&request_token=REQ"
    )
    kite.generate_session.assert_called_once_with("REQ", api_secret="test_secret")
    assert result.user_id == "AB1234"
    assert store.get_access_token() == "ACCESS"


def test_failed_login_raises(settings: Settings, tmp_path: Path) -> None:
    with pytest.raises(LoginError, match="status"):
        _run(settings, tmp_path, "status=cancelled")
