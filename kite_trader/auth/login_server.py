"""Daily Kite login: open the login page, catch the redirect locally, save the token.

You type your Zerodha password and 2FA in the browser yourself. This module never sees,
stores or automates them. It only receives the one-time ``request_token`` that Kite
appends to the redirect URL, then exchanges it (with the API secret) for an access token.
"""

from __future__ import annotations

import html
import logging
import time
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from kiteconnect import KiteConnect
from kiteconnect.exceptions import KiteException

from kite_trader.auth.token_store import TokenStore
from kite_trader.config import ConfigError, Settings, resolve_path

log = logging.getLogger(__name__)

_LOCAL_HOSTS = {"127.0.0.1", "localhost"}


class LoginError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class LoginResult:
    user_id: str
    token_path: Path


@dataclass(frozen=True, slots=True)
class RedirectTarget:
    host: str
    port: int
    path: str


def parse_redirect_url(url: str) -> RedirectTarget:
    parsed = urlparse(url)
    if parsed.scheme != "http" or parsed.hostname not in _LOCAL_HOSTS:
        raise ConfigError(f"redirect_url must be http://127.0.0.1:<port>/<path>, got {url}")
    return RedirectTarget(
        host="127.0.0.1",  # never bind to an external interface
        port=parsed.port or 80,
        path=parsed.path or "/",
    )


class CallbackServer(HTTPServer):
    def __init__(self, target: RedirectTarget) -> None:
        super().__init__((target.host, target.port), CallbackHandler)
        self.callback_path = target.path
        self.request_token: str | None = None
        self.error: str | None = None


_PAGE = (
    "<!doctype html><meta charset='utf-8'><title>kite-trader login</title>"
    "<body style='font-family:system-ui;margin:3rem'><h2>{title}</h2><p>{body}</p></body>"
)


class CallbackHandler(BaseHTTPRequestHandler):
    server: CallbackServer

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != self.server.callback_path:
            self._reply(404, "Not found", "Unknown path.")
            return
        qs = parse_qs(parsed.query)
        status = qs.get("status", [""])[0]
        token = qs.get("request_token", [""])[0]
        if status == "success" and token:
            self.server.request_token = token
            self._reply(200, "Login received", "You can close this tab and return to the terminal.")
        else:
            self.server.error = f"login failed (status={status!r})"
            self._reply(400, "Login failed", html.escape(self.server.error))

    def _reply(self, code: int, title: str, body: str) -> None:
        content = _PAGE.format(title=html.escape(title), body=body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, format: str, *args: Any) -> None:
        # The default handler prints the full URL (with request_token) to stderr. Don't.
        log.debug("callback request", extra={"path": urlparse(self.path).path})


def wait_for_request_token(
    server: CallbackServer,
    timeout_s: float,
    clock: Callable[[], float] = time.monotonic,
) -> str:
    server.timeout = 0.5
    deadline = clock() + timeout_s
    while server.request_token is None and server.error is None:
        if clock() >= deadline:
            raise LoginError(f"no login callback within {timeout_s:.0f}s")
        server.handle_request()
    if server.error:
        raise LoginError(server.error)
    assert server.request_token is not None
    return server.request_token


def run_login(
    settings: Settings,
    *,
    token_store: TokenStore | None = None,
    kite: Any | None = None,
    open_browser: bool = True,
    target: RedirectTarget | None = None,
) -> LoginResult:
    api_key, api_secret = settings.credentials.require()
    kite_client: Any = kite or KiteConnect(api_key=api_key)
    store = token_store or TokenStore(resolve_path(settings.auth.tokens_dir))
    tgt = target or parse_redirect_url(settings.auth.redirect_url)

    try:
        server = CallbackServer(tgt)  # bind before opening the browser: fail fast if busy
    except OSError as exc:
        raise LoginError(f"cannot listen on {tgt.host}:{tgt.port} ({exc})") from exc

    try:
        url = kite_client.login_url()
        print(f"\nOpen this URL and log in (password + 2FA are typed by you):\n\n  {url}\n")
        print(f"Waiting for the redirect on http://{tgt.host}:{tgt.port}{tgt.path} ...")
        if open_browser:
            webbrowser.open(url)
        request_token = wait_for_request_token(server, settings.auth.login_timeout_s)
    finally:
        server.server_close()

    try:
        session: dict[str, Any] = kite_client.generate_session(request_token, api_secret=api_secret)
    except KiteException as exc:  # e.g. request token expired/reused, wrong secret
        raise LoginError(f"generate_session failed: {exc}") from exc
    access_token = str(session["access_token"])
    user_id = str(session.get("user_id", ""))
    path = store.save(access_token, user_id)
    log.info("login complete", extra={"user_id": user_id, "token_file": str(path)})
    return LoginResult(user_id=user_id, token_path=path)
