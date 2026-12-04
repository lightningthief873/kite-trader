"""Pre-session readiness check used by daily_run.ps1.

Exit codes: 0 ready, 10 not a trading day (weekend / NSE holiday), 11 no valid token for
today (run scripts/login.py), 12 too late to trade today, 1 configuration error.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kite_trader.auth.token_store import TokenError, TokenStore  # noqa: E402
from kite_trader.config import ConfigError, load_settings, resolve_path  # noqa: E402
from kite_trader.utils.clock import is_trading_day, now_ist  # noqa: E402

READY, CONFIG, HOLIDAY, NO_TOKEN, TOO_LATE = 0, 1, 10, 11, 12


def main() -> int:
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"Config error: {exc}")
        return CONFIG
    now = now_ist()
    if not is_trading_day(now.date(), settings.market_holidays):
        print(f"{now:%A %Y-%m-%d} is not a trading day (weekend or NSE holiday).")
        return HOLIDAY
    if now.time() >= settings.session.entry_end:
        print(
            f"It is {now:%H:%M}; entries close at {settings.session.entry_end:%H:%M}. "
            "Too late to start today."
        )
        return TOO_LATE
    try:
        token = TokenStore(resolve_path(settings.auth.tokens_dir)).load_today()
    except TokenError as exc:
        print(f"No valid token: {exc}")
        return NO_TOKEN
    try:
        settings.credentials.require()
    except ConfigError as exc:
        print(str(exc))
        return CONFIG
    print(f"Ready: token for {token.user_id} valid until {token.expires_at:%H:%M} tomorrow.")
    return READY


if __name__ == "__main__":
    raise SystemExit(main())
