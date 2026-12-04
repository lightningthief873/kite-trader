"""Daily Kite login. Run once each trading morning (after 06:00 IST):

.venv\\Scripts\\python scripts\\login.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kite_trader.auth.login_server import LoginError, run_login  # noqa: E402
from kite_trader.auth.token_store import TokenError, TokenStore  # noqa: E402
from kite_trader.config import ConfigError, load_settings, resolve_path  # noqa: E402
from kite_trader.utils.logging_setup import setup_logging  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Daily Kite Connect login")
    parser.add_argument("--no-browser", action="store_true", help="only print the login URL")
    parser.add_argument("--settings", type=Path, default=None, help="path to settings.yaml")
    parser.add_argument("--force", action="store_true", help="log in even if today's token is OK")
    args = parser.parse_args(argv)

    try:
        settings = load_settings(args.settings)
        setup_logging(resolve_path(settings.logging.dir), settings.logging.level)
        store = TokenStore(resolve_path(settings.auth.tokens_dir))
        if not args.force:
            try:
                existing = store.load_today()
                print(
                    f"Today's token is already valid (user {existing.user_id}, "
                    f"expires {existing.expires_at:%Y-%m-%d %H:%M} IST). Use --force to redo."
                )
                return 0
            except TokenError:
                pass
        result = run_login(settings, token_store=store, open_browser=not args.no_browser)
    except (ConfigError, LoginError) as exc:
        print(f"Login failed: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130

    print(f"\nLogged in as {result.user_id}. Token saved to {result.token_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
