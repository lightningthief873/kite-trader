"""Main entry point: scan, trade 09:30-10:15, flat by 10:30, report.

    .venv\\Scripts\\python scripts\\run_trader.py            # PAPER (default)
    .venv\\Scripts\\python scripts\\run_trader.py --live     # REAL orders

LIVE needs all three: ``mode: LIVE`` in settings.yaml, the ``--live`` flag, and typing
the confirmation at startup. Ctrl+C triggers the kill switch (cancel + exit everything).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kite_trader.auth.token_store import TokenError, TokenStore  # noqa: E402
from kite_trader.broker.base import Broker, BrokerError  # noqa: E402
from kite_trader.broker.factory import create_broker  # noqa: E402
from kite_trader.config import ConfigError, Mode, Settings, load_settings, resolve_path  # noqa: E402
from kite_trader.data.universe import prepare_universe  # noqa: E402
from kite_trader.intraday.engine import Engine  # noqa: E402
from kite_trader.intraday.execution.eod_report import format_eod  # noqa: E402
from kite_trader.utils.clock import is_trading_day, now_ist  # noqa: E402
from kite_trader.utils.logging_setup import setup_logging  # noqa: E402

CONFIRM_WORD = "LIVE"


def confirm_live(capital: object) -> bool:
    print("\n" + "!" * 64)
    print(f"  LIVE MODE: real orders on your Zerodha account (capital Rs {capital}).")
    print("!" * 64)
    try:
        answer = input(f"Type {CONFIRM_WORD} to continue, anything else to abort: ")
    except EOFError:
        return False
    return answer.strip() == CONFIRM_WORD


def mode_allowed(settings: Settings, live_flag: bool) -> str | None:
    """None if OK to proceed, else the reason to refuse."""
    if live_flag:
        if settings.mode is not Mode.LIVE:
            return "--live given but settings.yaml has mode: PAPER. Refusing."
        if not confirm_live(settings.capital):
            return "LIVE not confirmed. Aborted."
    elif settings.mode is Mode.LIVE:
        return "settings.yaml has mode: LIVE. Pass --live (and confirm) or set mode: PAPER."
    return None


def trade(settings: Settings, broker: Broker, names: list[str] | None) -> int:
    engine: Engine | None = None
    report: dict[str, Any]
    try:
        universe = prepare_universe(settings, broker)
        if not universe.members:
            print("Universe is empty; see logs.", file=sys.stderr)
            return 1
        engine = Engine(settings, broker, universe, names=names)
        print(
            f"{settings.mode.value}: {len(universe.members)} symbols, strategies: "
            f"{', '.join(s.name for s in engine.strategies)}. Running until "
            f"{settings.session.square_off:%H:%M}..."
        )
        report = engine.run()
    except KeyboardInterrupt:
        if engine is None:  # nothing placed yet; never touch positions we did not open
            print("\nInterrupted before trading started.")
            return 130
        print("\nInterrupted: KILL SWITCH - cancelling and exiting our positions...")
        report = engine.shutdown("manual interrupt (Ctrl+C)")
    except (BrokerError, ConfigError) as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        if engine is None:
            return 1
        report = engine.shutdown(f"error: {exc}")
    print(format_eod(report))
    return 0 if not report["open_positions"] else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="kite-trader intraday engine")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--paper", action="store_true", help="simulated orders (default)")
    mode.add_argument("--live", action="store_true", help="REAL orders (needs mode: LIVE)")
    parser.add_argument("--settings", type=Path, default=None)
    parser.add_argument("--strategies", default=None, help="comma list; default: enabled")
    args = parser.parse_args(argv)

    try:
        settings = load_settings(args.settings)
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1
    setup_logging(resolve_path(settings.logging.dir), settings.logging.level)

    refusal = mode_allowed(settings, args.live)
    if refusal:
        print(refusal, file=sys.stderr)
        return 1
    today = now_ist().date()
    if not is_trading_day(today, settings.market_holidays):
        print(f"{today} is not a trading day.", file=sys.stderr)
        return 1
    try:
        token = TokenStore(resolve_path(settings.auth.tokens_dir)).get_access_token()
    except TokenError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    broker = create_broker(settings, token, live_flag=args.live)
    try:
        names = args.strategies.split(",") if args.strategies else None
        return trade(settings, broker, names)
    finally:
        broker.close()


if __name__ == "__main__":
    raise SystemExit(main())
