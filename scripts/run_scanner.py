"""Standalone pre-market + opening-range scanner. Places no orders.

    .venv\\Scripts\\python scripts\\run_scanner.py            # start before 09:14
    .venv\\Scripts\\python scripts\\run_scanner.py --strategies orb,gap
    .venv\\Scripts\\python scripts\\run_scanner.py --backfill # started late

Timeline: instrument dump + daily stats (cached per day) -> universe -> subscribe at
``scan.subscribe_at`` (09:14) -> build 1-min candles from ticks 09:15-09:30 -> scan at
``scanner_end`` + ``finalize_delay_s`` -> print and save the ranked shortlist to
``journal/scans/YYYY-MM-DD.json``. The historical API is used only pre-market (cached),
or once per symbol with ``--backfill``.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kite_trader.auth.token_store import TokenError, TokenStore  # noqa: E402
from kite_trader.broker.base import BrokerError  # noqa: E402
from kite_trader.broker.kite_broker import KiteBroker  # noqa: E402
from kite_trader.config import ConfigError, load_settings, resolve_path  # noqa: E402
from kite_trader.data.candle_builder import CandleBuilder  # noqa: E402
from kite_trader.data.universe import prepare_universe  # noqa: E402
from kite_trader.intraday.scanners.registry import build_scanners  # noqa: E402
from kite_trader.intraday.scanners.report import format_table, save_scan  # noqa: E402
from kite_trader.utils.clock import IST, is_trading_day, now_ist  # noqa: E402
from kite_trader.utils.logging_setup import setup_logging  # noqa: E402

log = logging.getLogger("run_scanner")


def wait_until(
    target: datetime,
    label: str,
    *,
    clock: Callable[[], datetime] = now_ist,
    sleep: Callable[[float], None] = time.sleep,
    progress: Callable[[], str] | None = None,
) -> None:
    last_log = 0.0
    while (remaining := (target - clock()).total_seconds()) > 0:
        if time.monotonic() - last_log >= 60:
            extra = f" ({progress()})" if progress else ""
            log.info(f"waiting for {label} at {target:%H:%M:%S}: {remaining:.0f}s{extra}")
            last_log = time.monotonic()
        sleep(min(remaining, 1.0))


def backfill(broker: KiteBroker, builder: CandleBuilder, start: datetime, end: datetime) -> None:
    """One historical call per symbol to recover minutes missed by a late start."""
    log.warning("backfilling 1-minute candles from the historical API (late start)")
    for token in builder.tokens:
        try:
            candles = broker.get_historical(token, start, end, "minute")
        except BrokerError:
            log.exception("backfill failed", extra={"token": token})
            continue
        builder.seed(token, [c for c in candles if c.ts + timedelta(minutes=1) <= end])


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0911, PLR0912, PLR0915 - linear script
    parser = argparse.ArgumentParser(description="Opening-range scanner (no orders)")
    parser.add_argument("--settings", type=Path, default=None)
    parser.add_argument("--strategies", default=None, help="comma list; default: enabled ones")
    parser.add_argument(
        "--backfill",
        action="store_true",
        help="if started after 09:15, fetch missed 1-min candles once per symbol",
    )
    args = parser.parse_args(argv)

    try:
        settings = load_settings(args.settings)
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1
    setup_logging(resolve_path(settings.logging.dir), settings.logging.level)
    sess = settings.session
    today = now_ist().date()
    if not is_trading_day(today, settings.market_holidays):
        print(f"{today} is not a trading day.", file=sys.stderr)
        return 1

    try:
        token = TokenStore(resolve_path(settings.auth.tokens_dir)).get_access_token()
    except TokenError as exc:
        print(f"{exc}", file=sys.stderr)
        return 1

    broker = KiteBroker(settings, token)  # read-only: orders are disabled
    try:
        names = args.strategies.split(",") if args.strategies else None
        scanners = build_scanners(settings, names)
        if not scanners:
            print("No scanners enabled (strategies.<name>.enabled + scanner block).")
            return 1
        universe = prepare_universe(settings, broker)
        if not universe.members:
            print("Universe is empty; see logs for rejection reasons.", file=sys.stderr)
            return 1
        for s in scanners:
            s.prepare(universe.stats)
        print(
            f"Universe: {len(universe.members)} symbols; scanners: "
            f"{', '.join(s.name for s in scanners)}"
        )

        def at(t: Any) -> datetime:
            return datetime.combine(today, t, tzinfo=IST)

        open_dt, end_dt = at(sess.market_open), at(sess.scanner_end)
        scan_dt = end_dt + timedelta(seconds=settings.scan.finalize_delay_s)
        builder = CandleBuilder(universe.instruments, sess.market_open)

        wait_until(at(settings.scan.subscribe_at), "subscription")
        now = now_ist()
        if now >= open_dt + timedelta(minutes=1):
            if args.backfill:
                backfill(broker, builder, open_dt, min(now, end_dt))
            else:
                log.warning(
                    "started after the open: opening range will be incomplete "
                    "(re-run with --backfill to fetch missed minutes)"
                )
        broker.subscribe_ticks(builder.tokens, builder.on_tick)
        log.info("subscribed", extra={"tokens": len(builder.tokens)})

        wait_until(scan_dt, "scan", progress=lambda: f"{builder.tick_count()} ticks")
        builder.close_until(end_dt)
        live = builder.snapshot(scan_dt)
        results = {s.name: s.scan(live) for s in scanners}

        for s in scanners:
            print(format_table(s.name, results[s.name], len(s.rejections)))
        path = save_scan(settings, scan_dt, universe, scanners, results)
        print(f"\nSaved shortlist to {path}")
        return 0
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130
    except (BrokerError, ConfigError) as exc:
        log.exception("scanner failed")
        print(f"Scanner failed: {exc}", file=sys.stderr)
        return 1
    finally:
        broker.close()


if __name__ == "__main__":
    raise SystemExit(main())
