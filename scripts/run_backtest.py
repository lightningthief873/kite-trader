"""Backtest the strategies on historical 1-minute data (downloaded + cached first).

    .venv\\Scripts\\python scripts\\run_backtest.py                       # last 60 trading days
    .venv\\Scripts\\python scripts\\run_backtest.py --start 2026-09-01 --end 2026-11-30
    .venv\\Scripts\\python scripts\\run_backtest.py --strategies orb --params my_params.yaml
    .venv\\Scripts\\python scripts\\run_backtest.py --walk-forward config\\grid.yaml
    .venv\\Scripts\\python scripts\\run_backtest.py --offline           # cached data only

Downloading needs today's token (run scripts/login.py). Results go to
journal/backtests/<timestamp>/: summary.csv, trades.csv, daily.csv, equity_curve.png.
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kite_trader.auth.token_store import TokenError, TokenStore  # noqa: E402
from kite_trader.broker.base import BrokerError  # noqa: E402
from kite_trader.broker.kite_broker import KiteBroker  # noqa: E402
from kite_trader.config import ConfigError, Settings, load_settings, resolve_path  # noqa: E402
from kite_trader.data.history_store import (  # noqa: E402
    HistoryDownloader,
    HistoryStore,
    trading_days_back,
    trading_days_between,
)
from kite_trader.data.instruments import InstrumentStore  # noqa: E402
from kite_trader.data.universe import load_constituents, select_instruments  # noqa: E402
from kite_trader.intraday.backtest.engine import BacktestRunner  # noqa: E402
from kite_trader.intraday.backtest.report import (  # noqa: E402
    format_summary,
    plot_equity,
    summarize,
    write_csvs,
)
from kite_trader.intraday.backtest.walk_forward import format_walk_forward, walk_forward  # noqa: E402
from kite_trader.utils.clock import now_ist  # noqa: E402


def load_yaml(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must be a mapping of strategy -> blocks")
    return data


def pick_days(args: argparse.Namespace, settings: Settings) -> list[date]:
    hol = settings.market_holidays
    yesterday = now_ist().date() - timedelta(days=1)
    end = date.fromisoformat(args.end) if args.end else yesterday
    if args.start:
        return trading_days_between(date.fromisoformat(args.start), end, hol)
    return trading_days_back(end, args.days or settings.backtest.default_days, hol)


def download(settings: Settings, store: HistoryStore, first: date, last: date) -> None:
    token = TokenStore(resolve_path(settings.auth.tokens_dir)).get_access_token()
    broker = KiteBroker(settings, token)  # read-only
    try:
        instruments = InstrumentStore(broker, resolve_path(settings.data.cache_dir)).by_symbol()
        constituents = load_constituents(resolve_path(settings.universe.constituents_csv))
        selected, rejected = select_instruments(
            constituents, instruments, settings.universe.exclude_symbols
        )
        for sym, why in rejected.items():
            print(f"  skip {sym}: {why}")
        print(f"Downloading {first} .. {last} for {len(selected)} symbols (cached files skipped)")
        summary = HistoryDownloader(broker, store).download(
            selected, first, last, progress=lambda m: print(f"  {m}", end="\r")
        )
        print(
            f"\nDownload done: {summary.requests} requests, {summary.skipped_files} cached, "
            f"{len(summary.failures)} failures"
        )
        for f in summary.failures:
            print(f"  FAILED {f}")
    finally:
        broker.close()


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0911, PLR0915 - linear CLI
    p = argparse.ArgumentParser(description="Backtest the intraday strategies")
    p.add_argument("--start", help="first trading day YYYY-MM-DD")
    p.add_argument("--end", help="last trading day YYYY-MM-DD (default: yesterday)")
    p.add_argument("--days", type=int, help="trading days ending at --end (default 60)")
    p.add_argument("--strategies", help="comma list (default: enabled in settings)")
    p.add_argument("--params", type=Path, help="YAML overrides: strategy -> params/scanner")
    p.add_argument("--walk-forward", type=Path, metavar="GRID", help="YAML parameter grid")
    p.add_argument("--offline", action="store_true", help="use cached history only")
    p.add_argument("--history-dir", type=Path, help="default: backtest.history_dir")
    p.add_argument("--out", type=Path, help="default: journal/backtests/<timestamp>")
    p.add_argument("--day-target", type=Decimal, help="Rs/day for the hit-rate metric")
    p.add_argument("--settings", type=Path)
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if not args.verbose:  # per-trade engine chatter (kills, exits) belongs in -v output
        for name in (
            "kite_trader.intraday.risk",
            "kite_trader.intraday.execution",
            "kite_trader.intraday.engine",
            "kite_trader.broker",
            "kite_trader.intraday.strategies",
            "kite_trader.intraday.scanners",
        ):
            logging.getLogger(name).setLevel(logging.ERROR)
    try:
        settings = load_settings(args.settings)
        overrides = load_yaml(args.params)
        grid = load_yaml(args.walk_forward)
    except (ConfigError, OSError, yaml.YAMLError) as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1
    bt = settings.backtest
    store = HistoryStore(args.history_dir or resolve_path(bt.history_dir))
    days = pick_days(args, settings)
    if not days:
        print("No trading days in that range.", file=sys.stderr)
        return 1
    warmup = trading_days_back(
        days[0] - timedelta(days=1), bt.warmup_days, settings.market_holidays
    )
    if not args.offline:
        try:
            download(settings, store, warmup[0], days[-1])
        except (TokenError, ConfigError, BrokerError) as exc:
            print(f"Download failed: {exc}\n(use --offline to run on cached data)", file=sys.stderr)
            return 1

    out = args.out or resolve_path(bt.output_dir) / f"{now_ist():%Y%m%d-%H%M%S}"
    try:
        runner = BacktestRunner(
            settings, store, out_dir=out, progress=lambda m: print(f"  replay {m}", end="\r")
        )
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    runner.load(warmup[0], days[-1])
    usable = runner.days_with_data(days)
    if len(usable) < len(days):
        print(f"Warning: {len(days) - len(usable)} of {len(days)} days have no data; skipped.")
    if not usable:
        print("No data for the requested days.", file=sys.stderr)
        return 1
    names = (
        args.strategies.split(",")
        if args.strategies
        else [n for n, c in settings.strategies.items() if c.enabled]
    )
    target = args.day_target if args.day_target is not None else settings.report_day_target

    if grid:
        results = walk_forward(runner, usable, grid, names, target)
        print(format_walk_forward(results))
        return 0

    result = runner.run(usable, overrides, names)
    metrics = summarize(result, target)
    paths = write_csvs(result, metrics, out)
    png = plot_equity(result, out, f"Backtest {usable[0]} .. {usable[-1]} (net of charges)")
    print(
        f"\n\nBacktest {usable[0]} .. {usable[-1]}: {len(usable)} days, "
        f"strategies {', '.join(names)}\n"
    )
    print(format_summary(metrics, target))
    if settings.backtest.pessimistic_intrabar:
        flipped = sum(d.pessimistic_bars for d in result.days)
        print(f"Pessimistic intrabar: {flipped} candles held both stop and target; stop filled")
    print(f"\nFiles: {', '.join(str(x) for x in [*paths, png])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
