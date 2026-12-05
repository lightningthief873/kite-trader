"""Weekly-cycle backtest (CNC, long-only, flat every week) on daily candles.

    .venv\\Scripts\\python scripts\\run_weekly_backtest.py                      # download + run
    .venv\\Scripts\\python scripts\\run_weekly_backtest.py --offline            # cached data only
    .venv\\Scripts\\python scripts\\run_weekly_backtest.py --strategy weekly_reversal
    ...  --strategy weekly_momentum,weekly_reversal    # one shared portfolio
    .venv\\Scripts\\python scripts\\run_weekly_backtest.py --start 2019-01-01 --end 2025-12-31
    ...  --strategy weekly_reversal --params "{\\"top_n\\": 1}"
    .venv\\Scripts\\python scripts\\run_weekly_backtest.py --params my_params.yaml
    .venv\\Scripts\\python scripts\\run_weekly_backtest.py --download-only

Unless --offline, first downloads daily candles for the current NIFTY 200
(data/static/nifty200.csv) and the NIFTY 50 index from data.history_start (weekly.yaml),
2000 days per request, resumable. That needs today's token (scripts/login.py). The first
run is ~200 symbols x ~3 requests (a few minutes); later runs fetch only the new days.

Several strategies in one run SHARE the slots and the weekly target/loss gate (a
portfolio). To judge a strategy on its own, run it alone (run_weekly_robustness.py does).
Parameters come from weekly.yaml (strategies:), then --params.

--params: a JSON/YAML mapping, inline or a file path. Either flat (applied to the single
--strategy) or keyed by strategy name: {"midweek_pullback": {"stop_atr": 2}}.

Results go to journal/weekly_backtests/<timestamp>/: trades.csv, weeks.csv, summary.csv,
yearly.csv, excluded.csv, report.txt, params.json, weekly_pnl.png, cumulative.png.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kite_trader.auth.token_store import TokenError, TokenStore  # noqa: E402
from kite_trader.backtest.data_loader import HistoryStore  # noqa: E402
from kite_trader.broker.base import BrokerError  # noqa: E402
from kite_trader.broker.kite_broker import KiteBroker  # noqa: E402
from kite_trader.config import ConfigError, load_settings, resolve_path  # noqa: E402
from kite_trader.data.instruments import InstrumentStore  # noqa: E402
from kite_trader.data.universe import load_constituents, select_instruments  # noqa: E402
from kite_trader.models import Instrument  # noqa: E402
from kite_trader.utils.clock import now_ist  # noqa: E402
from kite_trader.weekly.backtest import WeeklyBacktester, excluded_weeks  # noqa: E402
from kite_trader.weekly.config import WeeklySettings, load_weekly_settings  # noqa: E402
from kite_trader.weekly.data import (  # noqa: E402
    DailyDownloader,
    DailyStore,
    MinuteSource,
    load_panel,
    overnight_gap_flags,
)
from kite_trader.weekly.report import write_report  # noqa: E402
from kite_trader.weekly.strategies import REGISTRY, build_strategy, strategy_params  # noqa: E402


def parse_params(raw: str | None, names: list[str]) -> dict[str, dict[str, Any]]:
    if not raw:
        return {}
    p = Path(raw)
    text = p.read_text(encoding="utf-8") if p.suffix.lower() in {".json", ".yaml", ".yml"} else raw
    data = yaml.safe_load(text)  # YAML is a superset of JSON
    if not isinstance(data, dict):
        raise ValueError("--params must be a mapping")
    if all(k in REGISTRY and isinstance(v, dict) for k, v in data.items()):
        unknown = set(data) - set(names)
        if unknown:
            raise ValueError(f"--params for strategies not selected: {sorted(unknown)}")
        return {k: dict(v) for k, v in data.items()}
    if len(names) != 1:
        raise ValueError("flat --params need a single --strategy; key them by strategy name")
    return {names[0]: data}


def download(wcfg: WeeklySettings, settings_path: Path | None, store: DailyStore) -> list[str]:
    settings = load_settings(settings_path)
    token = TokenStore(resolve_path(settings.auth.tokens_dir)).get_access_token()
    broker = KiteBroker(settings, token)  # read-only: instruments + historical data
    try:
        instruments = InstrumentStore(broker, resolve_path(settings.data.cache_dir)).by_symbol()
        constituents = load_constituents(resolve_path(wcfg.data.constituents_csv))
        selected, rejected = select_instruments(constituents, instruments)
        for sym, why in rejected.items():
            print(f"  skip {sym}: {why}")
        bench = Instrument(wcfg.benchmark.instrument_token, wcfg.benchmark.symbol, "NSE")
        print(
            f"Downloading daily candles from {wcfg.data.history_start}: "
            f"{len(selected)} symbols + {bench.tradingsymbol}"
        )
        dl = DailyDownloader(broker, store, history_start=wcfg.data.history_start)
        s = dl.download([*selected, bench], progress=lambda m: print(f"  {m:<40}", end="\r"))
        print(f"\nDownload done: {s.requests} requests, {s.skipped} symbols already current")
        for sym in s.refetched:
            print(f"  {sym}: cached history was re-based (corporate action), refetched whole")
        return s.failures
    finally:
        broker.close()


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0911, PLR0915 - linear CLI
    p = argparse.ArgumentParser(description="Weekly-cycle backtest on daily candles")
    p.add_argument(
        "--strategy",
        default="weekly_momentum,weekly_reversal,midweek_pullback",
        help=f"comma list of: {', '.join(sorted(REGISTRY))}",
    )
    p.add_argument("--start", help="first week starting on/after YYYY-MM-DD")
    p.add_argument("--end", help="last week ending on/before YYYY-MM-DD")
    p.add_argument("--params", help="JSON/YAML mapping, inline or a file path")
    p.add_argument("--offline", action="store_true", help="no download; cached data only")
    p.add_argument("--download-only", action="store_true")
    p.add_argument("--no-minute", action="store_true", help="ignore the 1-minute cache")
    p.add_argument("--weekly-config", type=Path, help="default: config/weekly.yaml")
    p.add_argument("--settings", type=Path, help="default: config/settings.yaml (download)")
    p.add_argument("--out", type=Path, help="default: backtest.output_dir/<timestamp>")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if not args.verbose:
        logging.getLogger("kite_trader").setLevel(logging.ERROR)
    try:
        wcfg = load_weekly_settings(args.weekly_config)
        names = [s.strip() for s in args.strategy.split(",") if s.strip()]
        params = parse_params(args.params, names)
        strategies = [build_strategy(n, wcfg.strategies.get(n), params.get(n)) for n in names]
        start = date.fromisoformat(args.start) if args.start else None
        end = date.fromisoformat(args.end) if args.end else None
    except (ConfigError, ValueError, OSError, yaml.YAMLError) as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1

    store = DailyStore(resolve_path(wcfg.data.daily_dir))
    if not args.offline:
        try:
            failures = download(wcfg, args.settings, store)
        except (TokenError, ConfigError, BrokerError, RuntimeError) as exc:
            print(
                f"Download failed: {exc}\n(log in with scripts/login.py, or use --offline)",
                file=sys.stderr,
            )
            return 1
        for f in failures:
            print(f"  FAILED {f} (rerun to retry)")
    if args.download_only:
        return 0

    symbols = load_constituents(resolve_path(wcfg.data.constituents_csv))
    try:
        panel = load_panel(store, symbols, wcfg.benchmark.symbol)
    except FileNotFoundError as exc:
        print(f"{exc}\nRun without --offline once to download history.", file=sys.stderr)
        return 1
    if not panel.stocks:
        print("No stock data cached. Run without --offline once.", file=sys.stderr)
        return 1
    missing = len(symbols) - len(panel.stocks)
    flags = overnight_gap_flags(panel, float(wcfg.data.max_overnight_gap_pct))
    minute = (
        None
        if args.no_minute
        else MinuteSource(HistoryStore(resolve_path(wcfg.data.minute_history_dir)))
    )
    bt = WeeklyBacktester(panel, strategies, wcfg, minute=minute, excluded=excluded_weeks(flags))
    result = bt.run(start, end, progress=lambda m: print(f"  {m:<40}", end="\r"))
    result.excluded = flags
    print(" " * 60, end="\r")
    if not result.weeks:
        print("No complete trading weeks in that range.", file=sys.stderr)
        return 1

    w0, w1 = result.weeks[0], result.weeks[-1]
    header = "\n".join(
        [
            f"Weekly backtest: {', '.join(names)} | weeks {w0.first_day} .. {w1.last_day} "
            f"({len(result.weeks)}) | {len(panel.stocks)} symbols"
            + (f" ({missing} without data)" if missing else ""),
            f"capital Rs {wcfg.capital}/week, max {wcfg.max_positions} positions, "
            f"sizing {wcfg.backtest.sizing}, slippage {wcfg.backtest.slippage_pct}%, "
            f"target Rs {wcfg.weekly_net_target}, max loss Rs {wcfg.weekly_max_loss}",
            f"{len(flags)} overnight moves > {wcfg.data.max_overnight_gap_pct}% vs NIFTY "
            "excluded (stock-weeks)",
            "SURVIVORSHIP BIAS: universe = today's NIFTY 200 over all history; results are "
            "optimistic.",
        ]
    )
    run_params = {
        "strategies": {s.name: strategy_params(s) for s in strategies},
        "start": args.start,
        "end": args.end,
        "weekly": json.loads(wcfg.model_dump_json()),
        "minute_data": not args.no_minute,
    }
    out = args.out or resolve_path(wcfg.backtest.output_dir) / f"{now_ist():%Y%m%d-%H%M%S}"
    text, paths = write_report(result, wcfg, out, header=header, params=run_params)
    print(text)
    print(f"\nFiles in {out}: {', '.join(x.name for x in paths)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
