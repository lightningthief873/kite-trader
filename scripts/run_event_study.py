"""Event study on cached 1-minute history: raw signal quality per setup.

    .venv\\Scripts\\python scripts\\run_event_study.py                 # download + study
    .venv\\Scripts\\python scripts\\run_event_study.py --setups orb,gap_go
    .venv\\Scripts\\python scripts\\run_event_study.py --start 2026-01-01 --end 2026-11-30
    .venv\\Scripts\\python scripts\\run_event_study.py --years 3       # longer history
    .venv\\Scripts\\python scripts\\run_event_study.py --offline       # cached data only
    .venv\\Scripts\\python scripts\\run_event_study.py --download-only

Unless --offline, first downloads ``history_years`` (event_study.yaml, default 2) of
1-minute and daily candles for the universe and the NIFTY 50 index. That needs today's
token (scripts/login.py). Kite allows 60 days of minute data per request, so it fetches
one calendar month per request (3 req/s). Finished months are cached and skipped, so an
interrupted download resumes where it stopped. The first 2-year run is ~2,500
requests (~15-20 minutes); later runs only refresh the current month.

Results go to journal/event_studies/<timestamp>/: events.csv (every occurrence),
summary.csv (all splits), report.txt.
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kite_trader.auth.token_store import TokenError, TokenStore  # noqa: E402
from kite_trader.broker.base import BrokerError  # noqa: E402
from kite_trader.broker.kite_broker import KiteBroker  # noqa: E402
from kite_trader.config import ConfigError, Settings, load_settings, resolve_path  # noqa: E402
from kite_trader.data.history_store import HistoryDownloader, HistoryStore  # noqa: E402
from kite_trader.data.instruments import InstrumentStore  # noqa: E402
from kite_trader.data.universe import load_constituents, select_instruments  # noqa: E402
from kite_trader.models import Instrument  # noqa: E402
from kite_trader.research.event_study import (  # noqa: E402
    NiftyConfig,
    StudyInputs,
    format_report,
    load_daily_frame,
    load_minute_frame,
    load_study_config,
    nifty_days,
    resolve_events,
    run_study,
    summarize,
    write_outputs,
)
from kite_trader.utils.clock import now_ist  # noqa: E402


def history_start(years: int, today: date) -> date:
    """First day of the month ``years`` years before yesterday."""
    y = today - timedelta(days=1)
    return date(y.year - years, y.month, 1)


def download_history(
    settings: Settings, store: HistoryStore, nifty: NiftyConfig, first: date
) -> list[str]:
    """Resumable download of universe + NIFTY 50 candles from ``first``. Returns failures."""
    token = TokenStore(resolve_path(settings.auth.tokens_dir)).get_access_token()
    broker = KiteBroker(settings, token)  # read-only: instruments + historical data
    try:
        instruments = InstrumentStore(broker, resolve_path(settings.data.cache_dir)).by_symbol()
        constituents = load_constituents(resolve_path(settings.universe.constituents_csv))
        selected, rejected = select_instruments(
            constituents, instruments, settings.universe.exclude_symbols
        )
        for sym, why in rejected.items():
            print(f"  skip {sym}: {why}")
        last = now_ist().date() - timedelta(days=1)
        dl = HistoryDownloader(broker, store)
        print(f"Downloading {first} .. {last}: {len(selected)} symbols + {nifty.symbol}")
        index = Instrument(nifty.instrument_token, nifty.symbol, "NSE")
        s_index = dl.download([index], first, last, save_instruments=False)
        s = dl.download(selected, first, last, progress=lambda m: print(f"  {m:<40}", end="\r"))
        print(
            f"\nDownload done: {s.requests + s_index.requests} requests, "
            f"{s.skipped_files + s_index.skipped_files} cached files skipped"
        )
        return [*s_index.failures, *s.failures]
    finally:
        broker.close()


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915 - linear CLI
    p = argparse.ArgumentParser(description="Event study: forward returns per setup")
    p.add_argument("--events", type=Path, default=ROOT / "config" / "event_study.yaml")
    p.add_argument("--setups", help="comma list of event names (default: all in the file)")
    p.add_argument("--start", help="first day YYYY-MM-DD (default: first cached day)")
    p.add_argument("--end", help="last day YYYY-MM-DD (default: last cached day)")
    p.add_argument("--years", type=int, help="history to download (default: history_years)")
    p.add_argument("--offline", action="store_true", help="no download; cached data only")
    p.add_argument("--download-only", action="store_true", help="download, then exit")
    p.add_argument("--history-dir", type=Path, help="default: backtest.history_dir")
    p.add_argument("--out", type=Path, help="default: journal/event_studies/<timestamp>")
    p.add_argument("--settings", type=Path)
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if not args.verbose:  # per-request broker chatter belongs in -v output
        logging.getLogger("kite_trader").setLevel(logging.ERROR)
    try:
        settings = load_settings(args.settings)
        cfg = load_study_config(args.events)
        only = [s.strip() for s in args.setups.split(",")] if args.setups else None
        events = resolve_events(cfg, settings.strategies, only)
        start = date.fromisoformat(args.start) if args.start else None
        end = date.fromisoformat(args.end) if args.end else None
        years = args.years or cfg.history_years
        if years < 1:
            raise ValueError("--years must be >= 1")
    except (ConfigError, ValueError) as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1

    store = HistoryStore(args.history_dir or resolve_path(settings.backtest.history_dir))
    if not args.offline:
        try:
            failures = download_history(
                settings, store, cfg.nifty, history_start(years, now_ist().date())
            )
        except (TokenError, ConfigError, BrokerError, RuntimeError) as exc:
            print(
                f"Download failed: {exc}\n(log in with scripts/login.py, or use --offline)",
                file=sys.stderr,
            )
            return 1
        for f in failures:
            print(f"  FAILED {f} (rerun to retry; cached months are kept)")
    if args.download_only:
        return 0

    try:
        instruments = store.load_instruments()
    except FileNotFoundError as exc:
        print(f"{exc}\nRun without --offline once to download history.", file=sys.stderr)
        return 1
    constituents = load_constituents(resolve_path(settings.universe.constituents_csv))
    selected, _ = select_instruments(constituents, instruments, settings.universe.exclude_symbols)
    symbols = [i.tradingsymbol for i in selected]

    nifty_sym = cfg.nifty.symbol
    nifty_min = load_minute_frame(store, nifty_sym)
    nifty = nifty_days(
        nifty_min,
        load_daily_frame(store, nifty_sym, nifty_min) if len(nifty_min) else None,
        session_open=cfg.session_open,
        or_end=cfg.opening_range_end,
    )
    if not nifty:
        print(
            f"Warning: no {nifty_sym} candles cached: the NIFTY split shows n/a and the "
            "NIFTY-dependent setups find nothing."
        )

    inputs = StudyInputs(
        symbols=symbols,
        universe=settings.universe,
        lookback=settings.data.lookback_days,
        atr_period=settings.data.atr_period,
    )
    events_df = run_study(
        store,
        inputs,
        cfg,
        events,
        start=start,
        end=end,
        nifty=nifty,
        progress=lambda m: print(f"  {m:<40}", end="\r"),
    )
    print(" " * 60, end="\r")
    if events_df.empty:
        print("No occurrences of any setup in that range.")
    names = [e.name for e in events]
    summary = summarize(events_df, cfg, names)
    report = format_report(summary, cfg, events)
    days = sorted(set(events_df["date"])) if len(events_df) else []
    span = f"{days[0]} .. {days[-1]}" if days else "no events"
    header = (
        f"Event study: {len(symbols)} symbols, events {span}, window "
        f"{cfg.window.start:%H:%M}-{cfg.window.end:%H:%M}, "
        f"universe filter {'on' if cfg.apply_universe else 'off'}"
    )
    print(f"{header}\n\n{report}")

    out = args.out or resolve_path("journal/event_studies") / f"{now_ist():%Y%m%d-%H%M%S}"
    paths = write_outputs(events_df, summary, f"{header}\n\n{report}", out)
    print(f"\nFiles: {', '.join(str(x) for x in paths)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
