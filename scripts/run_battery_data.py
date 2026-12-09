"""Battery data pipeline: NIFTY 500 daily + 1-minute candles, benchmarks, data QA.

    .venv\\Scripts\\python scripts\\run_battery_data.py download --plan-only   # size + ETA only
    .venv\\Scripts\\python scripts\\run_battery_data.py download               # daily + minute
    .venv\\Scripts\\python scripts\\run_battery_data.py download --daily-only
    .venv\\Scripts\\python scripts\\run_battery_data.py download --minute-only --minute-months 24
    .venv\\Scripts\\python scripts\\run_battery_data.py qa                     # offline

download (needs today's token: scripts/login.py; read-only API calls, no orders):
  * universe: data/static/nifty500.csv (official niftyindices CSV), series EQ + BE,
    matched to today's instrument dump; REIT units excluded,
  * benchmarks: NIFTY 50, NIFTY 500 and the factor indices found in the INDICES dump
    (battery.yaml data.indices), daily, price-only,
  * daily candles from 2010 (or listing) into data/history/daily/ (shared with the weekly
    track; symbols already current are skipped),
  * 1-minute candles for the last data.minute_months months into
    data/history/minute/<SYMBOL>/<YYYY-MM>.parquet, one request per symbol-month,
    3 req/s, resumable (Ctrl+C is safe; rerun to continue).
  Prints the request count, download size and ETA before starting.

qa: writes journal/battery/data_qa.md (+ data_qa_daily.csv, data_qa_minute.csv,
eligibility_by_year.csv). Coverage uses dates only; anything derived from prices is
in-sample only (the holdout is locked).
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Mapping
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kite_trader.auth.token_store import TokenError, TokenStore  # noqa: E402
from kite_trader.backtest.data_loader import HistoryStore, months  # noqa: E402
from kite_trader.broker.base import BrokerError  # noqa: E402
from kite_trader.broker.kite_broker import KiteBroker  # noqa: E402
from kite_trader.config import ConfigError, load_settings, resolve_path  # noqa: E402
from kite_trader.data.instruments import InstrumentStore, latest_cached_dump  # noqa: E402
from kite_trader.models import Instrument  # noqa: E402
from kite_trader.research.battery.config import (  # noqa: E402
    BatterySettings,
    load_battery_settings,
)
from kite_trader.research.battery.data import (  # noqa: E402
    build_data,
    latest_minute_overall,
)
from kite_trader.research.battery.download import (  # noqa: E402
    MinuteDownloader,
    minute_requests,
    minute_start,
    plan_daily,
    plan_minute,
    resolve_indices,
)
from kite_trader.research.battery.holdout import DataKind, HoldoutGuard  # noqa: E402
from kite_trader.research.battery.qa import (  # noqa: E402
    QAInputs,
    daily_coverage,
    minute_coverage,
    session_minutes,
    session_segments,
    thin_days,
    write_report,
    zero_volume_days,
)
from kite_trader.research.battery.universe import (  # noqa: E402
    ResolvedUniverse,
    load_index_csv,
    resolve_dated_universe,
    resolve_universe,
    segment_start,
    universe_symbols,
)
from kite_trader.utils.clock import now_ist  # noqa: E402
from kite_trader.weekly.data import DailyDownloader, DailyStore  # noqa: E402


def _progress(msg: str) -> None:
    print(f"  {msg:<70}", end="\r", flush=True)


def universe_from_dump(
    cfg: BatterySettings, dump: Mapping[str, Instrument], dated_key: str | None = None
) -> ResolvedUniverse:
    """The pre-registered universe, plus (``dated_key``) a dated robustness list's members
    resolved by symbol or ISIN-confirmed rename; its gaps are printed by the caller."""
    current = load_index_csv(resolve_path(cfg.data.constituents_csv))
    if not dated_key:
        return resolve_universe(current, dump, cfg.data.series, cfg.data.universe.exclude)
    dated = next((d for d in cfg.data.dated_constituents if d.key == dated_key), None)
    if dated is None:
        raise KeyError(f"--constituents {dated_key!r} not in data.dated_constituents")
    du = resolve_dated_universe(
        load_index_csv(resolve_path(dated.constituents_csv)),
        dump,
        cfg.data.series,
        current=current,
        exclude=cfg.data.universe.exclude,
    )
    for old, new in sorted(du.renamed.items()):
        print(f"  {old}: renamed to {new} (same ISIN)")
    for sym, why in sorted(du.gaps.items()):
        print(f"  GAP {sym}: {why}")
    return du.resolved


def download(cfg: BatterySettings, args: argparse.Namespace) -> int:  # noqa: PLR0912
    settings = load_settings(args.settings)
    token = TokenStore(resolve_path(settings.auth.tokens_dir)).get_access_token()
    broker = KiteBroker(settings, token)  # read-only: instruments + historical data
    today = now_ist().date()
    try:
        dump = InstrumentStore(broker, resolve_path(settings.data.cache_dir)).by_symbol()
        uni = universe_from_dump(cfg, dump, args.constituents)
        idx = resolve_indices(cfg.data.indices, broker.get_index_instruments("NSE"))
        print(f"Universe: {len(uni.instruments)} stocks resolved")
        for sym, why in sorted(uni.rejected.items()):
            print(f"  skip {sym}: {why}")
        for sym, k in sorted(uni.kite_symbols.items()):
            if k != sym:
                print(f"  {sym}: Kite symbol {k}")
        for key, ksym in idx.kite_symbols.items():
            tok = next(i.instrument_token for i in idx.found if i.tradingsymbol == key)
            print(f"  benchmark {key}: Kite {ksym!r} (token {tok})")
        for k in idx.missing:
            print(f"  benchmark {k}: not in the instrument dump, skipped")
        for n in idx.notes:
            print(f"  note: {n}")

        daily_store = DailyStore(resolve_path(cfg.data.daily_dir))
        minute_store = HistoryStore(resolve_path(cfg.data.history_dir))
        daily_insts = [*uni.instruments, *idx.found]
        start_m = minute_start(today, args.minute_months or cfg.data.minute_months)
        reqs = minute_requests(minute_store, uni.instruments, start_m, today)
        do_daily, do_minute = not args.minute_only, not args.daily_only
        if do_daily:
            print(
                plan_daily(daily_store, daily_insts, cfg.data.history_start, today).describe(
                    f"Daily from {cfg.data.history_start}"
                )
            )
        if do_minute:
            n_months = len(months(start_m, today - timedelta(days=1)))
            print(
                plan_minute(minute_store, uni.instruments, reqs, n_months).describe(
                    f"1-minute from {start_m}"
                )
            )
        if args.plan_only:
            return 0

        failures: list[str] = []
        if do_daily:
            dl = DailyDownloader(broker, daily_store, history_start=cfg.data.history_start)
            s = dl.download(daily_insts, progress=_progress)
            print(f"\nDaily done: {s.requests} requests, {s.skipped} symbols already current")
            for sym in s.refetched:
                print(f"  {sym}: cached history was re-based (corporate action), refetched")
            failures += s.failures
        if do_minute:
            m = MinuteDownloader(broker, minute_store).run(reqs, progress=_progress)
            print(f"\n1-minute done: {m.requests} requests, {m.candles:,} candles")
            failures += m.failures
        for f in failures:
            print(f"  FAILED {f} (rerun to retry)")
        return 1 if failures else 0
    except KeyboardInterrupt:
        print("\nInterrupted: finished files are kept; rerun to resume.")
        return 130
    finally:
        broker.close()


def qa(cfg: BatterySettings, args: argparse.Namespace) -> int:
    settings = load_settings(args.settings)
    dump = latest_cached_dump(resolve_path(settings.data.cache_dir))
    uni = universe_symbols(
        resolve_path(cfg.data.constituents_csv), dump, cfg.data.series, cfg.data.universe.exclude
    )
    symbols = sorted(uni.kite_symbols)
    minute_store = HistoryStore(resolve_path(cfg.data.history_dir))
    latest = latest_minute_overall(minute_store, symbols)
    guard = HoldoutGuard(cfg, intraday_latest=latest)
    data = build_data(cfg, guard)
    w = args.workers if args.workers is not None else cfg.data.workers

    print(f"QA over {len(symbols)} symbols (workers={w or 'auto'}) ...")
    calendar = data.daily_dates(cfg.data.calendar_index)
    raw_dates = data.daily_dates_many(symbols, workers=w)
    gap = cfg.data.universe.trim_gap_days
    cut = {s: segment_start(ds, calendar, gap) for s, ds in raw_dates.items()}
    dates = {s: ds[cut[s] :] for s, ds in raw_dates.items()}
    trimmed = {s: (raw_dates[s][0], dates[s][0], cut[s]) for s in symbols if cut[s]}
    keys = [i.key for i in cfg.data.indices]
    idx_dates = data.daily_dates_many(keys)
    counts = data.minute_day_counts(symbols, workers=w)
    is_start, is_end = data.daily_range(None, None)
    universe = data.universe(symbols, workers=w)
    bars = data.daily_bars(symbols, workers=w)
    thin = thin_days(dates, calendar)
    session = session_minutes(counts)
    tiers = cfg.slippage.tiers
    labels = [
        f"{i}: >= Rs {t.min_median_traded_value / 10_000_000:,.0f} cr, {t.half_spread_pct}%"
        for i, t in enumerate(tiers, 1)
    ]
    q = QAInputs(
        generated=now_ist().isoformat(timespec="seconds"),
        in_sample=(is_start, is_end),
        daily_holdout_start=guard.holdout_start(DataKind.DAILY),
        intraday_holdout_start=guard.intraday_holdout_start,
        constituents=len(uni.kite_symbols) + len(uni.rejected),
        resolved=len(uni.kite_symbols),
        rejected=uni.rejected,
        kite_symbols=uni.kite_symbols,
        calendar_index=cfg.data.calendar_index,
        calendar=calendar,
        indices=[daily_coverage(k, idx_dates[k], calendar) for k in keys if idx_dates[k]],
        missing_indices=[k for k in keys if not idx_dates[k]],
        daily=[daily_coverage(s, dates[s], calendar, thin) for s in symbols],
        minute=[minute_coverage(s, counts[s], calendar, session, thin) for s in symbols],
        zero_volume={s: zero_volume_days(b) for s, b in bars.items()},
        universe=universe,
        tier_labels=labels,
        thin=thin,
        sessions=session_segments(session),
        trimmed=trimmed,
        trim_gap_days=gap,
    )
    md = write_report(q, args.out or resolve_path(cfg.output_dir))
    print(f"Wrote {md}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Battery data pipeline")
    p.add_argument("--battery-config", type=Path, help="default: config/battery.yaml")
    p.add_argument("--settings", type=Path, help="default: config/settings.yaml")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download", help="download universe + benchmarks (needs a token)")
    d.add_argument(
        "--constituents",
        help="download a dated robustness universe from data.dated_constituents instead",
    )
    d.add_argument("--plan-only", action="store_true", help="print size and ETA, then stop")
    only = d.add_mutually_exclusive_group()
    only.add_argument("--daily-only", action="store_true")
    only.add_argument("--minute-only", action="store_true")
    d.add_argument("--minute-months", type=int, help="override data.minute_months")
    q = sub.add_parser("qa", help="write journal/battery/data_qa.md (offline)")
    q.add_argument("--workers", type=int, help="processes (default data.workers; 1 = none)")
    q.add_argument("--out", type=Path, help="default: battery output_dir")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if not args.verbose:
        logging.getLogger("kite_trader").setLevel(logging.ERROR)
    try:
        cfg = load_battery_settings(args.battery_config)
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1
    if args.cmd == "download":
        try:
            return download(cfg, args)
        except (TokenError, ConfigError, BrokerError, RuntimeError) as exc:
            print(f"Download failed: {exc}\n(log in with scripts/login.py)", file=sys.stderr)
            return 1
    try:
        return qa(cfg, args)
    except (ConfigError, FileNotFoundError) as exc:
        print(f"QA failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
