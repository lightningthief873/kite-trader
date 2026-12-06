"""Battery Layer 1: the pre-registered classic-rule signal battery (in-sample only).

    .venv\\Scripts\\python scripts\\run_battery_layer1.py                       # both timeframes
    .venv\\Scripts\\python scripts\\run_battery_layer1.py --timeframe daily
    .venv\\Scripts\\python scripts\\run_battery_layer1.py --rules rsi14_30_70,engulfing
    .venv\\Scripts\\python scripts\\run_battery_layer1.py --offline             # no network at all

Reads the caches through ``BatteryData`` with the holdout LOCKED (there is no
--unlock-holdout here). Universe: the latest cached instrument dump (fetched with today's
token if none is cached and --offline is not given; --offline falls back to the CSV).

Writes journal/battery/layer1_<timestamp>/: events.parquet, results.csv (one row per
rule x timeframe x horizon), verdicts.csv, heatmap_<timeframe>.png, report.md.
A run with --rules is PARTIAL: its FDR correction does not cover the full pre-registered
test set and it is labelled as such in the report.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time as _time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kite_trader.backtest.data_loader import HistoryStore  # noqa: E402
from kite_trader.config import ConfigError, load_settings, resolve_path  # noqa: E402
from kite_trader.data.instruments import latest_cached_dump  # noqa: E402
from kite_trader.models import Instrument  # noqa: E402
from kite_trader.research.battery import layer1 as l1  # noqa: E402
from kite_trader.research.battery.config import (  # noqa: E402
    BatterySettings,
    load_battery_settings,
)
from kite_trader.research.battery.data import build_data, latest_minute_overall  # noqa: E402
from kite_trader.research.battery.download import minute_start  # noqa: E402
from kite_trader.research.battery.fastio import parallel_map  # noqa: E402
from kite_trader.research.battery.holdout import DataKind, HoldoutGuard, git_commit  # noqa: E402
from kite_trader.research.battery.layer1_report import RunInfo, write_outputs  # noqa: E402
from kite_trader.research.battery.rules import RULES, rules_for  # noqa: E402
from kite_trader.research.battery.universe import universe_symbols  # noqa: E402
from kite_trader.utils.clock import now_ist  # noqa: E402


def _progress(msg: str) -> None:
    print(f"  {msg:<78}", end="\r", flush=True)


def _dump(cfg: BatterySettings, args: argparse.Namespace) -> dict[str, Instrument]:
    settings = load_settings(args.settings)
    cache = resolve_path(settings.data.cache_dir)
    dump = latest_cached_dump(cache)
    if dump or args.offline:
        return dump
    from kite_trader.auth.token_store import TokenStore  # noqa: PLC0415
    from kite_trader.broker.kite_broker import KiteBroker  # noqa: PLC0415
    from kite_trader.data.instruments import InstrumentStore  # noqa: PLC0415

    token = TokenStore(resolve_path(settings.auth.tokens_dir)).get_access_token()
    broker = KiteBroker(settings, token)  # read-only: the instrument dump
    try:
        return InstrumentStore(broker, cache).by_symbol()
    finally:
        broker.close()


def run(cfg: BatterySettings, args: argparse.Namespace) -> int:  # noqa: PLR0915
    t0 = _time.monotonic()
    names = [s.strip() for s in args.rules.split(",")] if args.rules else None
    tfs = list(l1.TIMEFRAMES) if args.timeframe == "both" else [args.timeframe]
    uni = universe_symbols(
        resolve_path(cfg.data.constituents_csv),
        _dump(cfg, args),
        cfg.data.series,
        cfg.data.universe.exclude,
    )
    symbols = sorted(uni.kite_symbols)
    minute_store = HistoryStore(resolve_path(cfg.data.history_dir))
    latest = latest_minute_overall(minute_store, symbols)
    guard = HoldoutGuard(cfg, intraday_latest=latest)  # locked
    data = build_data(cfg, guard)
    workers = args.workers if args.workers is not None else cfg.data.workers
    all_names = list(RULES)
    rule_ids = {n: i for i, n in enumerate(all_names)}
    draws, seed = cfg.random_baseline.n_strategies, cfg.random_baseline.seed
    alpha = float(cfg.gates.signal.fdr_alpha)
    min_pct = float(cfg.gates.signal.min_positive_period_pct)
    top_n = cfg.data.universe.top_liquid_n

    collected: list[l1.Collected] = []
    rows: list[dict[str, object]] = []
    periods: dict[str, str] = {}
    hurdles: dict[str, l1.CostHurdle] = {}
    notes: list[str] = []
    for tf in tfs:
        specs = rules_for(tf, names)
        if not specs:
            continue
        hurdle = l1.cost_hurdle(cfg, l1.PRODUCT[tf])
        hurdles[tf] = hurdle
        rnames = tuple(s.name for s in specs)
        print(
            f"{tf}: {len(rnames)} rules over {len(symbols)} symbols (workers={workers or 'auto'})"
        )
        if tf == "daily":
            start, end = data.daily_range(None, None)
            periods[tf] = f"daily bars {start} .. {end} (in-sample), CNC, horizons 1/5/10/20 days"
            index, gaps = l1.daily_index_context(data, cfg)
            thin = l1.thin_from_metadata(data, symbols, cfg, workers)
            djobs = [
                l1.DailyJob(s, cfg, latest, gaps, thin, rnames, rule_ids, hurdle) for s in symbols
            ]
            res = parallel_map(l1._daily_job, djobs, workers)
            regime = l1.regime_by_date(index, lag=0)
            index_ret = l1.daily_index_return(index)  # NIFTY 500
        else:
            if latest is None:
                print("  no 1-minute data: intraday skipped")
                continue
            start = minute_start(latest, cfg.data.minute_months)
            end = guard.in_sample_end(DataKind.INTRADAY)
            switch = cfg.periods.daily.holdout_start
            index, gaps, days = l1.intraday_index_context(data, start, switch)
            first = min(days) if days else start
            periods[tf] = (
                f"5-minute bars {first} .. {end} (in-sample; holdout from "
                f"{guard.intraday_holdout_start}), MIS, signals closing 09:30-14:30, "
                f"horizons 15/30/60 min and to {cfg.intraday.exit_cutoff:%H:%M}"
            )
            ijobs = [
                l1.IntradayJob(s, cfg, latest, start, switch, gaps, days, rnames, rule_ids, hurdle)
                for s in symbols
            ]
            res = parallel_map(l1._intraday_job, ijobs, workers)
            regime = l1.regime_by_date(index, lag=1)
            index_ret = l1.intraday_index_return(  # NIFTY 50 (no NIFTY 500 1-minute data)
                l1.IntradayBars.from_frame(data.intraday_bars("NIFTY 50", start))
            )
        c = l1.add_context(l1.collect(tf, res, all_names, index_ret), regime, top_n)
        print(
            f"  sanity guard: {c.sanity_candidates:,} candidate returns and "
            f"{c.sanity_events.height:,} event returns dropped"
        )
        print(
            f"  {c.pool.height:,} candidates, {c.events.height:,} events "
            f"({_time.monotonic() - t0:,.0f}s); random baseline ..."
        )
        collected.append(c)
        rows += l1.battery_rows(
            c,
            list(rnames),
            draws=draws,
            seed=seed,
            min_period_pct=min_pct,
            rule_index=rule_ids,
            progress=_progress,
        )
        print()
    if not rows:
        print("Nothing to test.")
        return 1
    if "daily" in tfs:
        notes.append(
            "Daily short events are measured as signal information only: CNC delivery is "
            "long-only, so a daily short cannot be traded (see the long / short split)."
        )
    if "intraday" in tfs:
        notes.append(
            "Intraday eligibility and liquidity use the daily cache up to 2024-12-31 and "
            "daily bars built from the 1-minute data after that (the daily cache from "
            "2025 is the daily holdout and stays locked). The intraday regime and split "
            "reference use NIFTY 50 (no NIFTY 500 1-minute data). The intraday in-sample "
            "(2024-12 .. 2026-03) overlaps the daily holdout period in calendar time."
        )
        notes.append(
            "Intraday fixed horizons that would end after the exit cutoff are not measured "
            "(no truncated horizons), so late signals count only at shorter horizons and "
            "at the cutoff."
        )
    u = cfg.data.universe
    notes.append(
        "Data cleaning (pre-results amendment 2): each stock's daily history is trimmed to "
        f"its last contiguous segment (everything before its latest gap of >= "
        f"{u.trim_gap_days} missing NIFTY 500 trading days is dropped; the 252-day history "
        "rule counts from the trimmed start); excluded entirely: "
        + (", ".join(f"{k} ({v})" for k, v in u.exclude.items()) or "none")
        + ". Zero-volume bars are not tradable: no rule fires on them and a forward return "
        "whose entry or exit bar has zero volume is dropped (also for the random baseline). "
        f"Sanity guard: a forward return beyond +/-{l1.SANITY_LIMIT_PCT['daily']:g}% (daily) "
        f"or +/-{l1.SANITY_LIMIT_PCT['intraday']:g}% (intraday) not explained by the index "
        "over the same window (|stock - index| also beyond the limit; NIFTY 500 daily, "
        "NIFTY 50 intraday) is dropped, from events and the random baseline alike, and "
        "listed below."
    )
    notes.append(
        "Day-clustered standard errors treat days as independent; multi-day daily "
        "horizons overlap across days, so their t-statistics are optimistic. Gate (b) "
        "uses the matched random baseline, which is on the same dates and is not "
        "affected by the market's moves on those dates."
    )
    notes.append(
        "p-value for gate (b): one-sided, normal fit to the random draws' means (z = rule "
        "minus random mean, over their SD); the empirical p (floor 1/201) is in results.csv."
    )
    results = l1.finalize(rows, alpha)
    verdicts = l1.verdicts(results)
    stamp = now_ist().strftime("%Y%m%d_%H%M%S")
    out = args.out or resolve_path(cfg.output_dir) / f"layer1_{stamp}"
    info = RunInfo(
        generated=now_ist().isoformat(timespec="seconds"),
        git_commit=git_commit(),
        timeframes=[c.timeframe for c in collected],
        rules=names or all_names,
        all_rules=names is None,
        draws=draws,
        seed=seed,
        alpha=alpha,
        min_period_pct=min_pct,
        periods=periods,
        universe=len(symbols),
        hurdles=hurdles,
        skipped_liquidity={c.timeframe: c.skipped_liquidity for c in collected},
        candidates={c.timeframe: c.pool.height for c in collected},
        sanity={c.timeframe: (c.sanity_candidates, c.sanity_events) for c in collected},
        events={c.timeframe: c.events.height for c in collected},
        notes=notes,
    )
    paths = write_outputs(out, collected, results, verdicts, info, rule_order=all_names)
    print(f"Wrote {paths['report']} ({_time.monotonic() - t0:,.0f}s)")
    for v in verdicts.iter_rows(named=True):
        if v["verdict"] == "PASS":
            print(f"  PASS: {v['rule']} ({v['timeframe']})")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Battery Layer 1 signal battery (in-sample)")
    p.add_argument("--timeframe", choices=["daily", "intraday", "both"], default="both")
    p.add_argument("--rules", help="comma-separated rule names (partial run)")
    p.add_argument("--offline", action="store_true", help="no network: cached dump or CSV")
    p.add_argument("--workers", type=int, help="processes (default data.workers; 1 = none)")
    p.add_argument("--out", type=Path, help="output directory")
    p.add_argument("--battery-config", type=Path, help="default: config/battery.yaml")
    p.add_argument("--settings", type=Path, help="default: config/settings.yaml")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        cfg = load_battery_settings(args.battery_config)
        if args.rules:
            rules_for("daily", [s.strip() for s in args.rules.split(",")])  # validate names
        return run(cfg, args)
    except (ConfigError, FileNotFoundError, KeyError) as exc:
        print(f"Layer 1 failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
