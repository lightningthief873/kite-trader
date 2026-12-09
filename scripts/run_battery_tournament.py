"""Battery Layer 2: the strategy tournament (in-sample only).

    .venv\\Scripts\\python scripts\\run_battery_tournament.py                    # everything
    .venv\\Scripts\\python scripts\\run_battery_tournament.py --families quant
    .venv\\Scripts\\python scripts\\run_battery_tournament.py --families classic --tiers 10000
    .venv\\Scripts\\python scripts\\run_battery_tournament.py --offline          # no network at all

Every strategy x capital tier, net of charges and slippage, against NIFTY 50 / NIFTY 500 /
factor-index buy-and-hold and 200 matched random strategies. Reads the caches through
``BatteryData`` with the holdout LOCKED (there is no --unlock-holdout here), so gate (e)
is not evaluated. Writes journal/battery/layer2_<timestamp>/: leaderboard.csv,
equity_daily.png, equity_intraday.png, cost_wall.png, equity_curves.parquet, report.md.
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
from kite_trader.research.battery import tournament as tn  # noqa: E402
from kite_trader.research.battery.baselines import DailyRandomContext, flag_cumsum  # noqa: E402
from kite_trader.research.battery.config import BatterySettings, load_battery_settings  # noqa: E402
from kite_trader.research.battery.data import build_data, latest_minute_overall  # noqa: E402
from kite_trader.research.battery.download import minute_start  # noqa: E402
from kite_trader.research.battery.holdout import DataKind, HoldoutGuard, git_commit  # noqa: E402
from kite_trader.research.battery.portfolio import CostModel  # noqa: E402
from kite_trader.research.battery.rules import rules_for  # noqa: E402
from kite_trader.research.battery.tournament_report import ReportInfo, write_outputs  # noqa: E402
from kite_trader.research.battery.universe import (  # noqa: E402
    CLOSING_AUCTION_NOTE,
    PRICE_ONLY_NOTE,
    SURVIVORSHIP_NOTE,
    load_index_csv,
    resolve_dated_universe,
    universe_symbols,
)
from kite_trader.utils.clock import now_ist  # noqa: E402

T0 = _time.monotonic()


def _say(msg: str) -> None:
    print(f"[{(_time.monotonic() - T0) / 60:5.1f} min] {msg}", flush=True)


def _progress(msg: str) -> None:
    print(f"  {msg:<100}", end="\r", flush=True)


def _dump(args: argparse.Namespace) -> dict[str, Instrument]:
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


def _tiers(cfg: BatterySettings, arg: str | None) -> tuple[tuple[float, int], ...]:
    tiers = [(float(t.capital), t.max_positions) for t in cfg.capital_tiers]
    if not arg:
        return tuple(tiers)
    want = {float(x.replace("_", "")) for x in arg.split(",")}
    picked = tuple(t for t in tiers if t[0] in want)
    if len(picked) != len(want):
        raise KeyError(f"--tiers must be among {[int(t[0]) for t in tiers]}")
    return picked


def run(cfg: BatterySettings, args: argparse.Namespace) -> int:  # noqa: PLR0915
    families = list(tn.FAMILIES) if args.families == "all" else [args.families]
    tiers = _tiers(cfg, args.tiers)
    workers = args.workers if args.workers is not None else cfg.data.workers
    draws = args.draws if args.draws is not None else cfg.random_baseline.n_strategies
    seed = cfg.random_baseline.seed
    dump = _dump(args)
    label, gaps, renamed = "current NIFTY 500 stocks", {}, {}
    if args.constituents:
        dated = next((d for d in cfg.data.dated_constituents if d.key == args.constituents), None)
        if dated is None:
            known = [d.key for d in cfg.data.dated_constituents]
            raise KeyError(f"--constituents {args.constituents!r} not in battery.yaml {known}")
        if not dump:
            raise FileNotFoundError("a dated universe needs a cached instrument dump")
        du = resolve_dated_universe(
            load_index_csv(resolve_path(dated.constituents_csv)),
            dump,
            cfg.data.series,
            current=load_index_csv(resolve_path(cfg.data.constituents_csv)),
            exclude=cfg.data.universe.exclude,
        )
        symbols = du.symbols
        label = f"NIFTY 500 constituents as of {dated.as_of} (robustness universe {dated.key})"
        gaps, renamed = du.gaps, du.renamed
        _say(
            f"dated universe {dated.key}: {len(symbols)} resolved, {len(gaps)} gaps, "
            f"{len(renamed)} renamed"
        )
    else:
        uni = universe_symbols(
            resolve_path(cfg.data.constituents_csv),
            dump,
            cfg.data.series,
            cfg.data.universe.exclude,
        )
        symbols = sorted(uni.kite_symbols)
    latest = latest_minute_overall(HistoryStore(resolve_path(cfg.data.history_dir)), symbols)
    guard = HoldoutGuard(cfg, intraday_latest=latest)  # locked
    data = build_data(cfg, guard)
    costs = {p: CostModel.build(p, cfg.slippage) for p in ("CNC", "MIS")}
    _say(
        f"{len(symbols)} symbols, tiers {[int(t[0]) for t in tiers]}, families {families}, "
        f"{draws} random strategies each, workers={workers or 'auto'}"
    )

    universes = list(tn.UNIVERSES) if args.universe == "both" else [args.universe]
    daily_needed = any(f in families for f in ("classic", "quant", "event"))
    ctx = None
    jobs: list[tn.StrategyJob] = []
    shared_daily: dict[str, DailyRandomContext] = {}
    if daily_needed:
        thin = l1.thin_from_metadata(data, symbols, cfg, workers)
        ctx = tn.load_daily(data, cfg, symbols, thin, workers=workers)
        _say(
            f"daily matrix {len(ctx.dates)} days x {len(ctx.matrix.symbols)} stocks; trading "
            f"{ctx.dates[ctx.first]} .. {ctx.dates[ctx.last]}"
        )
        cum = flag_cumsum(ctx.matrix)
        for u in universes:
            view = tn.universe_view(ctx, u)
            shared_daily[u] = DailyRandomContext(view.matrix, cum, view.first, view.last)
            if "classic" in families or "event" in families:
                names = [r.name for r in rules_for("daily")]
                cands = tn.daily_candidates(view, names, workers=workers, progress=_say)
                _say(f"daily candidates ({u}): {sum(len(c) for c in cands.values()):,}")
                jobs += tn.classic_and_event_jobs(
                    cands, None, tiers, draws, seed, families, universe=u
                )
            if "quant" in families:
                jobs += tn.quant_jobs(view, tiers, draws, seed, universe=u)

    ic = None
    if "classic" in families and latest is not None and not args.no_intraday:
        start = minute_start(latest, cfg.data.minute_months)
        end = guard.in_sample_end(DataKind.INTRADAY)
        index_ctx = l1.intraday_index_context(data, start, cfg.periods.daily.holdout_start)
        ic = tn.intraday_candidates_all(
            data,
            cfg,
            symbols,
            [r.name for r in rules_for("intraday")],
            latest=latest,
            start=start,
            end=end,
            workers=workers,
            index_context=index_ctx,
            progress=_say,
        )
        _say(
            f"intraday grid {len(ic.grid.days)} days; candidates "
            f"{sum(len(c) for c in ic.candidates.values()):,}"
        )
        jobs += tn.classic_and_event_jobs(None, ic.candidates, tiers, draws, seed, families)
    if not jobs:
        print("Nothing to run.")
        return 1
    shared = tn.Shared(shared_daily, ic.grid if ic else None, costs)
    _say(f"running {len(jobs)} strategies x {len(tiers)} tiers (+{draws} random each) ...")
    scratch = resolve_path(cfg.output_dir) / "_tmp"
    results = tn.run_jobs(jobs, shared, workers=workers, scratch=scratch, progress=_progress)
    print()
    daily_bench = tn.daily_benchmarks(ctx) if ctx else {}
    intra_bench = tn.intraday_benchmark(ic) if ic else None
    gates = cfg.gates.strategy
    board = tn.leaderboard(
        results,
        daily_bench,
        intra_bench,
        min_excess=float(gates.min_excess_cagr_pct),
        random_pct=float(gates.random_percentile),
    )
    wf = tn.quant_walk_forward(results, daily_bench)
    stamp = now_ist().strftime("%Y%m%d_%H%M%S")
    out = args.out or resolve_path(cfg.output_dir) / f"layer2_{stamp}"
    daily_period = (
        f"{ctx.dates[ctx.first]} .. {ctx.dates[ctx.last]} (in-sample; data from "
        f"{ctx.dates[0]} for indicator and eligibility warm-up), CNC"
        if ctx
        else "not run"
    )
    intraday_period = (
        f"{ic.grid.days[0]} .. {ic.grid.days[-1]} ({len(ic.grid.days)} regular sessions, "
        f"in-sample; holdout from {guard.intraday_holdout_start}), MIS, 5-minute bars, exit "
        f"cutoff {cfg.intraday.exit_cutoff:%H:%M}"
        if ic
        else "not run"
    )
    info = ReportInfo(
        generated=now_ist().isoformat(timespec="seconds"),
        git_commit=git_commit(),
        families=families,
        tiers=list(tiers),
        draws=draws,
        seed=seed,
        daily_period=daily_period,
        intraday_period=intraday_period,
        universe=len(symbols),
        min_excess=float(gates.min_excess_cagr_pct),
        random_pct=float(gates.random_percentile),
        notes=_notes(cfg) + (_glitch_notes(ctx) if ctx else []),
        universe_label=label,
        gaps=gaps,
        renamed=renamed,
        seconds=_time.monotonic() - T0,
    )
    paths = write_outputs(out, board, results, daily_bench, intra_bench, wf, info)
    _say(f"wrote {paths['report']}")
    passed = board.filter(board["pass_a_to_d"])
    print(
        f"{passed.height} of {board.height} strategy x tier rows pass gates (a)-(d); "
        "gate (e) (holdout) not evaluated."
    )
    for r in passed.iter_rows(named=True):
        print(f"  (a)-(d): {r['strategy']} {r['timeframe']} @ Rs {r['capital']:,.0f}")
    return 0


def _glitch_notes(ctx: tn.DailyContext) -> list[str]:
    g = tn.index_glitches(ctx)
    if not g:
        return []
    items = "; ".join(f"{k} {d} {v:+.1f}%" for k, d, v in g)
    return [
        "Index data glitches (a daily move > 15% while NIFTY 500 moved < 5%): "
        + items
        + ". These factor-index series are broken on those days in the Kite data; the "
        "glitches revert, so their end-to-end CAGR (used for the factor-index comparison) "
        "is usable, but their volatility, Sharpe and drawdown in the benchmark table are not."
    ]


def _notes(cfg: BatterySettings) -> list[str]:
    return [
        SURVIVORSHIP_NOTE,
        PRICE_ONLY_NOTE + " Benchmarks are buy-and-hold from the first open with no costs.",
        CLOSING_AUCTION_NOTE + " The tournament prompt says 15:15; amendment 1 (15:10) wins.",
        "Fills: next bar's open; buys rounded up and sells down to the 0.05 tick; slippage "
        "per order = half-spread by liquidity tier + 0.1 x sqrt(order / median daily traded "
        "value), against the trader; an entry above 2% of the median daily traded value is "
        "skipped and counted (exits always fill). Charges: full Zerodha CNC (delivery) or MIS "
        "(intraday) round trip per position, each component rounded to paise (a float mirror "
        "of costs.products.round_trip, tested against it).",
        "Stops are checked on each bar's high/low; a gap through the stop fills at the open. "
        "Stop-and-target in one bar would be resolved stop-first (daily) or from the 1-minute "
        "bars (intraday), but no pre-registered strategy uses a target.",
        "Sizing: equal-weight slots = equity / max positions, whole shares, capped by free "
        "cash; daily equity is marked to market at the previous close (compounding), "
        "intraday equity is the start-of-day equity. More signals than free slots: the most "
        "liquid stocks (60-day median traded value at the signal) are taken first.",
        "Approximation: each stock's candidate trades are generated as if it traded alone "
        "(the next signal is taken only after the previous candidate's exit). When the "
        "portfolio skips a candidate for lack of a slot, that stock's later candidates are "
        "not recomputed as if it had been flat.",
        "Universes (daily): 'nifty500' = every eligible current NIFTY 500 stock; 'top200' = "
        "only the point-in-time top 200 by 60-day median traded value (CLAUDE.md: the less "
        "survivorship-biased subset), with its own random strategies drawn from the same "
        "subset. Intraday runs on the full universe only.",
        "Swing wrappers are long-only (CNC): a short signal only exits a long, so short-only "
        "rules (shooting_star) make no daily trades. Intraday (MIS) wrappers trade both sides.",
        "A split-detector flag while a daily position is open closes it at the previous close "
        "(the unadjusted gap is not a real move). Zero-volume bars are not tradable "
        "(amendment 2): no entries there and exits move to the next tradable bar.",
        "Quant: ranks at each month's last close, trades at the next open; kept names are not "
        "re-weighted; the market filter is checked at the rebalance only (NIFTY 500 close vs "
        "its 200-day SMA). The keep-buffer is pre-registered; the no-buffer variants were "
        "added for the walk-forward and are labelled post-hoc.",
        "post_results_drift is a PROXY: there is no earnings calendar in the data; a >= 4% "
        "gap on >= 3x volume on a quiet market day stands in for a results day.",
        "Random strategies: same trade count (minus draws that found no valid stock, column "
        "random_dropped), the same holding periods in each slot (shuffled with the idle gaps "
        "to new dates), same product, tier, costs and slot logic, on random eligible "
        "stocks; intraday days keep their schedule on a random in-sample day. Gate (c) = net "
        f"CAGR above their {cfg.gates.strategy.random_percentile}th percentile.",
        "Gate (d): quant = walk-forward over keep-buffer x market filter (5-year IS / 1-year "
        "OOS, 2016-2024 OOS); classic and event rules have no free parameters, so (d) is "
        "their excess over NIFTY 500 in the same 2016-2024 years. Intraday: not evaluable.",
        "Intraday rows use NIFTY 50 as the benchmark for (a) and (b): NIFTY 500 has no "
        "1-minute data and its daily data after 2024 is the daily holdout. The intraday "
        "in-sample overlaps the daily holdout period in calendar time. Intraday CAGR "
        "annualises ~15 months.",
        "Sharpe and Sortino: daily returns, risk-free rate 0, x sqrt(252). Longest drawdown "
        "in trading days. Cost %/yr = (charges + slippage) per year / average equity.",
    ]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Battery Layer 2 strategy tournament (in-sample)")
    p.add_argument("--families", choices=["classic", "quant", "event", "all"], default="all")
    p.add_argument("--tiers", help="comma-separated capitals (default: all tiers in battery.yaml)")
    p.add_argument("--offline", action="store_true", help="no network: cached dump or CSV")
    p.add_argument("--workers", type=int, help="processes (default data.workers; 1 = none)")
    p.add_argument("--draws", type=int, help="random strategies per row (default from config)")
    p.add_argument(
        "--universe",
        choices=["nifty500", "top200", "both"],
        default="both",
        help="daily universes: all eligible NIFTY 500 stocks and/or the point-in-time top 200 "
        "by liquidity (less survivorship bias)",
    )
    p.add_argument(
        "--constituents",
        help="robustness universe key from data.dated_constituents in battery.yaml (default: "
        "the pre-registered current NIFTY 500 list)",
    )
    p.add_argument("--no-intraday", action="store_true", help="skip the intraday classic wrappers")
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
        return run(cfg, args)
    except (ConfigError, FileNotFoundError, KeyError) as exc:
        print(f"Tournament failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
