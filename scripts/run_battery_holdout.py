"""Battery final evaluation: the survivors ONCE on the holdout (Prompt 4).

    .venv\\Scripts\\python scripts\\run_battery_holdout.py --dry-run-in-sample   # code check
    .venv\\Scripts\\python scripts\\run_battery_holdout.py --unlock-holdout      # THE run

* Survivors are READ from the newest in-sample results (Layer 1 ``results.csv``: column
  ``passes``; Layer 2 ``leaderboard.csv``: column ``pass_a_to_d``). If no Layer 2 row
  passed, the top 5 by in-sample excess CAGR run instead, labelled "did not pass gates,
  shown for information".
* Each survivor runs once on the daily holdout (2025-01-01 .. latest) with the unchanged
  tournament code, parameters, costs and tiers; its 200 matched random strategies and
  every benchmark index run on the same window. Positions start from cash on the first
  holdout day; indicators and eligibility use the history before it.
* Pre-unlock amendment 3: every survivor also runs on the NIFTY 500 constituents as of
  2024-12-31 (gaps listed), and every row shows excess vs NIFTY 500 AND vs Nifty200
  Momentum 30. Gate (e) stays: holdout excess vs NIFTY 500 > 0, pre-registered universe.
* ``--unlock-holdout`` is allowed only because this script is listed in
  ``holdout.unlock_scripts``; the unlock is audit-logged (timestamp, git commit) and
  copied to ``docs/battery_results/unlock.json``. After it the holdout is spent.
* ``--dry-run-in-sample`` runs the same code on a pseudo-holdout INSIDE the in-sample
  period (2023-01-01 .. 2024-12-31) with the guard locked, to check the pipeline without
  touching the holdout. Its output goes to journal/battery/holdout_dryrun_<ts>/.

Writes docs/battery_results/: holdout.csv, holdout_benchmarks.csv, master_table.csv,
layer1_table.csv, holdout_equity*.png, unlock.json, run.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time as _time
from dataclasses import replace
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import polars as pl  # noqa: E402

from kite_trader.backtest.data_loader import HistoryStore  # noqa: E402
from kite_trader.config import ConfigError, load_settings, resolve_path  # noqa: E402
from kite_trader.data.instruments import latest_cached_dump  # noqa: E402
from kite_trader.models import Instrument  # noqa: E402
from kite_trader.research.battery import holdout_eval as he  # noqa: E402
from kite_trader.research.battery import layer1 as l1  # noqa: E402
from kite_trader.research.battery import tournament as tn  # noqa: E402
from kite_trader.research.battery.baselines import DailyRandomContext, flag_cumsum  # noqa: E402
from kite_trader.research.battery.config import BatterySettings, load_battery_settings  # noqa: E402
from kite_trader.research.battery.data import (  # noqa: E402
    BatteryData,
    build_data,
    guard_from_args,
    latest_minute_overall,
)
from kite_trader.research.battery.holdout import git_commit  # noqa: E402
from kite_trader.research.battery.portfolio import CostModel  # noqa: E402
from kite_trader.research.battery.universe import (  # noqa: E402
    load_index_csv,
    resolve_dated_universe,
    universe_symbols,
)
from kite_trader.utils.clock import now_ist  # noqa: E402

T0 = _time.monotonic()
SCRIPT = Path(__file__)
DRY_START, DRY_END = date(2023, 1, 1), date(2024, 12, 31)


def _say(msg: str) -> None:
    print(f"[{(_time.monotonic() - T0) / 60:5.1f} min] {msg}", flush=True)


def _progress(msg: str) -> None:
    print(f"  {msg:<100}", end="\r", flush=True)


def _universe_sets(
    cfg: BatterySettings, dump: dict[str, Instrument], dated_key: str
) -> list[tuple[str, list[str], dict[str, str]]]:
    """[(label, symbols, gaps)]: the pre-registered universe, then the dated one."""
    uni = universe_symbols(
        resolve_path(cfg.data.constituents_csv), dump, cfg.data.series, cfg.data.universe.exclude
    )
    out: list[tuple[str, list[str], dict[str, str]]] = [
        (he.PRE_REGISTERED, sorted(uni.kite_symbols), {})
    ]
    dated = next((d for d in cfg.data.dated_constituents if d.key == dated_key), None)
    if dated is None:
        raise KeyError(f"{dated_key!r} not in data.dated_constituents")
    du = resolve_dated_universe(
        load_index_csv(resolve_path(dated.constituents_csv)),
        dump,
        cfg.data.series,
        current=load_index_csv(resolve_path(cfg.data.constituents_csv)),
        exclude=cfg.data.universe.exclude,
    )
    out.append((f"dated {dated.key}", du.symbols, du.gaps))
    return out


def _jobs(
    ctx: tn.DailyContext,
    plan: dict[tuple[str, str, str, str], list[float]],
    cfg: BatterySettings,
    draws: int,
    workers: int,
) -> tuple[list[tn.StrategyJob], dict[str, DailyRandomContext]]:
    tiers_all = {float(t.capital): (float(t.capital), t.max_positions) for t in cfg.capital_tiers}
    seed = cfg.random_baseline.seed
    cum = flag_cumsum(ctx.matrix)
    shared: dict[str, DailyRandomContext] = {}
    jobs: list[tn.StrategyJob] = []
    for (family, timeframe, name, universe), caps in plan.items():
        if timeframe != "daily":
            raise NotImplementedError(
                f"intraday survivor {name}: the intraday holdout path is not implemented "
                "(no intraday row passed (a)-(d))"
            )
        view = tn.universe_view(ctx, universe)
        if universe not in shared:
            shared[universe] = DailyRandomContext(view.matrix, cum, view.first, view.last)
        tiers = tuple(tiers_all[c] for c in caps)
        if family == "quant":
            pool = tn.quant_jobs(view, tiers, draws, seed, universe=universe)
        else:
            cands = tn.daily_candidates(
                view, [] if family == "event" else [name], workers=workers, progress=_say
            )
            pool = tn.classic_and_event_jobs(
                cands, None, tiers, draws, seed, [family], universe=universe
            )
        job = next((j for j in pool if j.name == name), None)
        if job is None:
            raise KeyError(f"survivor {name} ({family}) not found in the strategy list")
        jobs.append(replace(job, random_curves=True))
    return jobs, shared


def run(cfg: BatterySettings, args: argparse.Namespace) -> int:  # noqa: PLR0915
    workers = args.workers if args.workers is not None else cfg.data.workers
    draws = args.draws if args.draws is not None else cfg.random_baseline.n_strategies
    jroot = resolve_path(cfg.output_dir)
    l1_dir = args.layer1 or he.latest_run(jroot, "layer1", "results.csv")
    l2_dir = args.layer2 or he.latest_run(jroot, "layer2", "leaderboard.csv")
    board = he.read_leaderboard(l2_dir / "leaderboard.csv")
    layer1 = pl.read_csv(l1_dir / "results.csv", infer_schema_length=None)
    sel = he.select(board, layer1)
    _say(f"Layer 1 results: {l1_dir.name}: {sel.layer1_passed.height} of {layer1.height} pass")
    _say(
        f"Layer 2 results: {l2_dir.name}: {sel.rows.height} rows selected ({sel.label}), "
        f"{int((~sel.rows['post_hoc']).sum())} pre-registered"
    )
    plan = he.job_plan(sel.rows)
    for (fam, tf, name, u), caps in sorted(plan.items()):
        print(f"  {fam:7s} {tf:8s} {name:34s} {u:9s} {[int(c) for c in caps]}")

    settings = load_settings(args.settings)
    dump = latest_cached_dump(resolve_path(settings.data.cache_dir))
    if not dump:
        raise FileNotFoundError("no cached instrument dump (run the data download first)")
    sets = _universe_sets(cfg, dump, args.constituents)
    latest = latest_minute_overall(HistoryStore(resolve_path(cfg.data.history_dir)), sets[0][1])

    dry = args.dry_run_in_sample
    if dry:
        guard = guard_from_args(argparse.Namespace(), cfg, SCRIPT, intraday_latest=latest)
        start, end = DRY_START, DRY_END
        out = args.out or jroot / f"holdout_dryrun_{now_ist():%Y%m%d_%H%M%S}"
    else:
        # selection is read and printed BEFORE the unlock: a failure above burns nothing
        guard = guard_from_args(
            args, cfg, SCRIPT, intraday_latest=latest, reason="final holdout evaluation"
        )
        if not guard.unlocked:
            raise PermissionError("pass --unlock-holdout (or --dry-run-in-sample)")
        data0 = build_data(cfg, guard)
        start, end = cfg.periods.daily.holdout_start, data0.calendar()[-1]
        out = args.out or resolve_path(Path("docs/battery_results"))
    out.mkdir(parents=True, exist_ok=True)
    unlock = _unlock_record(cfg) if guard.unlocked else None
    if unlock:
        (out / "unlock.json").write_text(json.dumps(unlock, indent=2) + "\n", encoding="utf-8")
        _say(f"HOLDOUT UNLOCKED {unlock['ts']} at commit {unlock['git_commit']}")
    data: BatteryData = build_data(cfg, guard)
    costs = {p: CostModel.build(p, cfg.slippage) for p in ("CNC", "MIS")}
    _say(f"window {start} .. {end} ({'dry run, in-sample' if dry else 'HOLDOUT'})")

    tables: list[pl.DataFrame] = []
    benches: list[pl.DataFrame] = []
    meta: dict[str, object] = {}
    for label, symbols, gaps in sets:
        thin = l1.thin_from_metadata(data, symbols, cfg, workers)
        ctx = tn.load_daily(data, cfg, symbols, thin, workers=workers, end=end, trade_start=start)
        _say(
            f"[{label}] {len(ctx.matrix.symbols)} stocks; trading {ctx.dates[ctx.first]} .. "
            f"{ctx.dates[ctx.last]}; {len(gaps)} gaps"
        )
        jobs, shared_daily = _jobs(ctx, plan, cfg, draws, workers)
        shared = tn.Shared(shared_daily, None, costs)
        results = tn.run_jobs(
            jobs, shared, workers=workers, scratch=jroot / "_tmp", progress=_progress
        )
        print()
        bench = tn.daily_benchmarks(ctx)
        tables.append(he.holdout_table(results, sel, bench, universe_set=label))
        benches.append(he.benchmark_table(bench, label))
        slug = "" if label == he.PRE_REGISTERED else "_dated"
        n500 = bench["NIFTY 500"]
        he.plot_holdout(
            he.survivor_curves(results, sel, n500.dates, pre_registered_only=True),
            n500,
            out / f"holdout_equity{slug}.png",
            f"Holdout {ctx.dates[ctx.first]} .. {ctx.dates[ctx.last]}: Layer 2 survivors, "
            f"{label} universe (pre-registered strategies only)",
        )
        meta[label] = {
            "stocks": len(ctx.matrix.symbols),
            "trade_first": str(ctx.dates[ctx.first]),
            "trade_last": str(ctx.dates[ctx.last]),
            "gaps": gaps,
            "index_glitches": [(k, str(d), v) for k, d, v in tn.index_glitches(ctx)],
        }

    hold = pl.concat(tables, how="diagonal_relaxed")
    hold.write_csv(out / "holdout.csv")
    pl.concat(benches).write_csv(out / "holdout_benchmarks.csv")
    he.master_table(board, hold).write_csv(out / "master_table.csv")
    he.layer1_table(layer1).write_csv(out / "layer1_table.csv")
    run_info = {
        "generated": now_ist().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "mode": "dry-run in-sample" if dry else "holdout",
        "window": [str(start), str(end)],
        "layer1_run": l1_dir.name,
        "layer2_run": l2_dir.name,
        "selection": sel.label,
        "draws": draws,
        "seed": cfg.random_baseline.seed,
        "universe_sets": meta,
        "minutes": round((_time.monotonic() - T0) / 60, 1),
        "unlock": unlock,
    }
    (out / "run.json").write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")
    pre = hold.filter((pl.col("universe_set") == he.PRE_REGISTERED) & ~pl.col("post_hoc"))
    _say(f"wrote {out}")
    print(
        f"gate (e) on the pre-registered universe: {int(pre['gate_e'].sum())} of {pre.height} "
        "pre-registered survivor rows have holdout excess vs NIFTY 500 > 0"
    )
    return 0


def _unlock_record(cfg: BatterySettings) -> dict[str, str] | None:
    log = resolve_path(cfg.holdout.audit_log)
    lines = [ln for ln in log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rec = json.loads(lines[-1]) if lines else None
    return rec if rec and rec.get("event") == "holdout_unlocked" else None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Battery final holdout evaluation")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--unlock-holdout", action="store_true", help="THE final run (audit-logged, once)"
    )
    mode.add_argument(
        "--dry-run-in-sample",
        action="store_true",
        help=f"same code on {DRY_START} .. {DRY_END} (in-sample), holdout stays locked",
    )
    p.add_argument("--layer1", type=Path, help="Layer 1 run directory (default: newest)")
    p.add_argument("--layer2", type=Path, help="Layer 2 run directory (default: newest)")
    p.add_argument("--constituents", default="nifty500_2024-12-31", help="dated universe key")
    p.add_argument("--workers", type=int, help="processes (default data.workers)")
    p.add_argument("--draws", type=int, help="random strategies per row (default from config)")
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
    except (ConfigError, FileNotFoundError, KeyError, PermissionError) as exc:
        print(f"Holdout evaluation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
