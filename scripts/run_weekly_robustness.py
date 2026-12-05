"""Robustness study of the weekly strategies on the cached daily history (offline).

    .venv\\Scripts\\python scripts\\run_weekly_robustness.py
    .venv\\Scripts\\python scripts\\run_weekly_robustness.py --strategy weekly_reversal
    .venv\\Scripts\\python scripts\\run_weekly_robustness.py --workers 4 --no-minute

Per strategy, each run ALONE (its own slots and weekly gate), parameters from weekly.yaml:

1. Base run over the full history (full report in <out>/<strategy>/).
2. Parameter neighbourhood grid: top_n {1,2,3} x stop ATR multiple +/-0.5 x lookbacks
   +/-30% (scaled together) x target multiple {1.0, 1.5, 2.0, 3.0} = 108 points.
3. Walk-forward on the grid: 4-year in-sample -> 1-year out-of-sample, step 1 year,
   choosing the point with the best in-sample average weekly net.
4. Cost stress: slippage 0.2% and 0.3%. Weekly target lock OFF. Risk-based sizing.

Runs in parallel processes (each loads the panel once). Download first with
run_weekly_backtest.py (no --offline). Results: journal/weekly_robustness/<timestamp>/.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kite_trader.backtest.data_loader import HistoryStore  # noqa: E402
from kite_trader.config import resolve_path  # noqa: E402
from kite_trader.data.universe import load_constituents  # noqa: E402
from kite_trader.utils.clock import now_ist  # noqa: E402
from kite_trader.weekly.backtest import BacktestResult, WeeklyBacktester, excluded_weeks  # noqa: E402
from kite_trader.weekly.config import WeeklySettings, load_weekly_settings  # noqa: E402
from kite_trader.weekly.data import (  # noqa: E402
    DailyPanel,
    DailyStore,
    GapFlag,
    MinuteSource,
    load_panel,
    overnight_gap_flags,
)
from kite_trader.weekly.report import COMBINED, summarize, write_report  # noqa: E402
from kite_trader.weekly.robustness import (  # noqa: E402
    GridPoint,
    WeekRow,
    base_point,
    grid_points,
    grid_summary,
    in_sample_avg,
    stats,
    walk_forward,
    week_rows,
)
from kite_trader.weekly.strategies import REGISTRY, build_strategy  # noqa: E402

MAX_CACHED_FEATURES = 2500  # per worker (~85 MB of float arrays), then the cache resets

# --------------------------------------------------------------------------- workers


@dataclass
class _Ctx:
    cfg: WeeklySettings
    panel: DailyPanel
    flags: list[GapFlag]
    excluded: set[Any]
    minute: MinuteSource | None


_CTX: _Ctx | None = None


def _load(weekly_config: str | None, use_minute: bool) -> _Ctx:
    cfg = load_weekly_settings(weekly_config)
    symbols = load_constituents(resolve_path(cfg.data.constituents_csv))
    panel = load_panel(DailyStore(resolve_path(cfg.data.daily_dir)), symbols, cfg.benchmark.symbol)
    flags = overnight_gap_flags(panel, float(cfg.data.max_overnight_gap_pct))
    minute = (
        MinuteSource(HistoryStore(resolve_path(cfg.data.minute_history_dir)))
        if use_minute
        else None
    )
    return _Ctx(cfg, panel, flags, excluded_weeks(flags), minute)


def _init(weekly_config: str | None, use_minute: bool) -> None:
    global _CTX  # noqa: PLW0603 - one context per worker process
    _CTX = _load(weekly_config, use_minute)


@dataclass(frozen=True)
class Task:
    key: str  # "base" | "grid:<label>" | "slip0.2" | ...
    strategy: str
    overrides: tuple[tuple[str, Any], ...] = ()
    backtest: tuple[tuple[str, Any], ...] = ()  # WeeklyBacktestSettings updates
    keep_result: bool = False


def _run(task: Task) -> tuple[Task, list[WeekRow], BacktestResult | None]:
    ctx = _CTX
    assert ctx is not None, "worker not initialised"
    if ctx.panel.feature_count > MAX_CACHED_FEATURES:
        ctx.panel.clear_features()
    cfg = ctx.cfg
    if task.backtest:
        cfg = cfg.model_copy(
            update={"backtest": cfg.backtest.model_copy(update=dict(task.backtest))}
        )
    strat = build_strategy(task.strategy, cfg.strategies.get(task.strategy), dict(task.overrides))
    bt = WeeklyBacktester(ctx.panel, [strat], cfg, minute=ctx.minute, excluded=ctx.excluded)
    result = bt.run()
    result.excluded = ctx.flags
    return task, week_rows(result), result if task.keep_result else None


# --------------------------------------------------------------------------- output


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    cols: list[str] = []
    for r in rows:
        cols.extend(k for k in r if k not in cols)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _table(rows: Sequence[Mapping[str, Any]], cols: Sequence[str]) -> str:
    wid = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) + 2 for c in cols}
    lines = ["".join(c.rjust(wid[c]) for c in cols)]
    lines += ["".join(str(r.get(c, "")).rjust(wid[c]) for c in cols) for r in rows]
    return "\n".join(lines)


@dataclass
class StrategyOutcome:
    name: str
    base: list[WeekRow] = field(default_factory=list)
    base_result: BacktestResult | None = None
    grid: dict[GridPoint, list[WeekRow]] = field(default_factory=dict)
    variants: dict[str, list[WeekRow]] = field(default_factory=dict)


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915 - linear CLI
    p = argparse.ArgumentParser(description="Weekly strategy robustness study (offline)")
    p.add_argument("--strategy", default=",".join(REGISTRY), help="comma list")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--is-years", type=int, default=4)
    p.add_argument("--oos-years", type=int, default=1)
    p.add_argument("--no-minute", action="store_true", help="ignore the 1-minute cache")
    p.add_argument("--weekly-config", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)

    names = [s.strip() for s in args.strategy.split(",") if s.strip()]
    for n in names:
        if n not in REGISTRY:
            print(f"unknown strategy {n}; known: {', '.join(REGISTRY)}", file=sys.stderr)
            return 1
    wc = str(args.weekly_config) if args.weekly_config else None
    t0 = time.monotonic()
    print("Loading daily panel ...")
    ctx = _load(wc, not args.no_minute)
    cfg = ctx.cfg
    tgt, cap = cfg.weekly_net_target, cfg.capital

    tasks: list[Task] = []
    outcomes = {n: StrategyOutcome(n) for n in names}
    points: dict[tuple[str, str], GridPoint] = {}
    for n in names:
        base = build_strategy(n, cfg.strategies.get(n))
        tasks.append(Task("base", n, keep_result=True))
        for gp in grid_points(base):
            points[(n, gp.label)] = gp
            tasks.append(Task(f"grid:{gp.label}", n, gp.overrides))
        tasks.append(Task("slippage 0.2%", n, backtest=(("slippage_pct", Decimal("0.2")),)))
        tasks.append(Task("slippage 0.3%", n, backtest=(("slippage_pct", Decimal("0.3")),)))
        tasks.append(Task("target lock OFF", n, backtest=(("target_lock", False),)))
        tasks.append(Task("risk sizing", n, backtest=(("sizing", "risk"),)))
    print(
        f"{len(tasks)} backtests on {args.workers} workers "
        f"({len(ctx.panel.stocks)} symbols, {len(ctx.panel.index.dates)} days) ..."
    )

    done = 0
    with ProcessPoolExecutor(
        args.workers, initializer=_init, initargs=(wc, not args.no_minute)
    ) as ex:
        futures = [ex.submit(_run, t) for t in tasks]
        for fut in as_completed(futures):
            task, rows, result = fut.result()
            o = outcomes[task.strategy]
            if task.key == "base":
                o.base, o.base_result = rows, result
            elif task.key.startswith("grid:"):
                o.grid[points[(task.strategy, task.key[5:])]] = rows
            else:
                o.variants[task.key] = rows
            done += 1
            print(f"  {done}/{len(tasks)} done ({time.monotonic() - t0:.0f}s)", end="\r")
    print()

    out = args.out or resolve_path("journal/weekly_robustness") / f"{now_ist():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    report: list[str] = []
    summary_rows: list[dict[str, Any]] = []
    stress_rows: list[dict[str, Any]] = []
    oos_years: set[int] = set()
    any_bench: list[WeekRow] = []

    for n in names:
        o = outcomes[n]
        assert o.base_result is not None
        any_bench = o.base
        write_report(o.base_result, cfg, out / n, header=f"{n} (weekly.yaml parameters)")
        full = summarize(o.base_result, cfg)[0]  # the strategy's own row ("combined")
        assert full["scope"] == COMBINED

        # grid
        bp = base_point(build_strategy(n, cfg.strategies.get(n)))
        grid_rows = []
        for gp, rows in sorted(o.grid.items(), key=lambda kv: kv[0].label):
            s = stats(rows, target=tgt, capital=cap)
            grid_rows.append(
                {
                    "point": gp.label,
                    "top_n": gp.top_n,
                    "stop_atr": gp.stop_atr,
                    "lookback_scale": gp.lookback_scale,
                    "target": gp.target,
                    "avg_weekly_net": s["avg_weekly_net"],
                    "pct_weeks_ge_target": s["pct_weeks_ge_target"],
                    "pct_losing_weeks": s["pct_losing_weeks"],
                    "worst_week": s["worst_week"],
                    "max_drawdown": s["max_drawdown"],
                    "trades": s["trades"],
                    "params": json.dumps(gp.params()),
                }
            )
        _write_csv(out / f"grid_{n}.csv", grid_rows)
        gsum = grid_summary(o.grid, target=tgt)

        # walk-forward over the grid
        order = [gp.label for gp in sorted(o.grid, key=lambda g: g.label)]
        by_label = {gp.label: rows for gp, rows in o.grid.items()}
        folds, oos = walk_forward(
            by_label, is_years=args.is_years, oos_years=args.oos_years, order=order
        )
        oos_years |= {f.oos_year for f in folds}
        _write_csv(
            out / f"walkforward_{n}.csv",
            [
                {
                    "oos_year": f.oos_year,
                    "chosen": f.chosen,
                    "is_avg_weekly_net": round(f.is_avg, 2),
                    "oos_avg_weekly_net": round(f.oos_avg, 2),
                    "oos_weeks": f.oos_weeks,
                }
                for f in folds
            ],
        )
        oos_s = stats(oos, target=tgt, capital=cap)
        fixed_oos = stats(
            [r for r in o.base if r.year in {f.oos_year for f in folds}], target=tgt, capital=cap
        )

        summary_rows.append(
            {
                "scope": n,
                "avg_weekly_net": full.get("avg_weekly_net"),
                "pct_weeks_ge_100": full.get("pct_weeks_ge_target"),
                "pct_losing_weeks": full.get("pct_losing_weeks"),
                "worst_week": full.get("worst_week"),
                "max_drawdown": full.get("max_drawdown"),
                "charges_per_year": full.get("charges_per_year"),
                "trades": full.get("trades"),
                "wf_in_sample_avg": round(in_sample_avg(folds), 2),
                "wf_oos_avg": oos_s.get("avg_weekly_net"),
                "wf_oos_pct_ge_100": oos_s.get("pct_weeks_ge_target"),
                "wf_oos_pct_losing": oos_s.get("pct_losing_weeks"),
                "fixed_params_oos_avg": fixed_oos.get("avg_weekly_net"),
                "required_gross_pct": full.get("required_gross_pct", ""),
                "avg_gross_ret_pct": full.get("avg_gross_ret_pct", ""),
                "below_required": full.get("below_required", ""),
            }
        )
        base_s = stats(o.base, target=tgt, capital=cap)
        for label, rows in [("base (slippage 0.1%)", o.base), *sorted(o.variants.items())]:
            s = stats(rows, target=tgt, capital=cap) if rows is not o.base else base_s
            stress_rows.append(
                {
                    "strategy": n,
                    "variant": label,
                    "avg_weekly_net": s.get("avg_weekly_net"),
                    "pct_weeks_ge_100": s.get("pct_weeks_ge_target"),
                    "pct_losing_weeks": s.get("pct_losing_weeks"),
                    "worst_week": s.get("worst_week"),
                    "max_drawdown": s.get("max_drawdown"),
                    "trades": s.get("trades"),
                }
            )

        report += [
            f"\n=== {n}: parameter neighbourhood ({gsum['points']} points, full history) ===",
            *(f"  {k}: {v}" for k, v in gsum.items()),
            f"  weekly.yaml point: {bp.label}",
            "  top 5: "
            + "; ".join(
                f"{r['point']} {r['avg_weekly_net']}"
                for r in sorted(grid_rows, key=lambda r: r["avg_weekly_net"], reverse=True)[:5]
            ),
            f"\n  walk-forward ({args.is_years}y IS -> {args.oos_years}y OOS):",
            _table(
                [
                    {
                        "oos_year": f.oos_year,
                        "chosen": f.chosen,
                        "IS_avg": round(f.is_avg, 2),
                        "OOS_avg": round(f.oos_avg, 2),
                    }
                    for f in folds
                ],
                ["oos_year", "chosen", "IS_avg", "OOS_avg"],
            ),
        ]

    # benchmark rows (same weeks; OOS = the walk-forward years)
    for fld, label in (
        ("bench_gross", "NIFTY50 Mon-Fri gross"),
        ("bench_net", "NIFTY50 Mon-Fri net of charges"),
    ):
        full_b = stats(any_bench, target=tgt, capital=cap, field=fld)
        oos_b = stats(
            [r for r in any_bench if r.year in oos_years], target=tgt, capital=cap, field=fld
        )
        summary_rows.append(
            {
                "scope": label,
                "avg_weekly_net": full_b.get("avg_weekly_net"),
                "pct_weeks_ge_100": full_b.get("pct_weeks_ge_target"),
                "pct_losing_weeks": full_b.get("pct_losing_weeks"),
                "worst_week": full_b.get("worst_week"),
                "max_drawdown": full_b.get("max_drawdown"),
                "charges_per_year": "" if fld == "bench_gross" else "(1 round trip/wk)",
                "wf_oos_avg": oos_b.get("avg_weekly_net"),
                "wf_oos_pct_ge_100": oos_b.get("pct_weeks_ge_target"),
                "wf_oos_pct_losing": oos_b.get("pct_losing_weeks"),
                "fixed_params_oos_avg": oos_b.get("avg_weekly_net"),
            }
        )

    _write_csv(out / "summary.csv", summary_rows)
    _write_csv(out / "stress.csv", stress_rows)
    weeks = len(any_bench)
    span = f"{any_bench[0].monday} .. {any_bench[-1].monday}" if any_bench else "-"
    oos_span = f"{min(oos_years)}-{max(oos_years)}" if oos_years else "-"
    cols = [
        "scope",
        "avg_weekly_net",
        "pct_weeks_ge_100",
        "pct_losing_weeks",
        "worst_week",
        "max_drawdown",
        "charges_per_year",
        "trades",
        "wf_in_sample_avg",
        "wf_oos_avg",
        "wf_oos_pct_ge_100",
        "fixed_params_oos_avg",
    ]
    verdict = [
        f"{r['scope']}: walk-forward OOS avg weekly net Rs {r['wf_oos_avg']} "
        f"({'>=' if (r['wf_oos_avg'] or 0) >= tgt else 'BELOW'} Rs {tgt})"
        for r in summary_rows
        if r["scope"] in names
    ]
    hurdle = [
        f"{r['scope']}: avg gross/trade {r['avg_gross_ret_pct']}% vs required "
        f"{r['required_gross_pct']}% -> "
        f"{'FLAG: below required' if r['below_required'] == 'YES' else 'ok'}"
        for r in summary_rows
        if r["scope"] in names
    ]
    head = [
        f"Weekly robustness: {weeks} weeks ({span}), {len(ctx.panel.stocks)} symbols, "
        f"walk-forward OOS years {oos_span}",
        "Each strategy runs alone: capital Rs 10,000/week, max "
        f"{cfg.max_positions} positions, slippage {cfg.backtest.slippage_pct}%, weekly target "
        f"Rs {tgt} (lock on), max loss Rs {cfg.weekly_max_loss}.",
        "SURVIVORSHIP BIAS: today's NIFTY 200 over all history -> results are optimistic.",
        "",
        _table(summary_rows, cols),
        "",
        "Verdict (out-of-sample):",
        *(f"  {v}" for v in verdict),
        "",
        "Cost hurdle (gross per trade needed to net its share of Rs 100/week):",
        *(f"  {h}" for h in hurdle),
        "",
        "Stress / variants:",
        _table(
            stress_rows,
            [
                "strategy",
                "variant",
                "avg_weekly_net",
                "pct_weeks_ge_100",
                "pct_losing_weeks",
                "worst_week",
                "max_drawdown",
                "trades",
            ],
        ),
        *report,
    ]
    text = "\n".join(head)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\nFiles in {out} ({time.monotonic() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
