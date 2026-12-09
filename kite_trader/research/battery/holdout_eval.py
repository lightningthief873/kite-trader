"""Final holdout evaluation (Prompt 4): survivor selection from the in-sample results files,
holdout tables and the tables / charts of ``docs/BATTERY_RESULTS.md``.

Selection is READ from the results files (Layer 1 ``results.csv`` column ``passes``,
Layer 2 ``leaderboard.csv`` column ``pass_a_to_d``): nothing is re-selected with new
criteria. The holdout itself is simulated by the unchanged tournament code
(``tournament.run_jobs``) on a window that starts at the holdout start.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from kite_trader.research.battery.tournament import (
    FACTOR_INDEX,
    MOMENTUM_INDEX,
    Benchmark,
    StrategyResult,
)

FAMILY_ORDER = {"classic": 0, "event": 1, "quant": 2}
PRE_REGISTERED = "pre-registered"


# --------------------------------------------------------------------------- selection


def latest_run(root: Path, prefix: str, marker: str) -> Path:
    """Newest ``root/<prefix>_<timestamp>`` directory that contains ``marker``."""
    runs = sorted(p for p in root.glob(f"{prefix}_*") if (p / marker).is_file())
    if not runs:
        raise FileNotFoundError(f"no {prefix}_* run with {marker} under {root}")
    return runs[-1]


def read_leaderboard(path: Path) -> pl.DataFrame:
    return pl.read_csv(path, infer_schema_length=None)


@dataclass(frozen=True)
class Selection:
    rows: pl.DataFrame  # leaderboard rows to run on the holdout
    passed: bool  # False: nobody passed (a)-(d); rows = top 5, "shown for information"
    layer1_passed: pl.DataFrame  # Layer 1 tests with passes == True

    @property
    def label(self) -> str:
        return "survivor" if self.passed else "did not pass gates, shown for information"


def select(board: pl.DataFrame, layer1: pl.DataFrame) -> Selection:
    """Survivors = rows with ``pass_a_to_d`` (gates a-d as recorded in-sample). With none,
    the top 5 rows by in-sample excess CAGR, labelled as not having passed."""
    l1 = layer1.filter(pl.col("passes"))
    surv = board.filter(pl.col("pass_a_to_d"))
    if surv.height:
        return Selection(surv, True, l1)
    top = board.filter(pl.col("trades") > 0).sort("excess_cagr", descending=True).head(5)
    return Selection(top, False, l1)


def job_plan(rows: pl.DataFrame) -> dict[tuple[str, str, str, str], list[float]]:
    """(family, timeframe, strategy, universe) -> the capitals to run."""
    plan: dict[tuple[str, str, str, str], list[float]] = {}
    for r in rows.iter_rows(named=True):
        key = (r["family"], r["timeframe"], r["strategy"], r["universe"])
        plan.setdefault(key, []).append(float(r["capital"]))
    return {k: sorted(set(v)) for k, v in plan.items()}


# --------------------------------------------------------------------------- holdout table


def holdout_table(
    results: Sequence[StrategyResult],
    sel: Selection,
    bench: dict[str, Benchmark],
    *,
    universe_set: str,
) -> pl.DataFrame:
    """One row per selected leaderboard row: in-sample figures next to the holdout run.
    Gate (e) = holdout CAGR minus NIFTY 500 holdout CAGR > 0 (pre-registered universe)."""
    by = {(r.strategy_key, t.capital): (r, t) for r in _keyed(results) for t in r.result.tiers}
    n500 = bench.get("NIFTY 500")
    mom = bench.get(MOMENTUM_INDEX)
    out = []
    for row in sel.rows.iter_rows(named=True):
        hit = by.get(((row["strategy"], row["universe"]), float(row["capital"])))
        if hit is None:
            continue
        _, t = hit
        m = t.metrics
        b_cagr = n500.metrics["cagr"] if n500 else math.nan
        excess = m["cagr"] - b_cagr
        factors = [k for k in _factor_indices(row["strategy"], row["family"]) if k in bench]
        f_cagr = float(np.mean([bench[k].metrics["cagr"] for k in factors])) if factors else None
        rmed = float(np.median(t.random.cagrs)) if t.random.cagrs else math.nan
        out.append(
            {
                "universe_set": universe_set,
                "label": sel.label,
                "family": row["family"],
                "strategy": row["strategy"],
                "timeframe": row["timeframe"],
                "universe": row["universe"],
                "post_hoc": bool(row["post_hoc"]),
                "capital": float(row["capital"]),
                "max_positions": int(row["max_positions"]),
                "is_cagr": float(row["cagr"]),
                "is_excess": float(row["excess_cagr"]),
                "is_random_percentile": float(row["random_percentile"]),
                "ho_cagr": m["cagr"],
                "ho_gross_cagr": m["gross_cagr"],
                "ho_n500_cagr": b_cagr,
                "ho_excess": excess,
                "gate_e": bool(m["trades"] > 0 and excess > 0),
                "ho_momentum30_cagr": mom.metrics["cagr"] if mom else math.nan,
                "ho_excess_vs_momentum30": m["cagr"] - mom.metrics["cagr"] if mom else math.nan,
                "factor_index": ", ".join(factors) or None,
                "ho_excess_vs_factor": m["cagr"] - f_cagr if f_cagr is not None else None,
                "ho_sharpe": m["sharpe"],
                "ho_n500_sharpe": n500.metrics["sharpe"] if n500 else math.nan,
                "ho_max_dd": m["max_dd"],
                "ho_trades": int(m["trades"]),
                "ho_cost_pct_per_year": m["cost_pct_per_year"],
                "ho_skipped_liquidity": int(m["skipped_liquidity"]),
                "ho_random_median_cagr": rmed,
                "ho_random_p95_cagr": t.random.p95,
                "ho_random_percentile": t.random.percentile_of(m["cagr"]),
                "ho_beats_random_p95": bool(
                    math.isfinite(t.random.p95) and m["cagr"] > t.random.p95
                ),
                "ho_random_dropped": t.random.dropped,
            }
        )
    return pl.DataFrame(out, infer_schema_length=None)


@dataclass(frozen=True)
class _Keyed:
    strategy_key: tuple[str, str]
    result: StrategyResult


def _keyed(results: Sequence[StrategyResult]) -> list[_Keyed]:
    return [_Keyed((r.name, r.universe), r) for r in results]


def _factor_indices(strategy: str, family: str) -> list[str]:
    if family != "quant":
        return []
    return FACTOR_INDEX.get(
        strategy.split("_filter", maxsplit=1)[0].split("_nobuffer", maxsplit=1)[0], []
    )


def benchmark_table(bench: dict[str, Benchmark], period: str) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "period": period,
                "index": k,
                "cagr": b.metrics["cagr"],
                "vol": b.metrics["vol"],
                "sharpe": b.metrics["sharpe"],
                "max_dd": b.metrics["max_dd"],
            }
            for k, b in bench.items()
        ]
    )


# --------------------------------------------------------------------------- report tables


def fmt(x: Any, nd: int = 1, *, pct: bool = False, sign: bool = False) -> str:
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float) and not math.isfinite(x):
        return "-"
    if isinstance(x, (int, float)):
        s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
        return s + ("%" if pct else "")
    return str(x)


def md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def master_table(board: pl.DataFrame, hold: pl.DataFrame) -> pl.DataFrame:
    """Family x timeframe x universe x tier: best in-sample excess, its random percentile,
    gate passes, best holdout excess (pre-registered universe set)."""
    ho = hold.filter(pl.col("universe_set") == PRE_REGISTERED) if hold.height else hold
    rows = []
    keys = board.select("family", "timeframe", "universe", "capital").unique()
    for k in keys.iter_rows(named=True):
        g = board.filter(
            (pl.col("family") == k["family"])
            & (pl.col("timeframe") == k["timeframe"])
            & (pl.col("universe") == k["universe"])
            & (pl.col("capital") == k["capital"])
        )
        best = g.sort("excess_cagr", descending=True, nulls_last=True).row(0, named=True)
        pre = g.filter(~pl.col("post_hoc"))
        h = (
            ho.filter(
                (pl.col("family") == k["family"])
                & (pl.col("timeframe") == k["timeframe"])
                & (pl.col("universe") == k["universe"])
                & (pl.col("capital") == k["capital"])
            )
            if ho.height
            else ho
        )
        hpre = h.filter(~pl.col("post_hoc")) if h.height else h
        rows.append(
            {
                "family": k["family"],
                "timeframe": k["timeframe"],
                "universe": k["universe"],
                "capital": k["capital"],
                "strategies": g.height,
                "best_strategy": best["strategy"],
                "best_is_excess": best["excess_cagr"],
                "best_random_percentile": best["random_percentile"],
                "median_is_excess": g["excess_cagr"].median(),
                "pass_a_d": int(g["pass_a_to_d"].sum()),
                "pass_a_d_preregistered": int(pre["pass_a_to_d"].sum()),
                "pass_a_e_preregistered": int(hpre["gate_e"].sum()) if hpre.height else 0,
                "best_ho_excess": h["ho_excess"].max() if h.height else None,
                "worst_ho_excess": h["ho_excess"].min() if h.height else None,
            }
        )
    return pl.DataFrame(rows, infer_schema_length=None).sort(
        pl.col("family").replace_strict(FAMILY_ORDER, default=9),
        "timeframe",
        "universe",
        "capital",
    )


def layer1_table(results: pl.DataFrame) -> pl.DataFrame:
    """Rule x timeframe: best horizon by net mean, its FDR p, gate flags."""
    rows = []
    for (rule, tf), g in results.group_by(["rule", "timeframe"], maintain_order=True):
        best = g.sort("mean_net", descending=True).row(0, named=True)
        rows.append(
            {
                "rule": rule,
                "timeframe": tf,
                "best_horizon": best["horizon"],
                "best_mean_net": best["mean_net"],
                "mean_hurdle": best["mean_hurdle"],
                "min_p_bh": g["p_bh"].min(),
                "horizons_gate_a": int(g["gate_a"].sum()),
                "horizons_gate_b": int(g["gate_b"].sum()),
                "horizons_gate_c": int(g["gate_c"].sum()),
                "passes": bool(g["passes"].any()),
            }
        )
    return pl.DataFrame(rows, infer_schema_length=None)


# --------------------------------------------------------------------------- charts


@dataclass(frozen=True)
class Curve:
    label: str
    dates: list[date]
    equity: np.ndarray  # normalised to 1 at the start
    post_hoc: bool = False
    random_median: np.ndarray | None = None


def survivor_curves(
    results: Sequence[StrategyResult],
    sel: Selection,
    dates: list[date],
    *,
    pre_registered_only: bool = False,
) -> dict[tuple[str, float], list[Curve]]:
    """(universe, capital) -> survivor curves (net, normalised) for the chart."""
    want = {
        (r["strategy"], r["universe"], float(r["capital"])) for r in sel.rows.iter_rows(named=True)
    }
    out: dict[tuple[str, float], list[Curve]] = {}
    for r in results:
        for t in r.tiers:
            if (r.name, r.universe, t.capital) not in want or (pre_registered_only and r.post_hoc):
                continue
            rm = t.random_median / t.capital if t.random_median is not None else None
            out.setdefault((r.universe, t.capital), []).append(
                Curve(r.name, dates, t.equity / t.capital, r.post_hoc, rm)
            )
    return out


def plot_holdout(
    curves: dict[tuple[str, float], list[Curve]],
    n500: Benchmark,
    path: Path,
    title: str,
) -> Path | None:
    if not curves:
        return None
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    universes = sorted({u for u, _ in curves})
    caps = sorted({c for _, c in curves})
    fig, axes = plt.subplots(
        len(universes),
        len(caps),
        figsize=(4.6 * len(caps), 3.6 * len(universes)),
        squeeze=False,
        sharex=True,
    )
    bench = n500.equity / n500.equity[0]
    cmap = plt.get_cmap("tab10")
    names = sorted({cv.label for cs in curves.values() for cv in cs})
    colour = {n: cmap(i % 10) for i, n in enumerate(names)}
    for i, u in enumerate(universes):
        for j, c in enumerate(caps):
            ax = axes[i][j]
            ax.plot(n500.dates, bench, color="black", lw=2.0, label="NIFTY 500 (buy and hold)")
            for cv in sorted(curves.get((u, c), []), key=lambda x: x.label):
                col = colour[cv.label]
                ax.plot(
                    cv.dates,
                    cv.equity,
                    color=col,
                    lw=1.4,
                    ls=":" if cv.post_hoc else "-",
                    label=cv.label + (" (post-hoc)" if cv.post_hoc else ""),
                )
                if cv.random_median is not None:
                    ax.plot(cv.dates, cv.random_median, color=col, lw=0.9, ls="--", alpha=0.55)
            ax.set_title(f"{u}, Rs {c:,.0f}", fontsize=9)
            ax.axhline(1.0, color="grey", lw=0.5)
            ax.tick_params(labelsize=7)
            if curves.get((u, c)):
                ax.legend(fontsize=6, loc="upper left")
    fig.suptitle(
        title + "\n(net of all costs, start = 1; dashed = median of that strategy's 200 "
        "random strategies)",
        fontsize=10,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
