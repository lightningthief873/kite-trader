"""Layer 2 tournament outputs: leaderboard.csv, equity curves, the cost wall, report.md."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from kite_trader.research.battery.baselines import WalkForward
from kite_trader.research.battery.tournament import Benchmark, StrategyResult

# Categorical slots 1-2 (validated reference palette), recessive grays for benchmarks.
NET, GROSS = "#257de0", "#f47230"
BENCH, BENCH2 = "#8c8c8c", "#b5b5b5"
INK, INK2, GRID = "#1f1f1f", "#666666", "#e6e6e6"


@dataclass
class ReportInfo:
    generated: str
    git_commit: str
    families: list[str]
    tiers: list[tuple[float, int]]
    draws: int
    seed: int
    daily_period: str
    intraday_period: str
    universe: int
    min_excess: float
    random_pct: float
    notes: list[str] = field(default_factory=list)
    seconds: float = 0.0
    universe_label: str = "current NIFTY 500 stocks"
    gaps: dict[str, str] = field(default_factory=dict)  # dated universe: symbol -> reason
    renamed: dict[str, str] = field(default_factory=dict)  # old symbol -> today's symbol


def _style(ax: Any) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=7, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _plt() -> Any:
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    return plt


def _label(row: dict[str, Any]) -> str:
    cap = row["capital"]
    tier = f"Rs {cap / 1e5:g}L" if cap >= 1e5 else f"Rs {cap / 1e3:g}k"
    tf = "" if row["timeframe"] == "daily" else " (5-min MIS)"
    return f"{row['strategy']}{tf}\n{tier}, {row['max_positions']} slots"


def equity_chart(  # noqa: PLR0917
    board: pl.DataFrame,
    results: Sequence[StrategyResult],
    benches: dict[str, Benchmark],
    timeframe: str,
    path: Path,
    top: int,
) -> bool:
    """Small multiples: each of the ``top`` strategy x tier rows by CAGR (blue) against
    the benchmarks (grays), growth of Rs 1 on a log scale."""
    sub = board.filter(
        (pl.col("timeframe") == timeframe)
        & (pl.col("trades") > 0)
        & (pl.col("universe") == "nifty500")
    )
    sub = sub.sort("cagr", descending=True, nulls_last=True).head(top)
    if sub.is_empty() or not benches:
        return False
    plt = _plt()
    curves = {
        (r.name, t.capital): t
        for r in results
        if r.timeframe == timeframe and r.universe == "nifty500"
        for t in r.tiers
    }
    n = sub.height
    cols = min(5, n)
    rows_ = math.ceil(n / cols)
    fig, axes = plt.subplots(
        rows_, cols, figsize=(2.9 * cols, 2.4 * rows_ + 0.6), dpi=130, sharey=True, squeeze=False
    )
    bench_list = list(benches.values())[:2]
    for k, row in enumerate(sub.iter_rows(named=True)):
        ax = axes[k // cols][k % cols]
        _style(ax)
        t = curves[(row["strategy"], row["capital"])]
        dates = bench_list[0].dates
        for b, col, ls in zip(bench_list, (BENCH, BENCH2), ("-", "--"), strict=False):
            ax.plot(b.dates, b.equity / b.equity[0], color=col, lw=1.2, ls=ls, label=b.name)
        ax.plot(dates, t.equity / t.equity[0], color=NET, lw=2, label="strategy (net)")
        ax.set_yscale("log")
        ax.set_title(_label(row), fontsize=7.5, color=INK, loc="left")
        ax.text(
            0.02,
            0.04,
            f"CAGR {row['cagr']:+.1f}%  excess {row['excess_cagr']:+.1f}%",
            transform=ax.transAxes,
            fontsize=6.5,
            color=INK2,
        )
        ax.tick_params(axis="x", rotation=0)
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
    for k in range(n, rows_ * cols):
        axes[k // cols][k % cols].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8, labelcolor=INK
    )
    head = "daily, 2011-2024" if timeframe == "daily" else "intraday in-sample"
    fig.suptitle(
        f"Top {n} by net CAGR ({head}): growth of Rs 1, log scale",
        fontsize=10,
        color=INK,
        y=1.0,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return True


def cost_wall(board: pl.DataFrame, path: Path) -> bool:
    """Median gross vs net CAGR by capital tier, one panel per family x timeframe (full
    universe)."""
    sub = board.filter((pl.col("trades") > 0) & (pl.col("universe") == "nifty500"))
    if sub.is_empty():
        return False
    sub = sub.with_columns(
        pl.when(pl.col("timeframe") == "intraday")
        .then(pl.col("family") + " (intraday MIS)")
        .otherwise(pl.col("family") + " (daily CNC)")
        .alias("panel")
    )
    panels = sorted(set(sub["panel"].to_list()))
    agg = sub.group_by("panel", "capital").agg(
        pl.col("gross_cagr").median().alias("gross"),
        pl.col("cagr").median().alias("net"),
        pl.len().alias("n"),
    )
    plt = _plt()
    fig, axes = plt.subplots(
        1, len(panels), figsize=(3.3 * len(panels), 3.2), dpi=130, squeeze=False
    )
    for ax, p in zip(axes[0], panels, strict=True):
        _style(ax)
        a = agg.filter(pl.col("panel") == p).sort("capital")
        x = np.arange(a.height)
        w = 0.36
        g, nt = a["gross"].to_numpy(), a["net"].to_numpy()
        ax.bar(x - w / 2 - 0.01, g, w, color=GROSS, label="before costs")
        ax.bar(x + w / 2 + 0.01, nt, w, color=NET, label="after costs")
        for xi, gv, nv in zip(x, g, nt, strict=True):
            for off, v in ((-w / 2, gv), (w / 2, nv)):
                ax.text(
                    xi + off,
                    v + (0.3 if v >= 0 else -0.3),
                    f"{v:.1f}",
                    ha="center",
                    va="bottom" if v >= 0 else "top",
                    fontsize=6.5,
                    color=INK,
                )
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(x, [f"{c / 1e5:g}L" if c >= 1e5 else f"{c / 1e3:g}k" for c in a["capital"]])
        ax.set_title(
            f"{p}\nmedian of {int(a['n'].to_numpy().max())} strategies",
            fontsize=8,
            color=INK,
            loc="left",
        )
    axes[0][0].set_ylabel("CAGR % per year", fontsize=8, color=INK2)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper right", ncol=2, frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle(
        "The cost wall: CAGR before vs after charges and slippage, by capital (Rs)",
        fontsize=10,
        color=INK,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return True


# --------------------------------------------------------------------------- report.md


def _f(v: Any, nd: int = 1, pct: bool = False) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:+.{nd}f}" if pct else f"{v:.{nd}f}"
    return str(v)


def _yn(v: Any) -> str:
    return "**PASS**" if v is True else ("-" if v is None else "no")


def _table(df: pl.DataFrame) -> list[str]:
    cols = [
        ("strategy", "strategy"),
        ("universe", "universe"),
        ("timeframe", "tf"),
        ("capital", "capital"),
        ("cagr", "CAGR %"),
        ("gross_cagr", "gross %"),
        ("excess_cagr", "excess %"),
        ("sharpe", "Sharpe"),
        ("max_dd", "max DD %"),
        ("trades_per_year", "trades/yr"),
        ("avg_hold", "avg hold"),
        ("win_rate", "win %"),
        ("profit_factor", "PF"),
        ("cost_pct_per_year", "cost %/yr"),
        ("skipped_liquidity", "skip liq"),
        ("skipped_unaffordable", "skip px"),
        ("random_percentile", "rand pct"),
        ("gate_a", "a"),
        ("gate_b", "b"),
        ("gate_c", "c"),
        ("gate_d", "d"),
    ]
    out = ["| " + " | ".join(h for _, h in cols) + " |", "|" + "---|" * len(cols)]
    for r in df.iter_rows(named=True):
        cells = []
        for k, _ in cols:
            v = r[k]
            if k.startswith("gate_"):
                cells.append(_yn(v))
            elif k == "strategy":
                cells.append(f"{v}{' (post-hoc)' if r['post_hoc'] else ''}")
            elif k == "capital":
                cells.append(f"{v:,.0f}/{r['max_positions']}")
            elif k == "avg_hold":
                cells.append(f"{_f(v, 1)} {'d' if r['hold_unit'] == 'days' else 'min'}")
            elif k in ("cagr", "gross_cagr", "excess_cagr"):
                cells.append(_f(v, 1, pct=True))
            elif k in ("sharpe", "profit_factor"):
                cells.append(_f(v, 2))
            else:
                cells.append(_f(v, 1) if isinstance(v, float) else str(v))
        out.append("| " + " | ".join(cells) + " |")
    return out


def render(  # noqa: PLR0912, PLR0915, PLR0917
    board: pl.DataFrame,
    daily_bench: dict[str, Benchmark],
    intra_bench: Benchmark | None,
    wf: dict[tuple[str, float, str], WalkForward],
    info: ReportInfo,
    charts: dict[str, str],
) -> str:
    lines: list[str] = []
    a = lines.append
    a("# Battery Layer 2: strategy tournament (IN-SAMPLE ONLY)")
    a("")
    a(
        f"Generated {info.generated}, git {info.git_commit}, {info.seconds / 60:.0f} min. "
        f"Universe: {info.universe} {info.universe_label}. "
        f"Families: {', '.join(info.families)}. "
        f"Random strategies: {info.draws} per strategy x tier (seed {info.seed})."
    )
    a("")
    a(f"- Daily: {info.daily_period}")
    a(f"- Intraday: {info.intraday_period}")
    a(
        "- Holdout: locked. Gate (e) (holdout excess > 0) is NOT evaluated here; it belongs "
        "to the final holdout evaluation (Prompt 4). No strategy below can be called a pass."
    )
    a("")
    traded = board.filter(pl.col("trades") > 0)
    passed = traded.filter(pl.col("pass_a_to_d"))
    a("## Verdict")
    a("")
    a(
        f"{passed.height} of {board.height} strategy x tier rows pass gates (a)-(d) "
        f"({traded.height} rows have trades)."
    )
    for g, label in (
        ("gate_a", f"(a) excess CAGR >= {info.min_excess:g}%/yr"),
        ("gate_b", "(b) Sharpe above the benchmark's"),
        ("gate_c", f"(c) CAGR above the random {info.random_pct:g}th percentile"),
        ("gate_d", "(d) out-of-sample excess > 0"),
    ):
        a(f"- {label}: {int(traded[g].sum())} rows")
    if passed.height:
        a("")
        a("Rows passing (a)-(d), still pending the holdout (e):")
        a("")
        lines.extend(_table(passed))
    a("")
    a("## Benchmarks (price-only, buy at the first open, no costs)")
    a("")
    a("| benchmark | period | CAGR % | vol % | Sharpe | max DD % |")
    a("|---|---|---|---|---|---|")
    for b in [*daily_bench.values(), *([intra_bench] if intra_bench else [])]:
        m = b.metrics
        a(
            f"| {b.name} | {b.dates[0]} .. {b.dates[-1]} | {_f(m['cagr'], 2, True)} | "
            f"{_f(m['vol'])} | {_f(m['sharpe'], 2)} | {_f(m['max_dd'])} |"
        )
    a("")
    for key in ("equity_daily", "equity_intraday", "cost_wall"):
        if key in charts:
            a(f"![{key}]({charts[key]})")
            a("")
    a("## Capital tiers: what changes with size")
    a("")
    lines.extend(_tier_section(board))
    a("")
    if wf:
        a("## Walk-forward (quant free choices: keep-buffer x market filter)")
        a("")
        a(
            "Rolling 5-year in-sample / 1-year out-of-sample, 2011-2024; the variant with the "
            "best in-sample excess CAGR vs NIFTY 500 is used in the next year."
        )
        a("")
        a("| factor | universe | capital | OOS CAGR % | NIFTY 500 OOS % | OOS excess % | picks |")
        a("|---|---|---|---|---|---|---|")
        for (factor, cap, uni), w in sorted(
            wf.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1])
        ):
            picks = ", ".join(f"{y}:{v.replace(factor, '') or 'base'}" for y, v in w.picks.items())
            a(
                f"| {factor} | {uni} | {cap:,.0f} | {_f(w.oos_cagr, 2, True)} | "
                f"{_f(w.benchmark_oos_cagr, 2, True)} | {_f(w.oos_excess, 2, True)} | {picks} |"
            )
        a("")
    a("## Full leaderboard")
    a("")
    a(
        "Sorted by gates passed, then excess CAGR. Excess is vs NIFTY 500 for daily rows and "
        "vs NIFTY 50 for intraday rows. 'skip liq' = entries skipped because the order "
        "exceeded 2% of the median daily traded value; 'skip px' = slot too small for one "
        "share. 'rand pct' = percentile of the strategy's CAGR among its random strategies. "
        "All columns, plus factor-index comparisons, are in leaderboard.csv."
    )
    a("")
    for tf, uni in (("daily", "nifty500"), ("daily", "top200"), ("intraday", "nifty500")):
        sub = board.filter((pl.col("timeframe") == tf) & (pl.col("universe") == uni))
        if sub.height:
            a(f"### {tf.capitalize()}, universe {uni}")
            a("")
            lines.extend(_table(sub))
            a("")
    if info.gaps or info.renamed:
        a("## Universe gaps and renames")
        a("")
        a(
            f"{len(info.gaps)} constituents of this dated list have no Kite data (delisted, "
            f"merged or renamed without an ISIN match) and are left out; "
            f"{len(info.renamed)} were matched to today's symbol by ISIN."
        )
        a("")
        for sym, why in sorted(info.gaps.items()):
            a(f"- gap: {sym}: {why}")
        for old, new in sorted(info.renamed.items()):
            a(f"- renamed: {old} -> {new} (same ISIN)")
        a("")
    a("## Method and caveats")
    a("")
    for n in info.notes:
        a(f"- {n}")
    a("")
    return "\n".join(lines)


def _tier_section(board: pl.DataFrame) -> list[str]:
    sub = board.filter(pl.col("trades") > 0)
    if sub.is_empty():
        return ["No trades."]
    g = (
        sub.group_by("universe", "timeframe", "family", "capital")
        .agg(
            pl.col("gross_cagr").median().alias("gross"),
            pl.col("cagr").median().alias("net"),
            pl.col("cost_pct_per_year").median().alias("cost"),
            pl.col("skipped_liquidity").sum().alias("skip_liq"),
            pl.col("skipped_unaffordable").sum().alias("skip_px"),
        )
        .sort("universe", "timeframe", "family", "capital")
    )
    out = [
        "| universe | timeframe | family | capital | median gross CAGR % | median net CAGR % | "
        "cost drag (gross - net) | median cost %/yr | skipped: liquidity | skipped: price |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in g.iter_rows(named=True):
        drag = (r["gross"] or 0) - (r["net"] or 0)
        out.append(
            f"| {r['universe']} | {r['timeframe']} | {r['family']} | {r['capital']:,.0f} | "
            f"{_f(r['gross'], 1, True)} | {_f(r['net'], 1, True)} | {drag:.1f} | "
            f"{_f(r['cost'])} | {r['skip_liq']} | {r['skip_px']} |"
        )
    out += [
        "",
        "How to read this, in plain language:",
        "",
        "- **Fixed costs hurt small accounts.** CNC delivery pays a flat Rs 15.34 DP charge "
        "every time a stock is sold, whatever the size. On a Rs 3,333 position (Rs 10,000 "
        "split into 3 slots) that is about 0.46% per round trip on top of 0.2% STT, so a "
        "strategy trading every week or two loses several percent a year to it. MIS "
        "brokerage is 0.03% capped at Rs 20 per order, so it is proportional for small "
        "orders and stops growing above about Rs 66,667 per order. At Rs 10,000, small "
        "slots also cannot buy expensive shares at all ('skipped: price').",
        "- **Market impact hurts large accounts.** Slippage grows with the square root of "
        "the order's share of the stock's daily traded value, and orders above 2% of it "
        "are not allowed ('skipped: liquidity'). At Rs 25 lakh a slot is about Rs 83,000. "
        "That is still small for large caps but meaningful for the thinner end of the "
        "NIFTY 500, so impact and skipped orders rise with capital.",
        "- In between, the Rs 1-5 lakh tiers usually carry the lowest cost drag: the DP "
        "charge is diluted and impact is still small. Strategy returns are compounded, so "
        "a tier's slot size also grows with its equity over the years.",
    ]
    return out


def write_outputs(  # noqa: PLR0917
    out: Path,
    board: pl.DataFrame,
    results: Sequence[StrategyResult],
    daily_bench: dict[str, Benchmark],
    intra_bench: Benchmark | None,
    wf: dict[tuple[str, float, str], WalkForward],
    info: ReportInfo,
    *,
    top: int = 10,
) -> dict[str, Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = {"leaderboard": out / "leaderboard.csv", "report": out / "report.md"}
    board.write_csv(paths["leaderboard"])
    charts: dict[str, str] = {}
    db: dict[str, Benchmark] = {
        k: daily_bench[k] for k in ("NIFTY 500", "NIFTY 50") if k in daily_bench
    }
    if equity_chart(board, results, db, "daily", out / "equity_daily.png", top):
        charts["equity_daily"] = "equity_daily.png"
    if intra_bench and equity_chart(
        board,
        results,
        {"NIFTY 50": intra_bench},
        "intraday",
        out / "equity_intraday.png",
        min(top, 5),
    ):
        charts["equity_intraday"] = "equity_intraday.png"
    if cost_wall(board, out / "cost_wall.png"):
        charts["cost_wall"] = "cost_wall.png"
    for k, v in charts.items():
        paths[k] = out / v
    _write_curves(out / "equity_curves.parquet", board, results, daily_bench, top)
    paths["report"].write_text(
        render(board, daily_bench, intra_bench, wf, info, charts), encoding="utf-8"
    )
    return paths


def _write_curves(
    path: Path,
    board: pl.DataFrame,
    results: Sequence[StrategyResult],
    daily_bench: dict[str, Benchmark],
    top: int,
) -> None:
    """Daily equity of the top strategies (net and gross) and the benchmarks."""
    sub = board.filter(
        (pl.col("timeframe") == "daily")
        & (pl.col("trades") > 0)
        & (pl.col("universe") == "nifty500")
    )
    keep = {
        (r["strategy"], r["capital"])
        for r in sub.sort("cagr", descending=True).head(top).iter_rows(named=True)
    }
    frames = []
    for r in results:
        for t in r.tiers:
            if (r.name, t.capital) in keep and r.timeframe == "daily" and r.universe == "nifty500":
                any_b = next(iter(daily_bench.values()))
                frames.append(
                    pl.DataFrame(
                        {
                            "date": any_b.dates,
                            "series": f"{r.name} @ {t.capital:,.0f}",
                            "net": t.equity,
                            "gross": t.gross_equity,
                        }
                    )
                )
    for b in daily_bench.values():
        frames.append(
            pl.DataFrame({"date": b.dates, "series": b.name, "net": b.equity, "gross": b.equity})
        )
    if frames:
        pl.concat(frames, how="vertical_relaxed").write_parquet(path)
