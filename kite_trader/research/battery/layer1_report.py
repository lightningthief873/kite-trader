"""Layer 1 outputs: events.parquet, results.csv, heatmaps and report.md."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl

from kite_trader.research.battery.layer1 import Collected, CostHurdle, horizons
from kite_trader.research.battery.universe import (
    CLOSING_AUCTION_NOTE,
    PRICE_ONLY_NOTE,
    SURVIVORSHIP_NOTE,
)

# Diverging pair (blue = positive, red = negative) with a neutral gray midpoint.
POS, MID, NEG = "#257de0", "#efefef", "#ec4647"
INK = "#1f1f1f"


@dataclass
class RunInfo:
    generated: str
    git_commit: str
    timeframes: list[str]
    rules: list[str]
    all_rules: bool
    draws: int
    seed: int
    alpha: float
    min_period_pct: float
    periods: dict[str, str]
    universe: int
    hurdles: dict[str, CostHurdle]
    skipped_liquidity: dict[str, int]
    candidates: dict[str, int]
    events: dict[str, int]
    notes: list[str] = field(default_factory=list)
    # timeframe -> (candidate returns dropped, dropped event returns frame)
    sanity: dict[str, tuple[int, pl.DataFrame]] = field(default_factory=dict)


def write_events(collected: Sequence[Collected], path: Path) -> int:
    frames = []
    for c in collected:
        if c.events.is_empty():
            continue
        hs = list(horizons(c.timeframe))
        d = pl.col("direction").cast(pl.Float64)
        frames.append(
            c.events.select(
                pl.lit(c.timeframe).alias("timeframe"),
                "rule",
                "symbol",
                pl.from_epoch((pl.col("date").cast(pl.Int64) - 719163) * 86400, time_unit="s")
                .dt.date()
                .alias("date"),
                (pl.col("minute") if "minute" in c.events.columns else pl.lit(None, pl.Int16))
                .cast(pl.Int16)
                .alias("signal_close_minute"),
                pl.col("direction").cast(pl.Int8),
                pl.col("tier").cast(pl.Int8),
                pl.col("mtv").cast(pl.Float64).alias("median_traded_value"),
                pl.col("hurdle").cast(pl.Float64).alias("hurdle_pct"),
                "regime_up",
                "top_liquid",
                *((d * pl.col(h).cast(pl.Float64)).alias(f"gross_{h}") for h in hs),
            )
        )
    if not frames:
        pl.DataFrame().write_parquet(path)
        return 0
    df = pl.concat(frames, how="diagonal_relaxed")
    df.write_parquet(path, compression="zstd")
    return len(df)


def heatmap(results: pl.DataFrame, timeframe: str, path: Path, rule_order: Sequence[str]) -> bool:
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: PLC0415

    sub = results.filter(pl.col("timeframe") == timeframe)
    if sub.is_empty():
        return False
    hs = list(horizons(timeframe))
    rules = [r for r in rule_order if r in set(sub["rule"].to_list())]
    grid = np.full((len(rules), len(hs)), np.nan)
    passed = np.zeros_like(grid, dtype=bool)
    for r in sub.iter_rows(named=True):
        i, j = rules.index(r["rule"]), hs.index(r["horizon"])
        grid[i, j] = r.get("mean_net") if r.get("mean_net") is not None else np.nan
        passed[i, j] = bool(r.get("passes"))
    finite = np.abs(grid[np.isfinite(grid)])
    lim = float(np.percentile(finite, 95)) if len(finite) else 1.0
    lim = max(lim, 0.05)
    cmap = LinearSegmentedColormap.from_list("div", [NEG, MID, POS]).with_extremes(bad="#ffffff")
    fig, ax = plt.subplots(figsize=(1.4 * len(hs) + 3.2, 0.32 * len(rules) + 1.6), dpi=130)
    im = ax.imshow(
        np.ma.masked_invalid(grid), cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto"
    )
    for i in range(len(rules)):
        for j in range(len(hs)):
            v = grid[i, j]
            if np.isfinite(v):
                ax.text(
                    j,
                    i,
                    f"{v:+.2f}{' *' if passed[i, j] else ''}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color=INK,
                )
    ax.set_xticks(range(len(hs)), hs, fontsize=8)
    ax.set_yticks(range(len(rules)), rules, fontsize=7)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    product = "CNC" if timeframe == "daily" else "MIS"
    ax.set_title(
        f"{timeframe} ({product}): mean net forward return per event, % "
        "(after cost hurdle; * = passes the signal gate)",
        fontsize=8,
        color=INK,
        loc="left",
    )
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def _f(v: Any, fmt: str = "+.3f") -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "-"
    return format(v, fmt)


def _p(v: Any) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "-"
    return f"{v:.2g}" if v < 0.001 else f"{v:.3f}"


def render(results: pl.DataFrame, verdicts: pl.DataFrame, info: RunInfo) -> str:  # noqa: PLR0915
    lines: list[str] = []
    add = lines.append
    add("# Battery Layer 1: classic-rule signal battery (in-sample)")
    add("")
    add(
        f"Generated {info.generated}, git {info.git_commit}. "
        f"Timeframes: {', '.join(info.timeframes)}."
    )
    for tf, span in info.periods.items():
        add(f"- {tf}: {span}")
    add(
        f"- Universe: {info.universe} current NIFTY 500 stocks (EQ + BE), point-in-time "
        "eligibility (>= 252 days history, close >= Rs 20, no split flag in 252 days, a "
        "liquidity tier)."
    )
    add(
        f"- Random baseline: {info.draws} matched draws per test, seed {info.seed}. "
        f"Gate: BH-adjusted p < {info.alpha} across ALL {results.height} rule x timeframe x "
        f"horizon tests, net mean > 0, net mean positive in >= {info.min_period_pct:g}% of "
        "years (daily) / months (intraday)."
    )
    if not info.all_rules:
        add(
            "- **PARTIAL RUN** (--rules): the multiple-testing corrections cover only the "
            "tests run here, not the full pre-registered set. Not valid for the gate."
        )
    add("")
    add("## Caveats")
    add("")
    for note in (SURVIVORSHIP_NOTE, PRICE_ONLY_NOTE, CLOSING_AUCTION_NOTE, *info.notes):
        add(f"- {note}")
    add("")
    add("## Cost hurdle (Rs 1,00,000 tier, per event, round trip)")
    add("")
    add("| timeframe | product | position | charges | slippage per order | mean hurdle |")
    add("|---|---|---:|---:|---|---:|")
    for tf, h in info.hurdles.items():
        sub = results.filter(pl.col("timeframe") == tf)
        mean_h = sub["mean_hurdle"].drop_nulls().mean() if "mean_hurdle" in sub.columns else None
        spreads = " / ".join(f"{x:g}%" for x in h.half_spread_pct)
        add(
            f"| {tf} | {h.product} | Rs {h.position:,.0f} | {h.charges_pct:.3f}% | half-spread "
            f"{spreads} by tier + {h.impact_k:g} x sqrt(size / median traded value) | "
            f"{_f(mean_h, '.3f')}% |"
        )
    add("")
    for tf in info.timeframes:
        add(
            f"- {tf}: {info.candidates.get(tf, 0):,} eligible candidates, "
            f"{info.events.get(tf, 0):,} rule events; "
            f"{info.skipped_liquidity.get(tf, 0):,} candidates skipped (order > 2% of median "
            "traded value)."
        )
    add("")
    add("## Verdict per rule x timeframe")
    add("")
    for v in (
        "PASS",
        "beats random and costs, inconsistent across periods",
        "beats random, not costs",
        "net positive, not better than random",
        "nothing",
    ):
        sub = verdicts.filter(pl.col("verdict") == v)
        names = ", ".join(f"{r['rule']} ({r['timeframe']})" for r in sub.iter_rows(named=True))
        add(f"- **{v}** ({sub.height}): {names or 'none'}")
    add("")
    add(_plain_language(results, verdicts, info))
    add("")
    add(_sanity_section(info))
    add("## All tests, sorted by BH-adjusted p")
    add("")
    add(
        "Net = mean forward return after the cost hurdle (% per event, trade direction). "
        "t = net / day-clustered SE. vs random = rule net mean minus the mean of the random "
        "draws; pct = percentile of the rule among them. Gates a / b / c as pre-registered."
    )
    add("")
    add(
        "| rule | tf | h | n | days | gross | hurdle | net | t | % pos periods | vs random | "
        "pct | p | p BH | p Bonf | a | b | c | pass |"
    )
    add("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:-:|:-:|:-:|:-:|")
    for r in results.iter_rows(named=True):
        add(
            f"| {r['rule']} | {r['timeframe']} | {r['horizon']} | {r['n']:,} "
            f"| {r.get('days') or 0:,} "
            f"| {_f(r.get('mean_gross'))} | {_f(r.get('mean_hurdle'), '.3f')} "
            f"| {_f(r.get('mean_net'))} | {_f(r.get('t_clustered'), '+.1f')} "
            f"| {_f(r.get('pct_positive_periods'), '.0f')} | {_f(r.get('excess_vs_random'))} "
            f"| {_f(r.get('percentile_vs_random'), '.0f')} | {_p(r.get('p_value'))} "
            f"| {_p(r.get('p_bh'))} | {_p(r.get('p_bonferroni'))} "
            f"| {'y' if r.get('gate_a') else ''} | {'y' if r.get('gate_b') else ''} "
            f"| {'y' if r.get('gate_c') else ''} | {'**PASS**' if r.get('passes') else ''} |"
        )
    add("")
    add("## Splits (best horizon per rule x timeframe)")
    add("")
    add(
        "Net mean by liquidity tier (1 = most liquid), NIFTY regime (index above / below "
        "its 200-day SMA), side, and the top-200-by-liquidity subset (less survivorship "
        "bias). n in brackets."
    )
    add("")
    add(
        "| rule | tf | h | tier 1 | tier 2 | tier 3 | tier 4 | regime up | regime down "
        "| long | short | top 200 |"
    )
    add("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for vr in verdicts.iter_rows(named=True):
        row = results.filter(
            (pl.col("rule") == vr["rule"])
            & (pl.col("timeframe") == vr["timeframe"])
            & (pl.col("horizon") == vr["best_horizon"])
        )
        if row.is_empty():
            continue
        r = row.row(0, named=True)

        def cell(key: str, n_key: str, r: dict[str, Any] = r) -> str:
            return f"{_f(r.get(key))} ({r.get(n_key) or 0:,})"

        add(
            f"| {r['rule']} | {r['timeframe']} | {r['horizon']} "
            + "".join(f"| {cell(f'net_tier{t}', f'n_tier{t}')} " for t in (1, 2, 3, 4))
            + f"| {cell('net_regime_up', 'n_regime_up')} "
            f"| {cell('net_regime_down', 'n_regime_down')} "
            f"| {cell('net_long', 'n_long')} | {cell('net_short', 'n_short')} "
            f"| {cell('net_top_liquid', 'n_top_liquid')} |"
        )
    add("")
    return "\n".join(lines)


SANITY_ROWS = 200  # rows listed in report.md; sanity_dropped.csv has all


def _sanity_section(info: RunInfo) -> str:
    out = ["## Sanity guard: dropped forward returns", ""]
    if not info.sanity:
        return "\n".join([*out, "Not run.", ""])
    out.append(
        "Forward returns beyond the limit and not explained by the index over the same "
        "window (stock minus index also beyond the limit, or no index bar). Each is dropped "
        "from the events and from the random-baseline pool. All rows: sanity_dropped.csv."
    )
    out.append("")
    frames = []
    for tf, (n_cand, ev) in info.sanity.items():
        n_sym = ev["symbol"].n_unique() if ev.height else 0
        out.append(
            f"- {tf}: {n_cand:,} candidate returns dropped; {ev.height:,} event returns "
            f"(event x horizon) across {n_sym} symbols."
        )
        if ev.height:
            frames.append(ev.with_columns(pl.lit(tf).alias("timeframe")))
    out.append("")
    if frames:
        ev = pl.concat(frames, how="diagonal_relaxed")
        by_sym = ev.group_by("timeframe", "symbol").len().sort("len", descending=True)
        out.append(
            "By symbol: "
            + ", ".join(
                f"{r['symbol']} ({r['timeframe']}, {r['len']})"
                for r in by_sym.iter_rows(named=True)
            )
            + "."
        )
        out.append("")
        out.append("| tf | rule | symbol | dir | h | entry | exit | return % | index % |")
        out.append("|---|---|---|---:|---|---|---|---:|---:|")
        for r in ev.head(SANITY_ROWS).iter_rows(named=True):
            em = (
                f" {r['entry_min'] // 60:02d}:{r['entry_min'] % 60:02d}"
                if r["timeframe"] == "intraday"
                else ""
            )
            xm = (
                f" {r['exit_min'] // 60:02d}:{r['exit_min'] % 60:02d}"
                if r["timeframe"] == "intraday"
                else ""
            )
            out.append(
                f"| {r['timeframe']} | {r['rule']} | {r['symbol']} | {r['direction']:+d} "
                f"| {r['horizon']} | {r['entry_date']}{em} | {r['exit_date']}{xm} "
                f"| {_f(r['ret'], '+.1f')} | {_f(r['index_ret'], '+.1f')} |"
            )
        if ev.height > SANITY_ROWS:
            out.append(f"\n({ev.height - SANITY_ROWS:,} more in sanity_dropped.csv)")
        out.append("")
    return "\n".join(out)


def _plain_language(results: pl.DataFrame, verdicts: pl.DataFrame, info: RunInfo) -> str:
    out = ["## In plain language", ""]
    passed = verdicts.filter(pl.col("verdict") == "PASS")
    if passed.height:
        out.append(
            "These rules pass the pre-registered signal gate (net of costs, better than "
            "random after the FDR correction, positive in most periods) at one or more "
            "horizons:"
        )
        out.append("")
        for v in passed.iter_rows(named=True):
            sub = results.filter(
                (pl.col("rule") == v["rule"])
                & (pl.col("timeframe") == v["timeframe"])
                & pl.col("passes")
            )
            hs = ", ".join(
                f"{r['horizon']} (net {_f(r['mean_net'])}%, p BH {_p(r['p_bh'])}, "
                f"{'also Bonferroni' if r['bonferroni_ok'] else 'not Bonferroni'}, "
                f"long {_f(r.get('net_long'))} / short {_f(r.get('net_short'))})"
                for r in sub.iter_rows(named=True)
            )
            out.append(f"- {v['rule']} ({v['timeframe']}): {hs}")
        out.append("")
        if "daily" in passed["timeframe"].to_list():
            out.append(
                "A daily pass driven by the short side is not tradable on CNC (delivery is "
                "long-only); check the long column."
            )
            out.append("")
    else:
        out.append("No rule passes the pre-registered signal gate on any timeframe.")
        out.append("")
    br = verdicts.filter(pl.col("verdict") == "beats random, not costs")
    if br.height:
        out.append(
            "These pick better stocks than random entries on the same dates, but the edge "
            "is smaller than the round-trip cost: "
            + ", ".join(f"{r['rule']} ({r['timeframe']})" for r in br.iter_rows(named=True))
            + "."
        )
        out.append("")
    inc = verdicts.filter(
        pl.col("verdict") == "beats random and costs, inconsistent across periods"
    )
    if inc.height:
        out.append(
            "These beat random and costs on average but are net positive in fewer than "
            f"{info.min_period_pct:g}% of periods (the average is carried by a few good "
            "periods): "
            + ", ".join(f"{r['rule']} ({r['timeframe']})" for r in inc.iter_rows(named=True))
            + "."
        )
        out.append("")
    npos = verdicts.filter(pl.col("verdict") == "net positive, not better than random")
    if npos.height:
        out.append(
            "These are net positive at some horizon but no better than random entries on "
            "the same dates: the return is the market's (long drift on those dates), not "
            "the rule's: "
            + ", ".join(f"{r['rule']} ({r['timeframe']})" for r in npos.iter_rows(named=True))
            + "."
        )
        out.append("")
    nothing = verdicts.filter(pl.col("verdict") == "nothing")
    if nothing.height:
        out.append(
            "These do nothing useful (net negative everywhere and not better than random): "
            + ", ".join(f"{r['rule']} ({r['timeframe']})" for r in nothing.iter_rows(named=True))
            + "."
        )
        out.append("")
    worse = results.filter(
        pl.col("p_value").is_not_null() & (pl.col("p_value") > 0.999) & (pl.col("n") >= 100)
    )
    if worse.height:
        names = sorted({f"{r['rule']} ({r['timeframe']})" for r in worse.iter_rows(named=True)})
        out.append(
            "Significantly WORSE than random at some horizon (one-sided p > 0.999 in the "
            "other direction, i.e. the opposite trade would have selected better stocks; "
            "this is post-hoc information, not a pre-registered test): " + ", ".join(names) + "."
        )
        out.append("")
    return "\n".join(out)


def write_outputs(
    out: Path,
    collected: Sequence[Collected],
    results: pl.DataFrame,
    verdicts: pl.DataFrame,
    info: RunInfo,
    *,
    rule_order: Sequence[str],
) -> dict[str, Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = {"events": out / "events.parquet", "results": out / "results.csv"}
    write_events(collected, paths["events"])
    results.write_csv(paths["results"])
    frames = [
        ev.with_columns(pl.lit(tf).alias("timeframe"))
        for tf, (_, ev) in info.sanity.items()
        if ev.height
    ]
    if frames:
        pl.concat(frames, how="diagonal_relaxed").write_csv(out / "sanity_dropped.csv")
    verdicts.write_csv(out / "verdicts.csv")
    for tf in info.timeframes:
        p = out / f"heatmap_{tf}.png"
        if heatmap(results, tf, p, rule_order):
            paths[f"heatmap_{tf}"] = p
    paths["report"] = out / "report.md"
    paths["report"].write_text(render(results, verdicts, info), encoding="utf-8")
    return paths
