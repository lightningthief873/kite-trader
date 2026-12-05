"""Weekly backtest report: weekly and trade statistics, per strategy and combined, the
NIFTY 50 Monday-open -> Friday-close benchmark, a per-year table, CSVs and charts.

P&L is a simple sum of weekly nets (capital resets to the notional Rs 10,000 every week,
no compounding), so drawdown is measured on that running sum, in rupees.
"""

from __future__ import annotations

import csv
import json
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import fields
from decimal import Decimal
from pathlib import Path
from typing import Any

from kite_trader.costs.delivery import required_gross_pct
from kite_trader.utils.ticks import quantize_paise
from kite_trader.weekly.backtest import EXIT_REASONS, BacktestResult, Trade, WeekResult
from kite_trader.weekly.config import WeeklySettings

_ZERO = Decimal(0)
_WEEKS_PER_YEAR = Decimal("52.18")

COMBINED = "combined"
BENCH_GROSS = "NIFTY50_gross"
BENCH_NET = "NIFTY50_net_of_charges"


def _pct(n: int, d: int) -> Decimal:
    return (Decimal(100) * n / d).quantize(Decimal("0.1")) if d else _ZERO


def longest_streak(nets: Sequence[Decimal]) -> int:
    best = cur = 0
    for n in nets:
        cur = cur + 1 if n < 0 else 0
        best = max(best, cur)
    return best


def max_drawdown(nets: Sequence[Decimal]) -> Decimal:
    """Largest fall of the running sum from its peak (starting at 0), as a positive Rs."""
    peak = run = dd = _ZERO
    for n in nets:
        run += n
        peak = max(peak, run)
        dd = max(dd, peak - run)
    return dd


def weekly_stats(
    nets: Sequence[Decimal],
    *,
    target: Decimal,
    capital: Decimal,
    charges: Sequence[Decimal] = (),
) -> dict[str, Any]:
    if not nets:
        return {"weeks": 0}
    n = len(nets)
    total = sum(nets, _ZERO)
    avg = total / n
    out: dict[str, Any] = {
        "weeks": n,
        "total_net": quantize_paise(total),
        "avg_weekly_net": quantize_paise(avg),
        "avg_weekly_pct": (avg / capital * 100).quantize(Decimal("0.001")),
        "median_weekly_net": quantize_paise(Decimal(statistics.median(nets))),
        "pct_weeks_ge_target": _pct(sum(1 for x in nets if x >= target), n),
        "pct_losing_weeks": _pct(sum(1 for x in nets if x < 0), n),
        "worst_week": quantize_paise(min(nets)),
        "best_week": quantize_paise(max(nets)),
        "longest_losing_streak": longest_streak(nets),
        "max_drawdown": quantize_paise(max_drawdown(nets)),
    }
    if charges:
        out["charges_per_year"] = quantize_paise(sum(charges, _ZERO) / n * _WEEKS_PER_YEAR)
    return out


def trade_stats(trades: Sequence[Trade]) -> dict[str, Any]:
    n = len(trades)
    wins = [t.net for t in trades if t.net > 0]
    losses = [t.net for t in trades if t.net <= 0]
    out: dict[str, Any] = {
        "trades": n,
        "win_rate_pct": _pct(len(wins), n),
        "avg_win": quantize_paise(sum(wins, _ZERO) / len(wins)) if wins else _ZERO,
        "avg_loss": quantize_paise(sum(losses, _ZERO) / len(losses)) if losses else _ZERO,
        "profit_factor": (
            (sum(wins, _ZERO) / -sum(losses, _ZERO)).quantize(Decimal("0.01"))
            if losses and sum(losses, _ZERO) < 0
            else ""
        ),
        "avg_holding_days": (
            (Decimal(sum(t.holding_days for t in trades)) / n).quantize(Decimal("0.01"))
            if n
            else ""
        ),
        "total_charges": quantize_paise(sum((t.charges for t in trades), _ZERO)),
    }
    for r in EXIT_REASONS:
        out[f"exit_{r}"] = sum(1 for t in trades if t.exit_reason == r)
    out["same_day_by_minute"] = sum(1 for t in trades if t.resolution == "minute")
    out["same_day_assumed_stop"] = sum(1 for t in trades if t.resolution == "assumed_stop")
    out["gap_fills"] = sum(1 for t in trades if t.resolution == "gap")
    return out


def strategy_week_nets(
    weeks: Sequence[WeekResult], trades: Iterable[Trade]
) -> tuple[list[Decimal], list[Decimal]]:
    """Per-week net and charges for a subset of trades, every week included (0 if idle)."""
    net: dict[Any, Decimal] = {}
    chg: dict[Any, Decimal] = {}
    for t in trades:
        net[t.week] = net.get(t.week, _ZERO) + t.net
        chg[t.week] = chg.get(t.week, _ZERO) + t.charges
    return [net.get(w.monday, _ZERO) for w in weeks], [chg.get(w.monday, _ZERO) for w in weeks]


def cost_hurdle(trades: Sequence[Trade], cfg: WeeklySettings) -> dict[str, Any]:
    """Average gross return per trade vs the gross return a trade needs to net its share
    of the weekly target after delivery charges.

    Share = weekly target / average positions per traded week; position size = the
    average buy value. ``required_gross_pct`` (costs.delivery) inverts the charge table.
    ``below_required`` = YES flags a strategy whose average trade cannot pay for itself
    and its share of the goal, before any losing trades."""
    if not trades:
        return {}
    per_week: dict[Any, int] = {}
    for t in trades:
        per_week[t.week] = per_week.get(t.week, 0) + 1
    positions = Decimal(len(trades)) / len(per_week)
    avg_value = sum((t.buy_value for t in trades), _ZERO) / len(trades)
    share = cfg.weekly_net_target / positions
    need = required_gross_pct(avg_value, share, cfg.charges)
    avg_gross = sum((t.gross / t.buy_value for t in trades), _ZERO) / len(trades) * 100
    return {
        "positions_per_traded_week": positions.quantize(Decimal("0.01")),
        "avg_position_value": quantize_paise(avg_value),
        "net_share_per_trade": quantize_paise(share),
        "required_gross_pct": need,
        "avg_gross_ret_pct": avg_gross.quantize(Decimal("0.0001")),
        "below_required": "YES" if avg_gross < need else "no",
    }


def summarize(result: BacktestResult, cfg: WeeklySettings) -> list[dict[str, Any]]:
    """One row per scope: each strategy (if several), combined, and the benchmark."""
    tgt, cap = cfg.weekly_net_target, cfg.capital
    rows: list[dict[str, Any]] = []
    scopes = [*result.strategies, COMBINED] if len(result.strategies) > 1 else [COMBINED]
    for scope in scopes:
        trades = result.trades if scope == COMBINED else result.by_strategy(scope)
        nets, chg = strategy_week_nets(result.weeks, trades)
        rows.append(
            {
                "scope": scope,
                **weekly_stats(nets, charges=chg, target=tgt, capital=cap),
                **trade_stats(trades),
                **cost_hurdle(trades, cfg),
            }
        )
        if scope == COMBINED:
            rows[-1]["weeks_locked_at_target"] = sum(1 for w in result.weeks if w.lock_day)
            rows[-1]["weeks_halted_at_max_loss"] = sum(1 for w in result.weeks if w.halt_day)
    bench = [w for w in result.weeks if w.bench_gross is not None]
    rows.append(
        {
            "scope": BENCH_GROSS,
            **weekly_stats([w.bench_gross or _ZERO for w in bench], target=tgt, capital=cap),
        }
    )
    rows.append(
        {
            "scope": BENCH_NET,
            **weekly_stats([w.bench_net or _ZERO for w in bench], target=tgt, capital=cap),
        }
    )
    return rows


def yearly(result: BacktestResult, cfg: WeeklySettings) -> list[dict[str, Any]]:
    years = sorted({w.monday.year for w in result.weeks})
    rows: list[dict[str, Any]] = []
    for y in years:
        wk = [w for w in result.weeks if w.monday.year == y]
        nets = [w.net for w in wk]
        bench = [w for w in wk if w.bench_gross is not None]
        rows.append(
            {
                "year": y,
                "weeks": len(wk),
                "trades": sum(w.trades for w in wk),
                "net": quantize_paise(sum(nets, _ZERO)),
                "avg_weekly_net": quantize_paise(sum(nets, _ZERO) / len(wk)),
                "pct_weeks_ge_target": _pct(
                    sum(1 for x in nets if x >= cfg.weekly_net_target), len(wk)
                ),
                "pct_losing_weeks": _pct(sum(1 for x in nets if x < 0), len(wk)),
                "worst_week": quantize_paise(min(nets)),
                "charges": quantize_paise(sum((w.charges for w in wk), _ZERO)),
                "bench_gross": quantize_paise(sum((w.bench_gross or _ZERO for w in bench), _ZERO)),
                "bench_net": quantize_paise(sum((w.bench_net or _ZERO for w in bench), _ZERO)),
                "bench_pct_up_weeks": _pct(
                    sum(1 for w in bench if (w.bench_gross or 0) > 0), len(bench)
                ),
            }
        )
    return rows


# --------------------------------------------------------------------------- output


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    cols: list[str] = []
    for r in rows:
        cols.extend(k for k in r if k not in cols)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def trade_rows(trades: Sequence[Trade]) -> list[dict[str, Any]]:
    out = []
    for t in trades:
        row = {f.name: getattr(t, f.name) for f in fields(t)}
        row.update(gross=t.gross, net=t.net)
        out.append(row)
    return out


def week_rows(weeks: Sequence[WeekResult]) -> list[dict[str, Any]]:
    out = []
    for w in weeks:
        row = {f.name: getattr(w, f.name) for f in fields(w) if f.name != "skipped"}
        row["skipped"] = ";".join(f"{k}={v}" for k, v in sorted(w.skipped.items()))
        out.append(row)
    return out


def format_summary(
    rows: Sequence[Mapping[str, Any]], year_rows: Sequence[Mapping[str, Any]]
) -> str:
    keys: list[str] = []
    for r in rows:
        keys.extend(k for k in r if k not in keys and k != "scope")
    width = max(len(k) for k in keys) + 2
    head = "".ljust(width) + "".join(str(r["scope"]).rjust(24) for r in rows)
    lines = [head]
    for k in keys:
        lines.append(k.ljust(width) + "".join(str(r.get(k, "")).rjust(24) for r in rows))
    lines.append("")
    if year_rows:
        ycols = list(year_rows[0])
        wid = {c: max(len(c), *(len(str(r[c])) for r in year_rows)) + 2 for c in ycols}
        lines.append("".join(c.rjust(wid[c]) for c in ycols))
        lines.extend("".join(str(r[c]).rjust(wid[c]) for c in ycols) for r in year_rows)
    return "\n".join(lines)


def plot(result: BacktestResult, cfg: WeeklySettings, out: Path) -> list[Path]:
    import matplotlib  # noqa: PLC0415 - heavy, only when writing files

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    weeks = result.weeks
    if not weeks:
        return []
    x: Any = [w.monday for w in weeks]  # matplotlib plots dates natively
    nets = [float(w.net) for w in weeks]
    blue, red, orange, aqua, ink, grid = (
        "#257de0",
        "#ec4647",
        "#f47230",
        "#00b894",
        "#666666",
        "#e6e6e6",
    )

    def style(ax: Any, title: str) -> None:
        ax.set_title(title, loc="left", fontsize=11, color="#191919")
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
        ax.tick_params(colors=ink, labelsize=8)
        ax.set_ylabel("Rs", color=ink, fontsize=9)

    paths: list[Path] = []
    fig, ax = plt.subplots(figsize=(12, 4.5), dpi=120)
    ax.bar(x, nets, width=5, color=[blue if n >= 0 else red for n in nets], linewidth=0)
    ax.axhline(float(cfg.weekly_net_target), color=ink, linewidth=1, linestyle="--")
    ax.axhline(-float(cfg.weekly_max_loss), color=ink, linewidth=1, linestyle=":")
    ax.axhline(0, color=ink, linewidth=0.8)
    ax.annotate(
        f"target Rs {cfg.weekly_net_target}",
        (x[0], float(cfg.weekly_net_target)),
        xytext=(0, 3),
        textcoords="offset points",
        fontsize=8,
        color=ink,
    )
    ax.annotate(
        f"max loss -Rs {cfg.weekly_max_loss}",
        (x[0], -float(cfg.weekly_max_loss)),
        xytext=(0, -11),
        textcoords="offset points",
        fontsize=8,
        color=ink,
    )
    style(ax, f"Weekly net P&L after charges ({', '.join(result.strategies)})")
    fig.tight_layout()
    paths.append(out / "weekly_pnl.png")
    fig.savefig(paths[-1])
    plt.close(fig)

    def cum(vals: Iterable[float]) -> list[float]:
        run, acc = 0.0, []
        for v in vals:
            run += v
            acc.append(run)
        return acc

    fig, ax = plt.subplots(figsize=(12, 4.5), dpi=120)
    series = [
        ("Strategy (net)", cum(nets), blue, "-"),
        ("NIFTY 50 Mon-Fri (gross)", cum(float(w.bench_gross or 0) for w in weeks), orange, "-"),
        (
            "NIFTY 50 Mon-Fri (net of charges)",
            cum(float(w.bench_net or 0) for w in weeks),
            aqua,
            "-",
        ),
    ]
    for label, ys, color, ls in series:
        ax.plot(x, ys, color=color, linewidth=2, linestyle=ls, label=label)
        ax.annotate(
            f"Rs {ys[-1]:,.0f}",
            (x[-1], ys[-1]),
            xytext=(4, 0),
            textcoords="offset points",
            fontsize=8,
            color="#191919",
            va="center",
        )
    ax.axhline(0, color=ink, linewidth=0.8)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    style(ax, f"Cumulative simple-sum P&L on Rs {cfg.capital} per week (not compounded)")
    fig.tight_layout()
    paths.append(out / "cumulative.png")
    fig.savefig(paths[-1])
    plt.close(fig)
    return paths


def write_report(
    result: BacktestResult,
    cfg: WeeklySettings,
    out: Path,
    *,
    header: str = "",
    params: Mapping[str, Any] | None = None,
) -> tuple[str, list[Path]]:
    out.mkdir(parents=True, exist_ok=True)
    rows = summarize(result, cfg)
    years = yearly(result, cfg)
    text = f"{header}\n\n{format_summary(rows, years)}" if header else format_summary(rows, years)
    files = {
        "trades.csv": trade_rows(result.trades),
        "weeks.csv": week_rows(result.weeks),
        "summary.csv": rows,
        "yearly.csv": years,
        "excluded.csv": [
            {
                "symbol": f.symbol,
                "day": f.day,
                "gap_pct": f.gap_pct,
                "nifty_gap_pct": f.index_gap_pct,
            }
            for f in result.excluded
        ],
    }
    paths: list[Path] = []
    for name, data in files.items():
        if data:
            _write_csv(out / name, data)
            paths.append(out / name)
    (out / "report.txt").write_text(text + "\n", encoding="utf-8")
    paths.append(out / "report.txt")
    if params is not None:
        (out / "params.json").write_text(
            json.dumps(params, indent=2, default=str), encoding="utf-8"
        )
        paths.append(out / "params.json")
    paths.extend(plot(result, cfg, out))
    return text, paths
