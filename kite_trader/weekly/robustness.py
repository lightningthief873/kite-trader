"""Robustness tooling for weekly strategies: parameter neighbourhood grid, walk-forward
selection, and summary statistics over per-week results.

Weeks are independent in this track (capital resets every week, nothing is held over a
weekend, strategies only look backwards), so one full-history run per parameter point
gives every week's net for that point. Walk-forward then needs no re-running: for each
out-of-sample year it picks the point with the best in-sample average weekly net over
the previous ``is_years`` years and records what that point did in the OOS year.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from kite_trader.weekly.backtest import BacktestResult
from kite_trader.weekly.report import weekly_stats
from kite_trader.weekly.strategies import Strategy, strategy_params

_ZERO = Decimal(0)

# Parameters scaled together by the "lookback" axis, and the "target multiple" parameter.
LOOKBACKS: dict[str, tuple[str, ...]] = {
    "weekly_momentum": (
        "market_sma",
        "return_lookback",
        "vol_lookback",
        "trend_sma",
        "volume_weeks",
    ),
    "weekly_reversal": ("trend_sma",),
    "midweek_pullback": ("trend_sma", "market_sma", "target_sma"),
}
TARGET_PARAM: dict[str, str] = {
    "weekly_momentum": "target_r",
    "weekly_reversal": "target_r",
    "midweek_pullback": "min_target_r",
}
TOP_N = (1, 2, 3)
ATR_SHIFTS = (-0.5, 0.0, 0.5)
LOOKBACK_SCALES = (0.7, 1.0, 1.3)
TARGET_MULTIPLES = (1.0, 1.5, 2.0, 3.0)


@dataclass(frozen=True, slots=True)
class GridPoint:
    top_n: int
    stop_atr: float
    lookback_scale: float
    target: float
    overrides: tuple[tuple[str, Any], ...]  # parameter -> value, as passed to build_strategy

    @property
    def label(self) -> str:
        return f"n{self.top_n}_atr{self.stop_atr:g}_lb{self.lookback_scale:g}_t{self.target:g}"

    def params(self) -> dict[str, Any]:
        return dict(self.overrides)


def grid_points(base: Strategy) -> list[GridPoint]:
    """The neighbourhood of ``base``: top_n {1,2,3} x stop ATR multiple +/-0.5 x
    lookbacks +/-30% (scaled together) x target multiple {1.0, 1.5, 2.0, 3.0}."""
    p = strategy_params(base)
    name = base.name
    out: list[GridPoint] = []
    for n, shift, scale, tgt in itertools.product(
        TOP_N, ATR_SHIFTS, LOOKBACK_SCALES, TARGET_MULTIPLES
    ):
        atr_mult = round(max(0.5, float(p["stop_atr"]) + shift), 2)
        ov: dict[str, Any] = {"top_n": n, "stop_atr": atr_mult, TARGET_PARAM[name]: tgt}
        for k in LOOKBACKS[name]:
            ov[k] = max(2, round(int(p[k]) * scale))
        out.append(GridPoint(n, atr_mult, scale, tgt, tuple(sorted(ov.items()))))
    return out


def base_point(base: Strategy) -> GridPoint:
    p = strategy_params(base)
    ov = {
        "top_n": p["top_n"],
        "stop_atr": p["stop_atr"],
        TARGET_PARAM[base.name]: p[TARGET_PARAM[base.name]],
    }
    ov.update({k: p[k] for k in LOOKBACKS[base.name]})
    return GridPoint(
        int(p["top_n"]),
        float(p["stop_atr"]),
        1.0,
        float(p[TARGET_PARAM[base.name]]),
        tuple(sorted(ov.items())),
    )


# --------------------------------------------------------------------------- week rows


@dataclass(frozen=True, slots=True)
class WeekRow:
    monday: Any  # date (Any keeps it trivially picklable across processes)
    net: Decimal
    charges: Decimal
    trades: int
    bench_gross: Decimal | None
    bench_net: Decimal | None

    @property
    def year(self) -> int:
        return int(self.monday.year)


def week_rows(result: BacktestResult) -> list[WeekRow]:
    return [
        WeekRow(w.monday, w.net, w.charges, w.trades, w.bench_gross, w.bench_net)
        for w in result.weeks
    ]


def stats(
    rows: Sequence[WeekRow], *, target: Decimal, capital: Decimal, field: str = "net"
) -> dict[str, Any]:
    """weekly_stats over ``rows``; ``field`` = net | bench_gross | bench_net."""
    vals = [getattr(r, field) for r in rows]
    if field != "net":
        vals = [v for v in vals if v is not None]
    chg = [r.charges for r in rows] if field == "net" else []
    out = weekly_stats(vals, target=target, capital=capital, charges=chg)
    if field == "net":
        out["trades"] = sum(r.trades for r in rows)
    return out


# --------------------------------------------------------------------------- walk-forward


@dataclass(frozen=True, slots=True)
class Fold:
    oos_year: int
    chosen: str  # grid point label
    is_avg: Decimal  # chosen point's in-sample average weekly net
    oos_avg: Decimal  # its average weekly net in the OOS year
    oos_weeks: int


def _avg(rows: Sequence[WeekRow]) -> Decimal:
    return sum((r.net for r in rows), _ZERO) / len(rows) if rows else _ZERO


def walk_forward(
    grid: Mapping[str, Sequence[WeekRow]],
    *,
    is_years: int = 4,
    oos_years: int = 1,
    order: Sequence[str] | None = None,
) -> tuple[list[Fold], list[WeekRow]]:
    """Rolling selection: in-sample ``is_years`` -> out-of-sample ``oos_years``, step
    ``oos_years``. Picks the highest in-sample average weekly net (ties: earlier in
    ``order``). Returns the folds and the concatenated OOS weeks of the chosen points."""
    labels = list(order or grid)
    years = sorted({r.year for rows in grid.values() for r in rows})
    folds: list[Fold] = []
    oos: list[WeekRow] = []
    if not years:
        return folds, oos
    y = years[0] + is_years
    while y <= years[-1]:
        is_span = range(y - is_years, y)
        oos_span = range(y, y + oos_years)
        best, best_avg = labels[0], None
        for lab in labels:
            a = _avg([r for r in grid[lab] if r.year in is_span])
            if best_avg is None or a > best_avg:
                best, best_avg = lab, a
        chosen_oos = [r for r in grid[best] if r.year in oos_span]
        folds.append(Fold(y, best, best_avg or _ZERO, _avg(chosen_oos), len(chosen_oos)))
        oos.extend(chosen_oos)
        y += oos_years
    return folds, oos


def in_sample_avg(folds: Sequence[Fold]) -> Decimal:
    """Mean of the chosen points' in-sample average weekly nets (what the optimiser saw)."""
    return sum((f.is_avg for f in folds), _ZERO) / len(folds) if folds else _ZERO


def grid_summary(grid: Mapping[GridPoint, Sequence[WeekRow]], *, target: Decimal) -> dict[str, Any]:
    """How much of the neighbourhood works, and per-axis marginal averages."""
    avgs = {p: _avg(rows) for p, rows in grid.items()}
    vals = sorted(avgs.values())
    n = len(vals)
    out: dict[str, Any] = {
        "points": n,
        "pct_points_avg_net_gt_0": round(100 * sum(1 for v in vals if v > 0) / n, 1) if n else 0,
        "pct_points_avg_net_ge_target": round(100 * sum(1 for v in vals if v >= target) / n, 1)
        if n
        else 0,
        "best_avg_weekly_net": round(vals[-1], 2) if n else None,
        "median_avg_weekly_net": round(vals[n // 2], 2) if n else None,
        "worst_avg_weekly_net": round(vals[0], 2) if n else None,
    }
    for axis in ("top_n", "stop_atr", "lookback_scale", "target"):
        levels = sorted({getattr(p, axis) for p in avgs})
        for lv in levels:
            sel = [v for p, v in avgs.items() if getattr(p, axis) == lv]
            out[f"mean_by_{axis}={lv:g}"] = round(sum(sel, _ZERO) / len(sel), 2)
    return out
