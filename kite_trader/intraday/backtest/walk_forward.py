"""Walk-forward check: choose parameters on the first N days, judge them on the next M.

Grid file (YAML), one block per strategy; every list is a set of values to try:

    orb:
      params:  {target_r: [1.5, 2.0], stop_mode: [tightest, opposite]}
      scanner: {min_relative_volume: [1.5, 2.0]}

Each strategy is optimised on its own (other strategies off), picking the grid point with
the best in-sample net expectancy per trade among points with at least
``backtest.min_trades_in_sample`` trades. That point is then run out of sample. If
out-of-sample expectancy is below 50% of in-sample, the result is flagged as overfit.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Any

from kite_trader.intraday.backtest.engine import BacktestRunner, Overrides
from kite_trader.intraday.backtest.report import Metrics, compute_metrics

GridSpec = Mapping[str, Mapping[str, Mapping[str, Sequence[Any]]]]


def expand_grid(spec: Mapping[str, Mapping[str, Sequence[Any]]]) -> list[dict[str, dict[str, Any]]]:
    """{"params": {"a": [1, 2]}, "scanner": {"b": [3]}} -> every combination as overrides."""
    axes: list[tuple[str, str, Sequence[Any]]] = [
        (block, key, values if isinstance(values, (list, tuple)) else [values])
        for block, keys in spec.items()
        for key, values in keys.items()
    ]
    if not axes:
        return [{}]
    combos = []
    for values in itertools.product(*(a[2] for a in axes)):
        point: dict[str, dict[str, Any]] = {}
        for (block, key, _), v in zip(axes, values, strict=True):
            point.setdefault(block, {})[key] = v
        combos.append(point)
    return combos


def split_days(
    days: Sequence[date], in_sample: int, out_of_sample: int
) -> tuple[list[date], list[date]]:
    if len(days) >= in_sample + out_of_sample:
        return list(days[:in_sample]), list(days[in_sample : in_sample + out_of_sample])
    cut = max(1, round(len(days) * in_sample / (in_sample + out_of_sample)))
    return list(days[:cut]), list(days[cut:])


@dataclass
class WalkForwardResult:
    strategy: str
    best: dict[str, Any]
    in_sample: Metrics
    out_of_sample: Metrics
    grid: list[tuple[dict[str, Any], Metrics]] = field(default_factory=list)
    warning: str | None = None


def judge(is_m: Metrics, oos_m: Metrics) -> str | None:
    if is_m.trades == 0:
        return "no in-sample trades: nothing to judge"
    if is_m.expectancy <= 0:
        return (
            f"no in-sample edge (expectancy Rs {is_m.expectancy}/trade): even the best "
            "grid point loses money after charges"
        )
    if oos_m.expectancy < is_m.expectancy * Decimal("0.5"):
        return (
            f"OVERFITTING: out-of-sample expectancy Rs {oos_m.expectancy}/trade is below "
            f"50% of in-sample Rs {is_m.expectancy}/trade. Do not trust these parameters."
        )
    return None


def walk_forward(
    runner: BacktestRunner,
    days: Sequence[date],
    grid: GridSpec,
    strategies: Sequence[str],
    day_target: Decimal,
) -> list[WalkForwardResult]:
    s = runner.base_settings.backtest
    is_days, oos_days = split_days(days, s.in_sample_days, s.out_of_sample_days)
    results = []
    for strat in strategies:
        scored: list[tuple[dict[str, Any], Metrics]] = []
        for point in expand_grid(grid.get(strat, {})):
            overrides: Overrides = {strat: point} if point else {}
            res = runner.run(is_days, overrides, [strat])
            scored.append((point, compute_metrics(res, strat, day_target)))
        eligible = [x for x in scored if x[1].trades >= s.min_trades_in_sample] or scored
        best_point, best_is = max(eligible, key=lambda x: (x[1].expectancy, x[1].total_net))
        oos = runner.run(oos_days, {strat: best_point} if best_point else {}, [strat])
        oos_m = compute_metrics(oos, strat, day_target)
        results.append(
            WalkForwardResult(strat, best_point, best_is, oos_m, scored, judge(best_is, oos_m))
        )
    return results


def format_walk_forward(results: Sequence[WalkForwardResult]) -> str:
    lines = ["\n===== Walk-forward (in-sample -> out-of-sample) ====="]
    for r in results:
        lines.append(f"\n{r.strategy}: best params {r.best or '(defaults)'}")
        for label, m in (("in-sample", r.in_sample), ("out-of-sample", r.out_of_sample)):
            lines.append(
                f"  {label:<14} trades {m.trades:>4}  win {m.win_rate_pct:5.1f}%  "
                f"exp/trade Rs {m.expectancy!s:>7}  net Rs {m.total_net!s:>9}"
            )
        if r.warning:
            bar = "!" * 72
            lines += [f"  {bar}", f"  !! {r.warning}", f"  {bar}"]
        lines.append(f"  grid points tried: {len(r.grid)}")
    return "\n".join(lines)
