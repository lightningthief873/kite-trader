"""Robustness helpers: the parameter neighbourhood, walk-forward selection, grid summary."""

from __future__ import annotations

from datetime import date
from decimal import Decimal as D

from kite_trader.weekly.robustness import (
    GridPoint,
    WeekRow,
    base_point,
    grid_points,
    grid_summary,
    in_sample_avg,
    stats,
    walk_forward,
)
from kite_trader.weekly.strategies import MidweekPullback, WeeklyMomentum, WeeklyReversal


def rows(year_nets: dict[int, int]) -> list[WeekRow]:
    """Two weeks per year, each netting the given amount."""
    return [
        WeekRow(date(y, m, 5), D(n), D(10), 1, D(5), D(-20))
        for y, n in sorted(year_nets.items())
        for m in (3, 9)
    ]


def test_grid_points_cover_the_neighbourhood() -> None:
    pts = grid_points(WeeklyMomentum())
    assert len(pts) == 3 * 3 * 3 * 4
    assert {p.top_n for p in pts} == {1, 2, 3}
    assert {p.stop_atr for p in pts} == {1.0, 1.5, 2.0}
    assert {p.target for p in pts} == {1.0, 1.5, 2.0, 3.0}
    low = next(p for p in pts if p.lookback_scale == 0.7)
    assert low.params()["return_lookback"] == 14 and low.params()["market_sma"] == 35
    assert low.params()["volume_weeks"] == 7
    rev = grid_points(WeeklyReversal())
    assert {p.params()["trend_sma"] for p in rev} == {140, 200, 260}
    assert {p.stop_atr for p in rev} == {0.5, 1.0, 1.5}
    mid = grid_points(MidweekPullback())
    assert {p.params()["min_target_r"] for p in mid} == {1.0, 1.5, 2.0, 3.0}
    assert base_point(WeeklyMomentum()).label == "n2_atr1.5_lb1_t2"


def test_walk_forward_selects_in_sample_best_and_reports_its_oos() -> None:
    grid = {
        # good in-sample early, bad later: the classic overfit
        "a": rows({2010: 100, 2011: 100, 2012: 100, 2013: 100, 2014: -50, 2015: -50}),
        "b": rows({2010: 10, 2011: 10, 2012: 10, 2013: 10, 2014: 20, 2015: 20}),
    }
    folds, oos = walk_forward(grid, is_years=4, oos_years=1)
    assert [f.oos_year for f in folds] == [2014, 2015]
    assert folds[0].chosen == "a" and folds[0].is_avg == D(100) and folds[0].oos_avg == D(-50)
    # 2011-2014 in-sample: a = (100*3 - 50)/4 = 62.5 > b = 12.5 -> still a
    assert folds[1].chosen == "a" and folds[1].is_avg == D("62.5")
    assert [r.net for r in oos] == [D(-50)] * 4
    assert in_sample_avg(folds) == D("81.25")


def test_stats_and_grid_summary() -> None:
    r = rows({2020: 100, 2021: -50})
    s = stats(r, target=D(100), capital=D(10000))
    assert s["avg_weekly_net"] == D("25.00") and s["pct_weeks_ge_target"] == D("50.0")
    assert s["trades"] == 4
    b = stats(r, target=D(100), capital=D(10000), field="bench_net")
    assert b["avg_weekly_net"] == D("-20.00") and "trades" not in b
    g1 = GridPoint(1, 1.0, 1.0, 1.0, (("top_n", 1),))
    g2 = GridPoint(2, 1.0, 1.0, 1.0, (("top_n", 2),))
    summ = grid_summary({g1: rows({2020: 100}), g2: rows({2020: -10})}, target=D(100))
    assert summ["points"] == 2 and summ["pct_points_avg_net_gt_0"] == 50.0
    assert summ["pct_points_avg_net_ge_target"] == 50.0
    assert summ["mean_by_top_n=1"] == D("100") and summ["mean_by_top_n=2"] == D("-10")
