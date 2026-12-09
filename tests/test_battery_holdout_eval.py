"""Holdout evaluation: survivor selection is read from the results files, never re-derived;
holdout rows compute gate (e) and the amendment-3 comparisons."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from kite_trader.research.battery import holdout_eval as he
from kite_trader.research.battery.baselines import RandomSummary
from kite_trader.research.battery.tournament import Benchmark, StrategyResult, TierResult


def _board(passes: list[bool]) -> pl.DataFrame:
    n = len(passes)
    return pl.DataFrame(
        {
            "family": ["quant"] * n,
            "strategy": [f"s{i}" for i in range(n)],
            "timeframe": ["daily"] * n,
            "universe": ["nifty500"] * n,
            "post_hoc": [False] * n,
            "capital": [100000.0] * n,
            "max_positions": [10] * n,
            "cagr": [20.0 + i for i in range(n)],
            "excess_cagr": [float(i) for i in range(n)],
            "random_percentile": [90.0] * n,
            "trades": [100] * n,
            "pass_a_to_d": passes,
        }
    )


def _layer1(passes: list[bool]) -> pl.DataFrame:
    return pl.DataFrame(
        {"rule": ["r"] * len(passes), "passes": pl.Series(passes, dtype=pl.Boolean)}
    )


def test_select_reads_pass_column_only() -> None:
    # s0 has the lowest excess but is the only recorded pass: it is selected, alone
    sel = he.select(_board([True, False, False]), _layer1([False, False]))
    assert sel.passed and sel.rows["strategy"].to_list() == ["s0"]
    assert sel.label == "survivor" and sel.layer1_passed.height == 0


def test_select_falls_back_to_top5_labelled() -> None:
    sel = he.select(_board([False] * 7), _layer1([True]))
    assert not sel.passed
    assert sel.rows["strategy"].to_list() == ["s6", "s5", "s4", "s3", "s2"]
    assert sel.label == "did not pass gates, shown for information"
    assert sel.layer1_passed.height == 1


def test_job_plan_groups_tiers() -> None:
    b = pl.concat([_board([True]), _board([True]).with_columns(pl.lit(10000.0).alias("capital"))])
    assert he.job_plan(b) == {("quant", "daily", "s0", "nifty500"): [10000.0, 100000.0]}


def _bench(name: str, cagr: float) -> Benchmark:
    d = [date(2025, 1, 1), date(2026, 1, 1)]
    return Benchmark(name, {"cagr": cagr, "sharpe": 0.5}, np.array([1.0, 1.0]), {}, d)


def test_holdout_table_gate_e_and_momentum_comparison() -> None:
    board = _board([True]).with_columns(pl.lit("momentum_12_1").alias("strategy"))
    sel = he.select(board, _layer1([]))
    met = {
        "cagr": 15.0,
        "gross_cagr": 17.0,
        "sharpe": 0.9,
        "max_dd": -12.0,
        "trades": 50.0,
        "cost_pct_per_year": 1.0,
        "skipped_liquidity": 0.0,
    }
    tier = TierResult(
        100000.0,
        10,
        met,
        np.array([1.0]),
        np.array([1.0]),
        {},
        RandomSummary((1.0, 5.0, 9.0), 0, 50.0),
        {},
    )
    res = StrategyResult("momentum_12_1", "quant", "daily", "CNC", False, "nifty500", [tier])
    bench = {"NIFTY 500": _bench("NIFTY 500", 10.0), "NIFTY200 MOMENTUM 30": _bench("m", 18.0)}
    t = he.holdout_table([res], sel, bench, universe_set=he.PRE_REGISTERED)
    r = t.row(0, named=True)
    assert r["ho_excess"] == pytest.approx(5.0) and r["gate_e"]
    assert r["ho_excess_vs_momentum30"] == pytest.approx(-3.0)
    assert r["ho_excess_vs_factor"] == pytest.approx(-3.0)
    assert r["ho_random_percentile"] == pytest.approx(100.0) and r["ho_beats_random_p95"]
    assert r["is_excess"] == 0.0 and r["label"] == "survivor"


def test_latest_run_needs_marker(tmp_path: Path) -> None:
    (tmp_path / "layer2_20260101_000000").mkdir()
    good = tmp_path / "layer2_20250101_000000"
    good.mkdir()
    (good / "leaderboard.csv").write_text("x\n", encoding="utf-8")
    assert he.latest_run(tmp_path, "layer2", "leaderboard.csv") == good
    with pytest.raises(FileNotFoundError):
        he.latest_run(tmp_path, "layer1", "results.csv")
