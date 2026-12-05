"""Weekly strategies: causal indicators, signal level rules, the three strategies on
synthetic series, the registry/config, and the target-lock research switch."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime, time, timedelta
from decimal import Decimal as D
from pathlib import Path

import numpy as np
import pytest

from kite_trader.models import Candle
from kite_trader.utils.clock import IST
from kite_trader.weekly.backtest import WeeklyBacktester
from kite_trader.weekly.calendar import weeks_from_dates
from kite_trader.weekly.config import WeeklyBacktestSettings, WeeklySettings, load_weekly_settings
from kite_trader.weekly.data import Bars, DailyPanel, FloatArr, bars_from_candles
from kite_trader.weekly.strategies import (
    REGISTRY,
    DecisionView,
    EntrySignal,
    MidweekPullback,
    WeeklyMomentum,
    WeeklyReversal,
    build_strategy,
)
from kite_trader.weekly.strategies import indicators as ind

ROOT = Path(__file__).resolve().parents[1]
DAYS = [d for d in (date(2024, 1, 1) + timedelta(days=i) for i in range(420)) if d.weekday() < 5]


def series(
    closes: Sequence[float], volumes: Sequence[float] | None = None, days: Sequence[date] = DAYS
) -> Bars:
    """Open = previous close, high/low = +/-1% of the close."""
    vols = volumes if volumes is not None else [1000.0] * len(closes)
    out: list[Candle] = []
    prev = closes[0]
    for d, c, v in zip(days, closes, vols, strict=False):
        o, h, low = prev, max(prev, c) * 1.01, min(prev, c) * 0.99
        out.append(
            Candle(
                datetime.combine(d, time(0), tzinfo=IST),
                D(f"{o:.2f}"),
                D(f"{h:.2f}"),
                D(f"{low:.2f}"),
                D(f"{c:.2f}"),
                int(v),
            )
        )
        prev = c
    return bars_from_candles(out)


def panel(stocks: Mapping[str, Bars], index: Bars) -> DailyPanel:
    return DailyPanel(dict(stocks), index)


def trend(n: int, start: float = 100.0, step: float = 0.002) -> list[float]:
    return [start * (1 + step) ** i for i in range(n)]


N = len(DAYS)
UP_INDEX = series(trend(N))
DOWN_INDEX = series(trend(N, step=-0.002))


def last_friday() -> tuple[date, date]:
    """(a Friday decision day near the end of DAYS, the following Monday)."""
    fri = max(d for d in DAYS[:-5] if d.weekday() == 4)
    return fri, fri + timedelta(days=3)


# ------------------------------------------------------------------ indicators


RNG = np.random.default_rng(7)
RAND_CLOSE = 100 * np.cumprod(1 + RNG.normal(0, 0.02, N))
RAND = series(list(RAND_CLOSE), list(RNG.integers(500, 5000, N).astype(float)))

CAUSAL: dict[str, Callable[[Bars], FloatArr]] = {
    "sma": lambda b: ind.sma(b.close, 20),
    "pct_return": lambda b: ind.pct_return(b.close, 20),
    "volatility": lambda b: ind.volatility(b.close, 20),
    "atr": lambda b: ind.atr(b, 14),
    "rsi": lambda b: ind.rsi(b.close, 2),
    "week_start_close": ind.week_start_close,
    "week_avg_volume": ind.week_avg_volume,
    "prior_weeks_avg_volume": lambda b: ind.prior_weeks_avg_volume(b, 10),
}


@pytest.mark.parametrize("name", sorted(CAUSAL))
def test_indicators_are_causal(name: str) -> None:
    """Computing on the full history and reading row k == computing on rows 0..k."""
    fn = CAUSAL[name]
    full = fn(RAND)
    for k in (30, 77, 150, N - 1):
        cut = Bars(*(a[: k + 1] for a in RAND))  # type: ignore[arg-type]
        assert np.allclose(full[: k + 1], fn(cut), equal_nan=True), k


def test_indicator_values() -> None:
    x = np.array([1.0, 2, 3, 4, 5])
    assert np.isnan(ind.sma(x, 3)[1]) and ind.sma(x, 3)[4] == 4.0
    assert ind.pct_return(x, 2)[4] == pytest.approx(5 / 3 - 1)
    assert ind.rsi(x, 2)[4] == 100.0  # only gains
    assert ind.rsi(x[::-1].copy(), 2)[4] == 0.0  # only losses
    week = [date(2024, 1, 1) + timedelta(days=i) for i in (0, 1, 2, 7, 8)]  # Mon-Wed, Mon-Tue
    b = series([10, 11, 12, 13, 14], [100, 200, 300, 400, 600], days=week)
    assert list(ind.week_start_close(b)[3:]) == [12.0, 12.0]  # last close before the week
    assert list(ind.week_avg_volume(b)) == [100, 150, 200, 400, 500]
    assert ind.prior_weeks_avg_volume(b, 1)[4] == 200.0  # last complete week's daily avg


# ------------------------------------------------------------------ signal levels


def test_entry_signal_levels() -> None:
    tick = D("0.05")
    s = EntrySignal("X", 1, stop_distance=3.33, target_distance=6.66)
    assert s.levels(D("100"), tick) == (D("96.65"), D("106.70"))  # stop down, target up
    # nearer of a level and a distance
    s = EntrySignal("X", 1, stop_distance=2, target_distance=3, target_level=102.5)
    assert s.levels(D("100"), tick) == (D("98.00"), D("102.50"))
    s = EntrySignal("X", 1, stop_distance=2, target_distance=3, target_level=110)
    assert s.levels(D("100"), tick) == (D("98.00"), D("103.00"))
    # level below the entry, or nearer than the minimum distance: skip
    assert EntrySignal("X", 1, stop_distance=2, target_level=99).levels(D("100"), tick) is None
    near = EntrySignal("X", 1, stop_distance=2, target_level=102, min_target_distance=2.4)
    assert near.levels(D("100"), tick) is None
    assert EntrySignal("X", 1, stop_distance=0, target_distance=1).levels(D("100"), tick) is None


# ------------------------------------------------------------------ strategies


def test_weekly_momentum_ranks_filters_and_sizes_exits() -> None:
    fri, mon = last_friday()
    k = DAYS.index(fri) + 1
    vols = [3000.0 if k - 5 <= i < k else 1000.0 for i in range(N)]  # surge in fri's week
    fast = series(trend(N, step=0.004), vols)
    smooth = series([100 * 1.003**i * (1 + 0.004 * (i % 2)) for i in range(N)], vols)
    quiet = series(trend(N, step=0.004))  # no volume surge
    falling = series(trend(N, step=-0.003), vols)  # below its 20-day SMA
    stocks = {"FAST": fast, "SMOOTH": smooth, "QUIET": quiet, "FALL": falling}
    p = panel(stocks, UP_INDEX)
    week = next(w for w in weeks_from_dates(DAYS) if w.first == mon)
    sigs = WeeklyMomentum().decide(DecisionView(p, fri), mon, week)
    assert [s.symbol for s in sigs] == ["FAST", "SMOOTH"]  # top 2 by return / volatility
    assert sigs[0].score > sigs[1].score
    atr = ind.atr(fast, 14)[k - 1]
    assert sigs[0].stop_distance == pytest.approx(1.5 * atr)
    assert sigs[0].target_distance == pytest.approx(2 * 1.5 * atr)
    # market filter: NIFTY below its 50-day SMA -> nothing
    assert WeeklyMomentum().decide(DecisionView(panel(stocks, DOWN_INDEX), fri), mon, week) == []
    # only the first session of the week
    assert WeeklyMomentum().decide(DecisionView(p, mon), mon + timedelta(1), week) == []


def test_weekly_reversal_picks_uptrend_losers_and_sets_the_pre_drop_target() -> None:
    fri, mon = last_friday()
    k = DAYS.index(fri)  # last week's rows: k-4 .. k

    def dropper(drop: float, step: float = 0.002) -> Bars:
        c = trend(N, step=step)
        for i in range(k - 4, N):
            c[i] = c[k - 5] * (1 - drop) if i <= k else c[i]
        return series(c)

    stocks = {
        "DIP5": dropper(0.05),
        "DIP8": dropper(0.08),
        "CRASH": dropper(0.15),  # > 12%: likely news, skipped
        "DOWNTREND": dropper(0.09, step=-0.002),  # below its 200-day SMA
        "DIP3": dropper(0.03),
        "FLAT1": series(trend(N)),
        "FLAT2": series(trend(N)),
    }
    p = panel(stocks, UP_INDEX)
    week = next(w for w in weeks_from_dates(DAYS) if w.first == mon)
    sigs = WeeklyReversal().decide(DecisionView(p, fri), mon, week)
    assert [s.symbol for s in sigs] == ["DIP8", "DIP5"]  # most oversold first, top 2
    base = float(stocks["DIP8"].close[k - 5])  # close before last week = 2 Fridays ago
    assert sigs[0].target_level == pytest.approx(base)
    atr = ind.atr(stocks["DIP8"], 14)[k]
    assert sigs[0].stop_distance == pytest.approx(atr)
    assert sigs[0].target_distance == pytest.approx(1.5 * atr)
    # DIP3 is 5th worst after CRASH/DOWNTREND/DIP8/DIP5, but top_n = 2
    three = WeeklyReversal(top_n=3).decide(DecisionView(p, fri), mon, week)
    assert [s.symbol for s in three] == ["DIP8", "DIP5", "DIP3"]


def test_midweek_pullback_signals_and_target_minimum() -> None:
    tue = max(d for d in DAYS[:-5] if d.weekday() == 1)
    k = DAYS.index(tue)
    c = trend(N, step=0.003)
    c[k - 1] = c[k - 2] * 0.97
    c[k] = c[k - 1] * 0.97  # two down days: RSI(2) near 0, still above the 200-day SMA
    dip = series(c)
    p = panel({"DIP": dip, "STEADY": series(trend(N, step=0.003))}, UP_INDEX)
    week = next(w for w in weeks_from_dates(DAYS) if tue in w.days)
    wed = tue + timedelta(days=1)
    (s,) = MidweekPullback().decide(DecisionView(p, tue), wed, week)
    assert s.symbol == "DIP" and s.target_level == pytest.approx(ind.sma(dip.close, 5)[k])
    assert s.min_target_distance == pytest.approx(1.2 * s.stop_distance)
    assert ind.rsi(dip.close, 2)[k] < 10
    # the 5-day SMA sits ~3-4% above; with a 1.5 x ATR stop of ~3% the 1.2R minimum
    # decides whether the trade is taken at a given entry
    entry = D(f"{c[k]:.2f}")
    expected_ok = (s.target_level or 0) - float(entry) >= 1.2 * s.stop_distance
    assert (s.levels(entry, D("0.05")) is not None) == expected_ok
    assert (
        MidweekPullback().decide(DecisionView(panel({"DIP": dip}, DOWN_INDEX), tue), wed, week)
        == []
    )


# ------------------------------------------------------------------ registry / config


def test_registry_builds_from_weekly_yaml_and_validates_params() -> None:
    cfg = load_weekly_settings(ROOT / "config" / "weekly.yaml")
    assert set(cfg.strategies) == set(REGISTRY)
    for name, params in cfg.strategies.items():
        s = build_strategy(name, params)
        assert s.name == name
    m = build_strategy("weekly_momentum", cfg.strategies["weekly_momentum"], {"top_n": "3"})
    assert isinstance(m, WeeklyMomentum) and m.top_n == 3 and m.stop_atr == 1.5
    with pytest.raises(ValueError, match="unknown params"):
        build_strategy("weekly_reversal", {"nope": 1})
    with pytest.raises(ValueError, match="whole number"):
        build_strategy("weekly_reversal", {"top_n": 1.5})
    with pytest.raises(ValueError, match="unknown strategy"):
        build_strategy("nope")


# ------------------------------------------------------------------ target lock switch


def test_target_lock_off_keeps_entering_after_the_target() -> None:
    from tests.test_weekly_backtest import MON, TUE, Scripted, make_panel, sig  # noqa: PLC0415

    flat_panel = make_panel({"AAA": {MON: ("100", "106", "100", "105")}})
    plan = {MON: [sig("AAA")], TUE: [sig("CCC")]}
    holidays = [date(2025, 3, 14)]

    def run(lock: bool) -> set[str]:
        cfg = WeeklySettings(
            market_holidays=holidays,
            backtest=WeeklyBacktestSettings(slippage_pct=D(0), target_lock=lock),
        )
        bt = WeeklyBacktester(flat_panel, [Scripted(plan)], cfg)
        week = next(w for w in bt.all_weeks if w.monday == MON)
        return {t.symbol for t in bt.run_week(week)[1]}

    assert run(True) == {"AAA"}
    assert run(False) == {"AAA", "CCC"}
