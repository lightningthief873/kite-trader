"""Event study: detectors, forward returns / excursions, contexts, summary, end to end."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date, datetime, time, timedelta
from decimal import Decimal as D
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kite_trader.config import ConfigError, StrategyConfig, UniverseSettings, load_settings
from kite_trader.data.history_store import HistoryStore
from kite_trader.data.indicators import vwap_bands
from kite_trader.models import Candle
from kite_trader.research.event_study import (
    LONG,
    NIFTY_DOWN,
    NIFTY_NA,
    NIFTY_UP,
    SHORT,
    DayBars,
    DayContext,
    EventFilters,
    GapFillParams,
    GapGoParams,
    NiftyDay,
    OpeningDriveParams,
    OrbParams,
    RsPullbackParams,
    StudyConfig,
    StudyInputs,
    Times,
    VwapStretchParams,
    day_contexts,
    day_features,
    detect_gap_fill,
    detect_gap_go,
    detect_opening_drive,
    detect_orb,
    detect_rs_pullback,
    detect_vwap_stretch,
    format_report,
    load_daily_frame,
    load_minute_frame,
    load_study_config,
    measure,
    nifty_days,
    nifty_direction,
    resolve_events,
    rs_selection,
    run_study,
    summarize,
    vwap_and_std,
    write_outputs,
)
from kite_trader.utils.clock import IST

DAY = date(2026, 11, 30)  # Monday
T = Times(session_open=555, or_end=570, win_start=570, win_end=615)  # 09:15 / 09:30 / 10:15
Row = tuple[float, float, float, float, float]  # o, h, l, c, v


def bars(rows: Sequence[Row], start_minute: int = 555) -> DayBars:
    a = np.array(rows, dtype=np.float64).reshape(-1, 5)
    return DayBars(
        day=DAY,
        minute=np.arange(start_minute, start_minute + len(a), dtype=np.int64),
        open=a[:, 0].copy(),
        high=a[:, 1].copy(),
        low=a[:, 2].copy(),
        close=a[:, 3].copy(),
        volume=a[:, 4].copy(),
    )


def flat(n: int, price: float = 100.0, wick: float = 0.5, v: float = 1000.0) -> list[Row]:
    return [(price, price + wick, price - wick, price, v)] * n


def cfg_with(**kw: object) -> StudyConfig:
    return StudyConfig.model_validate({"events": [{"name": "orb", "kind": "orb_breakout"}], **kw})


# ------------------------------------------------------------------ measure


def test_measure_long_forward_returns_and_excursions() -> None:
    # entry candle 0 closes at 100; candles 1.. rise 1 per minute; highs +0.5, lows -0.5
    rows: list[Row] = [(100, 100, 100, 100, 1)]
    rows += [(100 + k - 1, 100 + k + 0.5, 100 + k - 1.5, 100 + k, 1) for k in range(1, 70)]
    b = bars(rows)
    o = measure(b, 0, LONG, horizons=[5, 60], excursion_minutes=60)
    assert o is not None
    assert o.entry == 100
    assert o.returns[0] == pytest.approx(5.0)  # candle 5 closes at 105 (entry + 5 min)
    assert o.returns[1] == pytest.approx(60.0)
    assert o.mfe == pytest.approx(60.5)  # max high over candles 1..60
    assert o.mae == pytest.approx(-0.5)  # candle 1 low 99.5


def test_measure_short_is_mirrored() -> None:
    rows: list[Row] = [(100, 100, 100, 100, 1), *[(100, 101, 98, 99, 1)] * 10]
    o = measure(bars(rows), 0, SHORT, horizons=[5], excursion_minutes=5)
    assert o is not None
    assert o.returns[0] == pytest.approx(1.0)
    assert o.mfe == pytest.approx(2.0)
    assert o.mae == pytest.approx(-1.0)


def test_measure_nan_past_end_of_data_and_next_open_entry() -> None:
    rows: list[Row] = [(100, 100, 100, 100, 1), (102, 103, 101, 103, 1), (103, 104, 102, 104, 1)]
    b = bars(rows)
    o = measure(b, 0, LONG, horizons=[1, 2, 5], excursion_minutes=60, entry_price="next_open")
    assert o is not None
    assert o.entry == 102
    assert o.returns[0] == pytest.approx((103 - 102) / 102 * 100)
    assert o.returns[1] == pytest.approx((104 - 102) / 102 * 100)
    assert math.isnan(o.returns[2])
    assert math.isnan(o.mfe) and math.isnan(o.mae)  # 60-min window incomplete
    assert (
        measure(b, 2, LONG, horizons=[1], excursion_minutes=1, entry_price="next_open") is None
    )  # no next candle


def test_measure_uses_last_candle_before_a_gap_in_data() -> None:
    b = bars([(100, 100, 100, 100, 1), (100, 101, 99, 101, 1)])
    gappy = DayBars(
        DAY,
        np.array([570, 571, 580], dtype=np.int64),
        np.array([100.0, 100.0, 110.0]),
        np.array([100.0, 101.0, 110.0]),
        np.array([100.0, 99.0, 110.0]),
        np.array([100.0, 101.0, 110.0]),
        np.array([1.0, 1.0, 1.0]),
    )
    o = measure(gappy, 0, LONG, horizons=[5], excursion_minutes=60)
    assert o is not None and o.returns[0] == pytest.approx(1.0)  # 09:31 close carries
    assert len(b) == 2


# ------------------------------------------------------------------ ORB


def orb_day(breakout_at: int = 20, close: float = 103.0) -> list[Row]:
    """OR 98-102 (09:15-09:29), quiet until ``breakout_at`` minutes after 09:15."""
    rows = [(100.0, 102.0, 98.0, 100.0, 3000.0)] * 15
    rows += flat(breakout_at - 15)
    rows.append((101.0, close + 0.2, 100.5, close, 2000.0))
    rows += flat(80, close)
    return rows


def test_orb_first_breakout_in_window() -> None:
    hits = detect_orb(bars(orb_day()), DayContext(), OrbParams(), T)
    assert hits == [(20, LONG)]  # 09:35 candle


def test_orb_ignores_breakouts_outside_the_window() -> None:
    # 10:15 candle starts at minute 615 -> closes 10:16, outside 09:30-10:15
    assert detect_orb(bars(orb_day(breakout_at=60)), DayContext(), OrbParams(), T) == []
    # 10:14 candle closes exactly at 10:15: inside
    assert detect_orb(bars(orb_day(breakout_at=59)), DayContext(), OrbParams(), T) == [(59, LONG)]


def test_orb_filters_buffer_and_direction() -> None:
    b = bars(orb_day(close=102.04))
    assert detect_orb(b, DayContext(), OrbParams(entry_buffer_pct=0.05), T) == []
    assert detect_orb(b, DayContext(), OrbParams(), T) == [(20, LONG)]
    assert detect_orb(b, DayContext(), OrbParams(direction="short"), T) == []
    # range 4/100 = 4% > 1.5% max
    assert detect_orb(b, DayContext(), OrbParams(max_range_pct=1.5), T) == []
    # first-15 volume 45k vs 30k average = 1.5x
    assert detect_orb(
        b, DayContext(avg_first15_volume=30_000), OrbParams(min_relative_volume=1.5), T
    )
    assert not detect_orb(
        b, DayContext(avg_first15_volume=40_000), OrbParams(min_relative_volume=1.5), T
    )
    assert not detect_orb(b, DayContext(), OrbParams(min_relative_volume=1.0), T)  # no baseline
    assert not detect_orb(b, DayContext(atr_pct=1.0), OrbParams(min_atr_pct=1.5), T)


def test_orb_fresh_crossings_respect_max_per_day() -> None:
    rows = orb_day()
    rows[25] = (100.0, 101.0, 99.0, 100.0, 1000.0)  # back inside
    rows[26] = (100.0, 103.5, 100.0, 103.0, 1000.0)  # second fresh breakout
    rows = rows[:27] + flat(80, 100.0)
    hits = detect_orb(bars(rows), DayContext(), OrbParams(), T)
    assert hits[:2] == [(20, LONG), (26, LONG)]
    assert len([h for h in hits if h[1] == LONG]) == 2


# ------------------------------------------------------------------ VWAP


def test_vwap_and_std_match_indicator_formula() -> None:
    rows: list[Row] = [(100, 101, 99, 100, 10), (100, 103, 100, 102, 30), (102, 102, 98, 99, 20)]
    b = bars(rows)
    vw, std = vwap_and_std(b)
    idx = pd.DatetimeIndex(
        [datetime.combine(DAY, time(9, 15), tzinfo=IST) + timedelta(minutes=i) for i in range(3)]
    )
    df = pd.DataFrame(
        {"high": b.high, "low": b.low, "close": b.close, "volume": b.volume}, index=idx
    )
    ref = vwap_bands(df, 2.0)
    assert np.allclose(vw, ref["vwap"].to_numpy())
    assert np.allclose(std, ref["std"].to_numpy())


def stretch_day(close: float) -> list[Row]:
    """Zig-zag 99.5 / 100.5 (VWAP ~100, std ~0.5, lower band ~99), then a 09:35 candle
    whose low (98.0) pierces the band; afterwards wide candles that stay inside."""
    rows: list[Row] = []
    for i in range(20):
        c = 100.5 if i % 2 else 99.5
        rows.append((c, c + 0.05, c - 0.05, c, 1000.0))
    rows.append((99.8, 99.9, 98.0, close, 1000.0))
    rows += [(100.0, 100.4, 99.6, 100.0, 1000.0)] * 70
    return rows


def test_vwap_stretch_long_on_rejection_only() -> None:
    p = VwapStretchParams()
    assert detect_vwap_stretch(bars(stretch_day(99.7)), DayContext(), p, T) == [(20, LONG)]
    # closes at the low: below the band, no wick -> no rejection
    assert detect_vwap_stretch(bars(stretch_day(98.0)), DayContext(), p, T) == []
    loose = VwapStretchParams(require_rejection=False)
    assert detect_vwap_stretch(bars(stretch_day(98.0)), DayContext(), loose, T) == [(20, LONG)]


def test_vwap_stretch_gap_filter() -> None:
    p = VwapStretchParams(max_gap_pct=3.0)
    b = bars(stretch_day(99.7))
    assert detect_vwap_stretch(b, DayContext(prev_close=99.0), p, T) == [(20, LONG)]
    assert detect_vwap_stretch(b, DayContext(prev_close=90.0), p, T) == []  # 11% gap
    assert detect_vwap_stretch(b, DayContext(), p, T) == []  # unknown prev close


# ------------------------------------------------------------------ gaps


def gap_day(first15_close: float, later: Sequence[Row]) -> list[Row]:
    rows: list[Row] = [(102.0, 102.5, 101.5, 102.0, 1000.0)] * 14
    rows.append((102.0, 102.6, 101.4, first15_close, 1000.0))
    return rows + list(later)


def test_gap_go_up_breaks_first15_high() -> None:
    later = [*flat(3, 102.3, 0.1), (102.3, 102.9, 102.2, 102.8, 1000.0), *flat(70, 102.8)]
    b = bars(gap_day(102.3, later))
    ctx = DayContext(prev_close=100.0)  # gap +2%
    assert detect_gap_go(b, ctx, GapGoParams(), T) == [(18, LONG)]
    assert detect_gap_go(b, ctx, GapGoParams(min_gap_pct=2.5), T) == []
    # first 15 min closed below the open: not a GO day
    assert detect_gap_go(bars(gap_day(101.8, later)), ctx, GapGoParams(), T) == []


def test_gap_fill_up_fades_toward_prev_close() -> None:
    later = [(101.8, 101.9, 101.6, 101.7, 1000.0), (101.7, 101.7, 101.0, 101.1, 1000.0)]
    later += flat(70, 101.1, 0.05)
    b = bars(gap_day(101.8, later))
    ctx = DayContext(prev_close=100.0)
    assert detect_gap_fill(b, ctx, GapFillParams(), T) == [(16, SHORT)]
    # already filled by 09:30 (first-15 close below prev close)
    assert detect_gap_fill(bars(gap_day(99.9, later)), ctx, GapFillParams(), T) == []
    assert detect_gap_fill(b, DayContext(), GapFillParams(), T) == []  # no prev close


# ------------------------------------------------------------------ config


def test_resolve_events_inherits_settings_and_overrides() -> None:
    cfg = StudyConfig.model_validate(
        {
            "events": [
                {"name": "orb", "kind": "orb_breakout", "inherit": "orb"},
                {"name": "go", "kind": "gap_go", "inherit": "gap", "params": {"min_gap_pct": 1}},
            ]
        }
    )
    strategies = {
        "orb": StrategyConfig(
            scanner={"min_range_pct": D("0.4"), "target_range_multiple": D("1.0")},
            params={"entry_buffer_pct": D("0.05"), "stop_mode": "tightest"},
        ),
        "gap": StrategyConfig(
            scanner={"min_gap_pct": D("0.8")}, params={"go_entry_buffer_pct": D("0.1")}
        ),
    }
    orb, go = resolve_events(cfg, strategies)
    assert isinstance(orb.params, OrbParams)
    assert orb.params.min_range_pct == 0.4
    assert orb.params.entry_buffer_pct == 0.05
    assert isinstance(go.params, GapGoParams)
    assert go.params.min_gap_pct == 1.0  # explicit params win
    assert go.params.entry_buffer_pct == 0.1  # aliased from go_entry_buffer_pct
    assert [e.name for e in resolve_events(cfg, strategies, ["go"])] == ["go"]


def test_resolve_events_errors() -> None:
    def cfg(event: dict[str, object]) -> StudyConfig:
        return StudyConfig.model_validate({"events": [event]})

    with pytest.raises(ConfigError, match="unknown kind"):
        resolve_events(cfg({"name": "x", "kind": "nope"}), {})
    with pytest.raises(ConfigError, match="inherit"):
        resolve_events(cfg({"name": "x", "kind": "orb_breakout", "inherit": "orb"}), {})
    with pytest.raises(ConfigError, match="x"):
        resolve_events(cfg({"name": "x", "kind": "orb_breakout", "params": {"bogus": 1}}), {})
    with pytest.raises(ConfigError, match="unknown setups"):
        resolve_events(cfg({"name": "x", "kind": "orb_breakout"}), {}, ["y"])


def test_study_config_validation(tmp_path: Path) -> None:
    assert cfg_with(horizons=[60, 5, 5]).horizons == [5, 60]
    with pytest.raises(ValueError, match="quote times"):
        cfg_with(window={"start": "09:30", "end": 615})
    with pytest.raises(ValueError, match="duplicate"):
        StudyConfig.model_validate({"events": [{"name": "a", "kind": "orb_breakout"}] * 2})
    path = tmp_path / "e.yaml"
    path.write_text(
        "events: [{name: a, kind: orb_breakout}]\nwindow: {start: '09:30', end: '10:00'}"
    )
    assert load_study_config(path).window.end == time(10, 0)
    path.write_text("- not a mapping")
    with pytest.raises(ConfigError):
        load_study_config(path)


def test_shipped_event_file_resolves_against_shipped_settings() -> None:
    root = Path(__file__).resolve().parents[1]
    settings = load_settings(root / "config" / "settings.yaml", env_path=None)
    cfg = load_study_config(root / "config" / "event_study.yaml")
    names = [e.name for e in resolve_events(cfg, settings.strategies)]
    assert names[:4] == ["orb", "vwap_stretch", "gap_go", "gap_fill"]


# ------------------------------------------------------------------ contexts / nifty


def test_day_contexts_use_only_prior_days_and_apply_universe() -> None:
    days = [date(2026, 11, 1) + timedelta(days=i) for i in range(25)]
    daily = pd.DataFrame(
        {
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": [100.0 + i for i in range(25)],
            "volume": 1_000_000.0,
        },
        index=pd.Index(days, name="day"),
    )
    minute = pd.DataFrame(
        {
            "day": [days[20], days[21]],
            "minute": [555, 555],
            "volume": [500.0, 700.0],
        }
    )
    uni = UniverseSettings(min_avg_traded_value_cr=D("0"))
    ctx = day_contexts(daily, minute, [days[0], days[21], days[22]], uni)
    assert not ctx[days[0]].tradable and math.isnan(ctx[days[0]].prev_close)
    assert ctx[days[21]].prev_close == 120.0  # the day before, never the day itself
    assert ctx[days[21]].avg_first15_volume == 500.0
    assert ctx[days[22]].avg_first15_volume == 600.0
    assert ctx[days[22]].tradable
    strict = UniverseSettings(min_avg_traded_value_cr=D("1000"))
    assert not day_contexts(daily, minute, [days[22]], strict)[days[22]].tradable
    off = day_contexts(daily, minute, [days[0]], strict, apply_universe=False)
    assert off[days[0]].tradable


def test_nifty_direction_vs_prev_close_and_open() -> None:
    d1, d2, d3 = date(2026, 11, 27), date(2026, 11, 30), date(2026, 12, 1)
    minute = pd.DataFrame(
        {
            "day": [d1, d1, d2, d2, d3],
            "minute": [569, 929, 555, 569, 600],
            "open": [100.0, 100.0, 101.0, 101.0, 99.0],
            "close": [100.0, 100.0, 101.0, 99.5, 99.0],
        }
    )
    got = nifty_direction(minute, None)
    assert got[d1] == NIFTY_NA  # no previous day
    assert got[d2] == NIFTY_DOWN  # 09:29 close 99.5 < prev 100
    assert got[d3] == NIFTY_NA  # no candle before 09:30
    official = pd.DataFrame({"close": [99.0]}, index=pd.Index([d1]))
    assert nifty_direction(minute, official)[d2] == NIFTY_UP  # official close 99 wins
    assert nifty_direction(minute, None, reference="open")[d2] == NIFTY_DOWN


# ------------------------------------------------------------------ summary


def test_summarize_stats_and_splits() -> None:
    cfg = cfg_with(horizons=[5], cost_hurdle_pct=0.15)
    ev = pd.DataFrame(
        {
            "setup": ["orb"] * 4,
            "symbol": ["A", "B", "A", "B"],
            "date": ["2026-10-01", "2026-10-01", "2026-11-02", "2026-11-03"],
            "year": ["2026"] * 4,
            "month": ["2026-10", "2026-10", "2026-11", "2026-11"],
            "side": ["LONG", "SHORT", "LONG", "LONG"],
            "nifty_0930": ["up", "up", "down", "up"],
            "ret_5m": [0.4, -0.2, 0.1, float("nan")],
            "mfe_60m": [0.5, 0.1, 0.2, 0.3],
            "mae_60m": [-0.1, -0.3, 0.0, -0.2],
        }
    )
    s = summarize(ev, cfg, ["orb", "empty"])
    overall = s[(s.setup == "orb") & (s.split == "all")].iloc[0]
    assert overall["n"] == 4 and overall["days"] == 3
    assert overall["mean_5m"] == pytest.approx(0.1)
    assert overall["median_5m"] == pytest.approx(0.1)
    assert overall["pct_pos_5m"] == pytest.approx(200 / 3)
    assert overall["net_5m"] == pytest.approx(-0.05)
    assert overall["days_pos_5m"] == 0.0  # day means 0.1, 0.1 (one all-NaN day dropped)
    loose = summarize(ev, cfg_with(horizons=[5], cost_hurdle_pct=0.05), ["orb"])
    assert loose.iloc[0]["days_pos_5m"] == 100.0
    assert overall["mfe_60m_mean"] == pytest.approx(0.275)
    groups = s[s.setup == "orb"].set_index(["split", "group"])["n"].to_dict()
    assert groups[("month", "2026-10")] == 2
    assert groups[("year", "2026")] == 4
    assert groups[("nifty_0930", "up")] == 3
    assert groups[("side", "SHORT")] == 1
    empty = s[s.setup == "empty"]
    assert list(empty["n"]) == [0] and math.isnan(empty.iloc[0]["mean_5m"])
    events = resolve_events(cfg_with(), {})
    text = format_report(s, cfg, events)
    assert "net+5m pos/d+" in text and "2026-10*" in text  # 2 < 30 events: thin
    assert "-- year" in text


# ------------------------------------------------------------------ end to end


def _candles(day: date, rows: Sequence[Row]) -> list[Candle]:
    start = datetime.combine(day, time(9, 15), tzinfo=IST)
    return [
        Candle(start + timedelta(minutes=i), D(str(o)), D(str(h)), D(str(lo)), D(str(c)), int(v))
        for i, (o, h, lo, c, v) in enumerate(rows)
    ]


def test_run_study_end_to_end(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path)
    days = [date(2026, 11, 2) + timedelta(days=i) for i in range(5)]
    candles: list[Candle] = []
    for d in days[:-1]:
        candles += _candles(d, flat(120))
    candles += _candles(days[-1], orb_day())
    store.write(store.minute_path("INFY", date(2026, 11, 1)), candles)
    nifty = {days[-1]: NiftyDay(open=100.0, close_0930=101.0, prev_close=99.0)}
    cfg = cfg_with(apply_universe=False)
    events = resolve_events(cfg, {})
    df = run_study(
        store, StudyInputs(["INFY", "MISSING"], UniverseSettings()), cfg, events, nifty=nifty
    )
    assert len(df) == 1
    row = df.iloc[0]
    assert (row["symbol"], row["date"], row["signal_time"], row["side"]) == (
        "INFY",
        "2026-11-06",
        "09:36",
        "LONG",
    )
    assert row["nifty_0930"] == NIFTY_UP
    assert row["year"] == "2026"
    assert row["ret_5m"] == pytest.approx(0.0)  # flat at 103 after the breakout
    assert row["mfe_60m"] == pytest.approx(0.5 / 103 * 100)
    # date range filter
    none = run_study(store, StudyInputs(["INFY"], UniverseSettings()), cfg, events, end=days[-2])
    assert none.empty
    # minute frame / daily fallback round-trip through Parquet
    mf = load_minute_frame(store, "INFY")
    assert len(mf) == len(candles) and mf["minute"].iloc[0] == 555
    daily = load_daily_frame(store, "INFY", mf)
    assert list(daily.index) == days and daily["close"].iloc[-1] == 103.0
    summary = summarize(df, cfg, ["orb"])
    paths = write_outputs(df, summary, "report", tmp_path / "out")
    assert all(p.exists() for p in paths)


# ------------------------------------------------------------------ NIFTY / filters


def test_nifty_day_returns_direction_and_open_move() -> None:
    nd = NiftyDay(open=100.0, close_0930=101.0, prev_close=102.0)
    assert nd.ret("prev_close") == pytest.approx((101 / 102 - 1) * 100)
    assert nd.ret("open") == pytest.approx(1.0)
    assert nd.direction("prev_close") == NIFTY_DOWN
    assert nd.direction("open") == NIFTY_UP
    assert nd.open_move == pytest.approx(1.0)
    unknown = NiftyDay(open=100.0)
    assert math.isnan(unknown.ret("open")) and unknown.direction("open") == NIFTY_NA


def test_nifty_days_levels() -> None:
    d1, d2 = date(2026, 11, 27), date(2026, 11, 30)
    minute = pd.DataFrame(
        {
            "day": [d1, d1, d2, d2, d2],
            "minute": [555, 929, 554, 555, 569],
            "open": [100.0, 100.0, 90.0, 101.0, 101.0],
            "close": [100.0, 98.0, 90.0, 101.0, 102.5],
        }
    )
    got = nifty_days(minute, None)
    assert got[d2] == NiftyDay(open=101.0, close_0930=102.5, prev_close=98.0)  # 09:14 ignored
    assert math.isnan(got[d1].prev_close)


def test_event_filters() -> None:
    up_day = DayContext(nifty_0930=NIFTY_UP, nifty_open_move=12.5)
    assert EventFilters().passes(SHORT, DayContext())
    assert EventFilters(side="long").passes(LONG, up_day)
    assert not EventFilters(side="long").passes(SHORT, up_day)
    assert EventFilters(nifty_0930="up").passes(SHORT, up_day)
    assert not EventFilters(nifty_0930="down").passes(LONG, up_day)
    aligned = EventFilters(nifty_open_move="aligned")
    assert aligned.passes(LONG, up_day) and not aligned.passes(SHORT, up_day)
    assert EventFilters(nifty_open_move="against").passes(SHORT, up_day)
    assert not aligned.passes(LONG, DayContext())  # unknown NIFTY move
    assert not aligned.passes(LONG, DayContext(nifty_open_move=0.0))  # flat


def test_filters_apply_before_max_per_day(tmp_path: Path) -> None:
    """A short breakout first, then a long one: an 'aligned' filter on an up day keeps the
    long, which becomes the first (and only) event."""
    rows = orb_day()
    rows[17] = (99.0, 99.5, 97.0, 97.5, 1000.0)  # 09:32 short breakout
    rows[18] = (98.0, 100.0, 98.0, 100.0, 1000.0)  # back inside
    store = HistoryStore(tmp_path)
    store.write(store.minute_path("INFY", DAY.replace(day=1)), _candles(DAY, rows))
    cfg = StudyConfig.model_validate(
        {
            "apply_universe": False,
            "events": [
                {"name": "plain", "kind": "orb_breakout"},
                {
                    "name": "aligned",
                    "kind": "orb_breakout",
                    "filters": {"nifty_open_move": "aligned"},
                },
            ],
        }
    )
    nifty = {DAY: NiftyDay(open=100.0, close_0930=100.4, prev_close=100.0)}
    df = run_study(
        store,
        StudyInputs(["INFY"], UniverseSettings()),
        cfg,
        resolve_events(cfg, {}),
        nifty=nifty,
    )
    got = {r.setup: (r.side, r.signal_time) for r in df.itertuples()}
    assert got == {"plain": ("SHORT", "09:33"), "aligned": ("LONG", "09:36")}


# ------------------------------------------------------------------ opening drive


def drive_day(close15: float, breakout: float = 104.5, v: float = 3000.0) -> list[Row]:
    """09:15-09:29 range 100-104, the 09:29 candle closing at ``close15``."""
    rows: list[Row] = [(100.0, 104.0, 100.0, 102.0, v)] * 14
    rows.append((102.0, 104.0, 101.0, close15, v))
    rows += flat(5, close15, 0.1)
    rows.append((close15, breakout + 0.2, close15, breakout, 1000.0))  # 09:35
    return rows + flat(70, breakout)


def test_opening_drive_long() -> None:
    ctx = DayContext(avg_first15_volume=20_000)  # 45k / 20k = 2.25x
    p = OpeningDriveParams()
    assert detect_opening_drive(bars(drive_day(103.5)), ctx, p, T) == [(20, LONG)]
    assert detect_opening_drive(bars(drive_day(103.0)), ctx, p, T) == []  # 75% of range
    assert (
        detect_opening_drive(bars(drive_day(103.5)), DayContext(avg_first15_volume=30_000), p, T)
        == []
    )
    assert detect_opening_drive(bars(drive_day(103.5)), DayContext(), p, T) == []  # no baseline
    assert detect_opening_drive(bars(drive_day(103.5, breakout=103.9)), ctx, p, T) == []


def test_opening_drive_short_mirror() -> None:
    ctx = DayContext(avg_first15_volume=20_000)
    rows = drive_day(100.5, breakout=99.5)
    both = OpeningDriveParams(direction="both")
    assert detect_opening_drive(bars(rows), ctx, both, T) == [(20, SHORT)]
    assert detect_opening_drive(bars(rows), ctx, OpeningDriveParams(), T) == []  # long only


# ------------------------------------------------------------------ RS leader pullback


def pullback_day() -> list[Row]:
    """VWAP ~100 before 09:30 (lows touch it then: must be ignored), then above it,
    a 09:35 candle that touches VWAP and closes below, and a 09:36 close back above."""
    rows = flat(15, 100.0)
    rows += [(101.0, 101.2, 100.6, 101.0, 1000.0)] * 5
    rows.append((101.0, 101.0, 99.9, 100.0, 1000.0))  # 09:35: touch, close below VWAP
    rows.append((100.0, 101.0, 100.0, 100.9, 1000.0))  # 09:36: back above VWAP
    return rows + [(100.9, 101.0, 100.8, 100.9, 1000.0)] * 70


def test_rs_pullback_first_reclaim_after_touch() -> None:
    b = bars(pullback_day())
    vw, _ = vwap_and_std(b)
    assert b.low[20] <= vw[20] and b.close[20] < vw[20] and b.close[21] > vw[21]
    assert detect_rs_pullback(b, DayContext(selected_side=LONG), RsPullbackParams(), T) == [
        (21, LONG)
    ]
    assert detect_rs_pullback(b, DayContext(), RsPullbackParams(), T) == []  # not selected


def test_rs_pullback_short_mirror() -> None:
    mirrored = [(200 - o, 200 - lo, 200 - h, 200 - c, v) for o, h, lo, c, v in pullback_day()]
    b = bars(mirrored)
    ctx = DayContext(selected_side=SHORT)
    assert detect_rs_pullback(b, ctx, RsPullbackParams(), T) == [(21, SHORT)]


def test_rs_selection_ranks_relative_strength() -> None:
    d = DAY
    rets = {"A": 3.0, "B": 2.0, "C": 1.0, "D": 0.6, "E": -1.0, "F": -2.0, "G": 5.0, "H": 4.0}
    rows = [
        {
            "symbol": s,
            "day": d,
            "tradable": s != "H",  # H is strongest after G but not tradable
            "or_candles": 15,
            "rvol": 1.0 if s == "G" else 2.5,  # G is strongest but on normal volume
            "ret_prev_close": r,
            "ret_open": 0.0,
        }
        for s, r in rets.items()
    ]
    feats = pd.DataFrame(rows)
    nifty = {d: NiftyDay(open=100.0, close_0930=100.5, prev_close=100.0)}  # NIFTY +0.5%
    sel = rs_selection(feats, nifty, RsPullbackParams(top_n=2))
    assert sel == {("A", d): LONG, ("B", d): LONG, ("F", d): SHORT, ("E", d): SHORT}
    # top 5 leaders need RS > 0: only A, B, C, D (D = +0.1) qualify
    wide = rs_selection(feats, nifty, RsPullbackParams(top_n=5, direction="long"))
    assert sorted(s for (s, _), side in wide.items() if side == LONG) == ["A", "B", "C", "D"]
    assert rs_selection(feats, {}, RsPullbackParams()) == {}  # no NIFTY data: no ranking


def test_day_features() -> None:
    minute = pd.DataFrame(
        {
            "day": [DAY] * 3,
            "minute": [555, 569, 600],
            "open": [100.0, 101.0, 110.0],
            "close": [101.0, 102.0, 110.0],
            "volume": [1000.0, 2000.0, 9.0],
        }
    )
    ctx = {DAY: DayContext(prev_close=98.0, avg_first15_volume=1500.0)}
    f = day_features("X", minute, ctx, T).iloc[0]
    assert f["or_candles"] == 2 and f["rvol"] == pytest.approx(2.0)
    assert f["ret_prev_close"] == pytest.approx((102 / 98 - 1) * 100)
    assert f["ret_open"] == pytest.approx(2.0)


def test_run_study_cross_sectional_end_to_end(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path)
    days = [date(2026, 11, 2) + timedelta(days=i) for i in range(5)]
    for sym in ("A", "B"):
        candles: list[Candle] = []
        for d in days[:-1]:
            candles += _candles(d, flat(120))  # 15k first-15 volume baseline
        last = [(r[0], r[1], r[2], r[3], 3000.0) for r in pullback_day()[:15]] if sym == "A" else []
        today = (last + pullback_day()[15:]) if sym == "A" else flat(120)
        candles += _candles(days[-1], today)
        store.write(store.minute_path(sym, date(2026, 11, 1)), candles)
    nifty = {days[-1]: NiftyDay(open=100.0, close_0930=99.8, prev_close=100.0)}  # -0.2%
    cfg = StudyConfig.model_validate(
        {
            "apply_universe": False,
            "events": [{"name": "rs", "kind": "rs_vwap_pullback", "params": {"top_n": 1}}],
        }
    )
    df = run_study(
        store,
        StudyInputs(["A", "B"], UniverseSettings()),
        cfg,
        resolve_events(cfg, {}),
        nifty=nifty,
    )
    # A: rvol 3x, RS 0 - (-0.2) = +0.2 -> leader. B: normal volume -> not ranked.
    assert [(r.symbol, r.side, r.signal_time) for r in df.itertuples()] == [("A", "LONG", "09:37")]
