"""Battery data pipeline: universe CSV + resolution, point-in-time eligibility, the
liquidity subset, index lookup, download chunk boundaries and resumability, the 5/15-min
resampler with 1-minute stop/target ordering, and the QA helpers. No network."""

from __future__ import annotations

import itertools
import os
from datetime import date, datetime, time, timedelta
from decimal import Decimal as D
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from kite_trader.backtest.data_loader import (
    MAX_DAYS_PER_REQUEST,
    HistoryStore,
    month_file_complete,
)
from kite_trader.broker.base import BrokerError
from kite_trader.costs.slippage import SlippageModel, SlippageSettings
from kite_trader.models import Candle, Instrument
from kite_trader.research.battery import fastio
from kite_trader.research.battery.config import (
    BatteryDataSettings,
    BatterySettings,
    IndexSpec,
    UniverseRules,
    load_battery_settings,
)
from kite_trader.research.battery.data import BatteryData
from kite_trader.research.battery.download import (
    MinuteDownloader,
    minute_requests,
    minute_start,
    plan_daily,
    plan_minute,
    resolve_indices,
)
from kite_trader.research.battery.holdout import HoldoutGuard, HoldoutLockedError
from kite_trader.research.battery.qa import (
    QAInputs,
    daily_coverage,
    eligibility_by_year,
    minute_coverage,
    render,
    session_minutes,
    session_segments,
    thin_days,
)
from kite_trader.research.battery.universe import (
    Constituent,
    assemble,
    liquidity_tiers,
    load_index_csv,
    resolve_dated_universe,
    resolve_universe,
    stock_eligibility,
    top_n_mask,
)
from kite_trader.utils.clock import IST
from kite_trader.weekly.data import Bars, DailyStore

ROOT = Path(__file__).resolve().parents[1]
SLIP = SlippageSettings()
SLIP5 = SlippageSettings(median_window_days=5)


def bdays(start: date, n: int) -> list[date]:
    out: list[date] = []
    d = start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def bars(days: list[date], close: list[float], volume: list[float] | None = None) -> Bars:
    c = np.array(close, dtype=float)
    v = np.array(volume if volume is not None else [1e7] * len(days), dtype=float)
    return Bars(np.array(days, dtype=object), c.copy(), c * 1.01, c * 0.99, c, v)


# ------------------------------------------------------------------ config + universe CSV


def test_battery_yaml_data_block() -> None:
    d = load_battery_settings(ROOT / "config" / "battery.yaml").data
    assert d.constituents_csv == Path("data/static/nifty500.csv")
    assert d.series == ["EQ", "BE"] and d.calendar_index == "NIFTY 500"
    assert d.universe.min_history_days == 252 and d.universe.min_price == D("20")
    assert d.universe.top_liquid_n == 200 and d.minute_months == 24
    keys = [i.key for i in d.indices]
    assert keys[:2] == ["NIFTY 50", "NIFTY 500"] and len(keys) == 6
    with pytest.raises(ValueError, match="calendar_index"):
        BatteryDataSettings(calendar_index="NIFTY 999")


def test_official_nifty500_csv_is_installed() -> None:
    rows = load_index_csv(ROOT / "data" / "static" / "nifty500.csv")
    assert len(rows) == 500
    assert {r.series for r in rows} <= {"EQ", "BE", "RR"}


def test_load_index_csv_and_resolution(tmp_path: Path) -> None:
    p = tmp_path / "n500.csv"
    p.write_text(
        "﻿Company Name,Industry,Symbol,Series,ISIN Code\n"
        "Alpha Ltd.,IT,ALPHA,EQ,X1\n"
        "Beta Ltd.,Telecom,BETA,BE,X2\n"
        "Gamma Ltd.,Telecom,GAMMA,BE,X3\n"
        "Some REIT,Realty,REIT1,RR,X4\n"
        "Gone Ltd.,IT,GONE,EQ,X5\n"
        "Alpha Ltd.,IT,ALPHA,EQ,X1\n",  # duplicate row ignored
        encoding="utf-8",
    )
    rows = load_index_csv(p)
    assert [r.symbol for r in rows] == ["ALPHA", "BETA", "GAMMA", "REIT1", "GONE"]
    assert rows[1] == Constituent("BETA", "BE", "Beta Ltd.", "Telecom")
    dump = {
        "ALPHA": Instrument(1, "ALPHA"),
        "BETA-BE": Instrument(2, "BETA-BE", tick_size=D("0.01")),
        "GAMMA": Instrument(3, "GAMMA"),  # BE in the CSV but EQ on Kite
    }
    u = resolve_universe(rows, dump, ["EQ", "BE"])
    assert [(i.tradingsymbol, i.instrument_token) for i in u.instruments] == [
        ("ALPHA", 1),
        ("BETA", 2),  # cache key = NSE symbol, token of BETA-BE
        ("GAMMA", 3),
    ]
    assert u.kite_symbols["BETA"] == "BETA-BE" and u.instruments[1].tick_size == D("0.01")
    assert "series RR" in u.rejected["REIT1"] and "dump" in u.rejected["GONE"]


def test_resolve_dated_universe_renames_by_isin_and_lists_gaps() -> None:
    dated = [
        Constituent("ALPHA", "EQ", "Alpha Ltd.", isin="INE000A"),
        Constituent("OLDNAME", "EQ", "Renamed Ltd.", isin="INE000B"),  # renamed since
        Constituent("DELISTED", "EQ", "Delisted Ltd.", isin="INE000C"),
        Constituent("ORPHAN", "EQ", "Orphan Ltd.", isin="INE000D"),  # ISIN not in today's list
        Constituent("BROKEN", "EQ", "Broken Ltd.", isin="INE000E"),
    ]
    current = [
        Constituent("ALPHA", "EQ", isin="INE000A"),
        Constituent("NEWNAME", "EQ", isin="INE000B"),
        Constituent("ELSEWHERE", "EQ", isin="INE000D"),  # in today's list but not in the dump
    ]
    dump = {
        "ALPHA": Instrument(1, "ALPHA"),
        "NEWNAME": Instrument(2, "NEWNAME"),
        "BROKEN": Instrument(5, "BROKEN"),
    }
    du = resolve_dated_universe(
        dated, dump, ["EQ", "BE"], current=current, exclude={"BROKEN": "broken series"}
    )
    assert du.renamed == {"OLDNAME": "NEWNAME"}
    assert du.symbols == ["ALPHA", "NEWNAME"]  # cache keys = today's symbols
    assert {i.tradingsymbol: i.instrument_token for i in du.resolved.instruments} == {
        "ALPHA": 1,
        "NEWNAME": 2,
    }
    assert sorted(du.gaps) == ["DELISTED", "ORPHAN"]
    assert "INE000C" in du.gaps["DELISTED"] and "Delisted Ltd." in du.gaps["DELISTED"]
    # an excluded stock is a config exclusion, not a data gap
    assert "BROKEN" in du.resolved.rejected and "BROKEN" not in du.gaps
    assert "OLDNAME" not in du.resolved.rejected


def test_dated_constituents_csv_is_consistent() -> None:
    """The committed Dec-2024 list: 500 unique companies, ISIN on every row, EQ/BE only,
    and wired into config/battery.yaml."""
    cfg = load_battery_settings(ROOT / "config" / "battery.yaml")
    (d,) = [d for d in cfg.data.dated_constituents if d.key == "nifty500_2024-12-31"]
    assert d.as_of == date(2024, 12, 31)
    rows = load_index_csv(ROOT / d.constituents_csv)
    assert len(rows) == 500 and len({r.isin for r in rows}) == 500
    assert all(r.isin.startswith("INE") for r in rows)
    assert {r.series for r in rows} <= {"EQ", "BE"}


# ------------------------------------------------------------------ eligibility


def test_liquidity_tiers_match_the_slippage_model() -> None:
    vals = [5e9, 2e9, 1.999e9, 6e8, 5e8, 2e8, 1e8, 5e7, 0.0]
    model = SlippageModel(SLIP)
    want = [model.tier(D(repr(v))) for v in vals]
    assert liquidity_tiers(np.array(vals), SLIP).tolist() == want == [1, 1, 2, 2, 2, 3, 3, 4, 4]
    assert liquidity_tiers(np.array([np.nan]), SLIP).tolist() == [0]


def test_point_in_time_eligibility_rules() -> None:
    days = bdays(date(2020, 1, 1), 40)
    close = [19.0] * 10 + [21.0] * 30  # below Rs 20 for the first 10 days
    close[30:] = [c * 3 for c in close[30:]]  # +200% overnight at day 30: split-like flag
    rules = UniverseRules(min_history_days=5, split_lookback_days=4, split_gap_pct=D("30"))
    slip = SlippageSettings(median_window_days=5)
    e = stock_eligibility("AAA", bars(days, close), {}, rules, slip)
    assert e.history_ok.tolist() == [False] * 4 + [True] * 36  # 5th bar onward
    assert not e.price_ok[:10].any() and e.price_ok[10:].all()
    assert [(f.symbol, f.day) for f in e.flags] == [("AAA", days[30])]
    assert e.split_ok[:30].all() and not e.split_ok[30:34].any() and e.split_ok[34:].all()
    assert e.tier[:4].tolist() == [0] * 4 and (e.tier[4:] > 0).all()  # 5-day median known
    elig = e.eligible
    assert not elig[:10].any() and elig[10:30].all() and not elig[30:34].any()
    assert elig[34:].all()
    # causal: eligibility through day k does not depend on later bars
    cut = stock_eligibility("AAA", bars(days[:25], close[:25]), {}, rules, slip)
    assert (cut.eligible == elig[:25]).all()


def test_split_detector_compares_against_the_index() -> None:
    days = bdays(date(2020, 3, 2), 3)
    b = bars(days, [100.0, 100.0, 60.0])  # -40% overnight on day 2
    rules = UniverseRules(split_gap_pct=D("30"))
    assert stock_eligibility("A", b, {}, rules, SLIP).flags  # index flat -> flagged
    crash = {days[2]: -35.0}  # the whole market fell 35%
    assert not stock_eligibility("A", b, crash, rules, SLIP).flags


def test_top_n_mask_ranks_only_eligible_by_liquidity() -> None:
    mtv = np.array([[5.0, 9.0, 7.0, 7.0], [1.0, 2.0, 3.0, np.nan]])
    elig = np.array([[True, False, True, True], [True, True, True, False]])
    m = top_n_mask(mtv, elig, 2)
    assert m.tolist() == [[False, False, True, True], [False, True, True, False]]
    assert top_n_mask(mtv, elig, 10).tolist() == elig.tolist()


def test_assemble_aligns_to_the_calendar() -> None:
    cal = bdays(date(2021, 1, 4), 12)
    rules = UniverseRules(min_history_days=1)
    a = stock_eligibility("A", bars(cal, [50.0] * 12, [1e9] * 12), {}, rules, SLIP5)
    b_days = [d for i, d in enumerate(cal) if i != 8]  # B misses cal[8]
    b = stock_eligibility("B", bars(b_days, [50.0] * 11, [1e6] * 11), {}, rules, SLIP5)
    u = assemble(cal, [a, b], top_n=1)
    assert u.present[:, 1].tolist() == [i != 8 for i in range(12)]
    assert not u.eligible[8, 1] and not u.eligible[:4].any()  # no tier before 5 bars
    assert u.members(cal[6]) == ["A", "B"] and u.members(cal[6], top_only=True) == ["A"]
    assert u.members(date(2021, 1, 9)) == []  # Saturday: not a calendar date


def write_daily(store: DailyStore, sym: str, days: list[date], px: list[float]) -> None:
    store.write(
        sym,
        [
            Candle(datetime.combine(d, time(0), tzinfo=IST), *(D(f"{p:.2f}"),) * 4, 2_000_000)
            for d, p in zip(days, px, strict=True)
        ],
    )


def test_battery_data_universe_is_guarded(tmp_path: Path) -> None:
    days = bdays(date(2024, 10, 1), 80)  # runs into January 2025 (holdout)
    store = DailyStore(tmp_path / "daily")
    write_daily(store, "NIFTY 500", days, [20000.0] * 80)
    write_daily(store, "AAA", days, [100.0] * 80)
    write_daily(store, "CHEAP", days, [10.0] * 80)
    cfg = BatterySettings(
        data=BatteryDataSettings(universe=UniverseRules(min_history_days=5)),
        slippage=SlippageSettings(median_window_days=5),
    )
    data = BatteryData(HoldoutGuard(cfg), daily_store=store)
    u = data.universe(["AAA", "CHEAP", "NOFILE"], start=date(2024, 10, 1), workers=1)
    assert u.symbols == ["AAA", "CHEAP"]  # no file -> left out
    assert max(u.dates) == date(2024, 12, 31)  # in-sample end, not January 2025
    assert u.eligible[4:, 0].all() and not u.eligible[:, 1].any()  # CHEAP below Rs 20
    with pytest.raises(HoldoutLockedError):
        data.universe(["AAA"], end=date(2025, 1, 2))
    got = data.daily_bars(["AAA"], start=date(2024, 10, 1), workers=1)["AAA"]
    assert got.close[0] == 100.0 and got.dates[-1] == date(2024, 12, 31)
    assert data.daily_dates("AAA")[-1] == days[-1]  # metadata spans everything


# ------------------------------------------------------------------ indices


def test_resolve_indices_by_token_pattern_and_missing() -> None:
    dump = [
        Instrument(268041, "NIFTY 500", name="NIFTY 500"),
        Instrument(111, "NIFTY200MOMENTM30", name="NIFTY200 MOMENTUM 30"),
        Instrument(222, "NIFTY100 LOWVOL30"),
        Instrument(333, "NIFTY ALPHA 50"),
    ]
    specs = [
        IndexSpec(key="NIFTY 500", instrument_token=268041, patterns=["^NIFTY500$"]),
        IndexSpec(key="NIFTY 50", instrument_token=256265, patterns=["^NIFTY50$"]),
        IndexSpec(key="MOM", patterns=["^NIFTY200MOM[A-Z]*30$"]),
        IndexSpec(key="LOWVOL", patterns=["^NIFTY100LO[A-Z]*VOL[A-Z]*30$"]),
        IndexSpec(key="ALPHA", instrument_token=999, patterns=["^NIFTYALPHA50$"]),
        IndexSpec(key="QUALITY", patterns=["^NIFTY200QU?A?L[A-Z]*30$"]),
    ]
    r = resolve_indices(specs, dump)
    assert [(i.tradingsymbol, i.instrument_token) for i in r.found] == [
        ("NIFTY 500", 268041),
        ("MOM", 111),
        ("LOWVOL", 222),
        ("ALPHA", 333),
    ]
    assert r.missing == ["NIFTY 50", "QUALITY"]
    assert any("999 not in the dump" in n for n in r.notes)


# ------------------------------------------------------------------ download chunks


def touch(path: Path, when: datetime) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    os.utime(path, (when.timestamp(), when.timestamp()))


def test_minute_start_and_request_boundaries(tmp_path: Path) -> None:
    assert minute_start(date(2026, 12, 6), 24) == date(2024, 12, 1)
    store = HistoryStore(tmp_path)
    inst = [Instrument(7, "AAA")]
    reqs = minute_requests(store, inst, date(2026, 9, 15), today=date(2026, 12, 4))
    assert [(r.start, r.end) for r in reqs] == [
        (date(2026, 9, 15), date(2026, 9, 30)),  # clipped to the start
        (date(2026, 10, 1), date(2026, 10, 31)),
        (date(2026, 11, 1), date(2026, 11, 30)),
        (date(2026, 12, 1), date(2026, 12, 3)),  # clipped to yesterday
    ]
    for a, b in itertools.pairwise(reqs):
        assert b.start == a.end + timedelta(days=1)  # contiguous, no overlap
    assert all((r.end - r.start).days + 1 <= MAX_DAYS_PER_REQUEST["minute"] for r in reqs)
    assert {r.month_start for r in reqs} == {date(2026, m, 1) for m in (9, 10, 11, 12)}


def test_complete_months_are_skipped_partial_ones_refetched(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path)
    oct_f = store.minute_path("AAA", date(2026, 10, 1))
    nov_f = store.minute_path("AAA", date(2026, 11, 1))
    dec_f = store.minute_path("AAA", date(2026, 12, 1))
    touch(oct_f, datetime(2026, 11, 2, 9, 0, tzinfo=IST))  # written after October: complete
    touch(nov_f, datetime(2026, 11, 20, 18, 0, tzinfo=IST))  # written mid-November: partial
    touch(dec_f, datetime(2026, 12, 3, 18, 0, tzinfo=IST))  # current month: always refetched
    assert month_file_complete(oct_f, date(2026, 10, 31))
    assert not month_file_complete(nov_f, date(2026, 11, 30))
    assert not month_file_complete(tmp_path / "nope.parquet", date(2026, 10, 31))
    reqs = minute_requests(store, [Instrument(7, "AAA")], date(2026, 10, 1), date(2026, 12, 4))
    assert [r.month_start.month for r in reqs] == [11, 12]
    plan = plan_minute(store, [Instrument(7, "AAA"), Instrument(8, "BBB")], reqs)
    assert plan.requests == 2 and plan.symbols_cached == 1 and plan.est_bytes > 0
    assert "ETA" in plan.describe("1-minute")


def test_plan_daily_counts_chunks(tmp_path: Path) -> None:
    store = DailyStore(tmp_path)
    today = date(2026, 12, 4)
    write_daily(store, "CUR", [date(2026, 12, 3)], [10.0])
    write_daily(store, "OLD", [date(2026, 11, 20)], [10.0])
    insts = [Instrument(1, "NEW"), Instrument(2, "CUR"), Instrument(3, "OLD")]
    p = plan_daily(store, insts, date(2010, 1, 1), today)
    # NEW: 2010-01-01 .. 2026-12-03 = 6181 days -> 4 chunks of <= 2000 days; OLD: 1 tail
    assert p.requests == 4 + 1 and p.symbols_cached == 1 and p.symbols_total == 3


class MinuteBroker:
    def __init__(self, fail: str | None = None) -> None:
        self.calls: list[tuple[int, datetime, datetime]] = []
        self.fail = fail

    def get_historical(
        self, token: int, frm: datetime, to: datetime, interval: str
    ) -> list[Candle]:
        assert interval == "minute"
        self.calls.append((token, frm, to))
        if token == 9:
            raise BrokerError("boom")
        ts = frm.replace(hour=9, minute=15)
        return [Candle(ts, D("1"), D("1"), D("1"), D("1"), 5)]


def test_minute_downloader_writes_months_and_skips_failed_symbols(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path)
    insts = [Instrument(9, "BAD"), Instrument(7, "AAA")]
    reqs = minute_requests(store, insts, date(2026, 10, 1), date(2026, 12, 4))
    broker = MinuteBroker()
    s = MinuteDownloader(broker, store).run(reqs)  # type: ignore[arg-type]
    assert s.requests == 3 and s.candles == 3 and len(s.failures) == 1  # BAD tried once
    assert [c[0] for c in broker.calls] == [9, 7, 7, 7]
    frm, to = broker.calls[1][1:]
    assert (frm.time(), to.time()) == (time(9, 0), time(15, 30)) and frm.tzinfo is not None
    assert store.minute_path("AAA", date(2026, 11, 1)).exists()
    assert not store.minute_path("BAD", date(2026, 10, 1)).exists()


def test_daily_store_instruments_are_merged(tmp_path: Path) -> None:
    store = DailyStore(tmp_path)
    store.save_instruments([Instrument(1, "AAA", tick_size=D("0.05"))])
    store.save_instruments([Instrument(2, "BBB", tick_size=D("0.01"))])
    store.save_instruments([Instrument(1, "AAA", tick_size=D("0.10"))])
    assert store.tick_sizes() == {"AAA": D("0.10"), "BBB": D("0.01")}


# ------------------------------------------------------------------ fast readers


def test_fast_readers_skip_empty_files_and_match_candles(tmp_path: Path) -> None:
    store = DailyStore(tmp_path)
    days = bdays(date(2023, 1, 2), 3)
    write_daily(store, "AAA", days, [101.25, 102.5, 99.95])
    store.write("EMPTY", [])
    b = fastio.read_daily_bars(store.path("AAA"), start=days[1])
    assert b.dates.tolist() == days[1:] and b.close.tolist() == [102.5, 99.95]
    assert len(fastio.read_daily_bars(store.path("EMPTY")).dates) == 0
    assert fastio.read_dates(store.path("EMPTY")) == []
    assert fastio.parallel_map(fastio.read_dates, [store.path("AAA")] * 3, workers=2) == [days] * 3


# ------------------------------------------------------------------ resampling


def minute_frame(
    day: date, rows: list[tuple[int, int, float, float, float, float]]
) -> pl.DataFrame:
    """rows: (hour, minute, open, high, low, close); volume 10 each."""
    ts = [datetime.combine(day, time(h, m), tzinfo=IST) for h, m, *_ in rows]
    return pl.DataFrame(
        {
            "ts": pl.Series(ts).dt.convert_time_zone("Asia/Kolkata").dt.cast_time_unit("us"),
            "open": [r[2] for r in rows],
            "high": [r[3] for r in rows],
            "low": [r[4] for r in rows],
            "close": [r[5] for r in rows],
            "volume": [10.0] * len(rows),
        }
    )


def full_day(day: date, last: time = time(15, 29)) -> pl.DataFrame:
    rows = []
    t = datetime.combine(day, time(9, 15))
    i = 0
    while t.time() <= last:
        p = 100.0 + i
        rows.append((t.hour, t.minute, p, p + 0.5, p - 0.5, p + 0.25))
        t += timedelta(minutes=1)
        i += 1
    return minute_frame(day, rows)


def test_resample_5_and_15_minutes_anchored_at_open() -> None:
    m = pl.concat([full_day(date(2025, 3, 3)), full_day(date(2025, 3, 4), last=time(15, 14))])
    r5 = fastio.resample(m, 5)
    r15 = fastio.resample(m, 15)
    assert r5.height == 75 + 72 and r15.height == 25 + 24
    first = r5.row(0, named=True)
    assert first["ts"].time() == time(9, 15) and first["n"] == 5
    # open of minute 0, high of minute 4, low of minute 0, close of minute 4, volume sum
    assert (first["open"], first["high"], first["low"], first["close"], first["volume"]) == (
        100.0,
        104.5,
        99.5,
        104.25,
        50.0,
    )
    day1 = r15.filter(pl.col("ts").dt.date() == date(2025, 3, 3))
    assert day1["ts"][-1].time() == time(15, 15) and day1["n"].to_list() == [15] * 25
    assert r15["ts"][25].time() == time(9, 15)  # next day starts fresh at 09:15
    assert fastio.resample(m.clear(), 5).is_empty()


def test_resample_marks_gaps_and_handles_unaligned_minutes() -> None:
    m = minute_frame(
        date(2025, 3, 3),
        [(9, 16, 1, 2, 1, 2), (9, 19, 2, 3, 2, 3), (9, 21, 3, 9, 3, 4)],  # 09:15,17,18 missing
    )
    r = fastio.resample(m, 5)
    assert [t.time() for t in r["ts"]] == [time(9, 15), time(9, 20)]
    assert r["n"].to_list() == [2, 1] and r["open"][0] == 1 and r["close"][0] == 3


def test_first_touch_inside_a_5min_bar() -> None:
    day = date(2025, 3, 3)
    m = minute_frame(
        day,
        [
            (10, 0, 100, 100.5, 99.8, 100),
            (10, 1, 100, 103.0, 100, 102),  # target (102) first
            (10, 2, 102, 102, 97.0, 98),  # then stop (98)
            (10, 3, 98, 98, 98, 98),
            (10, 4, 98, 98, 98, 98),
            (10, 5, 98, 99, 90, 91),  # next bar: ignored
        ],
    )
    start = datetime.combine(day, time(10, 0), tzinfo=IST)
    kw = {"stop": 98.0, "target": 102.0}
    assert fastio.first_touch_in_bar(m, start, 5, long=True, **kw) == "target"
    assert fastio.first_touch_in_bar(m, start, 5, long=True, stop=99.9, target=103) == "stop"
    # one minute touching both -> stop (conservative)
    both = minute_frame(day, [(10, 0, 100, 103, 97, 100)])
    assert fastio.first_touch_in_bar(both, start, 5, long=True, **kw) == "stop"
    # short: stop above, target below
    assert fastio.first_touch_in_bar(m, start, 5, long=False, stop=102.5, target=97.5) == "stop"
    assert fastio.first_touch_in_bar(m, start, 5, long=True, stop=50, target=200) is None
    later = datetime.combine(day, time(11, 0), tzinfo=IST)
    assert fastio.first_touch_in_bar(m, later, 5, long=True, **kw) is None  # no data


# ------------------------------------------------------------------ QA helpers


def test_thin_days_and_coverage() -> None:
    cal = bdays(date(2022, 1, 3), 10)
    special = cal[4]
    dates = {f"S{i}": [d for d in cal if d != special] for i in range(9)}
    dates["S9"] = list(cal)  # only one of ten has the special session
    dates["LATE"] = cal[6:]  # listed later: days before listing are not missing
    thin = thin_days(dates, cal)
    assert list(thin) == [special] and thin[special] == pytest.approx(1 / 10)
    c = daily_coverage("S0", dates["S0"], cal, thin)
    assert (c.bars, c.missing_days, c.extra_days) == (9, 0, 0)
    gap = daily_coverage("X", [cal[0], cal[3]], cal)
    assert gap.missing_days == 2 and daily_coverage("E", [], cal).first is None
    assert daily_coverage("LATE", dates["LATE"], cal).missing_days == 0


def test_session_length_is_the_daily_mode() -> None:
    d1, d2 = date(2026, 7, 31), date(2026, 8, 3)
    counts = {
        "A": {d1: 375, d2: 360},
        "B": {d1: 375, d2: 360},
        "C": {d1: 375, d2: 375},  # one odd symbol does not set the session
        "D": {d1: 300, d2: 360},
    }
    s = session_minutes(counts)
    assert s == {d1: 375, d2: 360}
    cal = [d1, d2]
    assert minute_coverage("D", counts["D"], cal, s).partial_days == 1
    assert minute_coverage("C", counts["C"], cal, s).partial_days == 0
    days = bdays(date(2026, 7, 1), 30)
    sess = dict.fromkeys(days[:20], 375) | {days[10]: 60} | dict.fromkeys(days[20:], 360)
    assert session_segments(sess) == [(days[0], days[19], 375), (days[20], days[29], 360)]


def test_eligibility_by_year_and_report() -> None:
    cal = bdays(date(2020, 12, 21), 15)  # 9 days of 2020, 6 of 2021
    rules = UniverseRules(min_history_days=1)
    a = stock_eligibility("A", bars(cal, [50.0] * 15, [3e9] * 15), {}, rules, SLIP5)
    u = assemble(cal, [a], top_n=200)
    years = eligibility_by_year(u, 4)
    assert [y.year for y in years] == [2020, 2021]
    assert years[1].avg_eligible == 1 and years[1].avg_by_tier[0] == 1 and years[0].with_data == 1
    q = QAInputs(
        generated="now",
        in_sample=(date(2010, 1, 1), date(2024, 12, 31)),
        daily_holdout_start=date(2025, 1, 1),
        intraday_holdout_start=None,
        constituents=2,
        resolved=1,
        rejected={"R": "series RR"},
        kite_symbols={"A": "A"},
        calendar_index="NIFTY 500",
        calendar=cal,
        indices=[daily_coverage("NIFTY 500", cal, cal)],
        missing_indices=["NIFTY ALPHA 50"],
        daily=[daily_coverage("A", cal, cal)],
        minute=[minute_coverage("A", {}, cal, {})],
        zero_volume={"A": 0},
        universe=u,
        tier_labels=["1", "2", "3", "4"],
    )
    md = render(q)
    for needle in ("Survivorship bias", "price-only", "Excluded R", "NIFTY ALPHA 50", "| 2021 |"):
        assert needle in md


def test_intraday_cutoff_is_1510_and_validated() -> None:
    cfg = load_battery_settings(ROOT / "config" / "battery.yaml")
    assert cfg.intraday.exit_cutoff == time(15, 10)
    with pytest.raises(ValueError, match="exit_cutoff"):
        BatterySettings.model_validate({"intraday": {"exit_cutoff": "15:20"}})


def test_exit_bar_is_the_last_bar_ending_by_the_cutoff_or_the_data_end() -> None:
    fno = full_day(date(2026, 8, 3), last=time(15, 14))  # closing auction: data ends 15:14
    cash = full_day(date(2026, 8, 4))  # non-F&O: continuous until 15:29
    muhurat = full_day(date(2026, 8, 5), last=time(10, 14))  # session ends early
    r5 = fastio.resample(pl.concat([fno, cash, muhurat]), 5)
    kept = fastio.session_bars(r5, 5, time(15, 10))
    assert kept["ts"].dt.time().max() == time(15, 5)  # 15:05-15:10 is the last bar
    ex = fastio.exit_bars(r5, 5, time(15, 10))
    assert ex["date"].to_list() == [date(2026, 8, 3), date(2026, 8, 4), date(2026, 8, 5)]
    assert [t.time() for t in ex["ts"]] == [time(15, 5), time(15, 5), time(10, 10)]
    r15 = fastio.resample(fno, 15)
    assert fastio.exit_bars(r15, 15, time(15, 10))["ts"][0].time() == time(14, 45)
