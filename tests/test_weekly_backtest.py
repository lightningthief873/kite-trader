"""Weekly research foundation on synthetic data: calendar from data, daily store and
downloader, data-quality flags, the backtester's fills / exits / weekly gates, the
no-look-ahead check, and the report.

Default fixture: every stock trades flat at 100 unless a test scripts a bar; capital
10,000 over 3 slots -> 33 shares (Rs 3,300) per position; slippage 0 unless stated.
Synthetic holiday: Friday 2025-03-14, so the week of 2025-03-10 ends on Thursday.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from decimal import Decimal as D
from pathlib import Path
from typing import Any, Literal, cast

import pytest

from kite_trader.backtest.data_loader import HistoryStore
from kite_trader.broker.base import Broker
from kite_trader.costs.delivery import round_trip_cost
from kite_trader.models import Candle, Instrument
from kite_trader.utils.clock import IST
from kite_trader.weekly.backtest import (
    LookAheadError,
    WeeklyBacktester,
    excluded_weeks,
    interleave,
)
from kite_trader.weekly.calendar import TradingWeek, weeks_from_dates
from kite_trader.weekly.config import WeeklyBacktestSettings, WeeklySettings
from kite_trader.weekly.data import (
    INDEX_KEY,
    DailyDownloader,
    DailyPanel,
    DailyStore,
    MinuteSource,
    bars_from_candles,
    load_panel,
    overnight_gap_flags,
    rebased,
)
from kite_trader.weekly.report import (
    longest_streak,
    max_drawdown,
    summarize,
    weekly_stats,
    write_report,
)
from kite_trader.weekly.strategies import (
    DecisionView,
    EntrySignal,
)

HOLIDAY = date(2025, 3, 14)  # Friday
PREV_WEEK = [date(2025, 3, 3) + timedelta(days=i) for i in range(5)]  # Mon 3 .. Fri 7
WEEK = [date(2025, 3, 10) + timedelta(days=i) for i in range(4)]  # Mon 10 .. Thu 13
NEXT_WEEK = [date(2025, 3, 17) + timedelta(days=i) for i in range(5)]  # Mon 17 .. Fri 21
DAYS = PREV_WEEK + WEEK + NEXT_WEEK
MON, TUE, WED, THU = WEEK

Bar = tuple[str, str, str, str]  # open, high, low, close
FLAT: Bar = ("100", "100", "100", "100")


def candle(day: date, bar: Bar, hh: int = 0, mm: int = 0) -> Candle:
    o, h, low, c = (D(x) for x in bar)
    return Candle(datetime.combine(day, time(hh, mm), tzinfo=IST), o, h, low, c, 1000)


def make_panel(
    scripted: Mapping[str, Mapping[date, Bar]] | None = None,
    *,
    symbols: Sequence[str] = ("AAA", "BBB", "CCC", "DDD"),
    index: Mapping[date, Bar] | None = None,
    days: Sequence[date] = DAYS,
) -> DailyPanel:
    scripted = scripted or {}
    stocks = {
        s: bars_from_candles([candle(d, scripted.get(s, {}).get(d, FLAT)) for d in days])
        for s in symbols
    }
    idx = bars_from_candles([candle(d, (index or {}).get(d, FLAT)) for d in days])
    return DailyPanel(stocks, idx)


def make_cfg(slippage: str = "0", **kw: Any) -> WeeklySettings:
    return WeeklySettings(
        market_holidays=[HOLIDAY],
        backtest=WeeklyBacktestSettings(slippage_pct=D(slippage)),
        **kw,
    )


@dataclass
class Scripted:
    """Emits fixed signals per fill day and records what it was allowed to see."""

    plan: dict[date, list[EntrySignal]]
    name: str = "scripted"
    entry_on: Literal["first_day", "any"] = "any"
    seen: list[tuple[date, date, date | None]] = field(default_factory=list)

    def decide(self, view: DecisionView, fill_day: date, week: TradingWeek) -> list[EntrySignal]:
        for s in view.symbols:
            view.bars(s)
        self.seen.append((view.as_of, fill_day, view.max_seen))
        return self.plan.get(fill_day, [])


def sig(sym: str, stop: float = 2, target: float = 5) -> EntrySignal:
    """Stop/target as rupee distances from the fill (= % at the fixture's price of 100)."""
    return EntrySignal(sym, 1.0, stop_distance=stop, target_distance=target, reason="test")


def run_week(
    panel: DailyPanel,
    plan: dict[date, list[EntrySignal]],
    cfg: WeeklySettings | None = None,
    **kw: Any,
) -> Any:
    bt = WeeklyBacktester(panel, [Scripted(plan)], cfg or make_cfg(), **kw)
    week = next(w for w in bt.all_weeks if w.monday == MON)
    return bt.run_week(week)


# ------------------------------------------------------------------ calendar


def test_weeks_from_dates_holidays_special_sessions_and_incomplete_tail() -> None:
    muhurat = date(2025, 3, 12)  # pretend a holiday with a one-hour session in the data
    saturday = date(2025, 3, 8)  # budget-day style weekend session
    weeks = weeks_from_dates([*DAYS, saturday, muhurat], {HOLIDAY, muhurat})
    assert [w.monday for w in weeks] == [date(2025, 3, 3), MON, date(2025, 3, 17)]
    assert weeks[1].days == (MON, TUE, THU)  # Friday holiday: ends Thursday
    assert saturday not in weeks[0].days
    # A last week missing Friday that is NOT a known holiday is still in progress: dropped.
    assert [w.monday for w in weeks_from_dates(DAYS[:-1], {HOLIDAY})][-1] == MON
    # Monday holiday: the week starts Tuesday.
    w = weeks_from_dates(WEEK[1:] + NEXT_WEEK, {MON, HOLIDAY})[0]
    assert w.first == TUE and w.entry_days() == (TUE, WED)


# ------------------------------------------------------------------ data


def test_daily_store_round_trip_and_panel(tmp_path: Path) -> None:
    store = DailyStore(tmp_path)
    store.write("AAA", [candle(d, FLAT) for d in DAYS])
    store.write("NIFTY 50", [candle(d, FLAT) for d in DAYS])
    store.save_instruments([Instrument(1, "AAA", tick_size=D("0.01"))])
    panel = load_panel(store, ["AAA", "MISSING"], "NIFTY 50")
    assert panel.symbols == ["AAA"]
    assert panel.tick("AAA") == D("0.01") and panel.tick("ZZZ") == D("0.05")
    assert panel.row("AAA", MON) == 5 and panel.row("AAA", HOLIDAY) is None
    assert panel.count_through("AAA", HOLIDAY) == 9
    assert panel.count_through(INDEX_KEY, date(2025, 1, 1)) == 0
    with pytest.raises(FileNotFoundError):
        load_panel(store, ["AAA"], "NOPE")


class FakeHistory:
    """Only what DailyDownloader uses: get_historical, from a fixed candle list."""

    def __init__(self, candles: list[Candle]) -> None:
        self.candles = candles
        self.calls: list[tuple[date, date]] = []

    def get_historical(
        self, token: int, frm: datetime, to: datetime, interval: str
    ) -> list[Candle]:
        assert interval == "day"
        self.calls.append((frm.date(), to.date()))
        return [c for c in self.candles if frm <= c.ts <= to]


def test_daily_downloader_chunks_resumes_and_refetches_rebased(tmp_path: Path) -> None:
    start = date(2015, 1, 1)
    days = [start + timedelta(days=i) for i in range(0, 4500, 7)]
    fake = FakeHistory([candle(d, FLAT) for d in days])
    store = DailyStore(tmp_path)
    clock = lambda: datetime(2027, 6, 1, 10, tzinfo=IST)  # noqa: E731
    dl = DailyDownloader(cast(Broker, fake), store, history_start=start, clock=clock)
    inst = [Instrument(1, "AAA")]
    s = dl.download(inst)
    assert s.requests == 3  # 2015-01-01 .. 2027-05-31 = 4534 days / 2000 per request
    assert all((b - a).days < 2000 for a, b in fake.calls)
    assert len(store.read("AAA")) == len(days)

    s2 = dl.download(inst)  # nothing new since the last candle (2027-04-..)? fetch tail only
    assert s2.requests == 1 and fake.calls[-1][0] > date(2027, 1, 1)

    # Kite re-based the history (e.g. a 1:1 bonus): the overlap no longer matches.
    fake.candles = [candle(d, ("50", "50", "50", "50")) for d in days]
    s3 = dl.download(inst)
    assert s3.refetched == ["AAA"]
    assert {c.close for c in store.read("AAA")} == {D("50")}


def test_rebased_tolerance() -> None:
    old = [candle(d, FLAT) for d in WEEK]
    assert not rebased(old, [candle(THU, ("100.4", "100.4", "100.4", "100.4"))])
    assert rebased(old, [candle(THU, ("101", "101", "101", "101"))])


def test_overnight_gap_flags_compare_against_nifty() -> None:
    days = [*PREV_WEEK, MON, TUE]
    panel = make_panel(
        {"AAA": {TUE: ("30", "30", "30", "30")}, "BBB": {TUE: ("45", "45", "45", "45")}},
        index={TUE: ("75", "75", "75", "75")},  # NIFTY itself fell 25%
        days=days,
    )
    flags = overnight_gap_flags(panel, 35)
    # AAA -70% vs NIFTY -25% -> flagged; BBB -55% is within 35 points of NIFTY -> kept
    assert [(f.symbol, f.day) for f in flags] == [("AAA", TUE)]
    assert flags[0].gap_pct == -70.0 and flags[0].index_gap_pct == -25.0
    assert excluded_weeks(flags) == {("AAA", MON)}


def test_minute_source_orders_touches_and_rejects_mismatched_data(tmp_path: Path) -> None:
    hs = HistoryStore(tmp_path)
    hs.write(
        hs.minute_path("AAA", MON.replace(day=1)),
        [
            candle(MON, ("100", "100.5", "99.8", "100"), 9, 15),
            candle(MON, ("100", "106", "100", "105.5"), 9, 16),  # target first
            candle(MON, ("105", "105", "96", "96"), 9, 17),
        ],
    )
    ms = MinuteSource(hs)
    kw = {"stop": D("97"), "target": D("105")}
    assert ms.first_touch("AAA", MON, high=D("106"), low=D("96"), **kw) == "target"
    assert ms.first_touch("AAA", MON, high=D("120"), low=D("96"), **kw) is None  # mismatch
    assert ms.first_touch("AAA", TUE, high=D("106"), low=D("96"), **kw) is None  # no data


# ------------------------------------------------------------------ backtest: exits


def test_forced_exit_on_last_trading_day_of_a_holiday_week() -> None:
    res, trades = run_week(make_panel(), {MON: [sig("AAA")]}, make_cfg(slippage="0.1"))
    (t,) = trades
    # entry 100 * 1.001 = 100.10 (up to tick); 3333.33 / 100.10 -> 33 shares
    assert (t.entry_day, t.entry_price, t.qty) == (MON, D("100.10"), 33)
    # Friday is a holiday: time exit Thursday at close 100 * 0.999 = 99.90 (down to tick)
    assert (t.exit_day, t.exit_reason, t.exit_price) == (THU, "time_exit", D("99.90"))
    assert t.holding_days == 4 and t.decided_on == date(2025, 3, 7)  # previous Friday
    assert res.last_day == THU and res.trades == 1


def test_gap_through_stop_fills_at_the_open() -> None:
    panel = make_panel({"AAA": {TUE: ("95", "96", "94", "95")}})
    _, (t,) = run_week(panel, {MON: [sig("AAA", stop=3)]})
    assert t.stop == D("97.00")
    assert (t.exit_day, t.exit_reason, t.exit_price, t.resolution) == (TUE, "stop", D("95"), "gap")


def test_gap_through_target_fills_at_the_open() -> None:
    panel = make_panel({"AAA": {TUE: ("108", "109", "107", "108")}})
    _, (t,) = run_week(panel, {MON: [sig("AAA", target=5)]})
    assert (t.exit_reason, t.exit_price, t.resolution) == ("target", D("108"), "gap")


def test_stop_and_target_same_day_without_minute_data_assumes_stop() -> None:
    panel = make_panel({"AAA": {MON: ("100", "106", "96", "100")}})
    _, (t,) = run_week(panel, {MON: [sig("AAA")]})
    assert (t.exit_day, t.exit_reason, t.exit_price, t.resolution) == (
        MON,
        "stop",
        D("98.00"),
        "assumed_stop",
    )


def test_stop_and_target_same_day_resolved_by_minute_data(tmp_path: Path) -> None:
    hs = HistoryStore(tmp_path)
    hs.write(
        hs.minute_path("AAA", MON.replace(day=1)),
        [
            candle(MON, ("100", "106", "100", "105"), 9, 15),  # target first ...
            candle(MON, ("105", "105", "96", "100"), 9, 16),  # ... then the stop
        ],
    )
    panel = make_panel({"AAA": {MON: ("100", "106", "96", "100")}})
    _, (t,) = run_week(panel, {MON: [sig("AAA")]}, minute=MinuteSource(hs))
    assert (t.exit_reason, t.exit_price, t.resolution) == ("target", D("105.00"), "minute")


def test_stop_pays_slippage_target_does_not() -> None:
    panel = make_panel(
        {"AAA": {TUE: ("100", "100", "96", "97")}, "BBB": {TUE: ("100", "106", "100", "105")}}
    )
    _, trades = run_week(panel, {MON: [sig("AAA"), sig("BBB")]}, make_cfg(slippage="0.1"))
    by = {t.symbol: t for t in trades}
    # entry 100.10: stop 100.10 - 2 = 98.10; fill 98.10 * 0.999 = 98.0019 -> 98.00 (down)
    assert by["AAA"].stop == D("98.10") and by["AAA"].exit_price == D("98.00")
    # target 100.10 + 5 = 105.10, filled at the level (no slippage on a resting limit)
    assert by["BBB"].target == D("105.10") and by["BBB"].exit_price == D("105.10")


def test_charges_include_the_dp_charge_per_position() -> None:
    _, (t,) = run_week(make_panel(), {MON: [sig("AAA")]})
    assert t.buy_value == D("3300") and t.sell_value == D("3300")
    assert t.charges == round_trip_cost(D("3300"), D("3300")).total
    assert round_trip_cost(D("3300"), D("3300")).dp == D("15.34")
    assert t.net == -t.charges


# ------------------------------------------------------------------ backtest: weekly gates


def test_weekly_target_lock_stops_new_entries_but_open_positions_keep_exits() -> None:
    panel = make_panel({"AAA": {MON: ("100", "106", "100", "105")}})  # +5% target Monday
    plan = {MON: [sig("AAA"), sig("BBB", target=20)], TUE: [sig("CCC")]}
    res, trades = run_week(panel, plan)
    by = {t.symbol: t for t in trades}
    # AAA: 33 x 5 = 165 gross, minus charges -> net >= 100: the week is locked Monday
    assert by["AAA"].exit_reason == "target" and by["AAA"].net >= 100
    assert res.lock_day == MON and res.state == "TARGET_REACHED"
    assert "CCC" not in by  # no entries after the lock
    assert by["BBB"].exit_reason == "time_exit" and by["BBB"].exit_day == THU


def test_weekly_max_loss_exits_everything_at_the_close_and_halts() -> None:
    down: Bar = ("100", "100", "98", "98")  # -2%, above the 2.5% stop
    panel = make_panel({"AAA": {MON: down}, "BBB": {MON: down}})
    plan = {MON: [sig("AAA", stop=2.5), sig("BBB", stop=2.5)], TUE: [sig("CCC")]}
    res, trades = run_week(panel, plan)
    assert {t.symbol for t in trades} == {"AAA", "BBB"}
    assert all(t.exit_reason == "weekly_loss" and t.exit_day == MON for t in trades)
    assert res.net <= -150 and res.halt_day == MON and res.state == "HALTED"


def test_entry_refused_when_its_stop_out_would_breach_the_weekly_loss() -> None:
    # A 10% stop on Rs 3,300 risks ~Rs 353 with charges: refused outright. With 3% stops
    # (~Rs 122 each) the third is refused: two open positions' MTM (-Rs 23 charges each)
    # plus its own Rs 122 stop-out would exceed Rs 150.
    res, trades = run_week(make_panel(), {MON: [sig("AAA", stop=10)]})
    assert trades == [] and res.skipped["risk_gate"] == 1
    three = [sig("AAA", stop=3), sig("BBB", stop=3), sig("CCC", stop=3)]
    res, trades = run_week(make_panel(), {MON: three})
    assert sorted(t.symbol for t in trades) == ["AAA", "BBB"] and res.skipped["risk_gate"] == 1


def test_max_positions_and_one_position_per_symbol_per_week() -> None:
    plan = {
        MON: [sig("AAA"), sig("BBB"), sig("CCC"), sig("DDD")],
        TUE: [sig("AAA")],
    }
    res, trades = run_week(make_panel(), plan)
    assert sorted(t.symbol for t in trades) == ["AAA", "BBB", "CCC"]
    assert res.skipped["max_positions"] == 1 and res.skipped["symbol_taken"] == 1


def test_data_flagged_stock_week_is_skipped() -> None:
    res, trades = run_week(make_panel(), {MON: [sig("AAA")]}, excluded={("AAA", MON)})
    assert trades == [] and res.skipped["data_flag"] == 1


def test_benchmark_is_first_open_to_last_close() -> None:
    panel = make_panel(index={MON: ("100", "101", "99", "100"), THU: ("102", "103", "101", "102")})
    res, _ = run_week(panel, {})
    assert res.bench_ret_pct == D("2.0000") and res.bench_gross == D("200.00")
    assert res.bench_net == D("200") - round_trip_cost(D("10000"), D("10200")).total


def test_full_run_is_flat_every_week_and_never_trades_the_last_day() -> None:
    plan = {d: [sig("AAA"), sig("BBB")] for d in DAYS}
    bt = WeeklyBacktester(make_panel(), [Scripted(plan)], make_cfg())
    result = bt.run()
    assert [w.monday for w in result.weeks] == [date(2025, 3, 3), MON, date(2025, 3, 17)]
    assert all(t.entry_day != t.exit_day or t.exit_reason != "time_exit" for t in result.trades)
    last_days = {w.last_day for w in result.weeks}
    assert not any(t.entry_day in last_days for t in result.trades)


# ------------------------------------------------------------------ no look-ahead


def test_strategies_only_see_data_through_the_decision_day() -> None:
    strat = Scripted({})
    bt = WeeklyBacktester(make_panel(), [strat], make_cfg())
    bt.run()
    assert strat.seen
    for as_of, fill_day, max_seen in strat.seen:
        assert max_seen is not None and max_seen <= as_of < fill_day
    assert (date(2025, 3, 7), MON, date(2025, 3, 7)) in strat.seen  # Monday from Friday


def test_look_ahead_is_detected() -> None:
    class Cheat(Scripted):
        def decide(
            self, view: DecisionView, fill_day: date, week: TradingWeek
        ) -> list[EntrySignal]:
            view.max_seen = fill_day  # pretend it read the fill day's bar
            return []

    bt = WeeklyBacktester(make_panel(), [Cheat({})], make_cfg())
    with pytest.raises(LookAheadError):
        bt.run()
    week = bt.all_weeks[1]
    with pytest.raises(LookAheadError):
        bt.decide(TUE, TUE, week)


def test_decision_view_truncates() -> None:
    view = DecisionView(make_panel(), TUE)
    b = view.bars("AAA")
    assert b is not None and b.dates[-1] == TUE and view.max_seen == TUE
    assert DecisionView(make_panel(), date(2024, 1, 1)).bars("AAA") is None


# ------------------------------------------------------------------ strategies


def test_interleave_round_robins_strategies() -> None:
    a = [sig("A1"), sig("A2")]
    b = [sig("B1")]
    assert [s.symbol for _, s in interleave([("a", a), ("b", b)])] == ["A1", "B1", "A2"]


# ------------------------------------------------------------------ report


def test_weekly_stat_helpers() -> None:
    nets = [D(x) for x in ("120", "-50", "-30", "40", "-60", "100")]
    assert longest_streak(nets) == 2
    assert max_drawdown(nets) == D("100")  # running sum peaks at 120, falls to 20
    st = weekly_stats(nets, target=D("100"), capital=D("10000"), charges=[D("10")] * 6)
    assert st["weeks"] == 6 and st["total_net"] == D("120.00")
    assert st["pct_weeks_ge_target"] == D("33.3") and st["pct_losing_weeks"] == D("50.0")
    assert st["worst_week"] == D("-60.00") and st["median_weekly_net"] == D("5.00")
    assert st["charges_per_year"] == D("521.80")


def test_report_writes_files(tmp_path: Path) -> None:
    panel = make_panel({"AAA": {MON: ("100", "106", "100", "105")}})
    plan = {MON: [sig("AAA"), sig("BBB", target=20)]}
    cfg = make_cfg()
    result = WeeklyBacktester(panel, [Scripted(plan)], cfg).run()
    rows = summarize(result, cfg)
    assert [r["scope"] for r in rows] == ["combined", "NIFTY50_gross", "NIFTY50_net_of_charges"]
    assert rows[0]["exit_target"] == 1 and rows[0]["exit_time_exit"] == 1
    assert rows[0]["exit_weekly_lock"] == 0 and rows[0]["weeks_locked_at_target"] == 1
    text, paths = write_report(result, cfg, tmp_path / "out", header="test", params={"x": 1})
    names = {p.name for p in paths}
    assert {"trades.csv", "weeks.csv", "summary.csv", "yearly.csv", "report.txt"} <= names
    assert {"weekly_pnl.png", "cumulative.png", "params.json"} <= names
    assert "avg_weekly_net" in text
