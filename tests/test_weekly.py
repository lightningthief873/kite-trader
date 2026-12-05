"""Weekly track: config, trading-week calendar, exit plans, risk gate, benchmark."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from decimal import Decimal as D
from pathlib import Path

import pytest

from kite_trader.config import ConfigError
from kite_trader.models import Candle
from kite_trader.utils.clock import IST
from kite_trader.weekly.benchmark import weekly_benchmark
from kite_trader.weekly.calendar import entry_window_open, trading_week, week_monday
from kite_trader.weekly.config import WeeklySession, WeeklySettings, load_weekly_settings
from kite_trader.weekly.rules import ExitPlan, GateState, WeeklyRiskGate, WeeklyRuleError

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cfg() -> WeeklySettings:
    return load_weekly_settings(ROOT / "config" / "weekly.yaml")


def at(d: date, hh: int, mm: int) -> datetime:
    return datetime.combine(d, time(hh, mm), tzinfo=IST)


# ------------------------------------------------------------------ config


def test_weekly_yaml_loads_with_hard_rules(cfg: WeeklySettings) -> None:
    assert cfg.product == "CNC" and cfg.long_only is True
    assert cfg.capital == D("10000")
    assert cfg.weekly_net_target == D("100") and cfg.weekly_max_loss == D("150")
    assert cfg.max_positions in (2, 3)
    assert cfg.session.time_exit == time(15, 15)
    assert cfg.session.last_entry_weekday == 3
    assert date(2026, 12, 25) in cfg.holidays  # from the shared holiday CSV
    assert cfg.charges.dp_per_scrip_sell_day == D("15.34")
    assert isinstance(cfg.weekly_net_target, D)  # exact, not float


def test_weekly_settings_reject_rule_breaks(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="CNC"):
        WeeklySettings.model_validate({"product": "MIS"})
    with pytest.raises(ValueError):
        WeeklySettings.model_validate({"long_only": False})
    with pytest.raises(ValueError):
        WeeklySettings.model_validate({"max_positions": 4})
    with pytest.raises(ValueError):
        WeeklySession(last_entry_weekday=4)  # Friday entries are never allowed
    with pytest.raises(ValueError, match="time_exit"):
        WeeklySession(time_exit=time(15, 30))
    with pytest.raises(ValueError, match="quote times"):
        WeeklySession.model_validate({"time_exit": 915})
    bad = tmp_path / "w.yaml"
    bad.write_text("max_positions: 5\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid weekly settings"):
        load_weekly_settings(bad)
    with pytest.raises(ConfigError, match="not found"):
        load_weekly_settings(tmp_path / "missing.yaml")


# ------------------------------------------------------------------ calendar


def test_normal_week(cfg: WeeklySettings) -> None:
    w = trading_week(date(2026, 12, 2), cfg.holidays)  # a Wednesday
    assert w.monday == date(2026, 11, 30)
    assert (w.first, w.last) == (date(2026, 11, 30), date(2026, 12, 4))
    assert w.entry_days() == tuple(date(2026, 11, 30) + timedelta(days=i) for i in range(4))
    assert w.time_exit() == at(date(2026, 12, 4), 15, 15)
    assert trading_week(date(2026, 12, 6), cfg.holidays) == w  # Sunday -> week before
    assert w.next_week(cfg.holidays).monday == date(2026, 12, 7)


def test_monday_holiday_week_starts_tuesday(cfg: WeeklySettings) -> None:
    w = trading_week(date(2026, 1, 28), cfg.holidays)  # 26 Jan (Mon) is a holiday
    assert w.first == date(2026, 1, 27)
    assert w.last == date(2026, 1, 30)
    assert w.entry_days() == (date(2026, 1, 27), date(2026, 1, 28), date(2026, 1, 29))


def test_friday_holiday_week_ends_thursday_with_no_thursday_entries(cfg: WeeklySettings) -> None:
    # 31 Mar (Tue) and 3 Apr (Fri) are holidays: Mon, Wed, Thu trade; Thu is the last day.
    w = trading_week(date(2026, 3, 30), cfg.holidays)
    assert w.days == (date(2026, 3, 30), date(2026, 4, 1), date(2026, 4, 2))
    assert w.entry_days() == (date(2026, 3, 30), date(2026, 4, 1))
    assert w.time_exit() == at(date(2026, 4, 2), 15, 15)
    xmas = trading_week(date(2026, 12, 25), cfg.holidays)
    assert xmas.last == date(2026, 12, 24) and date(2026, 12, 24) not in xmas.entry_days()


def test_degenerate_weeks() -> None:
    one = trading_week(date(2026, 12, 7), holidays=[date(2026, 12, d) for d in (8, 9, 10, 11)])
    assert one.days == (date(2026, 12, 7),) and one.entry_days() == ()
    empty = trading_week(date(2026, 12, 7), holidays=[date(2026, 12, d) for d in range(7, 12)])
    assert empty.is_empty and empty.entry_days() == ()
    with pytest.raises(ValueError, match="no trading days"):
        _ = empty.last
    assert week_monday(date(2026, 12, 13)) == date(2026, 12, 7)


def test_entry_window(cfg: WeeklySettings) -> None:
    w = trading_week(date(2026, 11, 30), cfg.holidays)
    assert not entry_window_open(at(date(2026, 11, 30), 9, 14), w)  # before the open
    assert entry_window_open(at(date(2026, 11, 30), 9, 15), w)
    assert entry_window_open(at(date(2026, 12, 3), 15, 29), w)  # Thursday, before close
    assert not entry_window_open(at(date(2026, 12, 3), 15, 30), w)  # Thursday close
    assert not entry_window_open(at(date(2026, 12, 4), 10, 0), w)  # last day: never
    assert not entry_window_open(at(date(2026, 12, 3), 14, 0), w, entry_end=time(14, 0))
    assert entry_window_open(at(date(2026, 12, 2), 15, 0), w, entry_end=time(14, 0))  # Wed
    assert not entry_window_open(at(date(2026, 12, 2), 10, 0), w, last_entry_weekday=1)
    other = trading_week(date(2026, 12, 7), cfg.holidays)
    assert not entry_window_open(at(date(2026, 12, 7), 10, 0), w)  # not this week
    assert entry_window_open(at(date(2026, 12, 7), 10, 0), other)


# ------------------------------------------------------------------ exit plan


def test_exit_plan_has_three_exits(cfg: WeeklySettings) -> None:
    w = trading_week(date(2026, 11, 30), cfg.holidays)
    plan = ExitPlan.build(
        "INFY",
        entry=D("1500.00"),
        stop=D("1470.00"),
        target=D("1525.05"),
        opened_at=at(date(2026, 12, 1), 10, 0),
        week=w,
        cfg=cfg,
    )
    assert plan.time_exit == at(date(2026, 12, 4), 15, 15)
    assert plan.due_exit(D("1490"), at(date(2026, 12, 2), 11, 0)) is None
    assert plan.due_exit(D("1470"), at(date(2026, 12, 2), 11, 0)) == "stop"
    assert plan.due_exit(D("1525.05"), at(date(2026, 12, 2), 11, 0)) == "target"
    assert plan.due_exit(D("1490"), at(date(2026, 12, 4), 15, 15)) == "time"


@pytest.mark.parametrize(
    ("entry", "stop", "target", "opened", "match"),
    [
        ("1500", "1510", "1550", (2026, 12, 1), "stop < entry < target"),  # stop above entry
        ("1500", "1450", "1490", (2026, 12, 1), "stop < entry < target"),  # target below
        ("1500", "1450.02", "1550", (2026, 12, 1), "multiple of"),  # off tick
        ("1500", "1450", "1550", (2026, 12, 7), "outside week"),  # next week
    ],
)
def test_exit_plan_rejects_rule_breaks(
    cfg: WeeklySettings,
    entry: str,
    stop: str,
    target: str,
    opened: tuple[int, int, int],
    match: str,
) -> None:
    w = trading_week(date(2026, 11, 30), cfg.holidays)
    with pytest.raises(WeeklyRuleError, match=match):
        ExitPlan.build(
            "INFY",
            entry=D(entry),
            stop=D(stop),
            target=D(target),
            opened_at=at(date(*opened), 10, 0),
            week=w,
            cfg=cfg,
        )
    with pytest.raises(WeeklyRuleError, match="outside week"):  # at/after the time exit
        ExitPlan.build(
            "INFY",
            entry=D("1500"),
            stop=D("1450"),
            target=D("1550"),
            opened_at=at(date(2026, 12, 4), 15, 15),
            week=w,
            cfg=cfg,
        )


# ------------------------------------------------------------------ risk gate


def test_gate_target_stops_new_entries_only(cfg: WeeklySettings) -> None:
    w = trading_week(date(2026, 11, 30), cfg.holidays)
    gate = WeeklyRiskGate(cfg, w)
    tue = at(date(2026, 12, 1), 10, 0)
    assert gate.can_enter(tue, open_positions=0) == (True, "ok")
    gate.record_close("A", D("60.50"))
    assert gate.state is GateState.OPEN
    gate.record_close("B", D("39.50"))  # realised 100.00 = target
    assert gate.state is GateState.TARGET_REACHED
    ok, why = gate.can_enter(tue, open_positions=1)
    assert not ok and "TARGET_REACHED" in why
    assert not gate.check_loss(D("-50"))  # open positions keep running on their exits


def test_gate_max_loss_halts_and_counts_unrealised(cfg: WeeklySettings) -> None:
    w = trading_week(date(2026, 11, 30), cfg.holidays)
    gate = WeeklyRiskGate(cfg, w)
    gate.record_close("A", D("-100"))
    assert not gate.check_loss(D("-49.99"))
    assert gate.check_loss(D("-50"))  # -150 total: breach
    assert gate.state is GateState.HALTED
    assert gate.check_loss()  # stays halted
    ok, why = gate.can_enter(at(date(2026, 12, 1), 10, 0), open_positions=0)
    assert not ok and "HALTED" in why


def test_gate_position_limit_window_and_stop_out_risk(cfg: WeeklySettings) -> None:
    w = trading_week(date(2026, 11, 30), cfg.holidays)
    gate = WeeklyRiskGate(cfg, w)
    tue = at(date(2026, 12, 1), 10, 0)
    ok, why = gate.can_enter(tue, open_positions=cfg.max_positions)
    assert not ok and "max" in why
    ok, why = gate.can_enter(at(date(2026, 12, 4), 10, 0), open_positions=0)
    assert not ok and "window" in why
    gate.record_close("A", D("-100"))
    ok, why = gate.can_enter(tue, open_positions=0, risk_rupees=D("50"))
    assert not ok and "stop-out" in why
    assert gate.can_enter(tue, open_positions=0, risk_rupees=D("49.99"))[0]
    assert gate.week_of == date(2026, 11, 30)


# ------------------------------------------------------------------ benchmark


def _day(d: date, o: str, c: str) -> Candle:
    return Candle(datetime.combine(d, time(0), tzinfo=IST), D(o), D(o), D(c), D(c), 0)


def test_benchmark_monday_open_to_friday_close(cfg: WeeklySettings) -> None:
    candles = [
        # normal week: Mon open 100, Fri close 102 -> +2%
        _day(date(2026, 11, 30), "100", "101"),
        _day(date(2026, 12, 1), "101", "99"),
        _day(date(2026, 12, 4), "101.5", "102"),
        # Monday holiday (26 Jan): Tue open 200 -> Fri close 198 -> -1%
        _day(date(2026, 1, 27), "200", "201"),
        _day(date(2026, 1, 30), "199", "198"),
        # Friday holiday (3 Apr; Tue 31 Mar too): Mon open 50 -> Thu close 51 -> +2%
        _day(date(2026, 3, 30), "50", "50.5"),
        _day(date(2026, 4, 2), "50.6", "51"),
        # incomplete week (no Friday candle yet): skipped
        _day(date(2026, 12, 7), "103", "104"),
    ]
    got = {(r.first_day, r.last_day): r.ret_pct for r in weekly_benchmark(candles, cfg.holidays)}
    assert got == {
        (date(2026, 1, 27), date(2026, 1, 30)): D("-1.0000"),
        (date(2026, 3, 30), date(2026, 4, 2)): D("2.0000"),
        (date(2026, 11, 30), date(2026, 12, 4)): D("2.0000"),
    }
