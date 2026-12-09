"""Holiday CSVs, journal range queries and the weekly review."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from decimal import Decimal as D
from pathlib import Path

import pytest

from kite_trader.config import ConfigError, Settings, load_holidays_csv
from kite_trader.costs.charges import ChargeBreakdown
from kite_trader.intraday.execution.journal import TradeJournal
from kite_trader.intraday.execution.trade import Leg, Trade, TradeFill, TradeState
from kite_trader.intraday.review import build_review, format_review, session_days
from kite_trader.models import Side
from kite_trader.utils.clock import IST
from tests.test_order_manager import make_plan


def test_holiday_csv(tmp_path: Path) -> None:
    p = tmp_path / "h.csv"
    p.write_text("# comment\ndate,description\n2027-01-26,Republic Day\n\n", encoding="utf-8")
    assert load_holidays_csv(p) == {date(2027, 1, 26)}
    assert load_holidays_csv(tmp_path / "missing.csv") == set()
    p.write_text("date,description\n26/01/2027,bad\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="bad date"):
        load_holidays_csv(p)


def test_repo_holidays_loaded(settings: Settings) -> None:
    assert date(2026, 12, 25) in settings.market_holidays  # from the 2026 CSV
    assert date(2027, 1, 26) in settings.market_holidays  # from the 2027 CSV


def closed_trade(
    day: date, strategy: str, net_gross: str, n: int = 0, mode: str = "PAPER"
) -> Trade:
    """A flat trade of 1 share with the given gross P&L and Rs 1 charges per leg."""
    at = datetime(day.year, day.month, day.day, 9, 40, tzinfo=IST) + timedelta(minutes=n)
    t = Trade.from_plan(f"{strategy}{day}{n}", make_plan(), D("500"), at)
    t.strategy, t.mode, t.state, t.closed_at = strategy, mode, TradeState.CLOSED, at
    one = ChargeBreakdown(D(1), D(0), D(0), D(0), D(0), D(0), D(1))
    t.fills = [
        TradeFill(Leg.ENTRY, "e", Side.BUY, 1, D("500"), at, one),
        TradeFill(Leg.TARGET, "x", Side.SELL, 1, D("500") + D(net_gross), at, one),
    ]
    return t


def test_journal_load_range(tmp_path: Path) -> None:
    j = TradeJournal(tmp_path / "t.db")
    for d in (date(2026, 11, 30), date(2026, 12, 1), date(2026, 12, 2)):
        t = closed_trade(d, "orb", "5")
        j.save(t, t.created_at.isoformat())
    got = j.load_range(date(2026, 12, 1), date(2026, 12, 2))
    assert [t.created_at.date() for t in got] == [date(2026, 12, 1), date(2026, 12, 2)]
    j.close()


def test_weekly_review(tmp_path: Path) -> None:
    mon, tue, wed = date(2026, 11, 30), date(2026, 12, 1), date(2026, 12, 2)
    period = [
        closed_trade(mon, "orb", "25"),  # net 23
        closed_trade(tue, "orb", "4"),  # net 2
        closed_trade(tue, "gap", "-8"),  # net -10
        closed_trade(tue, "gap", "40", mode="LIVE"),  # other mode: ignored
    ]
    # gap's history: 15 losing trades -> flagged; vwap: 3 losers -> "not enough"
    history = period + [closed_trade(mon - timedelta(days=7), "gap", "-1", n=i) for i in range(15)]
    history += [
        closed_trade(mon - timedelta(days=7), "vwap_reversion", "-3", n=i) for i in range(3)
    ]
    r = build_review(
        period, history, [mon, tue, wed], start=mon, end=wed, mode="PAPER", day_target=D("20")
    )
    assert r.sessions == 3 and r.days_hit == 1  # Mon 23; Tue -8; Wed 0 (no trades)
    assert r.total_net == D("15")
    by = {s.name: s for s in r.strategies}
    assert by["orb"].trades == 2 and by["orb"].net == D("25") and by["orb"].flag == ""
    assert by["gap"].net == D("-10") and "DISABLE" in by["gap"].flag
    assert by["gap"].recent_count == 15
    assert "not enough" in by["vwap_reversion"].flag
    text = format_review(r)
    assert "DISABLE" in text and "1/3" in text


def test_session_days_from_reports(tmp_path: Path) -> None:
    for d, mode in (("2026-12-01", "PAPER"), ("2026-12-02", "LIVE"), ("2026-12-03", "PAPER")):
        (tmp_path / f"{d}.json").write_text(json.dumps({"date": d, "mode": mode}), "utf-8")
    (tmp_path / "junk.json").write_text("{", encoding="utf-8")
    assert session_days(tmp_path, "PAPER", date(2026, 12, 1), date(2026, 12, 2)) == [
        date(2026, 12, 1)
    ]
