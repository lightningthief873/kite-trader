"""Backtester on deterministic synthetic history: data store, replay, metrics, walk-forward."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime, time, timedelta
from decimal import Decimal as D
from pathlib import Path
from types import SimpleNamespace

import pytest

from kite_trader.config import Settings
from kite_trader.data.history_store import (
    MAX_DAYS_PER_REQUEST,
    DayIndex,
    HistoryDownloader,
    HistoryStore,
    date_chunks,
    months,
    trading_days_back,
)
from kite_trader.intraday.backtest.engine import (
    BacktestResult,
    BacktestRunner,
    DayResult,
    TradeRecord,
    apply_overrides,
    stop_first_order,
    tick_path,
)
from kite_trader.intraday.backtest.report import (
    compute_metrics,
    max_drawdown,
    plot_equity,
    summarize,
    write_csvs,
)
from kite_trader.intraday.backtest.walk_forward import expand_grid, judge, split_days, walk_forward
from kite_trader.models import Candle, Instrument
from kite_trader.utils.clock import IST
from tests.test_paper_broker import FakeData

INFY = Instrument(408065, "INFY")
TEST_DAY = date(2026, 11, 30)  # Monday


def _c(day: date, i: int, o: str, h: str, low: str, c: str, v: int) -> Candle:
    ts = datetime.combine(day, time(9, 15), tzinfo=IST) + timedelta(minutes=i)
    return Candle(ts, D(o), D(h), D(low), D(c), v)


def quiet_day(day: date) -> list[Candle]:
    """Range 495-505 every minute (daily ATR ~2%), 3k shares a minute, closes at 500."""
    out = [_c(day, i, "500", "505", "495", "501" if i % 2 else "499", 3_000) for i in range(374)]
    out.append(_c(day, 374, "500", "505", "495", "500", 3_000))
    return out


def orb_day(day: date) -> list[Candle]:
    """OR 498-502 on 3x volume, a 09:30 close at 503, then a rally to 510."""
    out = [_c(day, i, "500", "502", "498", "501" if i % 2 else "499", 9_000) for i in range(15)]
    out.append(_c(day, 15, "501", "503.2", "500.8", "503", 9_000))  # breakout candle
    price = D("503")
    for _ in range(16, 375):
        nxt = min(price + D("0.5"), D("510"))
        out.append(
            Candle(
                out[-1].ts + timedelta(minutes=1),
                price,
                nxt + D("0.05"),
                price - D("0.05"),
                nxt,
                3_000,
            )
        )
        price = nxt
    return out


def build_store(
    root: Path, settings: Settings, special: dict[date, list[Candle]] | None = None
) -> tuple[HistoryStore, list[date]]:
    store = HistoryStore(root)
    store.save_instruments([INFY])
    warm = trading_days_back(TEST_DAY - timedelta(days=1), 25, settings.market_holidays)
    days = [*warm, TEST_DAY]
    by_month: dict[date, list[Candle]] = {}
    for d in days:
        candles = (special or {}).get(d) or (orb_day(d) if d == TEST_DAY else quiet_day(d))
        by_month.setdefault(d.replace(day=1), []).extend(candles)
    for m, candles in by_month.items():
        store.write(store.minute_path("INFY", m), candles)
    return store, days


@pytest.fixture
def runner(settings: Settings, tmp_path: Path) -> BacktestRunner:
    store, days = build_store(tmp_path / "history", settings)
    r = BacktestRunner(settings, store, out_dir=tmp_path / "out")
    r.load(days[0], days[-1])
    return r


# ------------------------------------------------------------------ data layer


def test_parquet_round_trip_is_exact(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path)
    c = [_c(TEST_DAY, 0, "1234.55", "1235.05", "1230.1", "1233.35", 42)]
    store.write(store.minute_path("X", TEST_DAY.replace(day=1)), c)
    assert store.load_minute("X", TEST_DAY, TEST_DAY) == c


def test_calendar_helpers(settings: Settings) -> None:
    days = trading_days_back(date(2026, 12, 28), 3, settings.market_holidays)
    assert days == [date(2026, 12, 23), date(2026, 12, 24), date(2026, 12, 28)]  # 25th holiday
    assert months(date(2026, 10, 15), date(2026, 12, 2)) == [
        (date(2026, 10, 1), date(2026, 10, 31)),
        (date(2026, 11, 1), date(2026, 11, 30)),
        (date(2026, 12, 1), date(2026, 12, 31)),
    ]
    idx = DayIndex([_c(TEST_DAY, 0, "1", "1", "1", "1", 1)])
    assert idx.on(TEST_DAY) and not idx.before(TEST_DAY)


class HistBroker(FakeData):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.calls: list[tuple[str, date]] = []

    def get_historical(
        self, instrument_token: int, from_dt: datetime, to_dt: datetime, interval: str
    ) -> list[Candle]:
        self.calls.append((interval, from_dt.date()))
        if interval == "day":  # first and last requested day: the file covers the range
            return [_c(d, 0, "100", "101", "99", "100", 10) for d in (from_dt.date(), to_dt.date())]
        return [_c(from_dt.date(), 0, "100", "101", "99", "100", 10)]


def test_downloader_is_resumable(settings: Settings, tmp_path: Path) -> None:
    broker = HistBroker(settings)
    store = HistoryStore(tmp_path)
    dl = HistoryDownloader(broker, store, clock=lambda: datetime(2026, 12, 4, 8, 0, tzinfo=IST))
    s1 = dl.download([INFY], date(2026, 10, 1), date(2026, 12, 3))
    assert [c[0] for c in broker.calls].count("minute") == 3 and s1.requests == 4
    broker.calls.clear()
    s2 = dl.download([INFY], date(2026, 10, 1), date(2026, 12, 3))
    # Oct and Nov are final (skipped); December (current month) refreshed; daily is fresh.
    assert broker.calls == [("minute", date(2026, 12, 1))]
    assert s2.requests == 1 and s2.skipped_files == 3


def test_downloader_backfills_daily_history_for_an_earlier_start(
    settings: Settings, tmp_path: Path
) -> None:
    broker = HistBroker(settings)
    store = HistoryStore(tmp_path)
    clock = lambda: datetime(2026, 12, 4, 8, 0, tzinfo=IST)  # noqa: E731
    dl = HistoryDownloader(broker, store, clock=clock, daily_lookback_days=120)
    dl.download([INFY], date(2026, 11, 1), date(2026, 12, 3))
    broker.calls.clear()
    # Extending the start: older minute months are fetched, and the daily file (which
    # only reached back to 2026-11-01 - 120 days) is refetched from the new start.
    dl.download([INFY], date(2026, 9, 1), date(2026, 12, 3))
    assert ("day", date(2026, 9, 1) - timedelta(days=120)) in broker.calls
    assert ("minute", date(2026, 9, 1)) in broker.calls
    daily = store.load_day("INFY")
    assert daily[0].ts.date() == date(2026, 9, 1) - timedelta(days=120)


def test_daily_download_is_chunked_to_the_kite_limit(settings: Settings, tmp_path: Path) -> None:
    broker = HistBroker(settings)
    clock = lambda: datetime(2026, 12, 4, 8, 0, tzinfo=IST)  # noqa: E731
    dl = HistoryDownloader(broker, HistoryStore(tmp_path), clock=clock, daily_lookback_days=0)
    dl.download([INFY], date(2020, 1, 1), date(2026, 12, 3))  # 2529 days of daily data
    assert [iv for iv, _ in broker.calls].count("minute") == 84  # one request per month
    day_calls = [d for iv, d in broker.calls if iv == "day"]
    assert day_calls == [date(2020, 1, 1), date(2025, 6, 23)]  # 2000 days, then the rest


def test_date_chunks() -> None:
    assert date_chunks(date(2026, 1, 1), date(2026, 1, 5), 2) == [
        (date(2026, 1, 1), date(2026, 1, 2)),
        (date(2026, 1, 3), date(2026, 1, 4)),
        (date(2026, 1, 5), date(2026, 1, 5)),
    ]
    assert date_chunks(date(2026, 1, 2), date(2026, 1, 1), 5) == []
    with pytest.raises(ValueError, match="max_days"):
        date_chunks(date(2026, 1, 1), date(2026, 1, 2), 0)
    assert MAX_DAYS_PER_REQUEST["minute"] >= 31  # one calendar month per minute request


# ------------------------------------------------------------------ replay


def test_tick_path_order() -> None:
    up = _c(TEST_DAY, 0, "100", "102", "99", "101", 1)
    assert [p for _, p in tick_path(up)] == [D("100"), D("99"), D("102"), D("101")]
    down = _c(TEST_DAY, 0, "100", "102", "99", "99.5", 1)
    assert [p for _, p in tick_path(down)] == [D("100"), D("102"), D("99"), D("99.5")]


def test_tick_path_forced_order_and_stop_first_rule() -> None:
    down = _c(TEST_DAY, 0, "100", "102", "99", "99.5", 1)
    assert [p for _, p in tick_path(down, low_first=True)] == [
        D("100"),
        D("99"),
        D("102"),
        D("99.5"),
    ]
    long_trade = SimpleNamespace(
        open_qty=5, stop_price=D("99.5"), target_price=D("101.5"), partial_target_price=None
    )
    short_trade = SimpleNamespace(
        open_qty=-5, stop_price=D("101.5"), target_price=D("99.5"), partial_target_price=None
    )
    assert stop_first_order(down, [long_trade]) is True  # long: stop below -> low first
    assert stop_first_order(down, [short_trade]) is False  # short: stop above -> high first
    flat = SimpleNamespace(**{**vars(long_trade), "open_qty": 0})
    assert stop_first_order(down, [flat]) is None  # entry not filled yet: not covered
    far = SimpleNamespace(**{**vars(long_trade), "target_price": D("103")})
    assert stop_first_order(down, [far]) is None  # only the stop is in range: no ambiguity
    partial = SimpleNamespace(**{**vars(far), "partial_target_price": D("101")})
    assert stop_first_order(down, [partial]) is True  # a partial target counts too


def ambiguous_day(day: date) -> list[Candle]:
    """ORB long fills at 09:31 (~503.30, SL 500, target 507.50). The 09:32 candle is a DOWN
    candle spanning 499.50..509: it holds both the stop and the target."""
    out = orb_day(day)[:16]
    out.append(_c(day, 16, "503", "503.4", "502.9", "503.2", 3_000))
    out.append(_c(day, 17, "504", "509", "499.5", "500", 3_000))
    out += [_c(day, i, "500", "500.2", "499.9", "500", 3_000) for i in range(18, 375)]
    return out


@pytest.mark.parametrize(("pessimistic", "reason"), [(True, "stop-loss"), (False, "target")])
def test_pessimistic_intrabar(
    settings: Settings, tmp_path: Path, pessimistic: bool, reason: str
) -> None:
    s = settings.model_copy(
        update={
            "backtest": settings.backtest.model_copy(update={"pessimistic_intrabar": pessimistic})
        }
    )
    store, days = build_store(tmp_path / "history", s, {TEST_DAY: ambiguous_day(TEST_DAY)})
    r = BacktestRunner(s, store, out_dir=tmp_path / "out")
    r.load(days[0], days[-1])
    (day,) = r.run([TEST_DAY], names=["orb"]).days
    (t,) = day.trades
    assert t.exit_reason == reason
    assert (t.gross < 0) if pessimistic else (t.gross > 0)
    # Down candle: the default path (O-H-L-C) would reach the target first, so it flipped.
    assert day.pessimistic_bars == (1 if pessimistic else 0)


def test_orb_day_replays_through_live_engine(runner: BacktestRunner) -> None:
    res = runner.run([TEST_DAY], names=["orb"])
    (day,) = res.days
    assert day.universe_size == 1 and day.watch == {"orb": ["INFY"]}
    (t,) = day.trades
    assert t.side == "BUY" and t.exit_reason == "target"
    # No look-ahead: entry only after the 09:30 candle closed, at its close (503) plus
    # 0.05% slippage, rounded up to tick: 503 x 1.0005 = 503.2515 -> 503.30.
    assert t.opened_at is not None and t.opened_at >= datetime(2026, 11, 30, 9, 31, tzinfo=IST)
    assert t.entry == D("503.30")
    assert t.charges > 0 and t.net == t.gross - t.charges and t.gross > 0


def test_quiet_day_no_trades_and_all_strategies_run(runner: BacktestRunner) -> None:
    prev = trading_days_back(TEST_DAY - timedelta(days=1), 1, [])[0]
    res = runner.run([prev], names=["orb", "vwap_reversion", "gap"])
    (day,) = res.days
    assert day.universe_size == 1
    assert not [t for t in day.trades if t.strategy == "orb"]  # rvol 1.0 < 1.5: no ORB
    assert all(t.charges > 0 and t.exit_reason for t in day.trades)  # anything else closed


def test_overrides_change_behaviour(runner: BacktestRunner, settings: Settings) -> None:
    s = apply_overrides(settings, {"orb": {"params": {"target_r": 3}}})
    assert s.strategies["orb"].params["target_r"] == 3
    assert s.strategies["orb"].params["stop_mode"] == "tightest"  # others kept
    strict = runner.run([TEST_DAY], {"orb": {"scanner": {"min_relative_volume": 10}}}, ["orb"])
    assert strict.trades == []  # rvol 3 < 10: scanner drops it


# ------------------------------------------------------------------ metrics


def _rec(day: date, net: str, strategy: str = "orb", charges: str = "2") -> TradeRecord:
    n, ch = D(net), D(charges)
    return TradeRecord(
        day, strategy, "X", "BUY", 1, D("100"), D("101"), n + ch, ch, "t", None, None
    )


def test_metrics_hand_computed() -> None:
    d1, d2, d3 = date(2026, 11, 2), date(2026, 11, 3), date(2026, 11, 4)
    res = BacktestResult(
        ["orb"],
        [
            DayResult(d1, [_rec(d1, "10"), _rec(d1, "-5")]),
            DayResult(d2, [_rec(d2, "20")]),
            DayResult(d3, []),  # no trades still counts as a day
        ],
    )
    m = compute_metrics(res, None, D("20"))
    assert m.trades == 3 and m.wins == 2
    assert m.win_rate_pct == pytest.approx(66.67, abs=0.01)
    assert m.avg_win == D("15.00") and m.avg_loss == D("-5.00")
    assert m.profit_factor == pytest.approx(6.0)  # 30 / 5
    assert m.expectancy == D("8.33")
    assert m.total_net == D("25") and m.total_charges == D("6")
    assert m.days == 3 and m.days_hit_target == 1  # only d2 >= 20
    assert m.worst_day == D("0") and m.max_drawdown == D("0")
    # charges 6 / gross profit of winners (12 + 22) = 17.6%
    assert m.charges_pct_of_gross_profit == pytest.approx(600 / 34)


def test_max_drawdown() -> None:
    assert max_drawdown([D(10), D(-15), D(5), D(-20), D(40)]) == D(30)


def test_csv_and_png_written(tmp_path: Path) -> None:
    d1 = date(2026, 11, 2)
    res = BacktestResult(["orb", "gap"], [DayResult(d1, [_rec(d1, "10"), _rec(d1, "-3", "gap")])])
    metrics = summarize(res, D("20"))
    assert [m.name for m in metrics] == ["gap", "orb", "combined"]
    paths = write_csvs(res, metrics, tmp_path)
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)
    assert "combined" in (tmp_path / "summary.csv").read_text(encoding="utf-8")
    png = plot_equity(res, tmp_path)
    assert png.read_bytes()[:4] == b"\x89PNG"


# ------------------------------------------------------------------ walk-forward


def test_expand_grid_and_split() -> None:
    grid = expand_grid({"params": {"a": [1, 2]}, "scanner": {"b": [3, 4]}})
    assert len(grid) == 4 and {"params": {"a": 2}, "scanner": {"b": 4}} in grid
    assert expand_grid({}) == [{}]
    days: Sequence[date] = [date(2026, 1, 1) + timedelta(days=i) for i in range(60)]
    is_d, oos_d = split_days(days, 40, 20)
    assert len(is_d) == 40 and len(oos_d) == 20 and is_d[-1] < oos_d[0]
    is_d, oos_d = split_days(days[:6], 40, 20)
    assert len(is_d) == 4 and len(oos_d) == 2


def test_overfit_warning_thresholds() -> None:
    d = date(2026, 11, 2)

    def metrics(net: str, n: int = 10) -> object:
        res = BacktestResult(["orb"], [DayResult(d, [_rec(d, net) for _ in range(n)])])
        return compute_metrics(res, "orb", D("20"))

    good, weak, losing = metrics("10"), metrics("4"), metrics("-1")
    assert judge(good, metrics("6")) is None  # type: ignore[arg-type]
    assert "OVERFITTING" in (judge(good, weak) or "")  # type: ignore[arg-type]
    assert "no in-sample edge" in (judge(losing, good) or "")  # type: ignore[arg-type]


def test_walk_forward_runs(runner: BacktestRunner) -> None:
    prev = trading_days_back(TEST_DAY - timedelta(days=1), 2, [])
    days = [*prev, TEST_DAY]
    results = walk_forward(
        runner, days, {"orb": {"params": {"target_r": [1.5, 2.0]}}}, ["orb"], D("20")
    )
    (r,) = results
    assert len(r.grid) == 2 and r.out_of_sample.trades == 1
