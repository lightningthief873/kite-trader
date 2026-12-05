"""The trading week: NSE trading days Monday..Friday of one calendar week.

If Monday is a holiday the week starts on its first trading day; if Friday is a holiday
it ends on its last trading day. Entries run from the first session through
``last_entry_weekday`` (Thursday) but never on the week's last trading day. Every
position is flat by ``time_exit`` (15:15) on that last day: nothing over a weekend.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

from kite_trader.utils.clock import IST, is_trading_day, to_ist


@dataclass(frozen=True, slots=True)
class TradingWeek:
    monday: date  # the calendar week's Monday (its identity, holiday or not)
    days: tuple[date, ...]  # trading days Mon..Fri, ascending; empty for an all-holiday week

    @property
    def is_empty(self) -> bool:
        return not self.days

    @property
    def first(self) -> date:
        if not self.days:
            raise ValueError(f"week of {self.monday} has no trading days")
        return self.days[0]

    @property
    def last(self) -> date:
        if not self.days:
            raise ValueError(f"week of {self.monday} has no trading days")
        return self.days[-1]

    def entry_days(self, last_entry_weekday: int = 3) -> tuple[date, ...]:
        """Days new positions may be opened: weekday <= ``last_entry_weekday`` and not the
        week's last trading day (a 1-day week has none)."""
        if not self.days:
            return ()
        return tuple(d for d in self.days if d.weekday() <= last_entry_weekday and d != self.last)

    def time_exit(self, at: time = time(15, 15)) -> datetime:
        """The time exit every position carries: the week's last trading day at ``at``."""
        return datetime.combine(self.last, at, tzinfo=IST)

    def next_week(self, holidays: Iterable[date] = ()) -> TradingWeek:
        return trading_week(self.monday + timedelta(days=7), holidays)


def week_monday(d: date) -> date:
    return d - timedelta(days=d.weekday())


def trading_week(d: date, holidays: Iterable[date] = ()) -> TradingWeek:
    """The trading week containing ``d`` (a Saturday/Sunday belongs to the week before)."""
    hol = set(holidays)
    monday = week_monday(d)
    days = tuple(
        monday + timedelta(days=i) for i in range(5) if is_trading_day(monday + timedelta(i), hol)
    )
    return TradingWeek(monday, days)


def entry_window_open(
    now: datetime,
    week: TradingWeek,
    *,
    market_open: time = time(9, 15),
    market_close: time = time(15, 30),
    last_entry_weekday: int = 3,
    entry_end: time = time(15, 30),
) -> bool:
    """True if a new position may be opened at ``now``: an entry day, during market hours,
    and before ``entry_end`` on the last entry day."""
    t_now = to_ist(now)
    days = week.entry_days(last_entry_weekday)
    if t_now.date() not in days:
        return False
    close = entry_end if t_now.date() == days[-1] else market_close
    return market_open <= t_now.time() < min(close, market_close)


def weeks_from_dates(dates: Iterable[date], holidays: Iterable[date] = ()) -> list[TradingWeek]:
    """Trading weeks built from the dates the market actually traded (e.g. NIFTY 50's
    daily candles), for history older than the holiday CSVs.

    Weekend special sessions (budget-day Saturdays) and dates listed as holidays (the
    one-hour Muhurat session on a Diwali holiday) are dropped: no weekly position may
    rely on them. The final week is dropped if it is still incomplete, i.e. a weekday
    after its last date is neither a holiday nor covered by the data."""
    hol = set(holidays)
    by_week: dict[date, list[date]] = {}
    for d in sorted(set(dates)):
        if d.weekday() < 5 and d not in hol:
            by_week.setdefault(week_monday(d), []).append(d)
    weeks = [TradingWeek(m, tuple(ds)) for m, ds in sorted(by_week.items())]
    if weeks:
        tail = weeks[-1]
        rest = (tail.monday + timedelta(days=i) for i in range(tail.last.weekday() + 1, 5))
        if any(d not in hol for d in rest):
            weeks.pop()
    return weeks
