"""The "do nothing clever" benchmark: NIFTY 50 bought at the week's first open and sold
at its last close (Monday open -> Friday close, holidays shifting both ends), every week.
Gross index return, no charges: any weekly strategy has to beat this after its charges.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from kite_trader.models import Candle
from kite_trader.utils.clock import to_ist
from kite_trader.weekly.calendar import trading_week, week_monday


@dataclass(frozen=True, slots=True)
class WeekReturn:
    monday: date
    first_day: date
    last_day: date
    open: Decimal
    close: Decimal

    @property
    def ret_pct(self) -> Decimal:
        return ((self.close / self.open - 1) * 100).quantize(Decimal("0.0001"))


def weekly_benchmark(daily: Sequence[Candle], holidays: Iterable[date] = ()) -> list[WeekReturn]:
    """One ``WeekReturn`` per week whose first AND last trading day both have a daily
    candle (partial or gappy weeks are skipped), oldest first."""
    hol = set(holidays)
    by_day = {to_ist(c.ts).date(): c for c in daily}
    out: list[WeekReturn] = []
    for monday in sorted({week_monday(d) for d in by_day}):
        week = trading_week(monday, hol)
        if week.is_empty or week.first not in by_day or week.last not in by_day:
            continue
        out.append(
            WeekReturn(
                monday=monday,
                first_day=week.first,
                last_day=week.last,
                open=by_day[week.first].open,
                close=by_day[week.last].close,
            )
        )
    return out
