"""Asia/Kolkata time helpers and the intraday session phase."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date, datetime
from enum import StrEnum
from zoneinfo import ZoneInfo

from kite_trader.config import SessionTimes

IST = ZoneInfo("Asia/Kolkata")


class SessionPhase(StrEnum):
    CLOSED = "CLOSED"  # holiday, weekend, before pre-open or after market close
    PRE_OPEN = "PRE_OPEN"  # pre_open .. market_open
    SCANNER = "SCANNER"  # market_open .. scanner_end: watch, no entries
    ENTRY = "ENTRY"  # entry_start .. entry_end: new entries allowed
    MANAGE = "MANAGE"  # entry_end .. square_off: manage/exit only
    FLAT = "FLAT"  # square_off .. market_close: must hold no positions


def now_ist() -> datetime:
    return datetime.now(IST)


def to_ist(dt: datetime) -> datetime:
    """Convert to IST. Naive datetimes (as Kite returns) are taken to already be IST."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=IST)
    return dt.astimezone(IST)


def today_ist() -> date:
    return now_ist().date()


def is_trading_day(d: date, holidays: Iterable[date] = ()) -> bool:
    return d.weekday() < 5 and d not in set(holidays)


def session_phase(  # noqa: PLR0911 - one return per phase reads clearest
    now: datetime | None = None,
    session: SessionTimes | None = None,
    holidays: Iterable[date] = (),
) -> SessionPhase:
    s = session or SessionTimes()
    t_now = to_ist(now) if now else now_ist()
    if not is_trading_day(t_now.date(), holidays):
        return SessionPhase.CLOSED
    t = t_now.time()
    if t < s.pre_open or t >= s.market_close:
        return SessionPhase.CLOSED
    if t < s.market_open:
        return SessionPhase.PRE_OPEN
    if t >= s.square_off:
        return SessionPhase.FLAT
    if t >= s.entry_end:
        return SessionPhase.MANAGE
    if t >= s.entry_start:
        return SessionPhase.ENTRY
    return SessionPhase.SCANNER


def is_market_open(
    now: datetime | None = None,
    session: SessionTimes | None = None,
    holidays: Iterable[date] = (),
) -> bool:
    """True during continuous trading (market_open <= t < market_close) on a trading day."""
    return session_phase(now, session, holidays) not in (SessionPhase.CLOSED, SessionPhase.PRE_OPEN)
