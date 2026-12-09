"""Weekly review of journalled (paper or live) trades.

* Net P&L per strategy for the period (after charges).
* Hit rate of the report day target (default Rs 20): % of SESSION days whose net >= it.
  Session days come from the end-of-day reports, so days with no trades count too.
* Disable flag: a strategy whose last ``last_n`` (15) closed trades have negative net
  expectancy, looked at across all history, not just this week.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path

from kite_trader.intraday.execution.trade import Trade

ZERO = Decimal(0)


def trade_net(t: Trade) -> Decimal:
    return t.realised_gross - t.charges.total


def closed(trades: Iterable[Trade]) -> list[Trade]:
    """Trades that were entered and are now flat."""
    return [t for t in trades if t.entry_filled > 0 and t.open_qty == 0]


def session_days(report_dir: Path, mode: str, start: date, end: date) -> list[date]:
    """Days with an end-of-day report of ``mode`` in ``start..end``."""
    out = []
    for f in sorted(report_dir.glob("*.json")):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            d = date.fromisoformat(data["date"])
        except (ValueError, KeyError, OSError):
            continue
        if data.get("mode") == mode and start <= d <= end:
            out.append(d)
    return out


@dataclass(frozen=True, slots=True)
class StrategyReview:
    name: str
    trades: int
    net: Decimal
    win_rate_pct: float
    recent_count: int
    recent_expectancy: Decimal | None
    flag: str  # "" = fine; otherwise why it should be disabled / watched


@dataclass(frozen=True, slots=True)
class Review:
    start: date
    end: date
    mode: str
    day_target: Decimal
    sessions: int
    days_hit: int
    total_net: Decimal
    strategies: list[StrategyReview]
    daily: list[tuple[date, Decimal]]

    @property
    def hit_rate_pct(self) -> float:
        return 100.0 * self.days_hit / self.sessions if self.sessions else 0.0


def build_review(
    period_trades: Sequence[Trade],
    history_trades: Sequence[Trade],
    sessions: Sequence[date],
    *,
    start: date,
    end: date,
    mode: str,
    day_target: Decimal,
    last_n: int = 15,
) -> Review:
    period = [t for t in closed(period_trades) if t.mode == mode]
    history = sorted(
        (t for t in closed(history_trades) if t.mode == mode),
        key=lambda t: t.closed_at or t.created_at,
    )
    by_day: dict[date, Decimal] = dict.fromkeys(sessions, ZERO)
    for t in period:
        d = t.created_at.date()
        by_day[d] = by_day.get(d, ZERO) + trade_net(t)
    names = sorted({t.strategy for t in period} | {t.strategy for t in history})
    reviews = []
    for name in names:
        mine = [t for t in period if t.strategy == name]
        recent = [t for t in history if t.strategy == name][-last_n:]
        exp = sum((trade_net(t) for t in recent), ZERO) / len(recent) if recent else None
        if exp is None:
            flag = ""
        elif len(recent) < last_n:
            flag = f"only {len(recent)} trades: not enough to judge" if exp < 0 else ""
        elif exp < 0:
            flag = f"DISABLE? negative expectancy over the last {last_n} trades"
        else:
            flag = ""
        wins = sum(1 for t in mine if trade_net(t) > 0)
        reviews.append(
            StrategyReview(
                name=name,
                trades=len(mine),
                net=sum((trade_net(t) for t in mine), ZERO),
                win_rate_pct=100.0 * wins / len(mine) if mine else 0.0,
                recent_count=len(recent),
                recent_expectancy=exp.quantize(Decimal("0.01")) if exp is not None else None,
                flag=flag,
            )
        )
    daily = sorted(by_day.items())
    return Review(
        start=start,
        end=end,
        mode=mode,
        day_target=day_target,
        sessions=len(daily),
        days_hit=sum(1 for _, n in daily if n >= day_target),
        total_net=sum((n for _, n in daily), ZERO),
        strategies=reviews,
        daily=daily,
    )


def format_review(r: Review) -> str:
    lines = [
        f"\n===== Weekly review {r.start} .. {r.end} ({r.mode}) =====",
        f"Sessions: {r.sessions}   net Rs {r.total_net:.2f}   days >= Rs {r.day_target}: "
        f"{r.days_hit}/{r.sessions} ({r.hit_rate_pct:.0f}%)",
        "",
        f"{'STRATEGY':<16}{'TRADES':>7}{'WIN%':>7}{'NET':>10}   LAST-15 EXP/TRADE",
    ]
    for s in r.strategies:
        exp = (
            "-" if s.recent_expectancy is None else f"Rs {s.recent_expectancy} (n={s.recent_count})"
        )
        lines.append(f"{s.name:<16}{s.trades:>7}{s.win_rate_pct:>7.0f}{s.net:>10.2f}   {exp}")
        if s.flag:
            lines.append(f"{'':<16}!! {s.flag}")
    if r.daily:
        lines += ["", "Daily net: " + ", ".join(f"{d:%a %d} {n:.2f}" for d, n in r.daily)]
    return "\n".join(lines)
