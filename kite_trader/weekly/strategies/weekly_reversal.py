"""B) weekly_reversal: Monday-open entries, one decision per week (previous week's close).

Short-term reversal inside a long-term uptrend:

* Last week's return = decision-day close vs the close before that week began.
* Candidates: the ``worst_k`` (5) worst of the whole universe over that week, that are
  above their ``trend_sma``-day (200) SMA and fell no more than ``max_drop_pct`` (12%;
  bigger drops are likely news).
* Buy the ``top_n`` most oversold (largest drop first) at the Monday open.
* Stop: ``stop_atr`` x ATR(``atr_period``) below the entry. Target: the close before last
  week's drop (two Fridays ago) or ``target_r`` x the stop distance, whichever is nearer.
  If the Monday open is already at/above that close, the trade is skipped (the bounce has
  happened before we could enter).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal

import numpy as np

from kite_trader.weekly.calendar import TradingWeek
from kite_trader.weekly.strategies import indicators as ind
from kite_trader.weekly.strategies.base import DecisionView, EntrySignal


@dataclass(frozen=True)
class WeeklyReversal:
    name: str = "weekly_reversal"
    entry_on: Literal["first_day", "any"] = "first_day"
    top_n: int = 2
    worst_k: int = 5
    max_drop_pct: float = 12.0
    trend_sma: int = 200
    atr_period: int = 14
    stop_atr: float = 1.0
    target_r: float = 1.5
    min_price: float = 20.0

    def decide(self, view: DecisionView, fill_day: date, week: TradingWeek) -> list[EntrySignal]:
        if fill_day != week.first:
            return []
        weekly: list[tuple[float, str, int, float]] = []  # (return, symbol, row, base close)
        for sym in view.symbols:
            r = view.row(sym, fresh=True)
            if r is None:
                continue
            base = view.feature(sym, r, "week_start_close", ind.week_start_close)
            if not base > 0:
                continue
            weekly.append((view.close(sym, r) / base - 1, sym, r, base))
        weekly.sort()
        ts, ap = self.trend_sma, self.atr_period
        out: list[EntrySignal] = []
        for ret, sym, r, base in weekly[: self.worst_k]:
            close = view.close(sym, r)
            if ret >= 0 or -ret * 100 > self.max_drop_pct or close < self.min_price:
                continue
            trend = view.feature(sym, r, f"sma{ts}", lambda b: ind.sma(b.close, ts))
            atr = view.feature(sym, r, f"atr{ap}", lambda b: ind.atr(b, ap))
            if not (close > trend and atr > 0 and np.isfinite(atr)):
                continue
            stop = self.stop_atr * atr
            out.append(
                EntrySignal(
                    sym,
                    -ret,
                    stop_distance=stop,
                    target_distance=self.target_r * stop,
                    target_level=base,
                    reason=f"week {ret * 100:.1f}%, back to {base:.2f}",
                )
            )
        return out[: self.top_n]
