"""A) weekly_momentum: Monday-open entries, one decision per week (previous week's close).

* Market filter: NIFTY 50 close > its ``market_sma``-day SMA.
* Rank by risk-adjusted momentum: ``return_lookback``-day return (4 weeks) divided by
  the ``vol_lookback``-day volatility of daily returns.
* Require close > ``trend_sma``-day SMA and last week's average daily volume above the
  average of the ``volume_weeks`` weeks before it (per-day averages, so holiday weeks
  compare fairly).
* Buy the top ``top_n`` at the Monday open.
* Stop: ``stop_atr`` x ATR(``atr_period``) below the entry. Target: ``target_r`` x the
  stop distance above it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal

import numpy as np

from kite_trader.weekly.calendar import TradingWeek
from kite_trader.weekly.strategies import indicators as ind
from kite_trader.weekly.strategies.base import DecisionView, EntrySignal, market_ok


@dataclass(frozen=True)
class WeeklyMomentum:
    name: str = "weekly_momentum"
    entry_on: Literal["first_day", "any"] = "first_day"
    top_n: int = 2
    market_sma: int = 50
    return_lookback: int = 20  # 4 weeks of trading days
    vol_lookback: int = 20
    trend_sma: int = 20
    volume_weeks: int = 10
    atr_period: int = 14
    stop_atr: float = 1.5
    target_r: float = 2.0
    min_price: float = 20.0

    def decide(self, view: DecisionView, fill_day: date, week: TradingWeek) -> list[EntrySignal]:
        if fill_day != week.first or not market_ok(view, self.market_sma):
            return []
        rl, vl, ts, vw, ap = (
            self.return_lookback,
            self.vol_lookback,
            self.trend_sma,
            self.volume_weeks,
            self.atr_period,
        )
        out: list[EntrySignal] = []
        for sym in view.symbols:
            r = view.row(sym, fresh=True)
            if r is None:
                continue
            close = view.close(sym, r)
            if close < self.min_price:
                continue
            trend = view.feature(sym, r, f"sma{ts}", lambda b: ind.sma(b.close, ts))
            if not close > trend:  # NaN-safe
                continue
            wk_vol = view.feature(sym, r, "week_avg_vol", ind.week_avg_volume)
            base_vol = view.feature(
                sym, r, f"prior_vol{vw}", lambda b: ind.prior_weeks_avg_volume(b, vw)
            )
            if not wk_vol > base_vol:
                continue
            ret = view.feature(sym, r, f"ret{rl}", lambda b: ind.pct_return(b.close, rl))
            vol = view.feature(sym, r, f"vol{vl}", lambda b: ind.volatility(b.close, vl))
            atr = view.feature(sym, r, f"atr{ap}", lambda b: ind.atr(b, ap))
            if not (np.isfinite(ret) and vol > 0 and atr > 0):
                continue
            stop = self.stop_atr * atr
            out.append(
                EntrySignal(
                    sym,
                    ret / vol,
                    stop_distance=stop,
                    target_distance=self.target_r * stop,
                    reason=f"ret{rl} {ret * 100:.1f}% / vol {vol * 100:.2f}%",
                )
            )
        out.sort(key=lambda s: s.score, reverse=True)
        return out[: self.top_n]
