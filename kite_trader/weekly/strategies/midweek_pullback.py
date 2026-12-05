"""C) midweek_pullback: a decision at every close, entries Monday to Thursday.

* Signal at a day's close: close > ``trend_sma``-day (200) SMA, RSI(``rsi_period``=2) <
  ``rsi_max`` (10) and NIFTY 50 > its ``market_sma``-day (50) SMA.
* Enter at the next session's open; the backtester only fills on the week's entry days
  (Monday for a previous-Friday signal, Tuesday to Thursday, never the last day).
* Stop: ``stop_atr`` x ATR(``atr_period``) below the entry. Target: the
  ``target_sma``-day (5) SMA at signal time, at least ``min_target_r`` x the stop
  distance above the entry, else the trade is skipped.
* Most oversold (lowest RSI) first, at most ``top_n`` signals per day.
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
class MidweekPullback:
    name: str = "midweek_pullback"
    entry_on: Literal["first_day", "any"] = "any"
    top_n: int = 3
    trend_sma: int = 200
    rsi_period: int = 2
    rsi_max: float = 10.0
    market_sma: int = 50
    target_sma: int = 5
    atr_period: int = 14
    stop_atr: float = 1.5
    min_target_r: float = 1.2
    min_price: float = 20.0

    def decide(self, view: DecisionView, fill_day: date, week: TradingWeek) -> list[EntrySignal]:
        if not market_ok(view, self.market_sma):
            return []
        ts, rp, tg, ap = self.trend_sma, self.rsi_period, self.target_sma, self.atr_period
        out: list[EntrySignal] = []
        for sym in view.symbols:
            r = view.row(sym, fresh=True)
            if r is None:
                continue
            close = view.close(sym, r)
            if close < self.min_price:
                continue
            rsi = view.feature(sym, r, f"rsi{rp}", lambda b: ind.rsi(b.close, rp))
            if not rsi < self.rsi_max:
                continue
            trend = view.feature(sym, r, f"sma{ts}", lambda b: ind.sma(b.close, ts))
            if not close > trend:
                continue
            target = view.feature(sym, r, f"sma{tg}", lambda b: ind.sma(b.close, tg))
            atr = view.feature(sym, r, f"atr{ap}", lambda b: ind.atr(b, ap))
            if not (np.isfinite(target) and atr > 0):
                continue
            stop = self.stop_atr * atr
            out.append(
                EntrySignal(
                    sym,
                    -rsi,
                    stop_distance=stop,
                    target_level=target,
                    min_target_distance=self.min_target_r * stop,
                    reason=f"RSI{rp} {rsi:.1f}, sma{tg} {target:.2f}",
                )
            )
        out.sort(key=lambda s: s.score, reverse=True)
        return out[: self.top_n]
