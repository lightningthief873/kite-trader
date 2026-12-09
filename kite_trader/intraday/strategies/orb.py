"""Opening Range Breakout.

* Entry: a 1-min candle CLOSES above OR high x (1 + entry_buffer_pct) -> long, or below
  OR low x (1 - buffer) -> short. Marketable LIMIT through the close; valid 2 minutes.
* SL: opposite side of the OR, or the OR midpoint (``stop_mode``: opposite | mid |
  tightest = whichever risks less). Never wider than ``max_stop_atr5`` x 5-min ATR.
* Target: ``target_r`` x R. SL moves to breakeven + costs after ``breakeven_after_r``.
* Only the first breakout per symbol per day; no entries after entry_end (10:15).
"""

from __future__ import annotations

from datetime import timedelta
from decimal import Decimal
from typing import Literal

from pydantic import Field

from kite_trader.intraday.strategies.base import Strategy, StrategyContext, StrategyParams, toward
from kite_trader.intraday.strategies.registry import register_strategy
from kite_trader.models import Candle, Side, Signal
from kite_trader.utils.ticks import Rounding, round_to_tick


class OrbStrategyParams(StrategyParams):
    entry_buffer_pct: Decimal = Field(default=Decimal("0.05"), ge=0)
    stop_mode: Literal["opposite", "mid", "tightest"] = "tightest"
    max_stop_atr5: Decimal = Field(default=Decimal("1.0"), gt=0)
    target_r: Decimal = Field(default=Decimal("1.5"), gt=0)
    breakeven_after_r: Decimal | None = Field(default=Decimal("1.0"), gt=0)
    entry_valid_minutes: int = Field(default=2, ge=1)


def marketable_limit(entry: Decimal, side: Side, buffer_pct: Decimal, tick: Decimal) -> Decimal:
    f = buffer_pct / Decimal(100)
    if side is Side.BUY:
        return round_to_tick(entry * (1 + f), tick, Rounding.UP)
    return round_to_tick(entry * (1 - f), tick, Rounding.DOWN)


@register_strategy
class OrbStrategy(Strategy):
    name = "orb"
    Params = OrbStrategyParams

    def on_candle(self, symbol: str, candle: Candle, ctx: StrategyContext) -> Signal | None:
        p: OrbStrategyParams = self.params
        if symbol in self.fired or not self.entry_window_ok(candle):
            return None
        lv = ctx.scan.levels
        hi, lo = lv["or_high"], lv["or_low"]
        mid = lv.get("or_mid", (hi + lo) / 2)
        buf = p.entry_buffer_pct / Decimal(100)
        if candle.close > hi * (1 + buf):
            side = Side.BUY
        elif candle.close < lo * (1 - buf):
            side = Side.SELL
        else:
            return None
        self.fired.add(symbol)  # first breakout only, even if it is later skipped

        entry, tick = candle.close, ctx.tick
        opposite = lo if side is Side.BUY else hi
        if p.stop_mode == "opposite":
            stop = opposite
        elif p.stop_mode == "mid":
            stop = mid
        else:
            stop = min((opposite, mid), key=lambda s: abs(entry - s))
        atr5 = ctx.atr_5m()
        if atr5 is not None and abs(entry - stop) > p.max_stop_atr5 * atr5:
            stop = entry - side.sign * p.max_stop_atr5 * atr5
        stop = toward(stop, entry, tick)
        if (entry - stop) * side.sign <= 0:
            self.skip(symbol, "degenerate stop")
            return None
        risk = abs(entry - stop)
        target = toward(entry + side.sign * p.target_r * risk, entry, tick)

        closed_at = candle.ts + timedelta(minutes=1)
        self._details[symbol] = {
            "entry_limit": marketable_limit(
                entry, side, self.settings.execution.entry_limit_buffer_pct, tick
            ),
            "breakeven_after_r": p.breakeven_after_r,
            "entry_valid_until": closed_at + timedelta(minutes=p.entry_valid_minutes),
        }
        return Signal(
            strategy=self.name,
            tradingsymbol=symbol,
            side=side,
            entry=entry,
            stop=stop,
            target=target,
            ts=closed_at,
            reason=f"close {entry} broke OR {'high' if side is Side.BUY else 'low'}",
            instrument_token=ctx.state.instrument_token,
        )
