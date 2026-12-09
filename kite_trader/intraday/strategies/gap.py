"""Gap strategy (classification comes from the gap scanner at 09:30).

GO   - enter when a 1-min candle closes beyond the 09:15-09:30 high (gap up) / low (gap
       down); SL at the opening price; target ``go_target_r`` x R.
FILL - enter on reversal confirmation: a 1-min candle closes beyond the previous candle's
       low (gap up) / high (gap down) AND on the prev-close side of the opening price.
       Target = prev close, with ``fill_partial_fraction`` of the quantity booked at 50%
       of the gap; SL beyond the day's extreme by ``fill_stop_buffer_pct``.
"""

from __future__ import annotations

from datetime import timedelta
from decimal import Decimal

from pydantic import Field

from kite_trader.intraday.strategies.base import (
    Strategy,
    StrategyContext,
    StrategyParams,
    away,
    toward,
)
from kite_trader.intraday.strategies.orb import marketable_limit
from kite_trader.intraday.strategies.registry import register_strategy
from kite_trader.models import Candle, Side, Signal


class GapStrategyParams(StrategyParams):
    go_entry_buffer_pct: Decimal = Field(default=Decimal("0"), ge=0)
    go_target_r: Decimal = Field(default=Decimal("1.5"), gt=0)
    fill_partial_fraction: Decimal = Field(default=Decimal("0.5"), gt=0, lt=1)
    fill_stop_buffer_pct: Decimal = Field(default=Decimal("0.05"), ge=0)
    entry_valid_minutes: int = Field(default=2, ge=1)


@register_strategy
class GapStrategy(Strategy):
    name = "gap"
    Params = GapStrategyParams

    def on_candle(self, symbol: str, candle: Candle, ctx: StrategyContext) -> Signal | None:
        if symbol in self.fired or not self.entry_window_ok(candle):
            return None
        kind = ctx.scan.meta.get("classification")
        if kind == "GO":
            sig = self._go(symbol, candle, ctx)
        elif kind == "FILL":
            sig = self._fill(symbol, candle, ctx)
        else:
            return None
        if sig is not None:
            self.fired.add(symbol)
        return sig

    def _signal(
        self,
        symbol: str,
        side: Side,
        *,
        entry: Decimal,
        stop: Decimal,
        target: Decimal,
        candle: Candle,
        ctx: StrategyContext,
        reason: str,
        partial: Decimal | None = None,
    ) -> Signal | None:
        if (entry - stop) * side.sign <= 0 or (target - entry) * side.sign <= 0:
            self.skip(symbol, "degenerate levels")
            return None
        closed_at = candle.ts + timedelta(minutes=1)
        details: dict[str, object] = {
            "entry_limit": marketable_limit(
                entry, side, self.settings.execution.entry_limit_buffer_pct, ctx.tick
            ),
            "entry_valid_until": closed_at + timedelta(minutes=self.params.entry_valid_minutes),
        }
        if partial is not None:
            details["partial_target_price"] = partial
            details["partial_fraction"] = self.params.fill_partial_fraction
        self._details[symbol] = details
        return Signal(
            self.name,
            symbol,
            side,
            entry,
            stop,
            target,
            closed_at,
            reason,
            instrument_token=ctx.state.instrument_token,
        )

    def _go(self, symbol: str, candle: Candle, ctx: StrategyContext) -> Signal | None:
        p: GapStrategyParams = self.params
        lv = ctx.scan.levels
        up = lv["day_open"] > lv["prev_close"]
        buf = p.go_entry_buffer_pct / Decimal(100)
        if up and candle.close > lv["first15_high"] * (1 + buf):
            side = Side.BUY
        elif not up and candle.close < lv["first15_low"] * (1 - buf):
            side = Side.SELL
        else:
            return None
        entry, stop = candle.close, lv["day_open"]
        target = toward(entry + side.sign * p.go_target_r * abs(entry - stop), entry, ctx.tick)
        return self._signal(
            symbol,
            side,
            entry=entry,
            stop=stop,
            target=target,
            candle=candle,
            ctx=ctx,
            reason="gap-and-go break",
        )

    def _fill(self, symbol: str, candle: Candle, ctx: StrategyContext) -> Signal | None:
        p: GapStrategyParams = self.params
        lv = ctx.scan.levels
        day_open, prev_close = lv["day_open"], lv["prev_close"]
        up = day_open > prev_close
        prev = ctx.previous_candle(candle)
        if prev is None:
            return None
        if up and candle.close < prev.low and candle.close < day_open:
            side = Side.SELL
        elif not up and candle.close > prev.high and candle.close > day_open:
            side = Side.BUY
        else:
            return None
        entry = candle.close
        today = ctx.state.candles_1m
        buf = p.fill_stop_buffer_pct / Decimal(100)
        if side is Side.SELL:
            stop = away(max(c.high for c in today) * (1 + buf), entry, ctx.tick)
        else:
            stop = away(min(c.low for c in today) * (1 - buf), entry, ctx.tick)
        half = toward(day_open - (day_open - prev_close) / 2, entry, ctx.tick)
        partial = half if (half - entry) * side.sign > 0 and half != prev_close else None
        return self._signal(
            symbol,
            side,
            entry=entry,
            stop=stop,
            target=prev_close,
            candle=candle,
            ctx=ctx,
            reason="gap-fill reversal confirmed",
            partial=partial,
        )
