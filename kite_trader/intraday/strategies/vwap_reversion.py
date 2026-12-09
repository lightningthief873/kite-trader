"""VWAP reversion.

* Entry: LIMIT at the rejection candle's close (from the scanner), back toward VWAP.
  Cancelled if unfilled after ``entry_valid_minutes``.
* SL: beyond the stretch candle's extreme by ``stop_atr5_multiple`` (0.2) x 5-min ATR,
  recomputed with the latest 5-min candles. No ATR -> no trade (never a 1-tick stop).
* Target: current session VWAP or ``target_r_cap`` x R, whichever is closer.
* Time stop: exit if the target is not reached ``time_stop_minutes`` after the fill.
One signal per symbol, evaluated on the first candle after the scan.
"""

from __future__ import annotations

from datetime import timedelta
from decimal import Decimal

from pydantic import Field

from kite_trader.data.indicators import candles_to_frame, vwap
from kite_trader.intraday.scanners.vwap_reversion_scanner import vwap_stop
from kite_trader.intraday.strategies.base import Strategy, StrategyContext, StrategyParams, toward
from kite_trader.intraday.strategies.registry import register_strategy
from kite_trader.models import Candle, Side, Signal


class VwapReversionStrategyParams(StrategyParams):
    stop_atr5_multiple: Decimal = Field(default=Decimal("0.2"), ge=0)
    target_r_cap: Decimal = Field(default=Decimal("1.2"), gt=0)
    time_stop_minutes: int = Field(default=20, ge=1)
    entry_valid_minutes: int = Field(default=5, ge=1)


@register_strategy
class VwapReversionStrategy(Strategy):
    name = "vwap_reversion"
    Params = VwapReversionStrategyParams

    def on_candle(self, symbol: str, candle: Candle, ctx: StrategyContext) -> Signal | None:
        p: VwapReversionStrategyParams = self.params
        if symbol in self.fired:
            return None
        self.fired.add(symbol)
        scan = ctx.scan
        if scan.side is None:
            return None
        side = scan.side
        extreme = scan.levels["candle_low"] if side is Side.BUY else scan.levels["candle_high"]
        entry, tick = scan.entry, ctx.tick
        if (candle.close - extreme) * side.sign <= 0:
            self.skip(symbol, "stretch continued past the rejection extreme")
            return None
        atr5 = ctx.atr_5m()
        if not atr5:  # a 1-tick stop would be inside normal noise: no ATR, no trade
            self.skip(symbol, "no 5-min ATR for the stop buffer")
            return None
        stop = vwap_stop(extreme, side, p.stop_atr5_multiple, atr5, tick)
        risk = abs(entry - stop)

        session = ctx.state.candles_between(self.settings.session.market_open, ctx.now.time())
        vw = Decimal(str(round(float(vwap(candles_to_frame(session)).iloc[-1]), 4)))
        r_target = entry + side.sign * p.target_r_cap * risk
        target = min((vw, r_target), key=lambda t: abs(t - entry))
        target = toward(target, entry, tick)
        if (target - entry) * side.sign <= 0:
            self.skip(symbol, f"VWAP {vw} not beyond entry {entry}")
            return None

        now = ctx.now
        self._details[symbol] = {
            "entry_limit": entry,
            "time_stop_minutes": p.time_stop_minutes,
            "entry_valid_until": now + timedelta(minutes=p.entry_valid_minutes),
        }
        return Signal(
            strategy=self.name,
            tradingsymbol=symbol,
            side=side,
            entry=entry,
            stop=stop,
            target=target,
            ts=now,
            reason=f"rejection beyond VWAP band; VWAP {vw}",
            instrument_token=ctx.state.instrument_token,
        )
