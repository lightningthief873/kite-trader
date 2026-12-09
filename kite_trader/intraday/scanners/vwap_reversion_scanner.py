"""B) VWAP reversion (mean reversion).

At scan time, using session-anchored VWAP and volume-weighted std bands on 1-min candles:
* the last completed candle stretched beyond VWAP +/- ``band_std`` std
  (low below the lower band -> long, high above the upper band -> short);
* the stretch is not news-driven: |gap from prev close| <= ``max_gap_pct``;
* the last candle shows rejection: it closed back inside the band, OR its rejection wick
  (lower wick for longs, upper for shorts) is >= ``min_wick_ratio`` of its range.
Score = |close - VWAP| / daily ATR. Entry = last close, target = VWAP, stop = the
rejection candle's extreme -/+ ``strategies.vwap_reversion.params.stop_atr5_multiple``
(0.2) x 5-min ATR, so normal Rs 0.05-0.10 noise does not stop the trade out. The
shortlist's quantity and charge check use this stop. No 5-min ATR -> rejected.
"""

from __future__ import annotations

from decimal import Decimal

from pydantic import Field

from kite_trader.config import Settings, StrategyConfig
from kite_trader.data.candle_builder import LiveState
from kite_trader.data.indicators import candles_to_frame, vwap_bands
from kite_trader.intraday.scanners.base import Candidate, Scanner, ScannerParams
from kite_trader.intraday.scanners.registry import register_scanner
from kite_trader.models import Side
from kite_trader.utils.ticks import Rounding, round_to_tick


class VwapReversionParams(ScannerParams):
    band_std: float = Field(default=2.0, gt=0)
    max_gap_pct: Decimal = Field(default=Decimal("3.0"), gt=0)
    min_wick_ratio: Decimal = Field(default=Decimal("0.5"), gt=0, le=1)
    min_candles: int = Field(default=5, ge=2)


def vwap_stop(
    extreme: Decimal, side: Side, multiple: Decimal, atr5: Decimal, tick: Decimal
) -> Decimal:
    """``multiple`` x 5-min ATR beyond the rejection candle's extreme, rounded to tick away
    from the trade, and always at least one tick beyond the extreme."""
    raw = extreme - side.sign * multiple * atr5
    stop = round_to_tick(raw, tick, Rounding.DOWN if side is Side.BUY else Rounding.UP)
    if (extreme - stop) * side.sign < tick:
        stop = extreme - side.sign * tick
    return stop


@register_scanner
class VwapReversionScanner(Scanner):
    name = "vwap_reversion"
    Params = VwapReversionParams

    def __init__(self, settings: Settings, strategy: StrategyConfig | None = None) -> None:
        super().__init__(settings, strategy)
        cfg = strategy or settings.strategies.get(self.name) or StrategyConfig()
        # One knob, owned by the strategy, so the shortlist is sized with the real stop.
        self.stop_atr5_multiple = Decimal(str(cfg.params.get("stop_atr5_multiple", "0.2")))

    def find_candidates(self, live: LiveState) -> list[Candidate]:  # noqa: PLR0915 - linear filters
        p: VwapReversionParams = self.params
        sess = self.settings.session
        out: list[Candidate] = []
        for token, st in live.symbols.items():
            stats = self.stats.get(token)
            if stats is None:
                self.reject(st.symbol, "no daily stats")
                continue
            candles = st.candles_between(sess.market_open, live.as_of.time())
            if len(candles) < p.min_candles:
                self.reject(st.symbol, f"only {len(candles)} candles")
                continue
            day_open = st.day_open
            assert day_open is not None  # candles exist
            gap_pct = (day_open - stats.prev_close) / stats.prev_close * 100
            if abs(gap_pct) > p.max_gap_pct:
                self.reject(st.symbol, f"gap {gap_pct:.2f}% (news-driven stretch)")
                continue

            bands = vwap_bands(candles_to_frame(candles), p.band_std).iloc[-1]
            vw = Decimal(str(round(float(bands["vwap"]), 4)))
            upper = Decimal(str(round(float(bands["upper"]), 4)))
            lower = Decimal(str(round(float(bands["lower"]), 4)))
            last = candles[-1]
            rng = last.high - last.low
            tick = st.tick_size

            side: Side
            if last.low < lower:
                side = Side.BUY
                wick = min(last.open, last.close) - last.low
                inside = last.close >= lower
                extreme = last.low
                target = round_to_tick(vw, tick, Rounding.DOWN)
            elif last.high > upper:
                side = Side.SELL
                wick = last.high - max(last.open, last.close)
                inside = last.close <= upper
                extreme = last.high
                target = round_to_tick(vw, tick, Rounding.UP)
            else:
                self.reject(st.symbol, "not stretched beyond the bands")
                continue

            wick_ok = rng > 0 and wick / rng >= p.min_wick_ratio
            if not (inside or wick_ok):
                self.reject(st.symbol, "no rejection on the last candle")
                continue
            atr5 = stats.live_atr_5m(st.candles(5, as_of=live.as_of), self.settings.data.atr_period)
            if not atr5:
                self.reject(st.symbol, "no 5-min ATR for the stop buffer")
                continue
            entry = last.close
            stop = vwap_stop(extreme, side, self.stop_atr5_multiple, atr5, tick)
            if (target - entry) * side.sign <= 0:
                self.reject(st.symbol, "VWAP target not beyond entry")
                continue
            distance_atr = abs(entry - vw) / stats.atr
            out.append(
                Candidate(
                    symbol=st.symbol,
                    instrument_token=token,
                    side=side,
                    score=float(distance_atr),
                    entry=entry,
                    stop=stop,
                    target=target,
                    levels={
                        "vwap": vw,
                        "upper_band": upper,
                        "lower_band": lower,
                        "candle_high": last.high,
                        "candle_low": last.low,
                    },
                    meta={
                        "distance_atr": float(distance_atr),
                        "gap_pct": float(gap_pct),
                        "closed_inside": inside,
                        "wick_ratio": float(wick / rng) if rng > 0 else 0.0,
                    },
                )
            )
        return out
