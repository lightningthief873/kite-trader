"""A) Opening Range Breakout (momentum).

Opening range (OR) = high/low of the 1-minute candles from market_open to scanner_end
(09:15-09:30). Keep symbols where:
* OR width is ``min_range_pct``..``max_range_pct`` of price (narrow = noise, wide = far SL);
* first-15-min volume / 20-day average first-15-min volume >= ``min_relative_volume``;
* daily ATR(14) >= ``min_atr_pct`` of price.
Score = relative volume x (ATR% / range%): active stocks with a tight range relative to
their usual daily movement. Direction is unknown until the breakout, so side is EITHER;
levels are costed as a long: entry OR high, stop OR low, target entry + range x multiple.
"""

from __future__ import annotations

from decimal import Decimal

from pydantic import Field

from kite_trader.data.candle_builder import LiveState
from kite_trader.data.indicators import relative_volume
from kite_trader.intraday.scanners.base import Candidate, Scanner, ScannerParams
from kite_trader.intraday.scanners.registry import register_scanner
from kite_trader.utils.ticks import Rounding, round_to_tick


class OrbParams(ScannerParams):
    min_range_pct: Decimal = Field(default=Decimal("0.4"), gt=0)
    max_range_pct: Decimal = Field(default=Decimal("1.5"), gt=0)
    min_relative_volume: float = Field(default=1.5, gt=0)
    min_atr_pct: Decimal = Field(default=Decimal("1.5"), ge=0)
    target_range_multiple: Decimal = Field(default=Decimal("1.0"), gt=0)
    min_or_candles: int = Field(default=10, ge=1, le=15)  # data-coverage guard


@register_scanner
class OrbScanner(Scanner):
    name = "orb"
    Params = OrbParams

    def find_candidates(self, live: LiveState) -> list[Candidate]:
        p: OrbParams = self.params
        sess = self.settings.session
        out: list[Candidate] = []
        for token, st in live.symbols.items():
            stats = self.stats.get(token)
            if stats is None:
                self.reject(st.symbol, "no daily stats")
                continue
            orc = st.candles_between(sess.market_open, sess.scanner_end)
            if len(orc) < p.min_or_candles:
                self.reject(st.symbol, f"only {len(orc)} opening-range candles")
                continue
            hi = max(c.high for c in orc)
            lo = min(c.low for c in orc)
            mid = (hi + lo) / 2
            range_pct = (hi - lo) / mid * 100
            if not p.min_range_pct <= range_pct <= p.max_range_pct:
                self.reject(st.symbol, f"range {range_pct:.2f}% outside band")
                continue
            vol15 = sum(c.volume for c in orc)
            rvol = relative_volume(vol15, stats.avg_first15_volume)
            if not rvol >= p.min_relative_volume:  # also rejects NaN (no baseline)
                self.reject(st.symbol, f"relative volume {rvol:.2f} too low")
                continue
            atr_pct = stats.atr_pct
            if atr_pct < p.min_atr_pct:
                self.reject(st.symbol, f"ATR {atr_pct:.2f}% too low")
                continue
            width = hi - lo
            target = round_to_tick(
                hi + width * p.target_range_multiple, st.tick_size, Rounding.DOWN
            )
            out.append(
                Candidate(
                    symbol=st.symbol,
                    instrument_token=token,
                    side=None,
                    score=rvol * float(atr_pct / range_pct),
                    entry=hi,
                    stop=lo,
                    target=target,
                    levels={
                        "or_high": hi,
                        "or_low": lo,
                        "or_mid": round_to_tick(mid, st.tick_size),
                    },
                    meta={
                        "range_pct": float(range_pct),
                        "relative_volume": rvol,
                        "atr_pct": float(atr_pct),
                        "first15_volume": vol15,
                    },
                )
            )
        return out
