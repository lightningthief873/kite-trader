"""C) Gap scanner: gap-and-go vs gap-fill.

Gap% = (open - prev close) / prev close; keep ``min_gap_pct`` <= |gap| <= ``max_gap_pct``.
Classified at scan time from the first-15-minute close (the 09:29 candle's close):
* GO:   it closed in the gap direction beyond the opening price (above the open for a
        gap-up). Trade with the gap: stop = other end of the first 15 min,
        target = entry + gap size x ``go_target_gap_multiple``.
* FILL: price has already reversed through the opening price toward the prev close, and
        has not yet filled. Trade toward the prev close: target = prev close,
        stop = first-15-min extreme in the gap direction.
Score = reward/risk x first-15-min relative volume (1.0 if no volume baseline).
"""

from __future__ import annotations

import math
from decimal import Decimal

from pydantic import Field

from kite_trader.data.candle_builder import LiveState
from kite_trader.data.indicators import relative_volume
from kite_trader.intraday.scanners.base import Candidate, Scanner, ScannerParams
from kite_trader.intraday.scanners.registry import register_scanner
from kite_trader.models import Side
from kite_trader.utils.ticks import Rounding, round_to_tick

GO = "GO"
FILL = "FILL"


class GapParams(ScannerParams):
    min_gap_pct: Decimal = Field(default=Decimal("0.8"), ge=0)
    max_gap_pct: Decimal = Field(default=Decimal("3.0"), gt=0)
    go_target_gap_multiple: Decimal = Field(default=Decimal("1.0"), gt=0)
    min_or_candles: int = Field(default=10, ge=1, le=15)


@register_scanner
class GapScanner(Scanner):
    name = "gap"
    Params = GapParams

    def find_candidates(self, live: LiveState) -> list[Candidate]:
        p: GapParams = self.params
        sess = self.settings.session
        out: list[Candidate] = []
        for token, st in live.symbols.items():
            stats = self.stats.get(token)
            if stats is None:
                self.reject(st.symbol, "no daily stats")
                continue
            first15 = st.candles_between(sess.market_open, sess.scanner_end)
            if len(first15) < p.min_or_candles or st.day_open is None:
                self.reject(st.symbol, f"only {len(first15)} first-15-min candles")
                continue
            day_open, prev = st.day_open, stats.prev_close
            gap_pct = (day_open - prev) / prev * 100
            if not p.min_gap_pct <= abs(gap_pct) <= p.max_gap_pct:
                self.reject(st.symbol, f"gap {gap_pct:.2f}% outside band")
                continue
            up = gap_pct > 0
            direction = 1 if up else -1
            close15 = first15[-1].close
            hi15 = max(c.high for c in first15)
            lo15 = min(c.low for c in first15)
            tick = st.tick_size
            moved = (close15 - day_open) * direction

            if moved > 0:
                kind = GO
                side = Side.BUY if up else Side.SELL
                stop = lo15 - tick if up else hi15 + tick
                move = abs(day_open - prev) * p.go_target_gap_multiple
                target = round_to_tick(
                    close15 + direction * move, tick, Rounding.DOWN if up else Rounding.UP
                )
            elif moved < 0 and (close15 - prev) * direction > 0:
                kind = FILL
                side = Side.SELL if up else Side.BUY
                stop = hi15 + tick if up else lo15 - tick
                target = prev
            elif moved < 0:
                self.reject(st.symbol, "gap already filled")
                continue
            else:
                self.reject(st.symbol, "closed at the open: no classification")
                continue

            entry = close15
            risk = abs(entry - stop)
            reward = abs(target - entry)
            if risk <= 0 or (target - entry) * side.sign <= 0:
                self.reject(st.symbol, "degenerate levels")
                continue
            rvol = relative_volume(sum(c.volume for c in first15), stats.avg_first15_volume)
            weight = rvol if math.isfinite(rvol) else 1.0
            out.append(
                Candidate(
                    symbol=st.symbol,
                    instrument_token=token,
                    side=side,
                    score=float(reward / risk) * weight,
                    entry=entry,
                    stop=stop,
                    target=target,
                    levels={
                        "prev_close": prev,
                        "day_open": day_open,
                        "first15_high": hi15,
                        "first15_low": lo15,
                    },
                    meta={
                        "classification": kind,
                        "gap_pct": float(gap_pct),
                        "relative_volume": rvol,
                        "reward_risk": float(reward / risk),
                    },
                )
            )
        return out
