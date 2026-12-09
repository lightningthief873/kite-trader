"""Scanner filters, ranking, shared base filters and the registry, on synthetic data."""

from __future__ import annotations

import json
from dataclasses import replace
from decimal import Decimal as D
from typing import Any

import pytest

from kite_trader.config import ConfigError, Settings, StrategyConfig
from kite_trader.data.candle_builder import LiveState, SymbolState
from kite_trader.data.indicators import candles_to_frame, vwap_bands
from kite_trader.intraday.scanners import registry
from kite_trader.intraday.scanners.base import Candidate, Scanner, planned_quantity
from kite_trader.intraday.scanners.gap_scanner import GapScanner
from kite_trader.intraday.scanners.orb_scanner import OrbScanner
from kite_trader.intraday.scanners.vwap_reversion_scanner import VwapReversionScanner, vwap_stop
from kite_trader.models import Candle, Side
from kite_trader.utils.ticks import Rounding, round_to_tick
from tests.market import bar, live, path_candles, state, stats

# ---------------------------------------------------------------- helpers


def or_candles(mid: str, half: str, *, volume: int = 10_000, n: int = 15) -> list[Candle]:
    """n one-minute candles oscillating so the opening range is mid +/- half."""
    m, h = D(mid), D(half)
    out = []
    for i in range(n):
        hi = m + h if i % 2 == 0 else m + h / 2
        lo = m - h / 2 if i % 2 == 0 else m - h
        out.append(bar(i, str(m), str(hi), str(lo), str(m), volume))
    return out


def with_settings(settings: Settings, **scan: Any) -> Settings:
    return settings.model_copy(update={"scan": settings.scan.model_copy(update=scan)})


def make(cls: type[Scanner], settings: Settings, st: dict[int, Any], **params: Any) -> Scanner:
    base = settings.strategies[cls.name]
    cfg = base.model_copy(update={"scanner": {**base.scanner, **params}})
    s = cls(settings, cfg)
    s.prepare(st)
    return s


# ---------------------------------------------------------------- ORB


def test_orb_filters_and_ranking(settings: Settings) -> None:
    # Range 498..502 on ~500 = 0.8%; volume 150k vs 75k avg = rvol 2.0; ATR 10 = 2%.
    good = state(1, "GOOD", or_candles("500", "2"))
    # Same, but 3x the volume -> higher score.
    better = state(2, "BETTER", or_candles("500", "2", volume=30_000))
    narrow = state(3, "NARROW", or_candles("500", "0.5"))  # 0.2% range
    wide = state(4, "WIDE", or_candles("500", "5"))  # 2.0% range
    quiet = state(5, "QUIET", or_candles("500", "2", volume=5_000))  # rvol 1.0
    calm = state(6, "CALM", or_candles("500", "2"))  # ATR 1% only
    st = {
        1: stats(1, "GOOD", "500", "10"),
        2: stats(2, "BETTER", "500", "10"),
        3: stats(3, "NARROW", "500", "10"),
        4: stats(4, "WIDE", "500", "10"),
        5: stats(5, "QUIET", "500", "10"),
        6: stats(6, "CALM", "500", "5"),
    }
    scanner = make(OrbScanner, settings, st)
    results = scanner.scan(live(good, better, narrow, wide, quiet, calm))
    assert [r.symbol for r in results] == ["BETTER", "GOOD"]
    r = results[1]
    assert r.side is None
    assert r.levels["or_high"] == D("502") and r.levels["or_low"] == D("498")
    assert (r.entry, r.stop, r.target) == (D("502"), D("498"), D("506.00"))
    # score = rvol x ATR% / range% = 2.0 x 2.0 / 0.8 = 5.0
    assert r.score == pytest.approx(5.0)
    assert r.quantity == 3  # floor(15 / 4)
    assert r.expected_move_rupees == D("12")
    assert "range" in scanner.rejections["NARROW"] and "range" in scanner.rejections["WIDE"]
    assert "relative volume" in scanner.rejections["QUIET"]
    assert "ATR" in scanner.rejections["CALM"]


def test_orb_top_n(settings: Settings) -> None:
    states = [
        state(i, f"S{i}", or_candles("500", "2", volume=10_000 + i * 1000)) for i in range(1, 7)
    ]
    st = {i: stats(i, f"S{i}", "500", "10") for i in range(1, 7)}
    results = make(OrbScanner, settings, st).scan(live(*states))
    assert [r.symbol for r in results] == ["S6", "S5", "S4", "S3"]  # top 4 by volume


def test_orb_needs_opening_range_coverage(settings: Settings) -> None:
    s = make(OrbScanner, settings, {1: stats(1, "A", "500", "10")})
    assert s.scan(live(state(1, "A", or_candles("500", "2", n=5)))) == []
    assert "opening-range candles" in s.rejections["A"]


# ---------------------------------------------------------------- shared base filters


def test_spread_filter(settings: Settings) -> None:
    st = {1: stats(1, "A", "500", "10"), 2: stats(2, "B", "500", "10")}
    tight = state(1, "A", or_candles("500", "2"), bid="499.90", ask="500.10")  # 0.04%
    wide = state(2, "B", or_candles("500", "2"), bid="499.80", ask="500.20")  # 0.08%
    s = make(OrbScanner, settings, st)
    assert [r.symbol for r in s.scan(live(tight, wide))] == ["A"]
    assert "spread" in s.rejections["B"]


def test_missing_depth_rejected(settings: Settings) -> None:
    candles = or_candles("500", "2")
    no_depth = SymbolState(1, "A", D("0.05"), tuple(candles), None)
    s = make(OrbScanner, settings, {1: stats(1, "A", "500", "10")})
    assert s.scan(LiveState(as_of=candles[-1].ts, symbols={1: no_depth})) == []
    assert "depth" in s.rejections["A"]


def test_charge_filter(settings: Settings) -> None:
    st = {1: stats(1, "A", "500", "10")}
    s = make(OrbScanner, with_settings(settings, min_reward_cost_ratio=D("10")), st)
    assert s.scan(live(state(1, "A", or_candles("500", "2")))) == []
    assert "cost" in s.rejections["A"]  # Rs 12 move < 10 x ~Rs 1.6 cost


def test_stop_too_wide_for_risk(settings: Settings) -> None:
    # 4000 +/- 28 (1.4% range): 56 per share > Rs 15 risk -> qty 0
    st = {1: stats(1, "A", "4000", "80")}
    s = make(OrbScanner, settings, st)
    assert s.scan(live(state(1, "A", or_candles("4000", "28")))) == []
    assert "qty < 1" in s.rejections["A"]


def test_planned_quantity_caps(settings: Settings) -> None:
    assert planned_quantity(D("500"), D("498"), settings) == 7  # 15 / 2
    # 15 / 0.05 = 300 shares but notional cap 10000 x 5 / 6 = 8333 -> 83 at Rs 100
    assert planned_quantity(D("100"), D("99.95"), settings) == 83
    assert planned_quantity(D("100"), D("100"), settings) == 0


# ---------------------------------------------------------------- VWAP reversion


FLAT = ["100.3", "99.8", "100.2", "99.7", "100.3", "99.8", "100.2", "100.0"]


def stretched_down(last: Candle) -> list[Candle]:
    return [*path_candles("100", FLAT, wick="0.30", volume=1000), last]


def mirror(c: Candle) -> Candle:
    two = D(200)
    return Candle(c.ts, two - c.open, two - c.low, two - c.high, two - c.close, c.volume)


def test_vwap_long_on_rejection(settings: Settings) -> None:
    # Hammer: opens 99.5, spikes to 97.0, closes back at 98.8 (inside the lower band).
    candles = stretched_down(bar(8, "99.5", "99.6", "97.0", "98.8", 3000))
    bands = vwap_bands(candles_to_frame(candles), 2.0).iloc[-1]
    assert candles[-1].low < D(str(bands["lower"])) <= candles[-1].close  # fixture sanity
    s = make(VwapReversionScanner, settings, {1: replace(stats(1, "A", "100", "2"), atr_5m=D(2))})
    lv = live(state(1, "A", candles))
    (r,) = s.scan(lv)
    assert r.side is Side.BUY
    # 5-min ATR: seed 2.00, Wilder-updated with today's 09:15 bar (TR 1.20) and the
    # 09:20 bar (TR 3.60): (2 x 13 + 1.2) / 14 = 1.942857, (1.942857 x 13 + 3.6) / 14
    atr5 = s.stats[1].live_atr_5m(lv.symbols[1].candles(5, as_of=lv.as_of))
    assert atr5 is not None and abs(atr5 - D("2.061224")) < D("0.000001")
    # Stop = 97.00 - 0.2 x 2.0612 = 96.588, rounded down: 96.55, not 1 tick (96.95).
    assert r.entry == D("98.8") and r.stop == D("96.55")
    assert r.quantity == 6  # floor(15 / 2.25): sized on the real stop
    vw = D(str(round(float(bands["vwap"]), 4)))
    assert r.target == round_to_tick(vw, D("0.05"), Rounding.DOWN)
    assert r.score == pytest.approx(float(abs(D("98.8") - vw) / 2), rel=1e-6)
    assert r.meta["closed_inside"] is True


def test_vwap_short_is_mirror(settings: Settings) -> None:
    candles = [mirror(c) for c in stretched_down(bar(8, "99.5", "99.6", "97.0", "98.8", 3000))]
    s = make(VwapReversionScanner, settings, {1: replace(stats(1, "A", "100", "2"), atr_5m=D(2))})
    (r,) = s.scan(live(state(1, "A", candles)))
    assert r.side is Side.SELL and r.entry == D("101.2") and r.stop == D("103.45")  # mirror
    assert r.target < r.entry


def test_vwap_stop_rule() -> None:
    t = D("0.05")
    # 0.2 x 1.30 = 0.26 beyond 97.00 -> 96.74 -> rounded away from entry: 96.70
    assert vwap_stop(D("97.00"), Side.BUY, D("0.2"), D("1.30"), t) == D("96.70")
    assert vwap_stop(D("103.00"), Side.SELL, D("0.2"), D("1.30"), t) == D("103.30")
    # tiny ATR (or multiple 0) still leaves at least one tick beyond the extreme
    assert vwap_stop(D("97.00"), Side.BUY, D("0.2"), D("0.10"), t) == D("96.95")
    assert vwap_stop(D("97.00"), Side.BUY, D("0"), D("1.30"), t) == D("96.95")


def test_vwap_stop_multiple_comes_from_strategy_params(settings: Settings) -> None:
    candles = stretched_down(bar(8, "99.5", "99.6", "97.0", "98.8", 3000))
    base = settings.strategies["vwap_reversion"]
    cfg = base.model_copy(update={"params": {**base.params, "stop_atr5_multiple": D("0.5")}})
    s = VwapReversionScanner(settings, cfg)
    s.prepare({1: replace(stats(1, "A", "100", "2"), atr_5m=D(2))})
    (r,) = s.scan(live(state(1, "A", candles)))
    assert r.stop == D("95.95")  # 97.00 - 0.5 x 2.0612 = 95.969, rounded down


def test_vwap_wick_rejection_alone_is_enough(settings: Settings) -> None:
    # Low-volume hammer: closes below the band, lower wick 1.4 of a 2.5 range (56%).
    candles = stretched_down(bar(8, "99.4", "99.5", "97.0", "98.4", 300))
    lower = D(str(vwap_bands(candles_to_frame(candles), 2.0).iloc[-1]["lower"]))
    assert candles[-1].close < lower  # outside the band
    (r,) = make(VwapReversionScanner, settings, {1: stats(1, "A", "100", "2")}).scan(
        live(state(1, "A", candles))
    )
    assert r.meta["closed_inside"] is False and r.meta["wick_ratio"] >= 0.5


def test_vwap_rejects_without_rejection_candle(settings: Settings) -> None:
    # Closes at the low: no wick, outside band.
    candles = stretched_down(bar(8, "99.5", "99.6", "97.0", "97.05", 3000))
    s = make(VwapReversionScanner, settings, {1: stats(1, "A", "100", "2")})
    assert s.scan(live(state(1, "A", candles))) == []
    assert "rejection" in s.rejections["A"]


def test_vwap_rejects_gap_driven_and_unstretched(settings: Settings) -> None:
    candles = stretched_down(bar(8, "99.5", "99.6", "97.0", "98.8", 3000))
    flat = [bar(i, "100", "100", "100", "100", 1000) for i in range(9)]  # std 0
    st = {1: stats(1, "GAP", "96", "2"), 2: stats(2, "FLAT", "100", "2")}  # 4.2% gap
    s = make(VwapReversionScanner, settings, st)
    assert s.scan(live(state(1, "GAP", candles), state(2, "FLAT", flat))) == []
    assert "gap" in s.rejections["GAP"]
    assert "not stretched" in s.rejections["FLAT"]


# ---------------------------------------------------------------- Gap


def gap_candles(open_: str, closes: list[str]) -> list[Candle]:
    pad = closes + [closes[-1]] * (15 - len(closes))
    return path_candles(open_, pad, wick="0.10")


def test_gap_and_go_long(settings: Settings) -> None:
    # prev 100, open 102 (+2%), first 15 min climbs to close 103.
    candles = gap_candles("102", ["102.2", "102.5", "102.8", "103"])
    s = make(GapScanner, settings, {1: stats(1, "A", "100", "3")})
    (r,) = s.scan(live(state(1, "A", candles)))
    assert r.meta["classification"] == "GO" and r.side is Side.BUY
    assert r.entry == D("103")
    assert r.stop == D("101.85")  # first-15 low (101.90) - 1 tick
    assert r.target == D("105.00")  # 103 + gap 2.00
    assert r.levels["prev_close"] == D("100") and r.levels["day_open"] == D("102")


def test_gap_fill_short(settings: Settings) -> None:
    # prev 100, open 102, reverses through the open to 101 (not yet filled).
    candles = gap_candles("102", ["102.2", "101.8", "101.4", "101"])
    (r,) = make(GapScanner, settings, {1: stats(1, "A", "100", "3")}).scan(
        live(state(1, "A", candles))
    )
    assert r.meta["classification"] == "FILL" and r.side is Side.SELL
    assert r.target == D("100") and r.entry == D("101")
    assert r.stop == D("102.35")  # first-15 high (102.30) + 1 tick


def test_gap_down_go_short(settings: Settings) -> None:
    candles = gap_candles("98", ["97.8", "97.5", "97.2", "97"])
    (r,) = make(GapScanner, settings, {1: stats(1, "A", "100", "3")}).scan(
        live(state(1, "A", candles))
    )
    assert r.meta["classification"] == "GO" and r.side is Side.SELL
    assert r.target == D("95.00") and r.stop == D("98.15")


def test_gap_rejections(settings: Settings) -> None:
    st = {
        1: stats(1, "SMALL", "100", "3"),
        2: stats(2, "BIG", "100", "3"),
        3: stats(3, "FILLED", "100", "3"),
    }
    small = state(1, "SMALL", gap_candles("100.5", ["100.6", "100.8"]))  # 0.5%
    big = state(2, "BIG", gap_candles("104", ["104.2", "104.5"]))  # 4%
    filled = state(3, "FILLED", gap_candles("102", ["101", "100.2", "99.6"]))
    s = make(GapScanner, settings, st)
    assert s.scan(live(small, big, filled)) == []
    assert "outside band" in s.rejections["SMALL"] and "outside band" in s.rejections["BIG"]
    assert "already filled" in s.rejections["FILLED"]


def test_gap_uses_exchange_open(settings: Settings) -> None:
    # First candle opens at 101 but the exchange open (tick.day_open) is 102.
    candles = gap_candles("101", ["102.2", "102.5", "102.8", "103"])
    (r,) = make(GapScanner, settings, {1: stats(1, "A", "100", "3")}).scan(
        live(state(1, "A", candles, day_open="102"))
    )
    assert r.levels["day_open"] == D("102")


# ---------------------------------------------------------------- registry & output


def test_registry_discovers_builtin_scanners(settings: Settings) -> None:
    found = registry.discover()
    assert {"orb", "vwap_reversion", "gap"} <= set(found)
    built = registry.build_scanners(settings)
    assert sorted(s.name for s in built) == ["gap", "orb", "vwap_reversion"]
    assert all(s.top_n == 4 for s in built)


def test_registry_plugin_and_errors(settings: Settings) -> None:
    @registry.register_scanner
    class DummyScanner(Scanner):
        name = "dummy_test"

        def find_candidates(self, live: LiveState) -> list[Candidate]:
            return []

    try:
        (d,) = registry.build_scanners(settings, ["dummy_test"])
        assert isinstance(d, DummyScanner)
        with pytest.raises(ValueError, match="already registered"):
            registry.register_scanner(type("Other", (DummyScanner,), {"name": "dummy_test"}))
    finally:
        registry._REGISTRY.pop("dummy_test", None)
    with pytest.raises(ConfigError, match="no registered scanner"):
        registry.build_scanners(settings, ["nope"])
    bad = settings.model_copy(
        update={
            "strategies": {
                "orb": StrategyConfig(enabled=True, scanner={"min_range_pct": 0.4, "typo": 1})
            }
        }
    )
    with pytest.raises(ConfigError, match=r"strategies\.orb\.scanner"):
        registry.build_scanners(bad)


def test_result_json_serialisable(settings: Settings) -> None:
    (r,) = make(OrbScanner, settings, {1: stats(1, "A", "500", "10")}).scan(
        live(state(1, "A", or_candles("500", "2")))
    )
    payload = json.loads(json.dumps(r.to_json()))
    assert payload["side"] == "EITHER" and payload["levels"]["or_high"] == "502"
