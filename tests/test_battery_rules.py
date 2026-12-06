"""Battery Layer 1 rule library: hand-built candles per rule, mirror symmetry and
look-ahead (an event at bar t must not change when later bars are added)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import date, timedelta

import numpy as np
import pytest

from kite_trader.research.battery import indicators as ind
from kite_trader.research.battery import rules as R  # noqa: N812
from kite_trader.weekly.data import Bars

D0 = date(2020, 1, 1)


def mk(
    o: Sequence[float] | np.ndarray,
    h: Sequence[float] | np.ndarray,
    lo: Sequence[float] | np.ndarray,
    c: Sequence[float] | np.ndarray,
    v: Sequence[float] | np.ndarray | None = None,
) -> Bars:
    n = len(c)
    return Bars(
        np.array([D0 + timedelta(days=i) for i in range(n)], dtype=object),
        np.asarray(o, float),
        np.asarray(h, float),
        np.asarray(lo, float),
        np.asarray(c, float),
        np.asarray(v if v is not None else [1000.0] * n, float),
    )


def flat(closes: Sequence[float], spread: float = 1.0) -> Bars:
    """open = close, high/low = close +/- spread."""
    c = np.asarray(closes, float)
    return mk(c, c + spread, c - spread, c)


def mirror(b: Bars, k: float = 400.0) -> Bars:
    """Price reflected around k/2: highs become lows. Bullish <-> bearish."""
    return Bars(b.dates, k - b.open, k - b.low, k - b.high, k - b.close, b.volume)


def events(sig: np.ndarray) -> dict[int, int]:
    return {int(i): int(sig[i]) for i in np.flatnonzero(sig)}


def declining(n: int = 25, start: float = 100.0) -> list[tuple[float, float, float, float]]:
    """Bearish bars, close falling 1 per bar: (open, high, low, close)."""
    out = []
    for i in range(n):
        c = start - i
        o = c + 0.5
        out.append((o, o + 0.2, c - 0.2, c))
    return out


def rising(n: int = 25, start: float = 100.0) -> list[tuple[float, float, float, float]]:
    out = []
    for i in range(n):
        c = start + i
        o = c - 0.5
        out.append((o, c + 0.2, o - 0.2, c))
    return out


def ohlc(
    rows: Sequence[tuple[float, float, float, float]], v: Sequence[float] | None = None
) -> Bars:
    o, h, lo, c = (list(x) for x in zip(*rows, strict=True))
    return mk(o, h, lo, c, v)


# ------------------------------------------------------------------ hand-built cases
# Each: rule -> (bars, expected {bar: direction}) for the LONG side; the mirrored bars
# must give the same bars with the opposite direction (two-sided rules).


def _step(levels: Sequence[tuple[float, int]]) -> Bars:
    return flat([lvl for lvl, n in levels for _ in range(n)])


def _decline_then(close_jump: float, n: int = 30) -> Bars:
    c = [100.0 - i for i in range(n)] + [100.0 - (n - 1) + close_jump]
    return flat(c)


def _rsi2_case() -> Bars:
    return flat([100.0 + i for i in range(10)] + [99.0])  # +1 x9 then -10


def _bollinger_case() -> Bars:
    c = [100.0 if i % 2 == 0 else 101.0 for i in range(25)] + [95.0, 100.0]
    return flat(c, 0.5)


def _osc_case() -> Bars:
    """Steady decline then one +10 bar (stochastic, CCI, Williams %R)."""
    return _decline_then(10.0, 25)


def _supertrend_case() -> Bars:
    return _step([(100.0, 30), (80.0, 10), (120.0, 10)])


def _psar_case() -> Bars:
    c = [100.0 + i for i in range(20)] + [80.0, 130.0]
    return flat(c)


def _donchian(n_flat: int) -> Bars:
    c = [100.0] * n_flat + [102.0, 102.0, 97.0]
    return flat(c)


def _engulfing() -> Bars:
    rows = declining()
    rows.append((75.8, 77.1, 75.7, 77.0))  # bullish, engulfs bar 24's body (76.5 -> 76)
    return ohlc(rows)


def _hammer() -> Bars:
    rows = declining()
    rows.append((75.6, 75.85, 74.5, 75.8))
    return ohlc(rows)


def _doji() -> Bars:
    rows = declining()
    rows.append((75.5, 76.0, 75.0, 75.52))
    return ohlc(rows)


def _morning_star() -> Bars:
    rows = declining(24)  # bar 23: open 77.5, close 77
    rows.append((76.9, 77.0, 76.6, 76.8))  # small star at/below bar 23's close
    rows.append((76.9, 77.7, 76.8, 77.6))  # bullish, closes above 77.25
    return ohlc(rows)


def _soldiers() -> Bars:
    rows = declining()
    for o, c in ((75.8, 76.8), (76.3, 77.6), (77.0, 78.4)):
        rows.append((o, c + 0.1, o - 0.1, c))
    return ohlc(rows)


def _inside_bar() -> Bars:
    rows = rising()  # bar 24: high 124.2, low 123.3
    rows.append((123.8, 124.1, 123.7, 124.0))  # inside bar
    rows.append((124.0, 124.6, 123.9, 124.5))  # closes above the inside bar's high
    return ohlc(rows)


def _nr7() -> Bars:
    # widening ranges, so no earlier bar ties for the narrowest of 7
    rows = [(o, h + 0.01 * i, lo, c) for i, (o, h, lo, c) in enumerate(rising())]
    rows.append((124.9, 125.05, 124.85, 125.0))  # narrowest range of 7
    rows.append((125.0, 125.6, 124.9, 125.5))
    return ohlc(rows)


def _volume() -> Bars:
    rows = [(100.0, 101.0, 99.0, 100.0)] * 25 + [(100.0, 101.0, 99.0, 100.9)]
    return ohlc(rows, [100.0] * 25 + [300.0])


def _adx_case() -> Bars:
    c = [100.0 + 2 * i for i in range(40)] + [178.0 - 4 * i for i in range(1, 16)]
    return flat(c)


CASES: dict[str, tuple[Callable[[], Bars], dict[int, int]]] = {
    "ema_cross_9_21": (lambda: _step([(100.0, 40), (110.0, 20), (90.0, 40)]), {40: 1, 60: -1}),
    "ema_cross_20_50": (lambda: _step([(100.0, 80), (110.0, 60), (90.0, 60)]), {80: 1, 140: -1}),
    "ema_cross_50_200": (
        lambda: _step([(100.0, 250), (110.0, 300), (90.0, 300)]),
        {250: 1, 550: -1},
    ),
    "close_cross_ema20": (lambda: flat([100.0] * 30 + [101.0] + [100.0] * 10), {30: 1, 31: -1}),
    "macd_zero_cross": (lambda: _step([(100.0, 60), (110.0, 40), (90.0, 40)]), {60: 1, 100: -1}),
    "supertrend_flip": (_supertrend_case, {30: -1, 40: 1}),
    "psar_flip": (_psar_case, {20: -1, 21: 1}),
    "donchian_20": (lambda: _donchian(30), {30: 1, 32: -1}),
    "donchian_55": (lambda: _donchian(60), {60: 1, 62: -1}),
    "high_52w": (lambda: flat([100.0] * 260 + [102.0]), {260: 1}),
    "rsi14_30_70": (lambda: _decline_then(10.0), {30: 1}),
    "rsi2_10_90": (_rsi2_case, {10: 1}),
    "bollinger_reentry": (_bollinger_case, {26: 1}),
    "stochastic_cross": (_osc_case, {25: 1}),
    "cci_reentry": (_osc_case, {25: 1}),
    "williams_r_reentry": (_osc_case, {25: 1}),
    "engulfing": (_engulfing, {25: 1}),
    "hammer": (_hammer, {25: 1}),
    "doji_after_move": (_doji, {25: 1}),
    "morning_evening_star": (_morning_star, {25: 1}),
    "three_soldiers_crows": (_soldiers, {27: 1}),
    "inside_bar_breakout": (_inside_bar, {26: 1}),
    "nr7_breakout": (_nr7, {26: 1}),
    "volume_spike": (_volume, {25: 1}),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_rule_hand_built(name: str) -> None:
    make, expected = CASES[name]
    assert events(R.RULES[name].fn(make())) == expected


@pytest.mark.parametrize(
    # supertrend starts in an up trend (convention), so its mirror has no first flip
    "name",
    sorted(n for n in CASES if R.RULES[n].sides == "both" and n != "supertrend_flip"),
)
def test_rule_mirror_gives_short(name: str) -> None:
    """Reflecting prices turns each long event into a short one at the same bar."""
    make, expected = CASES[name]
    assert events(R.RULES[name].fn(mirror(make()))) == {i: -d for i, d in expected.items()}


def test_supertrend_mirror_flips_down_only_after_starting_up() -> None:
    assert events(R.supertrend_flip(mirror(_supertrend_case()))) == {40: -1}


def test_one_sided_rules() -> None:
    assert events(R.shooting_star(mirror(_hammer()))) == {25: -1}
    assert events(R.shooting_star(_hammer())) == {}
    assert events(R.hammer(mirror(_hammer()))) == {}
    assert events(R.high_52w(mirror(flat([100.0] * 260 + [102.0])))) == {}


def test_rsi14_needs_a_real_recovery() -> None:
    # After 29 losses of 1, a +3 bar gives RSI = 100*3/(3+13) = 18.75 < 30: no event.
    assert events(R.rsi14_30_70(_decline_then(3.0))) == {}
    r = ind.rsi(_decline_then(10.0).close, 14)
    assert r[29] == pytest.approx(0.0) and r[30] == pytest.approx(100 * 10 / 23)


def test_macd_signal_cross_and_adx() -> None:
    ev = events(R.macd_signal_cross(_step([(100.0, 60), (110.0, 40)])))
    assert next(iter(ev.items())) == (60, 1)  # the step crosses the signal line at once
    assert -1 in ev.values()  # the signal line catches up later: a bearish cross
    b = _adx_case()
    ev = events(R.adx_di_cross(b))
    assert list(ev.values()) == [-1] and 40 <= next(iter(ev)) < 55  # in the decline
    a, pdi, mdi = ind.adx(b, 14)
    t = next(iter(ev))
    assert a[t] > 25 and mdi[t] > pdi[t] and mdi[t - 1] <= pdi[t - 1]


def test_candles_need_trend_context() -> None:
    # The same bullish engulfing after a RISE (close above SMA20) is not an event.
    rows = rising()
    rows.append((124.5, 124.6, 123.9, 124.0))  # bearish
    rows.append((123.9, 125.2, 123.8, 125.0))  # engulfing
    assert events(R.engulfing(ohlc(rows))) == {}


def test_events_frame() -> None:
    df = R.events("donchian_20", "AAA", _donchian(30))
    assert df.columns == ["symbol", "ts", "direction"]
    assert df.rows() == [("AAA", D0 + timedelta(days=30), 1), ("AAA", D0 + timedelta(days=32), -1)]


def test_rules_for_timeframes() -> None:
    assert "high_52w" in [r.name for r in R.rules_for("daily")]
    assert "high_52w" not in [r.name for r in R.rules_for("intraday")]
    assert len(R.rules_for("daily")) == len(R.RULES) == 27
    with pytest.raises(KeyError):
        R.rules_for("daily", ["nope"])


# ------------------------------------------------------------------ look-ahead


def _random_walk(n: int = 1200, seed: int = 7) -> Bars:
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, n)))
    o = c * np.exp(rng.normal(0, 0.005, n))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.006, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.006, n)))
    v = rng.lognormal(10, 0.6, n)
    return mk(o, h, lo, c, v)


def _cut(b: Bars, k: int) -> Bars:
    return Bars(*(a[: k + 1] for a in b))  # type: ignore[arg-type]


@pytest.mark.parametrize("name", sorted(R.RULES))
def test_rules_have_no_look_ahead(name: str) -> None:
    """Signals computed on bars 0..k equal the full-history signals at 0..k."""
    b = _random_walk()
    full = R.RULES[name].fn(b)
    for k in (40, 150, 280, 401, 555, 870, len(b) - 2):
        assert np.array_equal(R.RULES[name].fn(_cut(b, k)), full[: k + 1]), k
    assert np.any(full != 0) or name in {"three_soldiers_crows", "morning_evening_star"}


INDICATORS: dict[str, Callable[[Bars], np.ndarray]] = {
    "ema": lambda b: ind.ema(b.close, 21),
    "rsi": lambda b: ind.rsi(b.close, 14),
    "atr": lambda b: ind.atr(b, 14),
    "bollinger": lambda b: np.column_stack(ind.bollinger(b.close)),
    "macd": lambda b: np.column_stack(ind.macd(b.close)),
    "stochastic": lambda b: np.column_stack(ind.stochastic(b)),
    "cci": ind.cci,
    "williams": ind.williams_r,
    "adx": lambda b: np.column_stack(ind.adx(b)),
    "supertrend": lambda b: ind.supertrend(b).astype(float),
    "psar": lambda b: ind.parabolic_sar(b).astype(float),
}


@pytest.mark.parametrize("name", sorted(INDICATORS))
def test_indicators_are_causal(name: str) -> None:
    b = _random_walk(300)
    full = INDICATORS[name](b)
    for k in (20, 77, 160, 299):
        assert np.allclose(INDICATORS[name](_cut(b, k)), full[: k + 1], equal_nan=True), k


def test_indicator_values() -> None:
    x = np.arange(1.0, 31.0)
    e = ind.ema(x, 3)
    assert np.isnan(e[1]) and e[2] == pytest.approx(2.25)  # seeded at x[0]: 1, 1.5, 2.25
    lo, mid, hi = ind.bollinger(np.array([1.0, 2, 3, 4]), 4, 2.0)
    sd = np.std([1.0, 2, 3, 4])
    assert (
        mid[3] == 2.5
        and hi[3] == pytest.approx(2.5 + 2 * sd)
        and lo[3] == pytest.approx(2.5 - 2 * sd)
    )
    b = flat([10.0 + i for i in range(20)], 1.0)
    assert ind.williams_r(b, 14)[19] == pytest.approx(-100 * (30 - 29) / (30 - 15))
    assert ind.cci(flat([5.0] * 25), 20)[24] == 0.0
