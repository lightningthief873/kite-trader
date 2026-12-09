"""Layer 2 strategies (docs/PREREGISTRATION.md, "Layer 2: strategies").

* Classic-rule wrappers, for EVERY Layer 1 rule:
  - swing (daily bars, CNC, long only: a short signal only exits a long): enter at the
    next open after a long signal; exit on the opposite signal (next open), a stop at
    entry - 2 x ATR(14) (ATR at the signal bar; a gap through the stop fills at the open),
    or a 20-trading-day time stop (close of the 20th day held, entry day = day 1);
  - intraday (5-minute bars, MIS, long and short): signals whose bar closes 09:30-14:30
    enter at the next bar's open; exit on the opposite signal (next bar's open), a stop at
    1.5 x ATR(14, 5-minute), or the exit cutoff (15:10, pre-results amendment 1; the
    prompt's 15:15 is overridden) at the close of the last bar ending by then.
* Event proxy (CNC): post_results_drift PROXY (no earnings calendar; a large gap on heavy
  volume while the market is quiet stands in for a results day): open gap >= 4% vs the
  previous close, volume >= 3 x its 20-day average, NIFTY 500's gap within +/-1%; enter
  the next day's open, long only, hold 20 trading days, stop 2.5 x ATR(14).
* Quant (CNC, monthly): ranks on each month's last trading day, trades at the next open,
  top-N = the tier's max positions: momentum_12_1 (12-1 month return / 1-year daily
  volatility), low_volatility (lowest 1-year daily volatility), high_52w (close /
  52-week high), momentum_lowvol_combo (average rank). Variants: market filter (NIFTY 500
  close > its 200-day SMA at the rebalance, else all cash) and keep-buffer (holdings still
  in the top 2N are kept; without it, only those still in the top N).

Zero-volume bars are not tradable (amendment 2): no entry on them, no rule fires on them,
and exits scheduled on one move to the next tradable bar. A split-detector flag while a
daily position is open closes it at the previous close ("corporate_action"), since the
unadjusted gap is not a real loss or gain. Stops are checked on bar high/low; a bar that
touches both the stop and a target is resolved by ``tiebreak`` (daily: stop first;
intraday: the 1-minute bars, ``fastio.first_touch_in_bar``). The pre-registered
strategies use no targets, so the tie-break never triggers in this tournament.
"""

from __future__ import annotations

import bisect
import heapq
import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from kite_trader.research.battery.portfolio import (
    PHASE_CLOSE,
    PHASE_INSIDE,
    PHASE_OPEN,
    REASON_ID,
    Book,
    Candidates,
    CostModel,
    enter,
    leave,
    tick_down,
    tick_up,
)
from kite_trader.weekly.data import Bars

FloatArr = npt.NDArray[np.float64]
BoolArr = npt.NDArray[np.bool_]
IntArr = npt.NDArray[np.int64]

SWING_ATR_MULT = 2.0
SWING_MAX_HOLD = 20
INTRADAY_ATR_MULT = 1.5
ATR_PERIOD = 14
EVENT_GAP_PCT = 4.0
EVENT_VOLUME_MULT = 3.0
EVENT_VOLUME_DAYS = 20
EVENT_INDEX_GAP_PCT = 1.0
EVENT_ATR_MULT = 2.5
EVENT_HOLD = 20
QUANT_LOOKBACK = 252
QUANT_SKIP = 21
QUANT_MIN_OBS = 200
MARKET_SMA = 200
FACTORS = ("momentum_12_1", "low_volatility", "high_52w", "momentum_lowvol_combo")

# (stop, target) both touched inside one bar -> which first: "stop" or "target"
TieBreak = Callable[[int], str]


def stop_first(_bar: int) -> str:
    return "stop"


def bar_exit(
    o: float,
    h: float,
    lo: float,
    *,
    long: bool,
    stop: float,
    target: float | None,
    gap_allowed: bool,
    tiebreak: TieBreak,
    bar: int,
) -> tuple[float, int, str] | None:
    """Stop/target check on one bar: (price, phase, reason) or None. An open through a
    level fills at the open (``gap_allowed``: not on the entry bar, whose open IS the
    fill); otherwise a touched level fills at the level."""
    if gap_allowed:
        if (o <= stop) if long else (o >= stop):
            return o, PHASE_OPEN, "stop"
        if target is not None and ((o >= target) if long else (o <= target)):
            return o, PHASE_OPEN, "target"
    hit_stop = (lo <= stop) if long else (h >= stop)
    hit_target = target is not None and ((h >= target) if long else (lo <= target))
    if hit_stop and hit_target:
        first = tiebreak(bar)
        return (stop, PHASE_INSIDE, "stop") if first == "stop" else (target, PHASE_INSIDE, "target")  # type: ignore[return-value]
    if hit_stop:
        return stop, PHASE_INSIDE, "stop"
    if hit_target:
        return target, PHASE_INSIDE, "target"  # type: ignore[return-value]
    return None


# --------------------------------------------------------------------------- swing (daily)


@dataclass(frozen=True)
class SwingParams:
    atr_mult: float = SWING_ATR_MULT
    max_hold: int = SWING_MAX_HOLD
    opposite_exit: bool = True
    target_atr: float | None = None  # unused by the pre-registered strategies


@dataclass(frozen=True)
class DailySymbol:
    """One stock's trimmed daily bars with its point-in-time context."""

    col: int  # column in the tournament's symbol list
    bars: Bars
    cal: IntArr  # calendar index of each bar
    eligible: BoolArr
    mtv: FloatArr
    tier: npt.NDArray[np.int8]
    atr: FloatArr
    flag_next: BoolArr  # a split flag on the NEXT bar (exit at this bar's close)
    no_entry: BoolArr  # thin special-session days


def swing_candidates(
    s: DailySymbol,
    signal: npt.NDArray[np.int8],
    first_entry_cal: int,
    p: SwingParams,
    tiebreak: TieBreak = stop_first,
) -> list[tuple[Any, ...]]:
    """Long candidate trades of one stock (rows for ``Candidates.from_rows``)."""
    b = _Lists.of(s.bars)
    n = len(b.c)
    sig = signal.tolist()
    cal, no_entry = s.cal.tolist(), s.no_entry.tolist()
    atr, flag_next = s.atr.tolist(), s.flag_next.tolist()
    out: list[tuple[Any, ...]] = []
    starts = (
        np.flatnonzero(
            (signal[:-1] > 0) & s.eligible[:-1] & (s.cal[1:] >= first_entry_cal)
        ).tolist()
        if n > 1
        else []
    )
    nxt = 0
    for t in starts:
        if t < nxt:
            continue
        e = t + 1
        a = atr[t]
        if not (b.trad[t] and b.trad[e] and not no_entry[e] and not math.isnan(a) and a > 0):
            continue
        entry = b.o[e]
        stop = tick_down(entry - p.atr_mult * a)
        target = tick_up(entry + p.target_atr * a) if p.target_atr else None
        x, phase, price, reason = _swing_walk(b, sig, flag_next, e, stop, target, p, tiebreak)
        out.append(
            (
                s.col,
                cal[e] * 3 + PHASE_OPEN,
                cal[x] * 3 + phase,
                entry,
                price,
                1,
                float(s.mtv[t]),
                int(s.tier[t]),
                REASON_ID[reason],
            )
        )
        nxt = x
    return out


@dataclass(frozen=True)
class _Lists:
    """Bar arrays as Python lists (fast scalar access in the per-trade walks)."""

    o: list[float]
    h: list[float]
    lo: list[float]
    c: list[float]
    trad: list[bool]

    @classmethod
    def of(cls, b: Bars) -> _Lists:
        return cls(
            b.open.tolist(),
            b.high.tolist(),
            b.low.tolist(),
            b.close.tolist(),
            (b.volume > 0).tolist(),
        )


def _last_tradable(trad: Sequence[bool], lo: int, hi: int) -> int:
    for i in range(hi, lo - 1, -1):
        if trad[i]:
            return i
    return lo


def _swing_walk(  # noqa: PLR0917
    b: _Lists,
    signal: list[int],
    flag_next: list[bool],
    e: int,
    stop: float,
    target: float | None,
    p: SwingParams,
    tiebreak: TieBreak,
) -> tuple[int, int, float, str]:
    n = len(b.c)
    trad = b.trad
    d = e
    while True:
        if trad[d]:
            hit = bar_exit(
                b.o[d],
                b.h[d],
                b.lo[d],
                long=True,
                stop=stop,
                target=target,
                gap_allowed=d > e,
                tiebreak=tiebreak,
                bar=d,
            )
            if hit:
                return d, hit[1], hit[0], hit[2]
        if flag_next[d] or d == n - 1:
            x = _last_tradable(trad, e, d)
            return x, PHASE_CLOSE, b.c[x], "corporate_action" if flag_next[d] else "end"
        if trad[d] and d - e + 1 >= p.max_hold:
            return d, PHASE_CLOSE, b.c[d], "time"
        if p.opposite_exit and trad[d] and signal[d] < 0:
            k = d + 1
            while k < n and not trad[k]:
                k += 1
            if k >= n:
                x = _last_tradable(trad, e, n - 1)
                return x, PHASE_CLOSE, b.c[x], "end"
            return k, PHASE_OPEN, b.o[k], "signal"
        d += 1


# --------------------------------------------------------------------------- event proxy


def post_results_signal(b: Bars, index_gap_pct: Sequence[float] | FloatArr) -> npt.NDArray[np.int8]:
    """+1 on day t when the open gaps >= 4% over the previous close on volume >= 3 x the
    previous 20 days' average while the index gapped less than 1% either way
    (``index_gap_pct`` aligned with ``b``; NaN = unknown -> no signal). Known at t's close
    (volume), traded at t+1's open."""
    n = len(b.close)
    out = np.zeros(n, dtype=np.int8)
    if n < EVENT_VOLUME_DAYS + 2:
        return out
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = (b.open[1:] / b.close[:-1] - 1) * 100
    csum = np.concatenate([[0.0], np.cumsum(b.volume)])
    avg = np.full(n, np.nan)
    k = EVENT_VOLUME_DAYS
    avg[k:] = (csum[k:n] - csum[: n - k]) / k  # mean of t-20 .. t-1
    ig = np.asarray(index_gap_pct, dtype=float)
    ok = np.zeros(n, dtype=bool)
    ok[1:] = gap >= EVENT_GAP_PCT
    with np.errstate(invalid="ignore"):
        ok &= b.volume >= EVENT_VOLUME_MULT * avg
        ok &= np.abs(ig) < EVENT_INDEX_GAP_PCT
    ok &= np.isfinite(avg) & (avg > 0)
    out[ok] = 1
    return out


# --------------------------------------------------------------------------- intraday


@dataclass(frozen=True)
class IntradaySymbol:
    """One stock's 5-minute bars mapped onto the tournament's intraday grid."""

    col: int
    bars: Bars  # 5-minute bars, dates = bar start
    gbar: IntArr  # global bar index: day_index * bars_per_day + bar_of_day
    cut: IntArr  # per bar: index of its day's exit-cutoff bar (-1 = none)
    entry_ok: BoolArr  # signal bar closes 09:30-14:30 on a regular, eligible day
    mtv: FloatArr  # previous trading day's 60-day median traded value
    tier: npt.NDArray[np.int8]
    atr: FloatArr


def intraday_candidates(
    s: IntradaySymbol,
    signal: npt.NDArray[np.int8],
    atr_mult: float = INTRADAY_ATR_MULT,
    tiebreak: TieBreak = stop_first,
) -> list[tuple[Any, ...]]:
    """Long and short candidate trades of one stock on 5-minute bars."""
    b = _Lists.of(s.bars)
    n = len(b.c)
    sig = signal.tolist()
    cuts, atr, gbar = s.cut.tolist(), s.atr.tolist(), s.gbar.tolist()
    out: list[tuple[Any, ...]] = []
    starts = np.flatnonzero((signal[:-1] != 0) & s.entry_ok[:-1]).tolist() if n > 1 else []
    nxt = 0
    for t in starts:
        if t < nxt:
            continue
        e = t + 1
        d = sig[t]
        cut = cuts[t]
        a = atr[t]
        if not (
            b.trad[t] and cut >= e and cuts[e] == cut and b.trad[e] and not math.isnan(a) and a > 0
        ):
            continue
        long = d > 0
        entry = b.o[e]
        dist = atr_mult * a
        stop = tick_down(entry - dist) if long else tick_up(entry + dist)
        x, phase, price, reason = _intraday_walk(b, sig, e, cut, stop, long, tiebreak)
        out.append(
            (
                s.col,
                gbar[e] * 3 + PHASE_OPEN,
                gbar[x] * 3 + phase,
                entry,
                price,
                d,
                float(s.mtv[t]),
                int(s.tier[t]),
                REASON_ID[reason],
            )
        )
        nxt = x
    return out


def _intraday_walk(  # noqa: PLR0917
    b: _Lists,
    signal: list[int],
    e: int,
    cut: int,
    stop: float,
    long: bool,
    tiebreak: TieBreak,
) -> tuple[int, int, float, str]:
    trad = b.trad
    for j in range(e, cut + 1):
        if trad[j]:
            hit = bar_exit(
                b.o[j],
                b.h[j],
                b.lo[j],
                long=long,
                stop=stop,
                target=None,
                gap_allowed=j > e,
                tiebreak=tiebreak,
                bar=j,
            )
            if hit:
                return j, hit[1], hit[0], hit[2]
        if j == cut:
            break
        if trad[j] and signal[j] == (-1 if long else 1):
            k = j + 1
            while k <= cut and not trad[k]:
                k += 1
            if k <= cut:
                return k, PHASE_OPEN, b.o[k], "signal"
            break
    x = _last_tradable(trad, e, cut)
    return x, PHASE_CLOSE, b.c[x], "cutoff"


# --------------------------------------------------------------------------- quant


@dataclass(frozen=True)
class QuantSpec:
    factor: str
    market_filter: bool
    buffer: bool

    @property
    def name(self) -> str:
        return (
            f"{self.factor}"
            f"{'_filter' if self.market_filter else ''}"
            f"{'' if self.buffer else '_nobuffer'}"
        )

    @property
    def post_hoc(self) -> bool:
        """The pre-registration includes the keep-buffer; the no-buffer variants were
        added later as a walk-forward choice."""
        return not self.buffer


def quant_specs() -> list[QuantSpec]:
    return [QuantSpec(f, mf, buf) for f in FACTORS for mf in (False, True) for buf in (True, False)]


@dataclass
class DailyMatrix:
    """Daily stock data on the master calendar (rows = days, columns = symbols)."""

    dates: list[Any]
    symbols: list[str]
    open: FloatArr
    high: FloatArr
    close: FloatArr
    close_ff: FloatArr  # forward-filled close (marking positions across gaps)
    tradable: BoolArr  # bar present with volume > 0
    eligible: BoolArr
    mtv: FloatArr
    tier: npt.NDArray[np.int8]
    flag_cols: list[list[int]]  # per column: sorted calendar rows of split flags
    last_row: IntArr  # per column: last row with a bar


def rebalance_rows(dates: Sequence[Any], first_trade: int, last: int) -> list[int]:
    """Rows of each month's last trading day whose next day (the trade day) lies in
    ``first_trade .. last``."""
    out = []
    for t in range(max(first_trade - 1, 0), last):
        if dates[t].month != dates[t + 1].month and first_trade <= t + 1 <= last:
            out.append(t)
    return out


def _ranks(score: FloatArr, ok: BoolArr, *, ascending: bool) -> FloatArr:
    """1 = best among ``ok`` (ties by column); NaN elsewhere."""
    out = np.full(len(score), np.nan)
    idx = np.flatnonzero(ok)
    order = np.lexsort((idx, score[idx] if ascending else -score[idx]))
    out[idx[order]] = np.arange(1, len(idx) + 1)
    return out


def factor_ranking(m: DailyMatrix, t: int, factor: str) -> list[int]:
    """Columns ranked best first on row ``t`` (eligible stocks with a valid score)."""
    if t < QUANT_LOOKBACK:
        return []
    lo = t - QUANT_LOOKBACK + 1
    win = m.close[lo - 1 : t + 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.log(win[1:] / win[:-1])
    nobs = np.isfinite(lr).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        vol = np.nanstd(lr, axis=0, ddof=1) * math.sqrt(252)
    ok = m.eligible[t] & (nobs >= QUANT_MIN_OBS) & np.isfinite(vol) & (vol > 0)
    if factor in ("momentum_12_1", "momentum_lowvol_combo"):
        with np.errstate(divide="ignore", invalid="ignore"):
            mom = m.close_ff[t - QUANT_SKIP] / m.close_ff[t - QUANT_LOOKBACK] - 1
        mom_ok = ok & np.isfinite(mom)
    if factor == "momentum_12_1":
        score, valid, asc = mom / vol, mom_ok, False
    elif factor == "low_volatility":
        score, valid, asc = vol, ok, True
    elif factor == "high_52w":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            hi = np.nanmax(m.high[lo : t + 1], axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            score = m.close[t] / hi
        valid, asc = ok & np.isfinite(score) & (hi > 0), False
    elif factor == "momentum_lowvol_combo":
        r_mom = _ranks(mom / vol, mom_ok, ascending=False)
        r_vol = _ranks(vol, mom_ok, ascending=True)
        score, valid, asc = (r_mom + r_vol) / 2, mom_ok, True
    else:
        raise KeyError(f"unknown factor {factor!r}")
    idx = np.flatnonzero(valid)
    order = np.lexsort((idx, score[idx] if asc else -score[idx]))
    return [int(i) for i in idx[order]]


def market_filter_rows(index_close: FloatArr, rows: Sequence[int]) -> dict[int, bool]:
    """NIFTY 500 close > its 200-day SMA on each row (False until the SMA exists)."""
    c = np.asarray(index_close, dtype=float)
    csum = np.concatenate([[0.0], np.cumsum(np.nan_to_num(c))])
    out = {}
    for t in rows:
        if t + 1 < MARKET_SMA:
            out[t] = False
            continue
        sma = (csum[t + 1] - csum[t + 1 - MARKET_SMA]) / MARKET_SMA
        out[t] = bool(c[t] > sma)
    return out


@dataclass
class _Held:
    col: int
    qty: int
    fill: float
    entry_raw: float
    entry_row: int
    slot: int
    mtv: float
    tier: int
    forced: tuple[int, int, float, str] | None  # (row, phase, raw price, reason)


def _forced_exit(m: DailyMatrix, col: int, e: int, last: int) -> tuple[int, int, float, str] | None:
    """A split flag after entry (close the day before it) or the end of the stock's data
    before the backtest end."""
    flags = m.flag_cols[col]
    i = bisect.bisect_right(flags, e)
    best: tuple[int, int, float, str] | None = None
    if i < len(flags) and flags[i] - 1 >= e and flags[i] - 1 <= last:
        r = _tradable_back(m, col, e, flags[i] - 1)
        best = (r, PHASE_CLOSE, float(m.close[r, col]), "corporate_action")
    lr = int(m.last_row[col])
    if lr < last and (best is None or lr < best[0]):
        r = _tradable_back(m, col, e, lr)
        best = (r, PHASE_CLOSE, float(m.close[r, col]), "end")
    return best


def _tradable_back(m: DailyMatrix, col: int, lo: int, hi: int) -> int:
    for r in range(hi, lo - 1, -1):
        if m.tradable[r, col]:
            return r
    return lo


def simulate_quant(  # noqa: PLR0912, PLR0915, PLR0917
    m: DailyMatrix,
    rankings: dict[int, list[int]],
    filter_ok: dict[int, bool],
    spec: QuantSpec,
    capital: float,
    max_positions: int,
    costs: CostModel,
    last: int,
) -> Book:
    """Monthly top-N portfolio (see module doc). Rankings are made at the close of each
    rebalance row ``t``; sells and buys fill at the open of ``t + 1`` (a stock with no
    tradable bar then is sold at its next tradable open, and is not bought). Sizing:
    equity marked at ``t``'s close / N, capped by free cash; kept names are not
    re-weighted. Everything still open is sold at the close of row ``last``."""
    n = max_positions
    held: dict[int, _Held] = {}
    free = list(range(n))
    heapq.heapify(free)
    realised, committed = float(capital), 0.0
    rows: list[tuple[Any, ...]] = []
    fills: list[tuple[int, Any]] = []  # (slot, Fill)
    skipped = {"liquidity": 0, "unaffordable": 0}
    busy_until: dict[int, int] = {}  # slot -> row its delayed sell fills

    def book(h: _Held, row: int, phase: int, raw: float, reason: str) -> None:
        nonlocal realised, committed
        f = leave(costs, h.qty, h.fill, h.entry_raw, raw, 1, h.tier, h.mtv)
        realised += f.pnl
        committed -= h.qty * h.fill
        rows.append(
            (
                h.col,
                h.entry_row * 3 + PHASE_OPEN,
                row * 3 + phase,
                h.entry_raw,
                raw,
                1,
                h.mtv,
                h.tier,
                REASON_ID[reason],
            )
        )
        fills.append((h.slot, f))

    for t in sorted(rankings):
        e = t + 1
        if e > last:
            break
        for col, h in list(held.items()):  # forced exits before this trade day
            if h.forced and h.forced[0] * 3 + h.forced[1] < e * 3:
                book(h, *h.forced)
                del held[col]
                heapq.heappush(free, h.slot)
        for slot, row in list(busy_until.items()):
            if row < e:
                heapq.heappush(free, slot)
                del busy_until[slot]
        ranked = rankings[t]
        if spec.market_filter and not filter_ok.get(t, False):
            keep: set[int] = set()
        else:
            band = set(ranked[: 2 * n] if spec.buffer else ranked[:n])
            keep = {c for c in held if c in band}
        equity = realised + sum(
            h.qty * (m.close_ff[t, h.col] - h.fill)
            for h in held.values()
            if math.isfinite(m.close_ff[t, h.col])
        )
        for col in [c for c in held if c not in keep]:
            h = held.pop(col)
            x = e
            while x <= last and not m.tradable[x, col]:
                x += 1
            if x > last:
                r = _tradable_back(m, col, h.entry_row, last)
                book(h, r, PHASE_CLOSE, float(m.close[r, col]), "end")
            else:
                book(h, x, PHASE_OPEN, float(m.open[x, col]), "rebalance")
            if x == e:
                heapq.heappush(free, h.slot)
            else:
                busy_until[h.slot] = x
        if spec.market_filter and not filter_ok.get(t, False):
            continue
        for col in ranked:
            if not free:
                break
            if col in held or not m.tradable[e, col]:
                continue
            value = min(equity / n, realised - committed)
            if value <= 0:
                break
            mtv, tier = float(m.mtv[t, col]), int(m.tier[t, col])
            raw = float(m.open[e, col])
            got = enter(costs, value, raw, 1, tier, mtv)
            if isinstance(got, str):
                skipped[got] += 1
                continue
            qty, fill = got
            slot = heapq.heappop(free)
            committed += qty * fill
            held[col] = _Held(
                col, qty, fill, raw, e, slot, mtv, tier, _forced_exit(m, col, e, last)
            )
    for h in held.values():
        if h.forced and h.forced[0] <= last:
            book(h, *h.forced)
        else:
            r = _tradable_back(m, h.col, h.entry_row, last)
            book(h, r, PHASE_CLOSE, float(m.close[r, h.col]), "end")
    trades = Candidates.from_rows(rows)
    return Book(
        trades,
        np.array([s for s, _ in fills], dtype=np.int16),
        np.array([f.qty for _, f in fills], dtype=np.float64),
        np.array([f.entry_fill for _, f in fills], dtype=np.float64),
        np.array([f.exit_fill for _, f in fills], dtype=np.float64),
        np.array([f.charges for _, f in fills], dtype=np.float64),
        np.array([f.slippage for _, f in fills], dtype=np.float64),
        np.array([f.pnl for _, f in fills], dtype=np.float64),
        np.array([f.gross for _, f in fills], dtype=np.float64),
        float(capital),
        max_positions,
        3,
        0,
        skipped["liquidity"],
        skipped["unaffordable"],
    )
