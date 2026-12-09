"""Layer 2 portfolio engine: candidate trades -> a capital-tier portfolio, net of costs.

Generalises the weekly backtester's conventions (next-bar-open fills, tick-rounded fills
against the trader, stops paying slippage, stop-first when a daily bar touches both the
stop and the target) to any number of slots, both products and both timeframes.

Two stages:

1. A strategy turns each symbol's bars into CANDIDATE trades (``Candidates``): signal ->
   entry at the next bar's open -> exit (stop, opposite signal, time stop, cutoff). Prices
   are raw (no slippage); a symbol's candidates never overlap (the next one starts after
   the previous exit). Approximation, documented in the report: when the portfolio skips a
   candidate (no free slot), that symbol's later candidates are not recomputed as if it
   had been flat.
2. ``simulate`` walks the candidates in time order with ``max_positions`` equal-weight
   slots. At each entry time: exits at or before it are closed first, then free slots are
   filled in liquidity order (60-day median traded value at the signal, most liquid
   first; ties by symbol, deterministic). Size = equity / max_positions (capped by free
   cash), WHOLE shares; an order above ``max_adv_fraction`` (2%) of the stock's median
   daily traded value is skipped and counted, and so is a slot too small for one share.

Time keys: ``key = bar * 3 + phase`` with phase 0 = at the bar's open, 1 = inside the bar
(a stop level), 2 = at its close. Entries are at phase 0; an exit at the open of bar b
frees its slot for an entry at that same open. ``keys_per_day`` maps keys to days (daily:
3; intraday: bars per day x 3).

Sizing equity: daily = realised equity + open positions marked at the previous close
(compounding, mark-to-market); intraday = equity at the start of the day (every position
is flat by the exit cutoff).

Money: prices are float research data; every FILL is rounded to the 0.05 tick explicitly
(buys up, sells down: against the trader) and every charge component is rounded to paise
like ``costs.charges`` / ``costs.delivery`` (``CostModel`` mirrors them in float for
speed; ``tests/test_battery_portfolio.py`` checks it against the exact Decimal
``costs.products.round_trip``).
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field, fields
from datetime import date
from typing import Any

import numpy as np
import numpy.typing as npt

from kite_trader.config import ChargeRates
from kite_trader.costs import charges as mis_charges
from kite_trader.costs import delivery as cnc_charges
from kite_trader.costs.delivery import DeliveryChargeRates
from kite_trader.costs.slippage import SlippageSettings

FloatArr = npt.NDArray[np.float64]
IntArr = npt.NDArray[np.int64]

TICK = 0.05
PHASE_OPEN, PHASE_INSIDE, PHASE_CLOSE = 0, 1, 2
REASONS = ("stop", "target", "signal", "time", "cutoff", "corporate_action", "end", "rebalance")
REASON_ID = {r: i for i, r in enumerate(REASONS)}
_EPS = 1e-9


def tick_up(price: float, tick: float = TICK) -> float:
    """Round up to the tick (buy fills)."""
    return round(math.ceil(price / tick - _EPS) * tick, 2)


def tick_down(price: float, tick: float = TICK) -> float:
    """Round down to the tick (sell fills, long stops)."""
    return round(math.floor(price / tick + _EPS) * tick, 2)


def paise(x: float) -> float:
    """Half-up to 2 decimals (``utils.ticks.quantize_paise`` in float)."""
    return math.floor(x * 100 + 0.5 + _EPS) / 100


# --------------------------------------------------------------------------- costs


@dataclass(frozen=True)
class CostModel:
    """Charges (float mirror of the Decimal calculators) + slippage for one product."""

    product: str  # "MIS" or "CNC"
    brokerage_pct: float
    brokerage_cap: float  # MIS: per executed order; CNC: unused
    stt_pct: float  # MIS: sell side only; CNC: buy and sell
    txn_pct: float
    sebi_per_crore: float
    gst_pct: float
    stamp_buy_pct: float
    dp: float  # CNC: per scrip per sell day
    half_spread_pct: tuple[float, ...]  # by liquidity tier, most liquid first
    impact_k: float
    max_adv: float

    @classmethod
    def build(
        cls,
        product: str,
        slippage: SlippageSettings,
        *,
        intraday_rates: ChargeRates | None = None,
        delivery_rates: DeliveryChargeRates | None = None,
    ) -> CostModel:
        hs = tuple(float(t.half_spread_pct) for t in slippage.tiers)
        k, cap = float(slippage.impact_k), float(slippage.max_adv_fraction)
        if product == "MIS":
            r = intraday_rates or mis_charges.default_rates()
            return cls(
                "MIS",
                float(r.brokerage_pct),
                float(r.brokerage_cap_per_order),
                float(r.stt_sell_pct),
                float(r.exchange_txn_pct),
                float(r.sebi_per_crore),
                float(r.gst_pct),
                float(r.stamp_buy_pct),
                0.0,
                hs,
                k,
                cap,
            )
        if product == "CNC":
            d = delivery_rates or cnc_charges.default_rates()
            return cls(
                "CNC",
                float(d.brokerage_pct),
                0.0,
                float(d.stt_pct),
                float(d.exchange_txn_pct),
                float(d.sebi_per_crore),
                float(d.gst_pct),
                float(d.stamp_buy_pct),
                float(d.dp_per_scrip_sell_day),
                hs,
                k,
                cap,
            )
        raise ValueError(f"unknown product {product!r}")

    def charges(self, buy: float, sell: float) -> float:
        """Round-trip charges for one buy order and one sell order (Rs, each component
        rounded to paise)."""
        turnover = buy + sell
        if self.product == "MIS":
            brokerage = 0.0
            for v in (buy, sell):
                if v > 0:
                    brokerage += min(v * self.brokerage_pct / 100, self.brokerage_cap)
            stt = sell * self.stt_pct / 100
            dp = 0.0
        else:
            brokerage = turnover * self.brokerage_pct / 100
            stt = turnover * self.stt_pct / 100
            dp = self.dp if sell > 0 else 0.0
        txn = turnover * self.txn_pct / 100
        sebi = turnover * self.sebi_per_crore / 1e7
        gst = (brokerage + txn + sebi) * self.gst_pct / 100
        stamp = buy * self.stamp_buy_pct / 100
        return sum(paise(x) for x in (brokerage, stt, txn, sebi, gst, stamp, dp))

    def slip_pct(self, tier: int, value: float, mtv: float, *, capped: bool = True) -> float:
        """Slippage % for one order (half-spread + impact), NaN when it exceeds the
        liquidity cap (``capped``) or the liquidity is unknown."""
        if not (mtv > 0) or tier < 1:
            return math.nan
        frac = value / mtv
        if capped and frac > self.max_adv:
            return math.nan
        hs = self.half_spread_pct[min(tier, len(self.half_spread_pct)) - 1]
        return hs + self.impact_k * math.sqrt(max(frac, 0.0)) * 100


# --------------------------------------------------------------------------- candidates


def _cat(arrays: list[np.ndarray], dtype: Any) -> np.ndarray:
    return np.concatenate(arrays).astype(dtype) if arrays else np.array([], dtype=dtype)


@dataclass
class Candidates:
    """Candidate trades (raw prices, no costs), one row each."""

    sym: npt.NDArray[np.int32]  # column in the symbol list
    entry_key: IntArr
    exit_key: IntArr
    entry_raw: FloatArr
    exit_raw: FloatArr
    direction: npt.NDArray[np.int8]  # +1 long, -1 short
    mtv: FloatArr  # 60-day median traded value at the signal (Rs); slippage + ranking
    tier: npt.NDArray[np.int8]  # liquidity tier at the signal
    reason: npt.NDArray[np.int8]  # exit reason (REASONS)

    def __len__(self) -> int:
        return len(self.sym)

    @classmethod
    def empty(cls) -> Candidates:
        return cls.concat([])

    @classmethod
    def concat(cls, parts: list[Candidates]) -> Candidates:
        dt = {
            "sym": np.int32,
            "entry_key": np.int64,
            "exit_key": np.int64,
            "entry_raw": np.float64,
            "exit_raw": np.float64,
            "direction": np.int8,
            "mtv": np.float64,
            "tier": np.int8,
            "reason": np.int8,
        }
        return cls(**{k: _cat([getattr(p, k) for p in parts], t) for k, t in dt.items()})

    @classmethod
    def from_rows(cls, rows: list[tuple[Any, ...]]) -> Candidates:
        """Rows (sym, entry_key, exit_key, entry_raw, exit_raw, direction, mtv, tier,
        reason)."""
        if not rows:
            return cls.empty()
        cols = list(zip(*rows, strict=True))
        names = [f.name for f in fields(cls)]
        base = cls.empty()
        return cls(
            **{
                n: np.asarray(c, dtype=getattr(base, n).dtype)
                for n, c in zip(names, cols, strict=True)
            }
        )

    def take(self, idx: npt.ArrayLike) -> Candidates:
        i = np.asarray(idx, dtype=np.int64)
        return Candidates(**{f.name: getattr(self, f.name)[i] for f in fields(self)})


# --------------------------------------------------------------------------- simulation


@dataclass
class Book:
    """The trades a portfolio actually took, with fills and costs."""

    trades: Candidates
    slot: npt.NDArray[np.int16]
    qty: FloatArr
    entry_fill: FloatArr
    exit_fill: FloatArr
    charges: FloatArr
    slippage: FloatArr  # Rs lost to slippage and tick rounding (both legs)
    pnl: FloatArr  # net (after charges and slippage)
    gross: FloatArr  # qty x raw price move: before any cost
    capital: float
    max_positions: int
    keys_per_day: int
    skipped_slots: int = 0
    skipped_liquidity: int = 0
    skipped_unaffordable: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.qty)

    @property
    def final_equity(self) -> float:
        return self.capital + float(self.pnl.sum())

    @property
    def entry_day(self) -> IntArr:
        return self.trades.entry_key // self.keys_per_day

    @property
    def exit_day(self) -> IntArr:
        return self.trades.exit_key // self.keys_per_day


@dataclass
class _Ledger:
    """Accumulates accepted trades inside ``simulate``."""

    idx: list[int] = field(default_factory=list)
    slot: list[int] = field(default_factory=list)
    qty: list[float] = field(default_factory=list)
    fill: list[float] = field(default_factory=list)
    xfill: list[float] = field(default_factory=list)
    charges: list[float] = field(default_factory=list)
    slip: list[float] = field(default_factory=list)
    pnl: list[float] = field(default_factory=list)
    gross: list[float] = field(default_factory=list)


@dataclass(frozen=True)
class Fill:
    qty: int
    entry_fill: float
    exit_fill: float
    charges: float
    slippage: float
    pnl: float
    gross: float


def enter(  # noqa: PLR0917
    costs: CostModel, value: float, entry_raw: float, direction: int, tier: int, mtv: float
) -> tuple[int, float] | str:
    """Entry order for about ``value`` rupees: (whole-share qty, tick-rounded fill), or the
    skip reason "liquidity" (above the cap / unknown liquidity) or "unaffordable"."""
    s_in = costs.slip_pct(tier, value, mtv)
    if not math.isfinite(s_in):
        return "liquidity"
    if direction > 0:
        fill = tick_up(entry_raw * (1 + s_in / 100))
    else:
        fill = tick_down(entry_raw * (1 - s_in / 100))
    qty = math.floor(value / fill) if fill > 0 else 0
    return (qty, fill) if qty >= 1 else "unaffordable"


def leave(  # noqa: PLR0917
    costs: CostModel,
    qty: int,
    fill: float,
    entry_raw: float,
    exit_raw: float,
    direction: int,
    tier: int,
    mtv: float,
) -> Fill:
    """Exit order (always fills; slippage uncapped) and the round trip's costs and P&L."""
    s_out = costs.slip_pct(tier, qty * exit_raw, mtv, capped=False)
    if not math.isfinite(s_out):
        s_out = 0.0
    if direction > 0:
        xfill = tick_down(exit_raw * (1 - s_out / 100))
        buy, sell = qty * fill, qty * xfill
    else:
        xfill = tick_up(exit_raw * (1 + s_out / 100))
        buy, sell = qty * xfill, qty * fill
    ch = costs.charges(buy, sell)
    gross = qty * (exit_raw - entry_raw) * direction
    traded = qty * (xfill - fill) * direction
    return Fill(qty, fill, xfill, ch, gross - traded, traded - ch, gross)


def fill_trade(  # noqa: PLR0917
    costs: CostModel,
    value: float,
    entry_raw: float,
    exit_raw: float,
    direction: int,
    tier: int,
    mtv: float,
) -> Fill | str:
    """``enter`` then ``leave``: the whole trade, or the entry's skip reason."""
    e = enter(costs, value, entry_raw, direction, tier, mtv)
    if isinstance(e, str):
        return e
    return leave(costs, e[0], e[1], entry_raw, exit_raw, direction, tier, mtv)


def simulate(  # noqa: PLR0915
    c: Candidates,
    capital: float,
    max_positions: int,
    costs: CostModel,
    *,
    keys_per_day: int = 3,
    mark: FloatArr | None = None,
) -> Book:
    """Run candidates through ``max_positions`` equal-weight slots (see module doc).
    ``mark``: forward-filled close matrix [day, symbol] for mark-to-market sizing (daily);
    None = size on the equity at the start of each day (intraday)."""
    n = len(c)
    order: Any = np.lexsort((c.sym, -np.nan_to_num(c.mtv, nan=-1.0), c.entry_key)) if n else []
    ek, xk = c.entry_key.tolist(), c.exit_key.tolist()
    sym, er, xr = c.sym.tolist(), c.entry_raw.tolist(), c.exit_raw.tolist()
    dirs, mtv, tier = c.direction.tolist(), c.mtv.tolist(), c.tier.tolist()
    heap: list[tuple[int, int, float, float]] = []  # (exit_key, slot, pnl, committed)
    free = list(range(max_positions))
    heapq.heapify(free)
    open_pos: dict[int, tuple[int, float, float, int]] = {}  # slot -> (sym, qty, fill, dir)
    realised, committed = float(capital), 0.0
    led = _Ledger()
    skipped = {"slots": 0, "liquidity": 0, "unaffordable": 0}
    last_key, cur_day, equity = -1, -1, float(capital)

    def close_until(limit: int) -> None:
        nonlocal realised, committed
        while heap and heap[0][0] <= limit:
            _, slot, pnl, value = heapq.heappop(heap)
            realised += pnl
            committed -= value
            open_pos.pop(slot, None)
            heapq.heappush(free, slot)

    for i in order:
        k = ek[i]
        if k != last_key:
            day = k // keys_per_day
            if mark is None and day != cur_day:
                close_until(day * keys_per_day - 1)  # everything from earlier days
                equity = realised
                cur_day = day
            close_until(k)
            if mark is not None:
                equity = realised
                if day > 0:
                    row = mark[day - 1]
                    for s_, q_, f_, d_ in open_pos.values():
                        px = row[s_]
                        if not math.isnan(px):
                            equity += q_ * (px - f_) * d_
            last_key = k
        if not free:
            skipped["slots"] += 1
            continue
        value = min(equity / max_positions, realised - committed)
        if value <= 0:
            skipped["unaffordable"] += 1
            continue
        f = fill_trade(costs, value, er[i], xr[i], dirs[i], tier[i], mtv[i])
        if isinstance(f, str):
            skipped[f] += 1
            continue
        slot = heapq.heappop(free)
        cost_basis = f.qty * f.entry_fill
        committed += cost_basis
        open_pos[slot] = (sym[i], float(f.qty), f.entry_fill, dirs[i])
        heapq.heappush(heap, (xk[i], slot, f.pnl, cost_basis))
        led.idx.append(int(i))
        led.slot.append(slot)
        led.qty.append(float(f.qty))
        led.fill.append(f.entry_fill)
        led.xfill.append(f.exit_fill)
        led.charges.append(f.charges)
        led.slip.append(f.slippage)
        led.pnl.append(f.pnl)
        led.gross.append(f.gross)
    return Book(
        c.take(led.idx),
        np.asarray(led.slot, dtype=np.int16),
        np.asarray(led.qty, dtype=np.float64),
        np.asarray(led.fill, dtype=np.float64),
        np.asarray(led.xfill, dtype=np.float64),
        np.asarray(led.charges, dtype=np.float64),
        np.asarray(led.slip, dtype=np.float64),
        np.asarray(led.pnl, dtype=np.float64),
        np.asarray(led.gross, dtype=np.float64),
        float(capital),
        max_positions,
        keys_per_day,
        skipped["slots"],
        skipped["liquidity"],
        skipped["unaffordable"],
    )


# --------------------------------------------------------------------------- equity


def equity_curve(
    book: Book, n_days: int, *, mark: FloatArr | None = None, gross: bool = False
) -> FloatArr:
    """Equity at each day's close over days 0..n_days-1: capital + realised P&L (booked on
    the exit day) + open positions marked at the close (``mark``; daily). ``gross``: no
    charges or slippage (raw entry and exit prices), the "before costs" curve."""
    eq = np.full(n_days, book.capital, dtype=np.float64)
    if not len(book):
        return eq
    realised = np.zeros(n_days, dtype=np.float64)
    xd = np.clip(book.exit_day, 0, n_days - 1)
    np.add.at(realised, xd, book.gross if gross else book.pnl)
    eq += np.cumsum(realised)
    if mark is not None:
        ed = book.entry_day
        span = np.maximum(xd - ed, 0)  # open at the close of days ed .. xd-1
        if span.sum():
            rep = np.repeat(np.arange(len(book)), span)
            offs = np.arange(span.sum()) - np.repeat(np.cumsum(span) - span, span)
            days = ed[rep] + offs
            basis = book.trades.entry_raw if gross else book.entry_fill
            px = mark[days, book.trades.sym[rep]]
            unreal = book.qty[rep] * (px - basis[rep]) * book.trades.direction[rep]
            np.add.at(eq, days, np.nan_to_num(unreal))
    return eq


def holding_days(book: Book) -> IntArr:
    """Trading days held: entry day .. exit day inclusive, minus one when the exit is at
    an open (the position was not held through that day)."""
    phase = book.trades.exit_key % 3
    return np.asarray(book.exit_day - book.entry_day + (phase != PHASE_OPEN), dtype=np.int64)


# --------------------------------------------------------------------------- metrics


def years_between(first: date, last: date) -> float:
    return max((last - first).days, 1) / 365.25


def cagr(start_value: float, end_value: float, years: float) -> float:
    if start_value <= 0 or years <= 0:
        return math.nan
    if end_value <= 0:
        return -100.0
    return float(((end_value / start_value) ** (1 / years) - 1) * 100)


def drawdowns(eq: FloatArr) -> tuple[float, int]:
    """(max drawdown %, longest drawdown in days/bars from a peak to its recovery or the
    end)."""
    if not len(eq):
        return math.nan, 0
    peak = np.maximum.accumulate(eq)
    dd = eq / peak - 1
    under = dd < -1e-12
    longest = run = 0
    for u in under.tolist():
        run = run + 1 if u else 0
        longest = max(longest, run)
    return float(dd.min() * 100), longest


def curve_metrics(
    eq: FloatArr, dates: list[date], periods_per_year: float = 252.0
) -> dict[str, float]:
    """CAGR %, volatility %, Sharpe and Sortino (risk-free 0, from daily returns), max
    drawdown % and longest drawdown (trading days)."""
    yrs = years_between(dates[0], dates[-1])
    r = eq[1:] / eq[:-1] - 1 if len(eq) > 1 else np.array([0.0])
    sd = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
    down = float(np.sqrt(np.mean(np.minimum(r, 0.0) ** 2))) if len(r) else 0.0
    mean = float(np.mean(r)) if len(r) else 0.0
    root = math.sqrt(periods_per_year)
    mdd, longest = drawdowns(eq)
    return {
        "cagr": cagr(float(eq[0]), float(eq[-1]), yrs),
        "vol": sd * root * 100,
        "sharpe": mean / sd * root if sd > 0 else math.nan,
        "sortino": mean / down * root if down > 0 else math.nan,
        "max_dd": mdd,
        "longest_dd_days": float(longest),
    }


def trade_metrics(
    book: Book, years: float, avg_equity: float, *, hold: FloatArr
) -> dict[str, float]:
    """Trade counts and cost burden. ``hold``: holding period per trade (days for daily
    strategies, minutes for intraday)."""
    n = len(book)
    wins = book.pnl[book.pnl > 0].sum()
    losses = -book.pnl[book.pnl < 0].sum()
    cost = float(book.charges.sum() + book.slippage.sum())
    return {
        "trades": float(n),
        "trades_per_year": n / years if years > 0 else math.nan,
        "avg_hold": float(np.mean(hold)) if n else math.nan,
        "win_rate": float(np.mean(book.pnl > 0) * 100) if n else math.nan,
        "profit_factor": float(wins / losses)
        if losses > 0
        else (math.inf if wins > 0 else math.nan),
        "charges": float(book.charges.sum()),
        "slippage": float(book.slippage.sum()),
        "cost_pct_per_year": cost / years / avg_equity * 100
        if years > 0 and avg_equity > 0
        else math.nan,
        "skipped_liquidity": float(book.skipped_liquidity),
        "skipped_unaffordable": float(book.skipped_unaffordable),
        "skipped_slots": float(book.skipped_slots),
    }


def yearly_returns(
    eq: FloatArr, dates: list[date], start_value: float | None = None
) -> dict[int, float]:
    """Calendar-year returns (fraction) from a daily curve; the first year starts from
    ``start_value`` (default: the first point)."""
    out: dict[int, float] = {}
    prev = float(start_value if start_value is not None else eq[0])
    years = np.array([d.year for d in dates])
    for y in sorted(set(years.tolist())):
        last = float(eq[np.flatnonzero(years == y)[-1]])
        out[y] = last / prev - 1 if prev > 0 else math.nan
        prev = last
    return out


def chained_cagr(yearly: dict[int, float], years: list[int]) -> float:
    """Annualised % return over ``years`` from calendar-year returns."""
    vals = [yearly[y] for y in years if y in yearly]
    if not vals:
        return math.nan
    growth = float(np.prod([1 + v for v in vals]))
    return (growth ** (1 / len(vals)) - 1) * 100 if growth > 0 else -100.0
