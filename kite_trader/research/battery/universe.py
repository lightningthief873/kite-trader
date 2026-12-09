"""The battery universe: current NIFTY 500 constituents with point-in-time eligibility.

Constituents come from the official niftyindices CSV (``ind_nifty500list.csv`` saved as
``data/static/nifty500.csv``). Stocks of series EQ and BE are kept (a BE stock's Kite
symbol may be ``SYMBOL`` or ``SYMBOL-BE``; the cache file is always named by the NSE
symbol). REIT units (series RR) are not stocks and are excluded.

Eligibility of a stock on date t, using data through t's close only (a decision made with
it acts at t+1 or later):

1. >= ``min_history_days`` (252) trading days of its own history through t,
2. close(t) >= ``min_price`` (Rs 20),
3. not flagged by the split detector (``weekly.data.symbol_gap_flags``: an overnight move
   differing from NIFTY 500's by more than ``split_gap_pct``) within the last
   ``split_lookback_days`` trading days, because indicators over that window would mix
   unadjusted prices. Forward returns that span a flag must be dropped by the caller:
   ``StockEligibility.flags`` lists the dates,
4. a liquidity tier exists: 60-day median traded value (close x volume) is known
   (``costs.slippage.median_traded_value``) and maps to a ``SlippageModel`` tier.

``top_liquid`` marks, on each date, the ``top_liquid_n`` (200) eligible stocks with the
highest 60-day median traded value.

SURVIVORSHIP BIAS: this is TODAY's NIFTY 500 applied to the past. Stocks that were in the
index and were later dropped, merged or delisted are absent (disproportionately the
losers), and today's members are present for years in which they were too small to be in
the index. Results are optimistic. The top-200-by-liquidity subset is less biased (large,
liquid stocks are less likely to have been removed or delisted) and is reported too.
"""

from __future__ import annotations

import bisect
import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path

import numpy as np
import numpy.typing as npt

from kite_trader.costs.slippage import SlippageSettings, median_traded_value
from kite_trader.models import Instrument
from kite_trader.research.battery.config import UniverseRules
from kite_trader.weekly.data import Bars, GapFlag, symbol_gap_flags

BoolArr = npt.NDArray[np.bool_]
FloatArr = npt.NDArray[np.float64]

SURVIVORSHIP_NOTE = (
    "Survivorship bias: today's NIFTY 500 constituents are applied to the whole history. "
    "Delisted, merged and dropped stocks are absent, and current members appear for years "
    "before they were index-sized, so results are optimistic. The top-200-by-liquidity "
    "subset (point-in-time, by 60-day median traded value) is less biased and is reported "
    "alongside."
)
PRICE_ONLY_NOTE = (
    "Kite index data is price-only (no dividends). The strategies are price-only as well, "
    "so benchmark comparisons are like for like, but both understate total return by the "
    "dividend yield."
)

CLOSING_AUCTION_NOTE = (
    "Intraday cutoff: from 2026-08-03 NSE runs a closing auction for F&O stocks "
    "(continuous trading ends 15:15 for them, 15:30 for others). All intraday exits and "
    "forward-return horizons end at 15:10 for every stock (pre-results amendment); a day "
    "whose data ends earlier exits on its last continuous bar."
)


@dataclass(frozen=True, slots=True)
class Constituent:
    symbol: str
    series: str
    name: str = ""
    industry: str = ""
    isin: str = field(default="", compare=False)


def load_index_csv(path: Path) -> list[Constituent]:
    """All rows of an official niftyindices constituent CSV (any series)."""
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        cols = {c.strip().lower(): c for c in reader.fieldnames or []}
        if "symbol" not in cols:
            raise ValueError(f"{path} needs a 'Symbol' column, found {reader.fieldnames}")
        out: dict[str, Constituent] = {}
        for r in reader:
            sym = (r.get(cols["symbol"]) or "").strip().upper()
            if not sym or sym.startswith("#"):
                continue

            def get(name: str, row: Mapping[str, str | None] = r) -> str:
                return (row.get(cols[name]) or "").strip() if name in cols else ""

            out.setdefault(
                sym,
                Constituent(
                    sym,
                    get("series").upper() or "EQ",
                    get("company name"),
                    get("industry"),
                    get("isin code").upper(),
                ),
            )
    return list(out.values())


@dataclass
class ResolvedUniverse:
    instruments: list[Instrument]  # tradingsymbol = NSE symbol (cache key), Kite token
    kite_symbols: dict[str, str] = field(default_factory=dict)  # NSE symbol -> Kite symbol
    rejected: dict[str, str] = field(default_factory=dict)  # NSE symbol -> reason


def resolve_universe(
    constituents: Sequence[Constituent],
    dump: Mapping[str, Instrument],
    series: Sequence[str],
    exclude: Mapping[str, str] | None = None,
) -> ResolvedUniverse:
    """Match constituents to the NSE instrument dump (EQ rows, keyed by tradingsymbol).
    ``exclude``: symbol -> reason, left out entirely (broken series)."""
    keep = {s.upper() for s in series}
    excl = {k.upper(): v for k, v in (exclude or {}).items()}
    out = ResolvedUniverse([])
    for c in constituents:
        if c.symbol in excl:
            out.rejected[c.symbol] = f"excluded: {excl[c.symbol]}"
            continue
        if c.series not in keep:
            out.rejected[c.symbol] = f"series {c.series} not in {sorted(keep)}"
            continue
        for cand in dict.fromkeys([c.symbol, f"{c.symbol}-{c.series}", f"{c.symbol}-BE"]):
            if cand in dump:
                inst = dump[cand]
                out.instruments.append(replace(inst, tradingsymbol=c.symbol))
                out.kite_symbols[c.symbol] = cand
                break
        else:
            out.rejected[c.symbol] = "not in today's instrument dump"
    return out


# --------------------------------------------------------------------------- eligibility


@dataclass(frozen=True)
class StockEligibility:
    symbol: str
    dates: npt.NDArray[np.object_]
    history_ok: BoolArr
    price_ok: BoolArr
    split_ok: BoolArr
    mtv: FloatArr  # 60-day median traded value (Rs), NaN until known
    tier: npt.NDArray[np.int8]  # 1 = most liquid; 0 = unknown
    flags: list[GapFlag]

    @property
    def eligible(self) -> BoolArr:
        return self.history_ok & self.price_ok & self.split_ok & (self.tier > 0)


def stock_eligibility(
    symbol: str,
    bars: Bars,
    index_gap: Mapping[date, float],
    rules: UniverseRules,
    slippage: SlippageSettings,
) -> StockEligibility:
    n = len(bars.dates)
    history_ok = np.arange(1, n + 1) >= rules.min_history_days
    price_ok = bars.close >= float(rules.min_price)
    flags = symbol_gap_flags(symbol, bars, index_gap, float(rules.split_gap_pct))
    split_ok = np.ones(n, dtype=bool)
    if flags and rules.split_lookback_days:
        pos = {d: i for i, d in enumerate(bars.dates)}
        for f in flags:
            i = pos[f.day]
            split_ok[i : i + rules.split_lookback_days] = False
    mtv = median_traded_value(bars.close, bars.volume, slippage.median_window_days)
    return StockEligibility(
        symbol,
        bars.dates,
        history_ok,
        price_ok,
        split_ok,
        mtv,
        liquidity_tiers(mtv, slippage),
        flags,
    )


def liquidity_tiers(mtv: FloatArr, slippage: SlippageSettings) -> npt.NDArray[np.int8]:
    """Vectorised ``SlippageModel.tier`` (first tier whose minimum <= value); 0 if NaN."""
    mins = np.array([float(t.min_median_traded_value) for t in slippage.tiers])
    with np.errstate(invalid="ignore"):
        tier = 1 + (mtv[:, None] < mins[None, :]).sum(axis=1)
    return np.where(np.isfinite(mtv), tier, 0).astype(np.int8)


@dataclass(frozen=True)
class UniverseMatrix:
    """Eligibility on the master calendar: rows = dates, columns = symbols."""

    dates: npt.NDArray[np.object_]
    symbols: list[str]
    present: npt.NDArray[np.bool_]  # the stock has a bar on that date
    eligible: npt.NDArray[np.bool_]
    tier: npt.NDArray[np.int8]
    mtv: npt.NDArray[np.float64]
    top_liquid: npt.NDArray[np.bool_]
    flags: list[GapFlag]

    def members(self, day: date, *, top_only: bool = False) -> list[str]:
        i = bisect.bisect_left(list(self.dates), day)
        if i >= len(self.dates) or self.dates[i] != day:
            return []
        row = self.top_liquid[i] if top_only else self.eligible[i]
        return [s for s, ok in zip(self.symbols, row, strict=True) if ok]


def top_n_mask(mtv: npt.NDArray[np.float64], eligible: BoolArr, n: int) -> BoolArr:
    """Per row, the ``n`` eligible columns with the highest ``mtv`` (ties by column)."""
    score = np.where(eligible, mtv, -np.inf)
    out = np.zeros_like(eligible)
    if score.shape[1] == 0:
        return out
    k = min(n, score.shape[1])
    # stable descending order: sort by (-score, column)
    order = np.argsort(-score, axis=1, kind="stable")[:, :k]
    rows = np.arange(score.shape[0])[:, None]
    out[rows, order] = True
    return out & eligible


def assemble(
    calendar: Sequence[date], stocks: Sequence[StockEligibility], top_n: int
) -> UniverseMatrix:
    cal = np.array(list(calendar), dtype=object)
    pos = {d: i for i, d in enumerate(cal)}
    t, m = len(cal), len(stocks)
    present = np.zeros((t, m), dtype=bool)
    eligible = np.zeros((t, m), dtype=bool)
    tier = np.zeros((t, m), dtype=np.int8)
    mtv = np.full((t, m), np.nan)
    for j, s in enumerate(stocks):
        rows = np.array([pos.get(d, -1) for d in s.dates], dtype=np.int64)
        ok = rows >= 0  # stock dates outside the calendar are dropped
        present[rows[ok], j] = True
        eligible[rows[ok], j] = s.eligible[ok]
        tier[rows[ok], j] = s.tier[ok]
        mtv[rows[ok], j] = s.mtv[ok]
    flags = sorted((f for s in stocks for f in s.flags), key=lambda f: (f.day, f.symbol))
    return UniverseMatrix(
        cal,
        [s.symbol for s in stocks],
        present,
        eligible,
        tier,
        mtv,
        top_n_mask(mtv, eligible, top_n),
        flags,
    )


def universe_symbols(
    csv_path: Path,
    dump: Mapping[str, Instrument],
    series: Sequence[str],
    exclude: Mapping[str, str] | None = None,
) -> ResolvedUniverse:
    """The battery universe from an instrument dump; with no dump (offline, nothing
    cached), the CSV's symbols of the kept series are taken at face value."""
    constituents = load_index_csv(csv_path)
    if dump:
        return resolve_universe(constituents, dump, series, exclude)
    keep = {s.upper() for s in series}
    excl = {k.upper(): v for k, v in (exclude or {}).items()}
    out = ResolvedUniverse([])
    for c in constituents:
        if c.symbol in excl:
            out.rejected[c.symbol] = f"excluded: {excl[c.symbol]}"
        elif c.series in keep:
            out.kite_symbols[c.symbol] = c.symbol
        else:
            out.rejected[c.symbol] = f"series {c.series}"
    return out


def last_segment(bars: Bars, calendar: Sequence[date], min_gap: int) -> Bars:
    """``bars`` from the start of their last contiguous segment: everything before the
    most recent gap of >= ``min_gap`` calendar trading days missing between two
    consecutive bars is dropped (pre-listing junk, long suspensions). Dates not in the
    calendar are ignored for the gap count. ``min_gap`` 0 = unchanged."""
    start = segment_start(list(bars.dates), calendar, min_gap)
    return Bars(*(a[start:] for a in bars)) if start else bars  # type: ignore[arg-type]


def segment_start(dates: Sequence[date], calendar: Sequence[date], min_gap: int) -> int:
    """Index of the first date of the last contiguous segment (see ``last_segment``)."""
    if min_gap <= 0 or len(dates) < 2:
        return 0
    cal = list(calendar)
    pos = np.array([bisect.bisect_left(cal, d) for d in dates], dtype=np.int64)
    gaps = np.flatnonzero(pos[1:] - pos[:-1] - 1 >= min_gap)
    return int(gaps[-1]) + 1 if len(gaps) else 0


@dataclass
class DatedUniverse:
    """A dated constituent list (e.g. NIFTY 500 as of the holdout start) resolved against
    today's instrument dump. Constituents absent from the dump are GAPS (delisted, merged,
    or renamed without an ISIN match); they are reported, never silently dropped."""

    resolved: ResolvedUniverse
    renamed: dict[str, str] = field(default_factory=dict)  # old NSE symbol -> today's symbol
    gaps: dict[str, str] = field(default_factory=dict)  # NSE symbol -> reason

    @property
    def symbols(self) -> list[str]:
        """Cache keys (today's NSE symbols) of the resolved members."""
        return sorted(
            {*self.resolved.kite_symbols} - set(self.renamed) | set(self.renamed.values())
        )


def resolve_dated_universe(
    constituents: Sequence[Constituent],
    dump: Mapping[str, Instrument],
    series: Sequence[str],
    *,
    current: Sequence[Constituent] = (),
    exclude: Mapping[str, str] | None = None,
) -> DatedUniverse:
    """Resolve a dated list. A symbol missing from today's dump is mapped to today's
    symbol when its ISIN appears in ``current`` (today's official list) under another
    symbol that IS in the dump (an ISIN-confirmed rename); otherwise it is a gap."""
    by_isin = {c.isin: c.symbol for c in current if c.isin}
    res = resolve_universe(constituents, dump, series, exclude)
    out = DatedUniverse(res)
    for c in constituents:
        why = res.rejected.get(c.symbol)
        if why is None or not why.startswith("not in today's instrument dump"):
            continue
        new = by_isin.get(c.isin)
        if new and new != c.symbol and new in dump:
            del res.rejected[c.symbol]
            res.instruments.append(replace(dump[new], tradingsymbol=new))
            res.kite_symbols[c.symbol] = new
            out.renamed[c.symbol] = new
        else:
            out.gaps[c.symbol] = (
                f"{c.name or c.symbol} (ISIN {c.isin or '?'}): not in today's Kite instrument "
                "dump (delisted, merged or renamed); no data, left out"
            )
    return out
