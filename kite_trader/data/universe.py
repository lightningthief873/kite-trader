"""Build the day's tradable universe.

Pipeline:
1. NIFTY 100 constituents from ``data/static/nifty100.csv`` (user-maintained).
2. Present in today's instrument dump, and not in ``universe.exclude_symbols``
   (Zerodha publishes per-stock MIS eligibility; exclude the ones it disallows).
3. Previous close within ``min_price..max_price``.
4. 20-day average daily traded value >= ``min_avg_traded_value_cr`` crore.
"""

from __future__ import annotations

import csv
import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

from kite_trader.broker.base import Broker
from kite_trader.config import Settings, UniverseSettings, resolve_path
from kite_trader.data.daily_stats import DailyStats, DailyStatsService
from kite_trader.data.instruments import InstrumentStore
from kite_trader.models import Instrument

log = logging.getLogger(__name__)

CRORE = Decimal(10_000_000)


@dataclass(frozen=True, slots=True)
class UniverseMember:
    instrument: Instrument
    stats: DailyStats

    @property
    def symbol(self) -> str:
        return self.instrument.tradingsymbol

    @property
    def instrument_token(self) -> int:
        return self.instrument.instrument_token


@dataclass(slots=True)
class Universe:
    members: list[UniverseMember] = field(default_factory=list)
    rejected: dict[str, str] = field(default_factory=dict)  # symbol -> reason

    @property
    def instruments(self) -> list[Instrument]:
        return [m.instrument for m in self.members]

    @property
    def stats(self) -> dict[int, DailyStats]:
        return {m.instrument_token: m.stats for m in self.members}


def load_constituents(path: Path) -> list[str]:
    """Symbols from a CSV with a ``Symbol`` column (any case). Accepts NSE's official
    ``ind_nifty100list.csv`` as-is; rows with a non-EQ ``Series`` are skipped."""
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        cols = {c.strip().lower(): c for c in reader.fieldnames or []}
        if "symbol" not in cols:
            raise ValueError(f"{path} needs a 'Symbol' column, found {reader.fieldnames}")
        sym_col, series_col = cols["symbol"], cols.get("series")
        seen: dict[str, None] = {}
        for row in reader:
            sym = (row.get(sym_col) or "").strip().upper()
            if not sym or sym.startswith("#"):
                continue
            if series_col and (row.get(series_col) or "EQ").strip().upper() != "EQ":
                continue
            seen.setdefault(sym, None)
    return list(seen)


def select_instruments(
    constituents: Iterable[str],
    instruments_by_symbol: Mapping[str, Instrument],
    exclude: Iterable[str] = (),
) -> tuple[list[Instrument], dict[str, str]]:
    """Steps 1-2: constituents that exist today and are not excluded."""
    excluded = {s.strip().upper() for s in exclude}
    selected: list[Instrument] = []
    rejected: dict[str, str] = {}
    for sym in constituents:
        if sym in excluded:
            rejected[sym] = "excluded (not MIS-eligible / manual)"
        elif sym not in instruments_by_symbol:
            rejected[sym] = "not in instrument dump (renamed/delisted? update the CSV)"
        else:
            selected.append(instruments_by_symbol[sym])
    return selected, rejected


def build_universe(
    instruments: Iterable[Instrument],
    stats_by_token: Mapping[int, DailyStats],
    cfg: UniverseSettings,
    rejected: Mapping[str, str] | None = None,
) -> Universe:
    """Steps 3-4: price band and liquidity."""
    uni = Universe(rejected=dict(rejected or {}))
    min_value = cfg.min_avg_traded_value_cr * CRORE
    for inst in instruments:
        s = stats_by_token.get(inst.instrument_token)
        if s is None:
            uni.rejected[inst.tradingsymbol] = "no daily stats (insufficient history)"
        elif not cfg.min_price <= s.prev_close <= cfg.max_price:
            uni.rejected[inst.tradingsymbol] = f"price {s.prev_close} outside band"
        elif s.avg_traded_value < min_value:
            cr = (s.avg_traded_value / CRORE).quantize(Decimal("0.1"))
            uni.rejected[inst.tradingsymbol] = f"avg traded value Rs {cr} cr below minimum"
        else:
            uni.members.append(UniverseMember(inst, s))
    log.info("universe built", extra={"members": len(uni.members), "rejected": len(uni.rejected)})
    return uni


def prepare_universe(settings: Settings, broker: Broker) -> Universe:
    """Full pre-market pipeline: instrument dump, daily stats (both cached), filters."""
    cache = resolve_path(settings.data.cache_dir)
    instruments = InstrumentStore(
        broker, cache, exchange=settings.broker.exchange, keep_days=settings.data.keep_cache_days
    ).by_symbol()
    constituents = load_constituents(resolve_path(settings.universe.constituents_csv))
    selected, rejected = select_instruments(
        constituents, instruments, settings.universe.exclude_symbols
    )
    stats = DailyStatsService(
        broker,
        cache,
        lookback=settings.data.lookback_days,
        atr_period=settings.data.atr_period,
        daily_calendar_days=settings.data.daily_history_calendar_days,
        intraday_calendar_days=settings.data.intraday_history_calendar_days,
        session_open=settings.session.market_open,
    ).load_or_build(selected)
    return build_universe(selected, stats, settings.universe, rejected)
