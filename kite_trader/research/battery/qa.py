"""Data QA report for the battery: ``journal/battery/data_qa.md`` (+ CSVs).

Two kinds of numbers, kept apart because of the holdout:

* Coverage (first/last date, bar count, missing days, minute-day completeness) uses
  METADATA only (which dates exist) and spans all data, holdout included.
* Everything derived from prices or volumes (zero-volume days, split flags, eligibility
  per year) is computed on the in-sample period only, through ``BatteryData``.
"""

from __future__ import annotations

import bisect
import csv
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np

from kite_trader.research.battery.universe import (
    CLOSING_AUCTION_NOTE,
    PRICE_ONLY_NOTE,
    SURVIVORSHIP_NOTE,
    UniverseMatrix,
)
from kite_trader.weekly.data import Bars

THIN_DAY_SHARE = 0.5  # calendar days on which fewer than half the listed stocks have a bar


def thin_days(
    dates_by_symbol: Mapping[str, Sequence[date]],
    calendar: Sequence[date],
    min_share: float = THIN_DAY_SHARE,
) -> dict[date, float]:
    """Calendar days on which fewer than ``min_share`` of the stocks listed at the time
    have a bar: special sessions (Saturday budget days, Diwali Muhurat trading) that Kite
    covers for a handful of stocks only. Not counted as missing days."""
    have: dict[date, int] = dict.fromkeys(calendar, 0)
    listed: dict[date, int] = dict.fromkeys(calendar, 0)
    cal = sorted(calendar)
    for ds in dates_by_symbol.values():
        if not ds:
            continue
        for d in ds:
            if d in have:
                have[d] += 1
        lo, hi = bisect.bisect_left(cal, ds[0]), bisect.bisect_right(cal, ds[-1])
        for d in cal[lo:hi]:
            listed[d] += 1
    return {d: have[d] / listed[d] for d in cal if listed[d] and have[d] / listed[d] < min_share}


def session_minutes(counts_by_symbol: Mapping[str, Mapping[date, int]]) -> dict[date, int]:
    """Length of each date's session in 1-minute bars: the most common count across
    symbols that day (ties: the larger). NSE's session is not constant (the cached data
    has 375 bars a day, 09:15-15:29, and 360 from August 2026 for most symbols), so partial
    days are judged against this, not a fixed number. Uses timestamps only."""
    per_day: dict[date, Counter[int]] = {}
    for counts in counts_by_symbol.values():
        for d, n in counts.items():
            per_day.setdefault(d, Counter())[n] += 1
    return {d: max(c.items(), key=lambda kv: (kv[1], kv[0]))[0] for d, c in per_day.items()}


def session_segments(
    session: Mapping[date, int], min_days: int = 5
) -> list[tuple[date, date, int]]:
    """Runs of >= ``min_days`` consecutive dates with the same session length."""
    runs: list[tuple[date, date, int]] = []
    for d in sorted(session):
        n = session[d]
        if runs and runs[-1][2] == n:
            runs[-1] = (runs[-1][0], d, n)
        else:
            runs.append((d, d, n))
    days = sorted(session)
    pos = {d: i for i, d in enumerate(days)}
    out: list[tuple[date, date, int]] = []
    for r in runs:  # drop short runs (one-off special sessions), then merge equal neighbours
        if pos[r[1]] - pos[r[0]] + 1 < min_days:
            continue
        if out and out[-1][2] == r[2]:
            out[-1] = (out[-1][0], r[1], r[2])
        else:
            out.append(r)
    return out


@dataclass(frozen=True)
class DailyCoverage:
    symbol: str
    first: date | None
    last: date | None
    bars: int
    missing_days: int  # calendar trading days between first and last with no bar
    extra_days: int  # bars on dates absent from the calendar


def daily_coverage(
    symbol: str,
    dates: Sequence[date],
    calendar: Sequence[date],
    skip: Collection[date] = frozenset(),
) -> DailyCoverage:
    """``skip``: calendar days not counted as missing (thin special sessions)."""
    if not dates:
        return DailyCoverage(symbol, None, None, 0, 0, 0)
    have = set(dates)
    cal = [d for d in calendar if dates[0] <= d <= dates[-1] and d not in skip]
    return DailyCoverage(
        symbol,
        dates[0],
        dates[-1],
        len(dates),
        sum(1 for d in cal if d not in have),
        len(have - set(calendar)) if calendar else 0,
    )


@dataclass(frozen=True)
class MinuteCoverage:
    symbol: str
    first: date | None
    last: date | None
    days: int
    partial_days: int  # fewer 1-minute bars than that date's session length
    missing_days: int  # calendar days between first and last without minute data


def minute_coverage(
    symbol: str,
    counts: Mapping[date, int],
    calendar: Sequence[date],
    session: Mapping[date, int],
    skip: Collection[date] = frozenset(),
) -> MinuteCoverage:
    if not counts:
        return MinuteCoverage(symbol, None, None, 0, 0, 0)
    days = sorted(counts)
    cal = [d for d in calendar if days[0] <= d <= days[-1] and d not in skip]
    return MinuteCoverage(
        symbol,
        days[0],
        days[-1],
        len(days),
        sum(1 for d in days if counts[d] < session.get(d, 0)),
        sum(1 for d in cal if d not in counts),
    )


@dataclass(frozen=True)
class YearEligibility:
    year: int
    days: int
    with_data: int  # stocks with >= 1 bar that year
    avg_eligible: float
    min_eligible: int
    max_eligible: int
    year_end_eligible: int
    avg_top_liquid: float
    avg_by_tier: tuple[float, ...]


def eligibility_by_year(u: UniverseMatrix, n_tiers: int) -> list[YearEligibility]:
    years = np.array([d.year for d in u.dates])
    out: list[YearEligibility] = []
    for y in sorted(set(years.tolist())):
        rows = years == y
        el = u.eligible[rows]
        per_day = el.sum(axis=1)
        tiers = u.tier[rows]
        out.append(
            YearEligibility(
                y,
                int(rows.sum()),
                int(u.present[rows].any(axis=0).sum()),
                float(per_day.mean()),
                int(per_day.min()),
                int(per_day.max()),
                int(per_day[-1]),
                float(u.top_liquid[rows].sum(axis=1).mean()),
                tuple(float(((tiers == t) & el).sum(axis=1).mean()) for t in range(1, n_tiers + 1)),
            )
        )
    return out


def zero_volume_days(bars: Bars) -> int:
    return int((bars.volume <= 0).sum())


@dataclass
class QAInputs:
    generated: str
    in_sample: tuple[date, date]
    daily_holdout_start: date
    intraday_holdout_start: date | None
    constituents: int
    resolved: int
    rejected: Mapping[str, str]
    kite_symbols: Mapping[str, str]
    calendar_index: str
    calendar: Sequence[date]
    indices: Sequence[DailyCoverage]
    missing_indices: Sequence[str]
    daily: Sequence[DailyCoverage]
    minute: Sequence[MinuteCoverage]
    zero_volume: Mapping[str, int]  # in-sample
    universe: UniverseMatrix  # in-sample
    tier_labels: Sequence[str]
    thin: Mapping[date, float] = field(default_factory=dict)
    sessions: Sequence[tuple[date, date, int]] = ()
    notes: list[str] = field(default_factory=list)
    # symbol -> (raw first date, trimmed first date, bars dropped): last-segment trimming
    trimmed: Mapping[str, tuple[date, date, int]] = field(default_factory=dict)
    trim_gap_days: int = 0


def _end_time(n: int) -> str:
    m = 9 * 60 + 15 + n - 1
    return f"{m // 60:02d}:{m % 60:02d}"


def _d(x: date | None) -> str:
    return x.isoformat() if x else "-"


def render(q: QAInputs) -> str:  # noqa: PLR0912, PLR0915 - linear report
    u = q.universe
    flags_by_sym: dict[str, list[date]] = {}
    for f in u.flags:
        flags_by_sym.setdefault(f.symbol, []).append(f.day)
    elig_days = dict(zip(u.symbols, u.eligible.sum(axis=0).tolist(), strict=True))
    lines: list[str] = []
    a = lines.append
    a("# Battery data QA")
    a("")
    a(f"Generated {q.generated}. Daily in-sample {q.in_sample[0]} .. {q.in_sample[1]}; daily")
    ih = _d(q.intraday_holdout_start)
    a(f"holdout from {q.daily_holdout_start}; intraday holdout from {ih}.")
    a("")
    a("Coverage columns use dates only (metadata) and span all data. Zero-volume days,")
    a("split flags and eligibility are computed on the in-sample period only (holdout locked).")
    a("")
    a("## Caveats (apply to every battery report)")
    a("")
    a(f"- {SURVIVORSHIP_NOTE}")
    a(f"- {PRICE_ONLY_NOTE}")
    a(f"- {CLOSING_AUCTION_NOTE}")
    a("- Split detector: an overnight move differing from the calendar index's by more than")
    a("  the configured threshold. Kite back-adjusts splits/bonuses (none seen in the cache),")
    a("  so flags are mostly demergers, unadjusted actions or genuine shocks. A flagged stock")
    a("  is ineligible for the configured lookback; forward returns spanning a flag must be")
    a("  dropped.")
    for n in q.notes:
        a(f"- {n}")
    a("")
    a("## Universe")
    a("")
    a(f"- Constituents in the CSV: {q.constituents}; resolved to Kite instruments: {q.resolved}.")
    for sym, why in sorted(q.rejected.items()):
        a(f"- Excluded {sym}: {why}")
    for sym, k in sorted(q.kite_symbols.items()):
        if k != sym:
            a(f"- {sym} trades on Kite as {k} (cache file named {sym})")
    a("")
    if q.trim_gap_days:
        a("## Trimmed histories (last contiguous segment)")
        a("")
        a(
            f"Each stock keeps only its last contiguous daily segment: bars before its most "
            f"recent gap of >= {q.trim_gap_days} missing {q.calendar_index} trading days are "
            f"dropped (pre-listing junk, long suspensions). {len(q.trimmed)} stocks trimmed; "
            "coverage, eligibility and split flags below use the trimmed histories."
        )
        a("")
        if q.trimmed:
            a("| symbol | raw first | trimmed first | bars dropped |")
            a("|---|---|---|---:|")
            for sym, (raw, new, dropped) in sorted(q.trimmed.items()):
                a(f"| {sym} | {raw} | {new} | {dropped} |")
            a("")
    a("## Benchmarks (daily, price-only)")
    a("")
    a("| index | first | last | bars | missing days |")
    a("|---|---|---|---:|---:|")
    for c in q.indices:
        a(f"| {c.symbol} | {_d(c.first)} | {_d(c.last)} | {c.bars} | {c.missing_days} |")
    for k in q.missing_indices:
        a(f"| {k} | not in the instrument dump / not cached | | | |")
    a("")
    a(f"Master calendar: {q.calendar_index}, {len(q.calendar)} trading days.")
    a("")
    a("## Thin calendar days (special sessions)")
    a("")
    a(
        f"Days on which fewer than {THIN_DAY_SHARE:.0%} of the stocks listed at the time have "
        "a bar (Saturday budget sessions, Diwali Muhurat trading): not counted as missing. "
        "Research code should skip them."
    )
    a("")
    a(", ".join(f"{d} ({v:.0%})" for d, v in sorted(q.thin.items())) or "None.")
    a("")
    a("## Eligible stocks per year (in-sample)")
    a("")
    tier_cols = " | ".join(f"tier {t}" for t in q.tier_labels)
    a(
        "| year | days | with data | avg eligible | min | max | year end | avg top-liquid | "
        f"{tier_cols} |"
    )
    a("|---" * (8 + len(q.tier_labels)) + "|")
    for y in eligibility_by_year(u, len(q.tier_labels)):
        tiers = " | ".join(f"{v:.0f}" for v in y.avg_by_tier)
        a(
            f"| {y.year} | {y.days} | {y.with_data} | {y.avg_eligible:.0f} | {y.min_eligible} | "
            f"{y.max_eligible} | {y.year_end_eligible} | {y.avg_top_liquid:.0f} | {tiers} |"
        )
    a("")
    a(f"Tiers: {', '.join(q.tier_labels)} (60-day median traded value).")
    a("")
    a("## Split flags (in-sample)")
    a("")
    if u.flags:
        a("| date | symbol | stock gap % | index gap % |")
        a("|---|---|---:|---:|")
        for f in u.flags:
            a(f"| {f.day} | {f.symbol} | {f.gap_pct:+.1f} | {f.index_gap_pct:+.1f} |")
    else:
        a("None.")
    a("")
    total_missing = sum(c.missing_days for c in q.daily)
    a("## Daily coverage per symbol")
    a("")
    a(
        f"{sum(1 for c in q.daily if c.bars)} of {len(q.daily)} symbols cached; "
        f"{total_missing} missing symbol-days in total; "
        f"{sum(q.zero_volume.values())} zero-volume symbol-days (in-sample)."
    )
    a("")
    a(
        "| symbol | first | last | bars | missing | extra | zero-vol (IS) | split flags (IS) | "
        "eligible days (IS) |"
    )
    a("|---|---|---|---:|---:|---:|---:|---|---:|")
    for c in q.daily:
        fl = ", ".join(d.isoformat() for d in flags_by_sym.get(c.symbol, [])) or ""
        a(
            f"| {c.symbol} | {_d(c.first)} | {_d(c.last)} | {c.bars} | {c.missing_days} | "
            f"{c.extra_days} | {q.zero_volume.get(c.symbol, 0)} | {fl} | "
            f"{elig_days.get(c.symbol, 0)} |"
        )
    a("")
    a("## 1-minute coverage per symbol")
    a("")
    have = [m for m in q.minute if m.days]
    a(
        f"{len(have)} of {len(q.minute)} symbols have minute data; "
        f"{sum(m.partial_days for m in q.minute)} partial days (fewer bars than that "
        f"date's session), {sum(m.missing_days for m in q.minute)} missing days in total."
    )
    a("")
    if q.sessions:
        a("Session length (1-minute bars per day; runs of >= 5 days):")
        a("")
        for lo, hi, bars_n in q.sessions:
            a(f"- {lo} .. {hi}: {bars_n} bars (09:15 .. {_end_time(bars_n)})")
        a("")
    a("| symbol | first | last | days | partial days | missing days |")
    a("|---|---|---|---:|---:|---:|")
    for m in q.minute:
        a(
            f"| {m.symbol} | {_d(m.first)} | {_d(m.last)} | {m.days} | {m.partial_days} | "
            f"{m.missing_days} |"
        )
    a("")
    return "\n".join(lines)


def write_report(q: QAInputs, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    md = out_dir / "data_qa.md"
    md.write_text(render(q), encoding="utf-8")
    flags_by_sym: dict[str, int] = {}
    for f in q.universe.flags:
        flags_by_sym[f.symbol] = flags_by_sym.get(f.symbol, 0) + 1
    with (out_dir / "data_qa_daily.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "symbol",
                "first",
                "last",
                "bars",
                "missing_days",
                "extra_days",
                "zero_volume_days_is",
                "split_flags_is",
            ]
        )
        for c in q.daily:
            w.writerow(
                [
                    c.symbol,
                    _d(c.first),
                    _d(c.last),
                    c.bars,
                    c.missing_days,
                    c.extra_days,
                    q.zero_volume.get(c.symbol, 0),
                    flags_by_sym.get(c.symbol, 0),
                ]
            )
    with (out_dir / "data_qa_minute.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["symbol", "first", "last", "days", "partial_days", "missing_days"])
        for m in q.minute:
            w.writerow([m.symbol, _d(m.first), _d(m.last), m.days, m.partial_days, m.missing_days])
    with (out_dir / "eligibility_by_year.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "year",
                "days",
                "with_data",
                "avg_eligible",
                "min",
                "max",
                "year_end",
                "avg_top_liquid",
                *(f"avg_tier_{t}" for t in q.tier_labels),
            ]
        )
        for y in eligibility_by_year(q.universe, len(q.tier_labels)):
            w.writerow(
                [
                    y.year,
                    y.days,
                    y.with_data,
                    f"{y.avg_eligible:.1f}",
                    y.min_eligible,
                    y.max_eligible,
                    y.year_end_eligible,
                    f"{y.avg_top_liquid:.1f}",
                    *(f"{v:.1f}" for v in y.avg_by_tier),
                ]
            )
    return md
