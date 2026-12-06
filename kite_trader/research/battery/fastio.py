"""Fast readers for the Parquet caches (polars) and per-symbol multiprocessing.

The caches store prices as strings (exact Decimals through Parquet). For research over
500 symbols that is too slow to turn into ``Candle``/``Decimal`` objects, so these readers
cast to float64 in polars. Fills and costs convert back to ``Decimal`` and round to the
tick size explicitly (CLAUDE.md money rule); nothing here is a money calculation.

Do not call these directly from battery or tournament code: go through ``BatteryData``,
which applies the holdout guard before any read.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import date, time
from pathlib import Path

import numpy as np
import polars as pl

from kite_trader.backtest.data_loader import months
from kite_trader.weekly.data import Bars

_PRICES = ["open", "high", "low", "close"]
IST_TZ = "Asia/Kolkata"


def _empty_bars() -> Bars:
    f = np.array([], dtype=np.float64)
    return Bars(np.array([], dtype=object), f, f.copy(), f.copy(), f.copy(), f.copy())


def read_daily_frame(
    path: Path, start: date | None = None, end: date | None = None
) -> pl.DataFrame:
    """Daily candles as a polars frame: date, open..close (float64), volume (float64)."""
    raw = _read_nonempty(path) if path.exists() else None
    if raw is None:
        return pl.DataFrame(
            schema=pl.Schema([("date", pl.Date), *((c, pl.Float64) for c in [*_PRICES, "volume"])])
        )
    df = raw.select(
        pl.col("ts").dt.convert_time_zone(IST_TZ).dt.date().alias("date"),
        *(pl.col(c).cast(pl.Float64) for c in _PRICES),
        pl.col("volume").cast(pl.Float64),
    )
    if start is not None:
        df = df.filter(pl.col("date") >= start)
    if end is not None:
        df = df.filter(pl.col("date") <= end)
    return df.unique("date", keep="last").sort("date")


def read_daily_bars(path: Path, start: date | None = None, end: date | None = None) -> Bars:
    df = read_daily_frame(path, start, end)
    if df.is_empty():
        return _empty_bars()
    return Bars(
        np.array(df["date"].to_list(), dtype=object),
        *(df[c].to_numpy().astype(np.float64) for c in [*_PRICES, "volume"]),
    )


def read_dates(path: Path) -> list[date]:
    """Only the dates of a daily file (metadata: no prices are read)."""
    if not path.exists() or (df := _read_nonempty(path, ["ts"])) is None:
        return []
    s = df["ts"].dt.convert_time_zone(IST_TZ).dt.date()
    return sorted(set(s.to_list()))


def _read_nonempty(path: Path, columns: list[str] | None = None) -> pl.DataFrame | None:
    """A cached file, or None if it holds no rows (an empty month before a listing is
    stored without a datetime type, which would break concatenation)."""
    df = pl.read_parquet(path, columns=columns)
    return None if df.is_empty() else df


def minute_files(history_dir: Path, symbol: str, start: date, end: date) -> list[Path]:
    folder = history_dir / "minute" / symbol
    return [p for m, _ in months(start, end) if (p := folder / f"{m:%Y-%m}.parquet").exists()]


def read_minute_frame(history_dir: Path, symbol: str, start: date, end: date) -> pl.DataFrame:
    """1-minute candles ``start..end`` (inclusive dates): ts (IST), open..close, volume."""
    files = minute_files(history_dir, symbol, start, end)
    schema = pl.Schema(
        [("ts", pl.Datetime("us", IST_TZ)), *((c, pl.Float64) for c in [*_PRICES, "volume"])]
    )
    frames = [f for p in files if (f := _read_nonempty(p)) is not None]
    if not frames:
        return pl.DataFrame(schema=schema)
    df = pl.concat(frames, how="vertical_relaxed").select(
        pl.col("ts").dt.convert_time_zone(IST_TZ).dt.cast_time_unit("us"),
        *(pl.col(c).cast(pl.Float64) for c in _PRICES),
        pl.col("volume").cast(pl.Float64),
    )
    d = pl.col("ts").dt.date()
    return df.filter((d >= start) & (d <= end)).unique("ts", keep="last").sort("ts")


def minute_day_counts(history_dir: Path, symbol: str) -> dict[date, int]:
    """Minutes per date over the whole minute cache (metadata: timestamps only)."""
    files = sorted((history_dir / "minute" / symbol).glob("*.parquet"))
    frames = [f for p in files if (f := _read_nonempty(p, ["ts"])) is not None]
    if not frames:
        return {}
    ts = pl.concat(frames)
    counts = (
        ts.unique("ts")
        .group_by(pl.col("ts").dt.convert_time_zone(IST_TZ).dt.date().alias("d"))
        .len()
    )
    return dict(zip(counts["d"].to_list(), counts["len"].to_list(), strict=True))


# --------------------------------------------------------------------------- resampling

SESSION_OPEN_MIN = 9 * 60 + 15  # 09:15 IST, the first minute of the NSE session


def resample(minute: pl.DataFrame, minutes: int) -> pl.DataFrame:
    """Aggregate 1-minute bars into ``minutes``-minute bars anchored at 09:15 IST.

    Bar k of a day covers [09:15 + k*minutes, 09:15 + (k+1)*minutes); its ``ts`` is the
    start. open = first, high = max, low = min, close = last, volume = sum, ``n`` = the
    number of 1-minute bars inside (fewer than ``minutes`` = a gap in the data)."""
    if minutes < 1:
        raise ValueError("minutes must be >= 1")
    if minute.is_empty():
        return minute.with_columns(pl.lit(0, pl.UInt32).alias("n")).clear()
    mod = pl.col("ts").dt.hour().cast(pl.Int32) * 60 + pl.col("ts").dt.minute().cast(pl.Int32)
    offset = ((mod - SESSION_OPEN_MIN) // minutes) * minutes - (mod - SESSION_OPEN_MIN)
    start = pl.col("ts").dt.truncate("1m") + pl.duration(minutes=offset)
    return (
        minute.sort("ts")
        .with_columns(start.alias("bar"))
        .group_by("bar", maintain_order=True)
        .agg(
            pl.col("open").first(),
            pl.col("high").max(),
            pl.col("low").min(),
            pl.col("close").last(),
            pl.col("volume").sum(),
            pl.len().cast(pl.UInt32).alias("n"),
        )
        .rename({"bar": "ts"})
        .sort("ts")
    )


def session_bars(bars: pl.DataFrame, minutes: int, cutoff: time) -> pl.DataFrame:
    """Coarse bars that END at or before ``cutoff`` (bar start + ``minutes``). With
    cutoff 15:10 and 5-minute bars the last kept bar is 15:05-15:10. Bars after a day's
    last continuous bar do not exist in the data (closing auction prints are not 1-minute
    candles), so nothing beyond the data is ever assumed."""
    end = pl.col("ts").dt.offset_by(f"{minutes}m")
    limit = pl.col("ts").dt.date().dt.combine(cutoff, time_unit="us").dt.replace_time_zone(IST_TZ)
    return bars.filter(end <= limit)


def exit_bars(bars: pl.DataFrame, minutes: int, cutoff: time) -> pl.DataFrame:
    """One row per day: the bar whose close is the intraday exit / horizon end, i.e. the
    last bar ending at or before ``cutoff``, or the day's last bar in the data if the
    session ended earlier (read from the data, never assumed)."""
    kept = session_bars(bars, minutes, cutoff)
    return (
        kept.group_by(pl.col("ts").dt.date().alias("date"), maintain_order=True)
        .agg(pl.all().sort_by("ts").last())
        .sort("date")
    )


def first_touch_in_bar(
    minute: pl.DataFrame, bar_start: object, minutes: int, *, stop: float, target: float, long: bool
) -> str | None:
    """Which level a position hit first inside one ``minutes``-minute bar, from its
    1-minute bars: 'stop', 'target', or None (neither, or no minute data). A 1-minute bar
    touching both counts as 'stop' (conservative). Used only when the coarse bar touched
    both levels; the battery itself runs on the coarse bars."""
    end = pl.lit(bar_start).dt.offset_by(f"{minutes}m")
    inside = minute.filter((pl.col("ts") >= pl.lit(bar_start)) & (pl.col("ts") < end)).sort("ts")
    for hi, lo in zip(inside["high"].to_list(), inside["low"].to_list(), strict=True):
        hit_stop = lo <= stop if long else hi >= stop
        hit_target = hi >= target if long else lo <= target
        if hit_stop:
            return "stop"
        if hit_target:
            return "target"
    return None


# --------------------------------------------------------------------------- parallel


def worker_count(requested: int, jobs: int) -> int:
    n = requested or os.cpu_count() or 1
    return max(1, min(n, jobs))


def parallel_map[T, R](
    fn: Callable[[T], R], items: Sequence[T] | Iterable[T], workers: int = 0
) -> list[R]:
    """``[fn(x) for x in items]`` across processes (order kept). ``workers=1`` runs in
    this process (tests, debugging). ``fn`` must be a module-level function."""
    seq = list(items)
    n = worker_count(workers, len(seq))
    if n == 1 or len(seq) < 2:
        return [fn(x) for x in seq]
    with ProcessPoolExecutor(max_workers=n) as pool:
        return list(pool.map(fn, seq, chunksize=max(1, len(seq) // (n * 4))))
