"""Generate the synthetic daily dataset in data/fixtures/ used by ``make demo``.

Fake stocks (DEMO01..) and two fake indices ("NIFTY 50", "NIFTY 500") drawn from a
one-factor random walk: no real market data, no edge planted. The battery code runs on
them end to end without a Kite account. Dates are in-sample only (before 2025), so the
holdout guard is never touched. Deterministic (fixed seed): rerunning rewrites the same
files.

    python scripts/make_demo_data.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kite_trader.models import Candle  # noqa: E402
from kite_trader.utils.clock import IST  # noqa: E402
from kite_trader.weekly.data import DailyStore  # noqa: E402

START = date(2010, 1, 1)
END = date(2024, 12, 31)
SEED = 20261209


def _weekdays(start: date, end: date) -> list[date]:
    out = []
    d = start
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def _tick(x: float) -> Decimal:
    return (Decimal(str(round(x / 0.05) * 0.05))).quantize(Decimal("0.05"))


def _candles(
    days: list[date], close: np.ndarray, vol: np.ndarray, rng: np.random.Generator
) -> list[Candle]:
    out = []
    prev = close[0]
    for d, c, v in zip(days, close, vol, strict=True):
        o = prev * (1 + rng.normal(0, 0.004))
        hi = max(o, c) * (1 + abs(rng.normal(0, 0.006)))
        lo = min(o, c) * (1 - abs(rng.normal(0, 0.006)))
        out.append(
            Candle(
                ts=datetime.combine(d, time(0, 0), IST),
                open=_tick(o),
                high=_tick(hi),
                low=_tick(lo),
                close=_tick(c),
                volume=int(v),
            )
        )
        prev = c
    return out


def generate(out_dir: Path, n_stocks: int) -> None:
    rng = np.random.default_rng(SEED)
    days = _weekdays(START, END)
    n = len(days)
    market = rng.normal(0.0004, 0.011, n)  # ~10%/yr drift, ~17% vol
    store = DailyStore(out_dir / "daily")
    for key, level, beta in (("NIFTY 500", 4000.0, 1.0), ("NIFTY 50", 5000.0, 0.95)):
        r = beta * market + rng.normal(0, 0.001, n)
        close = level * np.exp(np.cumsum(r))
        store.write(key, _candles(days, close, np.zeros(n), rng))

    rows = []
    for i in range(1, n_stocks + 1):
        sym = f"DEMO{i:02d}"
        beta = rng.uniform(0.6, 1.4)
        r = beta * market + rng.normal(0, rng.uniform(0.012, 0.025), n)
        close = rng.uniform(80, 2500) * np.exp(np.cumsum(r))
        # traded value spread across the four liquidity tiers (Rs 2 cr .. 400 cr / day)
        value = np.exp(rng.uniform(np.log(2e7), np.log(4e9))) * rng.lognormal(0, 0.4, n)
        listed = int(rng.integers(0, 600)) if i % 5 == 0 else 0  # some late listings
        store.write(sym, _candles(days[listed:], close[listed:], (value / close)[listed:], rng))
        rows.append([f"Demo Company {i:02d} Ltd.", "Synthetic", sym, "EQ", f"INDEMO{i:05d}"])

    with (out_dir / "demo_constituents.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Company Name", "Industry", "Symbol", "Series", "ISIN Code"])
        w.writerows(rows)
    print(f"wrote {n_stocks} stocks + 2 indices, {n} days, to {out_dir}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    p.add_argument("--out", type=Path, default=ROOT / "data" / "fixtures")
    p.add_argument("--stocks", type=int, default=30)
    args = p.parse_args(argv)
    generate(args.out, args.stocks)
    return 0


if __name__ == "__main__":
    sys.exit(main())
