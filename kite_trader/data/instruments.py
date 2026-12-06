"""Daily cache of the NSE instrument dump (``kite.instruments("NSE")``).

Kite regenerates the dump around 08:30 IST, so download after that. The cache file is
``data/cache/instruments_NSE_YYYY-MM-DD.csv``; reruns the same day read it instead of
calling the API. Only cash-equity (EQ) rows are kept.
"""

from __future__ import annotations

import csv
import logging
from collections.abc import Callable
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

from kite_trader.broker.base import Broker
from kite_trader.models import Instrument
from kite_trader.utils.clock import now_ist

log = logging.getLogger(__name__)

_FIELDS = ["instrument_token", "tradingsymbol", "exchange", "tick_size", "lot_size", "name"]


class InstrumentStore:
    def __init__(
        self,
        broker: Broker,
        cache_dir: Path,
        *,
        exchange: str = "NSE",
        keep_days: int = 5,
        clock: Callable[[], datetime] = now_ist,
    ) -> None:
        self._broker = broker
        self._dir = cache_dir
        self._exchange = exchange
        self._keep_days = keep_days
        self._clock = clock

    def path_for(self, day: date) -> Path:
        return self._dir / f"instruments_{self._exchange}_{day.isoformat()}.csv"

    def load(self, *, refresh: bool = False) -> list[Instrument]:
        path = self.path_for(self._clock().date())
        if path.exists() and not refresh:
            return self._read(path)
        instruments = self._broker.get_instruments(self._exchange)
        if not instruments:
            raise RuntimeError(f"instrument dump for {self._exchange} came back empty")
        self._write(path, instruments)
        self._prune()
        log.info("instrument dump cached", extra={"count": len(instruments), "path": str(path)})
        return instruments

    def by_symbol(self, *, refresh: bool = False) -> dict[str, Instrument]:
        return {i.tradingsymbol: i for i in self.load(refresh=refresh)}

    def _write(self, path: Path, instruments: list[Instrument]) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=_FIELDS)
            w.writeheader()
            for i in instruments:
                w.writerow(
                    {
                        "instrument_token": i.instrument_token,
                        "tradingsymbol": i.tradingsymbol,
                        "exchange": i.exchange,
                        "tick_size": str(i.tick_size),
                        "lot_size": i.lot_size,
                        "name": i.name,
                    }
                )
        tmp.replace(path)

    @staticmethod
    def _read(path: Path) -> list[Instrument]:
        with path.open(newline="", encoding="utf-8") as fh:
            return [
                Instrument(
                    instrument_token=int(r["instrument_token"]),
                    tradingsymbol=r["tradingsymbol"],
                    exchange=r["exchange"],
                    tick_size=Decimal(r["tick_size"]),
                    lot_size=int(r["lot_size"]),
                    name=r["name"],
                )
                for r in csv.DictReader(fh)
            ]

    def _prune(self) -> None:
        files = sorted(self._dir.glob(f"instruments_{self._exchange}_*.csv"))
        for old in files[: -self._keep_days]:
            old.unlink(missing_ok=True)


def latest_cached_dump(cache_dir: Path, exchange: str = "NSE") -> dict[str, Instrument]:
    """The most recent cached dump by tradingsymbol (offline use); empty if none."""
    files = sorted(cache_dir.glob(f"instruments_{exchange}_*.csv"))
    return {i.tradingsymbol: i for i in InstrumentStore._read(files[-1])} if files else {}
