"""SQLite trade journal (``journal/trades.db``): every state change is persisted so a
restart can recover the day's open trades."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import date
from pathlib import Path

from kite_trader.intraday.execution.trade import Trade

_SCHEMA = """
CREATE TABLE IF NOT EXISTS trades (
    trade_id   TEXT PRIMARY KEY,
    trade_date TEXT NOT NULL,
    strategy   TEXT NOT NULL,
    symbol     TEXT NOT NULL,
    state      TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    data       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_trades_date ON trades(trade_date);
"""


class TradeJournal:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA)

    def save(self, trade: Trade, updated_at: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO trades (trade_id, trade_date, strategy, symbol, state, updated_at,"
                " data) VALUES (?,?,?,?,?,?,?) ON CONFLICT(trade_id) DO UPDATE SET"
                " state=excluded.state, updated_at=excluded.updated_at, data=excluded.data",
                (
                    trade.trade_id,
                    trade.created_at.date().isoformat(),
                    trade.strategy,
                    trade.symbol,
                    trade.state.value,
                    updated_at,
                    json.dumps(trade.to_json()),
                ),
            )

    def load_day(self, day: date) -> list[Trade]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT data FROM trades WHERE trade_date=? ORDER BY rowid", (day.isoformat(),)
            ).fetchall()
        return [Trade.from_json(json.loads(r[0])) for r in rows]

    def load_range(self, start: date, end: date) -> list[Trade]:
        """All trades with ``start <= trade date <= end``, oldest first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT data FROM trades WHERE trade_date BETWEEN ? AND ? ORDER BY trade_date,"
                " rowid",
                (start.isoformat(), end.isoformat()),
            ).fetchall()
        return [Trade.from_json(json.loads(r[0])) for r in rows]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
