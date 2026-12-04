"""SQLite persistence for paper orders and fills (``journal/paper.db``).

Decimals are stored as TEXT so values round-trip exactly.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from kite_trader.costs.charges import ChargeBreakdown
from kite_trader.models import Fill, Order, OrderStatus, OrderType, Product, Side

_SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (
    order_id        TEXT PRIMARY KEY,
    trade_date      TEXT NOT NULL,
    strategy        TEXT NOT NULL,
    tag             TEXT,
    exchange        TEXT NOT NULL,
    tradingsymbol   TEXT NOT NULL,
    instrument_token INTEGER,
    side            TEXT NOT NULL,
    order_type      TEXT NOT NULL,
    product         TEXT NOT NULL,
    quantity        INTEGER NOT NULL,
    price           TEXT,
    trigger_price   TEXT,
    status          TEXT NOT NULL,
    filled_quantity INTEGER NOT NULL DEFAULT 0,
    average_price   TEXT,
    status_message  TEXT,
    placed_at       TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_orders_date ON orders(trade_date);
CREATE TABLE IF NOT EXISTS fills (
    fill_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id        TEXT NOT NULL REFERENCES orders(order_id),
    trade_date      TEXT NOT NULL,
    ts              TEXT NOT NULL,
    strategy        TEXT NOT NULL,
    exchange        TEXT NOT NULL,
    tradingsymbol   TEXT NOT NULL,
    side            TEXT NOT NULL,
    quantity        INTEGER NOT NULL,
    price           TEXT NOT NULL,
    value           TEXT NOT NULL,
    charges_total   TEXT NOT NULL,
    charges_json    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_fills_date ON fills(trade_date);
"""


def _s(v: Decimal | None) -> str | None:
    return None if v is None else str(v)


def _d(v: str | None) -> Decimal | None:
    return None if v is None else Decimal(v)


class PaperJournal:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        # Ticks arrive on the KiteTicker thread, so allow cross-thread use under our lock.
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA)

    def upsert_order(self, order: Order, strategy: str) -> None:
        placed = order.placed_at or order.updated_at
        if placed is None or order.updated_at is None:
            raise ValueError("paper orders must carry placed_at and updated_at")
        row = {
            "order_id": order.order_id,
            "trade_date": placed.date().isoformat(),
            "strategy": strategy,
            "tag": order.tag,
            "exchange": order.exchange,
            "tradingsymbol": order.tradingsymbol,
            "instrument_token": order.instrument_token,
            "side": order.side.value,
            "order_type": order.order_type.value,
            "product": order.product.value,
            "quantity": order.quantity,
            "price": _s(order.price),
            "trigger_price": _s(order.trigger_price),
            "status": order.status.value,
            "filled_quantity": order.filled_quantity,
            "average_price": _s(order.average_price),
            "status_message": order.status_message,
            "placed_at": placed.isoformat(),
            "updated_at": order.updated_at.isoformat(),
        }
        cols = ", ".join(row)
        marks = ", ".join(f":{k}" for k in row)
        updates = ", ".join(f"{k}=excluded.{k}" for k in row if k != "order_id")
        sql = (
            f"INSERT INTO orders ({cols}) VALUES ({marks}) "  # noqa: S608 - fixed column names
            f"ON CONFLICT(order_id) DO UPDATE SET {updates}"
        )
        with self._lock, self._conn:
            self._conn.execute(sql, row)

    def insert_fill(self, fill: Fill, strategy: str, charges: ChargeBreakdown) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO fills (order_id, trade_date, ts, strategy, exchange, tradingsymbol,"
                " side, quantity, price, value, charges_total, charges_json)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    fill.order_id,
                    fill.ts.date().isoformat(),
                    fill.ts.isoformat(),
                    strategy,
                    fill.exchange,
                    fill.tradingsymbol,
                    fill.side.value,
                    fill.quantity,
                    str(fill.price),
                    str(fill.value),
                    str(charges.total),
                    json.dumps(charges.as_dict()),
                ),
            )

    def orders_for(self, day: date) -> list[tuple[Order, str]]:
        """Orders of ``day`` with their strategy name, in placement order."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM orders WHERE trade_date=? ORDER BY placed_at", (day.isoformat(),)
            ).fetchall()
        return [(self._order(r), r["strategy"]) for r in rows]

    def fills_for(self, day: date) -> list[Fill]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM fills WHERE trade_date=? ORDER BY fill_id", (day.isoformat(),)
            ).fetchall()
        return [
            Fill(
                order_id=r["order_id"],
                tradingsymbol=r["tradingsymbol"],
                exchange=r["exchange"],
                side=Side(r["side"]),
                quantity=r["quantity"],
                price=Decimal(r["price"]),
                ts=datetime.fromisoformat(r["ts"]),
                charges=Decimal(r["charges_total"]),
            )
            for r in rows
        ]

    @staticmethod
    def _order(r: Any) -> Order:
        return Order(
            order_id=r["order_id"],
            tradingsymbol=r["tradingsymbol"],
            exchange=r["exchange"],
            side=Side(r["side"]),
            order_type=OrderType(r["order_type"]),
            product=Product(r["product"]),
            quantity=r["quantity"],
            status=OrderStatus(r["status"]),
            price=_d(r["price"]),
            trigger_price=_d(r["trigger_price"]),
            filled_quantity=r["filled_quantity"],
            average_price=_d(r["average_price"]),
            tag=r["tag"],
            status_message=r["status_message"],
            placed_at=datetime.fromisoformat(r["placed_at"]),
            updated_at=datetime.fromisoformat(r["updated_at"]),
            instrument_token=r["instrument_token"],
        )

    def close(self) -> None:
        with self._lock:
            self._conn.close()
