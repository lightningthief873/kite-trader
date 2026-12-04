"""Structured logging: JSON lines to ``logs/YYYY-MM-DD.log`` plus readable console output.

Pass structured fields with ``extra``::

    log.info("order placed", extra={"order_id": oid, "symbol": "INFY"})
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from kite_trader.utils.clock import IST, now_ist

# Attributes every LogRecord has; anything else came from ``extra``.
_STD_ATTRS = frozenset(
    vars(logging.LogRecord("", 0, "", 0, "", None, None)).keys() | {"message", "asctime"}
)


def _json_default(o: Any) -> Any:
    if isinstance(o, Decimal):
        return str(o)
    if isinstance(o, datetime):
        return o.isoformat()
    return repr(o)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, IST).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        payload.update({k: v for k, v in vars(record).items() if k not in _STD_ATTRS})
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=_json_default, ensure_ascii=False)


class ConsoleFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created, IST).strftime("%H:%M:%S")
        extras = {k: v for k, v in vars(record).items() if k not in _STD_ATTRS}
        tail = " " + json.dumps(extras, default=_json_default) if extras else ""
        line = f"{ts} {record.levelname:<7} {record.name}: {record.getMessage()}{tail}"
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        return line


def setup_logging(log_dir: Path, level: str = "INFO", *, console: bool = True) -> Path:
    """Configure the root logger. Returns the path of today's log file."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{now_ist():%Y-%m-%d}.log"

    root = logging.getLogger()
    root.setLevel(level)
    for h in list(root.handlers):
        root.removeHandler(h)
        h.close()

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(JsonFormatter())
    root.addHandler(file_handler)

    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(ConsoleFormatter())
        root.addHandler(console_handler)

    # Third-party libraries are noisy at DEBUG and can log request URLs.
    for noisy in ("urllib3", "kiteconnect", "twisted", "autobahn"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return log_file
