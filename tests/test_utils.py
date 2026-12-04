from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from decimal import Decimal as D
from pathlib import Path

import pytest

from kite_trader.utils.clock import IST, SessionPhase, is_market_open, session_phase, to_ist
from kite_trader.utils.logging_setup import setup_logging
from kite_trader.utils.ticks import Rounding, round_to_tick
from tests.conftest import ist


@pytest.mark.parametrize(
    ("price", "direction", "expected"),
    [
        ("101.32", Rounding.NEAREST, "101.30"),
        ("101.325", Rounding.NEAREST, "101.35"),  # half-up
        ("101.32", Rounding.UP, "101.35"),
        ("101.38", Rounding.DOWN, "101.35"),
        ("101.35", Rounding.UP, "101.35"),  # already on tick
        ("101.35", Rounding.DOWN, "101.35"),
        ("0.01", Rounding.UP, "0.05"),
    ],
)
def test_round_to_tick(price: str, direction: Rounding, expected: str) -> None:
    assert round_to_tick(D(price), direction=direction) == D(expected)


def test_round_to_tick_float_and_custom_tick() -> None:
    assert round_to_tick(101.32, "0.10", "up") == D("101.40")
    assert str(round_to_tick(100, direction="down")) == "100.00"
    with pytest.raises(ValueError, match="positive"):
        round_to_tick(D("1"), D("0"))


@pytest.mark.parametrize(
    ("h", "m", "phase"),
    [
        (8, 59, SessionPhase.CLOSED),
        (9, 0, SessionPhase.PRE_OPEN),
        (9, 15, SessionPhase.SCANNER),
        (9, 29, SessionPhase.SCANNER),
        (9, 30, SessionPhase.ENTRY),
        (10, 14, SessionPhase.ENTRY),
        (10, 15, SessionPhase.MANAGE),
        (10, 30, SessionPhase.FLAT),
        (15, 29, SessionPhase.FLAT),
        (15, 30, SessionPhase.CLOSED),
    ],
)
def test_session_phase_weekday(h: int, m: int, phase: SessionPhase) -> None:
    assert session_phase(ist(2026, 12, 4, h, m)) is phase  # a Friday


def test_weekend_and_holiday_closed() -> None:
    saturday = ist(2026, 12, 5, 10, 0)
    assert session_phase(saturday) is SessionPhase.CLOSED
    friday = ist(2026, 12, 4, 10, 0)
    assert session_phase(friday, holidays=[friday.date()]) is SessionPhase.CLOSED


def test_is_market_open_and_timezones() -> None:
    assert is_market_open(ist(2026, 12, 4, 9, 15))
    assert not is_market_open(ist(2026, 12, 4, 9, 14))
    # 04:00 UTC == 09:30 IST
    assert session_phase(datetime(2026, 12, 4, 4, 0, tzinfo=UTC)) is SessionPhase.ENTRY
    naive = datetime(2026, 12, 4, 9, 30)
    assert to_ist(naive).tzinfo is IST


def test_json_logging(tmp_path: Path) -> None:
    log_file = setup_logging(tmp_path, "INFO", console=False)
    logging.getLogger("t").info("hello", extra={"price": D("1.05"), "symbol": "INFY"})
    for h in logging.getLogger().handlers:
        h.flush()
    record = json.loads(log_file.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert record["msg"] == "hello"
    assert record["price"] == "1.05"
    assert record["symbol"] == "INFY"
    assert "+05:30" in record["ts"]
    for h in list(logging.getLogger().handlers):
        logging.getLogger().removeHandler(h)
        h.close()
