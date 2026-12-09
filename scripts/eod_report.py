"""Print (and if missing, rebuild) the end-of-day report.

run_trader.py saves journal/reports/YYYY-MM-DD.json itself. This script prints it; if it
is missing (e.g. the trader crashed) or --rebuild is given, it rebuilds the report from
the trade journal (journal/trades.db).

    .venv\\Scripts\\python scripts\\eod_report.py                  # today
    .venv\\Scripts\\python scripts\\eod_report.py --date 2026-12-07 --rebuild
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kite_trader.config import ConfigError, load_settings, resolve_path  # noqa: E402
from kite_trader.intraday.execution.eod_report import build_eod_report, format_eod, save_eod  # noqa: E402
from kite_trader.intraday.execution.journal import TradeJournal  # noqa: E402
from kite_trader.utils.clock import now_ist  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="End-of-day report")
    p.add_argument("--date", help="YYYY-MM-DD (default today)")
    p.add_argument("--rebuild", action="store_true", help="rebuild from the trade journal")
    p.add_argument("--settings", type=Path)
    args = p.parse_args(argv)
    try:
        settings = load_settings(args.settings, env_path=None)
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1
    day = date.fromisoformat(args.date) if args.date else now_ist().date()
    path = resolve_path(settings.execution.report_dir) / f"{day.isoformat()}.json"
    if path.exists() and not args.rebuild:
        print(format_eod(json.loads(path.read_text(encoding="utf-8"))))
        return 0
    db = resolve_path(settings.execution.journal_db)
    if not db.exists():
        print(f"No journal at {db}; nothing to report for {day}.")
        return 0
    journal = TradeJournal(db)
    try:
        trades = [t for t in journal.load_day(day) if t.mode == settings.mode.value]
    finally:
        journal.close()
    report = build_eod_report(settings, trades, {}, day, halt_reason="(rebuilt from journal)")
    saved = save_eod(settings, report)
    print(format_eod(report))
    print(f"\nSaved {saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
