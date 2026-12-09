"""Weekly review of journalled trades (default: PAPER, last 7 days).

.venv\\Scripts\\python scripts\\weekly_review.py
.venv\\Scripts\\python scripts\\weekly_review.py --weeks 2 --mode LIVE
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kite_trader.config import ConfigError, load_settings, resolve_path  # noqa: E402
from kite_trader.intraday.execution.journal import TradeJournal  # noqa: E402
from kite_trader.intraday.review import build_review, format_review, session_days  # noqa: E402
from kite_trader.utils.clock import now_ist  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Weekly review of journalled trades")
    p.add_argument("--weeks", type=int, default=1)
    p.add_argument("--until", help="last day YYYY-MM-DD (default today)")
    p.add_argument("--mode", choices=["PAPER", "LIVE"], default="PAPER")
    p.add_argument("--target", type=Decimal, help="Rs/day hit-rate threshold")
    p.add_argument("--last-n", type=int, default=15, help="trades for the disable check")
    p.add_argument("--settings", type=Path)
    args = p.parse_args(argv)
    try:
        settings = load_settings(args.settings, env_path=None)
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1
    end = date.fromisoformat(args.until) if args.until else now_ist().date()
    start = end - timedelta(days=7 * args.weeks - 1)
    db = resolve_path(settings.execution.journal_db)
    if not db.exists():
        print(f"No journal yet at {db} - run some paper sessions first.")
        return 0
    journal = TradeJournal(db)
    try:
        period = journal.load_range(start, end)
        history = journal.load_range(date(2000, 1, 1), end)
    finally:
        journal.close()
    sessions = session_days(resolve_path(settings.execution.report_dir), args.mode, start, end)
    review = build_review(
        period,
        history,
        sessions,
        start=start,
        end=end,
        mode=args.mode,
        day_target=args.target if args.target is not None else settings.report_day_target,
        last_n=args.last_n,
    )
    print(format_review(review))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
