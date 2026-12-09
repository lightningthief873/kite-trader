"""Scan output: console table and the daily JSON shortlist (journal/scans/)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from kite_trader.config import Settings, resolve_path
from kite_trader.data.universe import Universe
from kite_trader.intraday.scanners.base import Scanner, ScanResult
from kite_trader.utils.clock import now_ist


def scan_path(settings: Settings, day: datetime) -> Path:
    return resolve_path(settings.scan.output_dir) / f"{day:%Y-%m-%d}.json"


def format_table(name: str, results: list[ScanResult], rejected: int) -> str:
    lines = [f"\n== {name}: {len(results)} selected ({rejected} rejected) =="]
    if not results:
        return lines[0] + "\n  (nothing passed the filters)"
    lines.append(
        f"  {'#':<2} {'SYMBOL':<12} {'SIDE':<6} {'SCORE':>7} {'ENTRY':>9} {'STOP':>9} "
        f"{'TARGET':>9} {'QTY':>4} {'MOVE':>8} {'COST':>6}  NOTES"
    )
    for i, r in enumerate(results, 1):
        side = r.side.value if r.side else "EITHER"
        notes = ", ".join(
            f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}"
            for k, v in r.meta.items()
            if k in ("classification", "relative_volume", "range_pct", "distance_atr", "gap_pct")
        )
        lines.append(
            f"  {i:<2} {r.symbol:<12} {side:<6} {r.score:>7.2f} {r.entry!s:>9} {r.stop!s:>9} "
            f"{r.target!s:>9} {r.quantity:>4} {r.expected_move_rupees!s:>8} "
            f"{r.round_trip_cost!s:>6}  {notes}"
        )
    return "\n".join(lines)


def save_scan(
    settings: Settings,
    as_of: datetime,
    universe: Universe,
    scanners: list[Scanner],
    results: dict[str, list[ScanResult]],
) -> Path:
    path = scan_path(settings, as_of)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "date": as_of.date().isoformat(),
        "scanned_at": as_of.isoformat(),
        "generated_at": now_ist().isoformat(),
        "universe": [m.symbol for m in universe.members],
        "universe_rejected": universe.rejected,
        "results": {name: [r.to_json() for r in rs] for name, rs in results.items()},
        "rejections": {s.name: s.rejections for s in scanners},
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_scan(path: Path) -> dict[str, list[ScanResult]]:
    """Results saved by ``save_scan`` (used to resume after a restart)."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        name: [ScanResult.from_json(r) for r in rows] for name, rows in payload["results"].items()
    }
