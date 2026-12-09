"""End-of-day report: every trade, gross P&L, each charge, net P&L vs the daily target."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from kite_trader.config import Settings, resolve_path
from kite_trader.intraday.execution.position_tracker import PositionTracker
from kite_trader.intraday.execution.trade import Trade

_CHARGE_NAMES = ["brokerage", "stt", "txn", "sebi", "gst", "stamp"]


def _s(v: Decimal | None) -> str | None:
    return None if v is None else str(v.quantize(Decimal("0.01")))


def build_eod_report(
    settings: Settings,
    trades: Iterable[Trade],
    ltps: Mapping[str, Decimal],
    day: date,
    *,
    halt_reason: str = "",
) -> dict[str, Any]:
    all_trades = list(trades)
    tracker = PositionTracker(settings)
    pnl = tracker.snapshot(all_trades, ltps)
    rows = []
    for t in all_trades:
        if t.entry_filled == 0:
            continue
        tp = tracker.trade_pnl(t, ltps.get(t.symbol))
        rows.append(
            {
                "trade_id": t.trade_id,
                "strategy": t.strategy,
                "symbol": t.symbol,
                "side": t.side.value,
                "qty": t.entry_filled,
                "avg_entry": _s(t.avg_entry),
                "avg_exit": _s(t.avg_exit),
                "state": t.state.value,
                "exit_reason": t.exit_reason,
                "gross": _s(tp.gross),
                "charges": _s(tp.charges.total + tp.est_exit_charges),
                "net": _s(tp.net),
                "open_qty": t.open_qty,
            }
        )
    total = pnl.total
    target = settings.daily_net_target
    return {
        "date": day.isoformat(),
        "mode": settings.mode.value,
        "halt_reason": halt_reason,
        "trades": rows,
        "orders_not_filled": sum(1 for t in all_trades if t.entry_filled == 0),
        "gross_pnl": _s(total.gross),
        "charges": {n: _s(getattr(total.charges, n)) for n in _CHARGE_NAMES},
        "charges_total": _s(total.charges.total),
        "est_exit_charges_open": _s(total.est_exit_charges),
        "net_pnl": _s(total.net),
        "daily_net_target": _s(target),
        "target_met": total.net >= target,
        "open_positions": total.open_positions,
        "by_strategy": {
            name: {"trades": p.trades, "gross": _s(p.gross), "net": _s(p.net)}
            for name, p in pnl.by_strategy.items()
        },
    }


def format_eod(r: dict[str, Any]) -> str:
    lines = [f"\n===== End of day {r['date']} ({r['mode']}) ====="]
    if r["halt_reason"]:
        lines.append(f"Kill switch / stop: {r['halt_reason']}")
    if r["trades"]:
        lines.append(
            f"{'SYMBOL':<12}{'STRAT':<15}{'SIDE':<5}{'QTY':>5}{'ENTRY':>10}{'EXIT':>10}"
            f"{'GROSS':>9}{'CHG':>7}{'NET':>9}  REASON"
        )
        for t in r["trades"]:
            lines.append(
                f"{t['symbol']:<12}{t['strategy']:<15}{t['side']:<5}{t['qty']:>5}"
                f"{t['avg_entry'] or '-':>10}{t['avg_exit'] or '-':>10}{t['gross']:>9}"
                f"{t['charges']:>7}{t['net']:>9}  {t['exit_reason'] or t['state']}"
            )
    else:
        lines.append("No trades filled.")
    c = r["charges"]
    lines += [
        f"Unfilled/cancelled entries: {r['orders_not_filled']}",
        f"Gross P&L:   Rs {r['gross_pnl']}",
        "Charges:     "
        + ", ".join(f"{k} {v}" for k, v in c.items())
        + f"  = Rs {r['charges_total']}",
        f"Net P&L:     Rs {r['net_pnl']}  vs target Rs {r['daily_net_target']} -> "
        + ("MET" if r["target_met"] else "not met"),
    ]
    if r["open_positions"]:
        lines.append(f"WARNING: {r['open_positions']} position(s) still open - check Kite!")
    return "\n".join(lines)


def save_eod(settings: Settings, report: dict[str, Any]) -> Path:
    out = resolve_path(settings.execution.report_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{report['date']}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path
