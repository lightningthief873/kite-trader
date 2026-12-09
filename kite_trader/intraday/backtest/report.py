"""Backtest metrics per strategy and combined, CSV export and equity-curve PNG.

All P&L figures are NET of every charge unless labelled gross. Day-based figures include
days with no trades (net 0): a strategy that rarely trades does not look better for it.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from kite_trader.intraday.backtest.engine import BacktestResult, TradeRecord

ZERO = Decimal(0)
COMBINED = "combined"


@dataclass(frozen=True, slots=True)
class Metrics:
    name: str
    trades: int
    wins: int
    win_rate_pct: float
    avg_win: Decimal
    avg_loss: Decimal
    profit_factor: float | None  # gross wins / gross losses, on NET P&L; None = no losses
    expectancy: Decimal  # mean net P&L per trade
    total_gross: Decimal
    total_charges: Decimal
    total_net: Decimal
    max_drawdown: Decimal  # on the cumulative daily net curve (positive number)
    days: int
    days_hit_target: int
    pct_days_hit_target: float
    worst_day: Decimal
    worst_day_date: date | None
    charges_pct_of_gross_profit: float | None  # charges / gross P&L of winning trades

    def row(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for k, v in asdict(self).items():
            if isinstance(v, float):
                out[k] = f"{v:.2f}"
            elif v is None:
                out[k] = ""
            else:
                out[k] = str(v)
        return out


def daily_net(result: BacktestResult, strategy: str | None = None) -> list[tuple[date, Decimal]]:
    out = []
    for d in result.days:
        net = sum((t.net for t in d.trades if strategy in (None, t.strategy)), ZERO)
        out.append((d.day, net))
    return out


def max_drawdown(values: Sequence[Decimal]) -> Decimal:
    peak = equity = dd = ZERO
    for v in values:
        equity += v
        peak = max(peak, equity)
        dd = max(dd, peak - equity)
    return dd


def compute_metrics(result: BacktestResult, strategy: str | None, day_target: Decimal) -> Metrics:
    trades: list[TradeRecord] = [t for t in result.trades if strategy in (None, t.strategy)]
    wins = [t.net for t in trades if t.net > 0]
    losses = [t.net for t in trades if t.net <= 0]
    gross_win = sum(wins, ZERO)
    gross_loss = -sum(losses, ZERO)
    days = daily_net(result, strategy)
    nets = [n for _, n in days]
    worst = min(days, key=lambda x: x[1]) if days else None
    gross_profit = sum((t.gross for t in trades if t.gross > 0), ZERO)
    charges = sum((t.charges for t in trades), ZERO)
    hit = sum(1 for n in nets if n >= day_target)
    return Metrics(
        name=strategy or COMBINED,
        trades=len(trades),
        wins=len(wins),
        win_rate_pct=100.0 * len(wins) / len(trades) if trades else 0.0,
        avg_win=(gross_win / len(wins)).quantize(Decimal("0.01")) if wins else ZERO,
        avg_loss=(sum(losses, ZERO) / len(losses)).quantize(Decimal("0.01")) if losses else ZERO,
        profit_factor=float(gross_win / gross_loss) if gross_loss > 0 else None,
        expectancy=(sum((t.net for t in trades), ZERO) / len(trades)).quantize(Decimal("0.01"))
        if trades
        else ZERO,
        total_gross=sum((t.gross for t in trades), ZERO),
        total_charges=charges,
        total_net=sum((t.net for t in trades), ZERO),
        max_drawdown=max_drawdown(nets),
        days=len(days),
        days_hit_target=hit,
        pct_days_hit_target=100.0 * hit / len(days) if days else 0.0,
        worst_day=worst[1] if worst else ZERO,
        worst_day_date=worst[0] if worst else None,
        charges_pct_of_gross_profit=float(charges / gross_profit * 100)
        if gross_profit > 0
        else None,
    )


def summarize(result: BacktestResult, day_target: Decimal) -> list[Metrics]:
    names = sorted({t.strategy for t in result.trades} | set(result.strategies))
    return [compute_metrics(result, n, day_target) for n in names] + [
        compute_metrics(result, None, day_target)
    ]


def format_summary(metrics: Sequence[Metrics], day_target: Decimal) -> str:
    def pf(m: Metrics) -> str:
        return "-" if m.profit_factor is None else f"{m.profit_factor:.2f}"

    def cg(m: Metrics) -> str:
        return (
            "-"
            if m.charges_pct_of_gross_profit is None
            else f"{m.charges_pct_of_gross_profit:.0f}%"
        )

    head = (
        f"{'':<15}{'TRADES':>7}{'WIN%':>6}{'AVG WIN':>9}{'AVG LOSS':>9}{'PF':>6}"
        f"{'EXP/TR':>8}{'NET':>10}{'MAX DD':>9}{f'D>={day_target}':>8}{'WORST D':>9}"
        f"{'CHG/GP':>7}"
    )
    lines = [head]
    for m in metrics:
        lines.append(
            f"{m.name:<15}{m.trades:>7}{m.win_rate_pct:>6.1f}{m.avg_win!s:>9}{m.avg_loss!s:>9}"
            f"{pf(m):>6}{m.expectancy!s:>8}{m.total_net!s:>10}{m.max_drawdown!s:>9}"
            f"{m.pct_days_hit_target:>7.1f}%{m.worst_day!s:>9}{cg(m):>7}"
        )
    lines.append(
        "All P&L net of charges and slippage. PF = profit factor, EXP/TR = net "
        "expectancy per trade, CHG/GP = charges as % of gross profit."
    )
    return "\n".join(lines)


def write_csvs(result: BacktestResult, metrics: Sequence[Metrics], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    trades_path = out_dir / "trades.csv"
    with trades_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "day",
                "strategy",
                "symbol",
                "side",
                "qty",
                "entry",
                "exit",
                "gross",
                "charges",
                "net",
                "exit_reason",
                "opened_at",
                "closed_at",
            ]
        )
        for t in result.trades:
            w.writerow(
                [
                    t.day,
                    t.strategy,
                    t.symbol,
                    t.side,
                    t.qty,
                    t.entry,
                    t.exit or "",
                    t.gross,
                    t.charges,
                    t.net,
                    t.exit_reason,
                    t.opened_at.isoformat() if t.opened_at else "",
                    t.closed_at.isoformat() if t.closed_at else "",
                ]
            )
    daily_path = out_dir / "daily.csv"
    names = sorted({t.strategy for t in result.trades} | set(result.strategies))
    per = {n: dict(daily_net(result, n)) for n in names}
    with daily_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["day", *names, COMBINED, "universe", "halt_reason", "note"])
        for d in result.days:
            w.writerow(
                [
                    d.day,
                    *(per[n][d.day] for n in names),
                    sum((t.net for t in d.trades), ZERO),
                    d.universe_size,
                    d.halt_reason,
                    d.note,
                ]
            )
    summary_path = out_dir / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as fh:
        rows = [m.row() for m in metrics]
        w2 = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["name"])
        w2.writeheader()
        w2.writerows(rows)
    return [trades_path, daily_path, summary_path]


def plot_equity(
    result: BacktestResult, out_dir: Path, title: str = "Backtest equity (net)"
) -> Path:
    import matplotlib  # noqa: PLC0415 - heavy; only needed for the chart

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "equity_curve.png"
    fig, ax = plt.subplots(figsize=(10, 5))
    names = sorted({t.strategy for t in result.trades} | set(result.strategies))
    for name in [*names, None]:
        series = daily_net(result, name)
        xs: Any = [d for d, _ in series]  # matplotlib plots dates natively
        ys: list[float] = []
        total = 0.0
        for _, v in series:
            total += float(v)
            ys.append(total)
        ax.plot(xs, ys, label=name or COMBINED, linewidth=2.5 if name is None else 1.2)
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.set_title(title)
    ax.set_ylabel("Cumulative net P&L (Rs)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
