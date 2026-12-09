"""Print the committed battery results (docs/battery_results/) as Markdown tables.

Read-only: it reads the CSV/JSON files written by the final runs. It never touches
market data and never runs the holdout evaluation (the holdout is spent).

    python scripts/show_results.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kite_trader.research.battery.holdout_eval import md_table  # noqa: E402

RESULTS = ROOT / "docs" / "battery_results"


def _rows(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _pct(x: str) -> str:
    return "" if x in ("", "NaN", "nan") else f"{float(x):+.1f}"


def main() -> int:
    unlock = json.loads((RESULTS / "unlock.json").read_text(encoding="utf-8"))
    print(
        f"# Battery results\n\nHoldout unlocked once: {unlock['ts']} "
        f"(commit {unlock['git_commit'][:7]}, {unlock['script']})\n"
    )

    l1 = _rows("layer1_table.csv")
    passed = [r for r in l1 if r["passes"] == "true"]
    print(
        f"## Layer 1 (signals)\n\n{len(passed)} of {len(l1)} rule x timeframe rows pass "
        "the signal gate.\n"
    )

    master = _rows("master_table.csv")
    print("## Layer 2 (strategies, in-sample 2011-2024)\n")
    print(
        md_table(
            [
                "family",
                "timeframe",
                "universe",
                "capital",
                "best",
                "best IS excess %/yr",
                "pass a-d",
            ],
            [
                [
                    r["family"],
                    r["timeframe"],
                    r["universe"],
                    f"{float(r['capital']):,.0f}",
                    r["best_strategy"],
                    _pct(r["best_is_excess"]),
                    r["pass_a_d"],
                ]
                for r in master
            ],
        )
    )

    ho = [r for r in _rows("holdout.csv") if r["label"] == "survivor"]
    print("\n## Holdout (2025-01-01 .. latest), survivors\n")
    print(
        md_table(
            [
                "universe set",
                "strategy",
                "universe",
                "capital",
                "IS excess",
                "HO excess",
                "gate (e)",
            ],
            [
                [
                    r["universe_set"],
                    r["strategy"],
                    r["universe"],
                    f"{float(r['capital']):,.0f}",
                    _pct(r["is_excess"]),
                    _pct(r["ho_excess"]),
                    r["gate_e"],
                ]
                for r in ho
            ],
        )
    )
    bench = _rows("holdout_benchmarks.csv")
    print("\n## Holdout benchmarks (price-only)\n")
    print(
        md_table(
            ["period", "index", "CAGR %", "Sharpe"],
            [
                [r["period"], r["index"], _pct(r["cagr"]), f"{float(r['sharpe']):.2f}"]
                for r in bench
            ],
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
