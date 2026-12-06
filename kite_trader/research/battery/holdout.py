"""Holdout enforcement: research code cannot read holdout dates by accident.

* Daily data: holdout = ``periods.daily.holdout_start`` .. latest.
* Intraday data: holdout = the last ``periods.intraday.holdout_months`` months of the
  minute data (measured back from its latest date).

Every data request goes through ``HoldoutGuard.check``, which raises ``HoldoutLockedError``
if the requested range touches the holdout. ``unlock`` is allowed only for a script listed
in ``holdout.unlock_scripts`` (the final holdout evaluation) and appends an audit line with
the timestamp, git commit, script and reason to ``holdout.audit_log``.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from datetime import date, datetime
from enum import StrEnum
from pathlib import Path

from kite_trader.config import PROJECT_ROOT, resolve_path
from kite_trader.research.battery.config import BatterySettings
from kite_trader.utils.clock import now_ist


class HoldoutLockedError(PermissionError):
    """A request touched holdout data while the holdout is locked."""


class DataKind(StrEnum):
    DAILY = "daily"
    INTRADAY = "intraday"


def months_before(d: date, months: int) -> date:
    """``d`` moved back by whole calendar months (day clipped to the month's length)."""
    y, m = divmod(d.year * 12 + (d.month - 1) - months, 12)
    m += 1
    for day in (d.day, 30, 29, 28):
        try:
            return date(y, m, day)
        except ValueError:
            continue
    raise AssertionError("unreachable")


def git_commit(root: Path = PROJECT_ROOT) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],  # noqa: S607 - git from PATH
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],  # noqa: S607
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


class HoldoutGuard:
    def __init__(
        self,
        cfg: BatterySettings,
        *,
        intraday_latest: date | None = None,
        clock: Callable[[], datetime] = now_ist,
    ) -> None:
        self.cfg = cfg
        self._clock = clock
        self.unlocked = False
        self.intraday_holdout_start: date | None = (
            months_before(intraday_latest, cfg.periods.intraday.holdout_months)
            if intraday_latest
            else None
        )

    def holdout_start(self, kind: DataKind) -> date:
        if kind is DataKind.DAILY:
            return self.cfg.periods.daily.holdout_start
        if self.intraday_holdout_start is None:
            raise HoldoutLockedError(
                "intraday holdout start unknown: build the guard with intraday_latest"
            )
        return self.intraday_holdout_start

    def in_sample_end(self, kind: DataKind) -> date:
        """Last date research code may read while locked."""
        from datetime import timedelta  # noqa: PLC0415

        return self.holdout_start(kind) - timedelta(days=1)

    def check(self, kind: DataKind, start: date, end: date) -> None:
        """Raise unless ``start..end`` is entirely before the holdout (or unlocked)."""
        if start > end:
            raise ValueError(f"start {start} after end {end}")
        if self.unlocked:
            return
        h = self.holdout_start(kind)
        if end >= h:
            raise HoldoutLockedError(
                f"{kind.value} data {start}..{end} reaches the holdout (from {h}); "
                "the holdout is locked (only the final evaluation script may unlock it)"
            )

    def unlock(self, script: str | Path, reason: str = "") -> None:
        """Unlock for ``script`` (must be in holdout.unlock_scripts) and audit-log it."""
        rel = _relative(Path(script))
        allowed = {_relative(Path(s)) for s in self.cfg.holdout.unlock_scripts}
        if rel not in allowed:
            raise HoldoutLockedError(
                f"{rel} may not unlock the holdout; allowed: {sorted(allowed) or 'none yet'}"
            )
        entry = {
            "ts": self._clock().isoformat(timespec="seconds"),
            "event": "holdout_unlocked",
            "git_commit": git_commit(),
            "script": rel,
            "reason": reason,
        }
        log = resolve_path(self.cfg.holdout.audit_log)
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        self.unlocked = True


def _relative(p: Path) -> str:
    q = p if p.is_absolute() else PROJECT_ROOT / p
    try:
        return q.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return q.resolve().as_posix()
