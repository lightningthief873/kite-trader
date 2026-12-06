"""Statistics for the signal battery: clustered standard errors, multiple-testing
corrections and the matched random-entry baseline.

* ``clustered_se``: standard error of a mean with events clustered by day (events on the
  same day share the market move and are not independent). CR1 small-sample factor
  G / (G - 1).
* ``benjamini_hochberg`` / ``bonferroni``: adjusted p-values across ALL tests at once.
* ``random_baseline``: for each event, a random event drawn (with replacement) from the
  pool of eligible (stock, bar) pairs in the SAME group (same date; for intraday also the
  same time-of-day bucket) and taking the event's direction. Each draw has the rule's
  exact per-group counts and long/short mix. ``draws`` such draws give the distribution
  of the mean a rule with no stock-selection skill would get on those dates.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArr = npt.NDArray[np.float64]
IntArr = npt.NDArray[np.int64]


def clustered_se(values: FloatArr, clusters: npt.ArrayLike) -> float:
    """Cluster-robust standard error of ``mean(values)`` (CR1)."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n < 2:
        return math.nan
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    g = int(inv.max()) + 1
    if g < 2:
        return math.nan
    resid = x - x.mean()
    sums = np.bincount(inv, weights=resid, minlength=g)
    return float(math.sqrt(g / (g - 1) * float(np.sum(sums**2))) / n)


def normal_sf(z: float) -> float:
    """P(Z > z) for a standard normal."""
    return 0.5 * math.erfc(z / math.sqrt(2))


def benjamini_hochberg(p: Sequence[float] | FloatArr) -> FloatArr:
    """BH-adjusted p-values (step-up, monotone, capped at 1). NaN stays NaN and is not
    counted in the number of tests."""
    arr = np.asarray(p, dtype=float)
    out = np.full(len(arr), np.nan)
    ok = np.flatnonzero(np.isfinite(arr))
    m = len(ok)
    if not m:
        return out
    order = ok[np.argsort(arr[ok], kind="stable")]
    ranked = arr[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out[order] = np.minimum(adj, 1.0)
    return out


def bonferroni(p: Sequence[float] | FloatArr) -> FloatArr:
    arr = np.asarray(p, dtype=float)
    m = int(np.isfinite(arr).sum())
    return np.asarray(np.minimum(arr * m, 1.0), dtype=np.float64)


@dataclass(frozen=True)
class Pool:
    """Random-entry candidates for one timeframe x horizon, sorted by group.

    ``net_long`` / ``net_short``: net return (%, after the per-candidate cost hurdle) of a
    long / short entry. ``starts[g]``, ``counts[g]``: slice of group ``g`` (dense ids)."""

    group_keys: IntArr  # sorted unique group keys
    starts: IntArr
    counts: IntArr
    net_long: npt.NDArray[np.float32]
    net_short: npt.NDArray[np.float32]

    @classmethod
    def build(cls, groups: IntArr, net_long: FloatArr, net_short: FloatArr) -> Pool:
        order = np.argsort(groups, kind="stable")
        g = np.asarray(groups)[order]
        keys, starts, counts = np.unique(g, return_index=True, return_counts=True)
        return cls(
            keys.astype(np.int64),
            starts.astype(np.int64),
            counts.astype(np.int64),
            np.asarray(net_long, dtype=np.float32)[order],
            np.asarray(net_short, dtype=np.float32)[order],
        )

    def locate(self, groups: IntArr) -> IntArr:
        """Dense index of each group key; -1 if the pool has no candidate there."""
        pos = np.searchsorted(self.group_keys, groups)
        pos = np.clip(pos, 0, max(len(self.group_keys) - 1, 0))
        found = (len(self.group_keys) > 0) & (self.group_keys[pos] == groups)
        return np.where(found, pos, -1)


@dataclass(frozen=True)
class BaselineResult:
    means: FloatArr  # one mean net return per draw
    rule_mean: float
    used: int  # events matched to a non-empty pool group

    @property
    def null_mean(self) -> float:
        return float(np.mean(self.means)) if len(self.means) else math.nan

    @property
    def null_sd(self) -> float:
        return float(np.std(self.means, ddof=1)) if len(self.means) > 1 else math.nan

    @property
    def excess(self) -> float:
        """Rule mean minus the mean of the random means."""
        return self.rule_mean - self.null_mean

    @property
    def percentile(self) -> float:
        """% of random means strictly below the rule mean (ties count half)."""
        if not len(self.means):
            return math.nan
        below = np.sum(self.means < self.rule_mean) + 0.5 * np.sum(self.means == self.rule_mean)
        return float(100 * below / len(self.means))

    @property
    def p_empirical(self) -> float:
        """One-sided (1 + #random >= rule) / (1 + draws); floor 1 / (draws + 1)."""
        if not len(self.means):
            return math.nan
        return float((1 + np.sum(self.means >= self.rule_mean)) / (1 + len(self.means)))

    @property
    def p_normal(self) -> float:
        """One-sided p from a normal fitted to the random means (z = excess / null sd).
        Used for the multiple-testing corrections: the empirical p cannot go below
        1 / (draws + 1), which no Bonferroni threshold over hundreds of tests reaches."""
        sd = self.null_sd
        if not math.isfinite(sd) or sd <= 0:
            return math.nan
        return normal_sf(self.excess / sd)


def random_baseline(
    pool: Pool,
    groups: IntArr,
    directions: npt.ArrayLike,
    rule_net: FloatArr,
    *,
    draws: int,
    rng: np.random.Generator,
    chunk_events: int = 2_000_000,
) -> BaselineResult:
    """Matched random draws for one rule x timeframe x horizon (see the module doc).
    Events whose group has no candidate are dropped from both sides."""
    loc = pool.locate(np.asarray(groups, dtype=np.int64))
    keep = loc >= 0
    loc = loc[keep]
    d = np.asarray(directions)[keep]
    rule_mean = float(np.mean(np.asarray(rule_net)[keep])) if keep.any() else math.nan
    n = len(loc)
    if n == 0:
        return BaselineResult(np.array([]), rule_mean, 0)
    starts, counts = pool.starts[loc], pool.counts[loc]
    is_long = d > 0
    per = max(1, chunk_events // n)
    means: list[float] = []
    done = 0
    while done < draws:
        k = min(per, draws - done)
        u = rng.random((k, n))
        idx = starts + (u * counts).astype(np.int64)
        idx = np.minimum(idx, starts + counts - 1)
        vals = np.where(is_long, pool.net_long[idx], pool.net_short[idx])
        means.extend(vals.mean(axis=1, dtype=np.float64).tolist())
        done += k
    return BaselineResult(np.array(means), rule_mean, n)
