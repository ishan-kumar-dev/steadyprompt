"""What the collected answers and live runs say. No model calls are made here."""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import numpy.typing as npt
from scipy.stats import binomtest

from steadyprompt.models import Run, Verdict
from steadyprompt.stats.correction import bonferroni
from steadyprompt.stats.policy import plan_comparison
from steadyprompt.stats.sequential import Design, Outcome, group_sequential

Bools = npt.NDArray[np.bool_]
Pool = dict[str, dict[str, Bools]]  # version -> test -> answers in the order they were made

MARGIN, ALPHA, BETA = 0.30, 0.05, 0.10
FIXED_RUNS = 66  # per version for 20 tests: docs/simulation-results.md
REPLAYS = 2_000
SEED = 20261224

# PromptVerdict's published defaults and rules, at commit ee04e86 (MIT licence):
# https://github.com/Sanjana177/promptverdict/blob/ee04e86/src/promptverdict/runner.py
PV_REPEATS, PV_CONFIRM, PV_SUSPECTS, PV_SUSPICIOUS_DROP, PV_RESAMPLES = 3, 6, 10, 0.5, 10_000


@dataclass(frozen=True)
class Replayed:
    flagged: float  # share of suites reported as regressed
    detected: dict[str, float]  # share of suites naming each test
    calls: float  # average for the whole suite


def drops(pool: Pool, before: str, after: str) -> dict[str, float]:
    return {t: float(pool[before][t].mean() - pool[after][t].mean()) for t in pool[before]}


def _draw(pool: Pool, before: str, after: str, size: int) -> tuple[Bools, Bools]:
    """Random answers for each version, shaped (replay, test, run).

    Drawn with replacement: using each answer once would hide some of the natural variation.
    """
    rng = np.random.default_rng(SEED)

    def draw(version: str) -> Bools:
        picks = [rng.choice(pool[version][test], size=(REPLAYS, size)) for test in pool[before]]
        return np.stack(picks, axis=1)

    return draw(before), draw(after)


def _play(design: Design, old: Bools, new: Bools) -> tuple[Bools, float]:
    old_passes, new_passes = old.cumsum(axis=2), new.cumsum(axis=2)
    outcome = np.zeros(old.shape[:2], dtype=np.int8)
    runs = np.zeros(old.shape[:2], dtype=np.int64)
    for look, table in zip(design.looks, design.tables, strict=True):
        active = outcome == Outcome.CONTINUE
        found = table[old_passes[:, :, look - 1], new_passes[:, :, look - 1]]
        outcome[active] = found[active]
        runs[active] = look
    return outcome == Outcome.REGRESSED, float(2 * runs.sum(axis=1).mean())


@lru_cache
def fisher_drop(old_passes: int, new_passes: int, runs: int) -> float:
    """One-sided Fisher exact test with equal runs."""
    total = old_passes + new_passes
    ways = sum(
        math.comb(runs, k) * math.comb(runs, total - k)
        for k in range(max(0, total - runs), new_passes + 1)
    )
    return ways / math.comb(2 * runs, total)


def _promptverdict(old: Bools, new: Bools, names: list[str]) -> tuple[Bools, Bools, float]:
    """Suites flagged, tests confirmed as broken, and average calls."""
    suites, tests, _ = old.shape
    picks = np.random.default_rng(0).integers(0, tests, size=(PV_RESAMPLES, tests))
    first, last = slice(0, PV_REPEATS), slice(PV_REPEATS, PV_REPEATS + PV_CONFIRM)
    change = new[:, :, first].mean(axis=2) - old[:, :, first].mean(axis=2)
    old_fresh, new_fresh = old[:, :, last].sum(axis=2), new[:, :, last].sum(axis=2)
    broken = np.zeros((suites, tests), dtype=np.bool_)
    overall = np.zeros(suites, dtype=np.bool_)
    retested = 0
    for i in range(suites):
        overall[i] = np.quantile(change[i][picks].mean(axis=1), 1 - ALPHA / 2) < 0
        suspects = sorted(
            (t for t in range(tests) if change[i, t] <= -PV_SUSPICIOUS_DROP),
            key=lambda t: (change[i, t], names[t]),
        )[:PV_SUSPECTS]
        retested += len(suspects)
        for t in suspects:
            p = fisher_drop(int(old_fresh[i, t]), int(new_fresh[i, t]), PV_CONFIRM)
            broken[i, t] = p <= ALPHA / 2 / len(suspects)
    calls = 2 * PV_REPEATS * tests + 2 * PV_CONFIRM * retested / suites
    return overall | broken.any(axis=1), broken, calls


def replay(pool: Pool, before: str, after: str) -> dict[str, Replayed]:
    """Every method on the same collected answers."""
    names = list(pool[before])
    adaptive = plan_comparison(len(names), MARGIN, ALPHA, BETA).design
    fixed = group_sequential(FIXED_RUNS, 1, bonferroni(ALPHA, len(names)), BETA, MARGIN)
    old, new = _draw(pool, before, after, max(FIXED_RUNS, adaptive.looks[-1]))
    results = {}
    for name, design in (("steadyprompt", adaptive), ("Fixed-run", fixed)):
        found, calls = _play(design, old, new)
        shares = dict(zip(names, found.mean(axis=0).tolist(), strict=True))
        results[name] = Replayed(float(found.any(axis=1).mean()), shares, calls)
    flagged, found, calls = _promptverdict(old, new, names)
    shares = dict(zip(names, found.mean(axis=0).tolist(), strict=True))
    results["PromptVerdict's rules"] = Replayed(float(flagged.mean()), shares, calls)
    return results


def independence(pool: Pool) -> tuple[float, float]:
    """p-values for "answers do not depend on the one before" and "rates did not drift".

    The statistics assume both. Each answer sequence is shuffled to see what chance gives.
    """
    rng = np.random.default_rng(SEED)
    sequences = [a.astype(float) for tests in pool.values() for a in tests.values()]
    sequences = [a - a.mean() for a in sequences if 0 < a.mean() < 1]
    if not sequences:
        return 1.0, 1.0

    def measure(series: Iterable[npt.NDArray[np.float64]]) -> npt.NDArray[np.float64]:
        neighbours = halves = 0.0
        for a in series:
            spread = float((a**2).sum())
            neighbours += float((a[1:] * a[:-1]).sum()) / spread
            middle = len(a) // 2
            halves += float(a[:middle].mean() - a[middle:].mean()) ** 2 / spread * len(a) ** 2
        return np.array([abs(neighbours), halves])

    observed = measure(sequences)
    shuffles = 1_000
    beaten = sum(
        measure(rng.permutation(a) for a in sequences) >= observed for _ in range(shuffles)
    )
    first, second = ((np.asarray(beaten) + 1) / (shuffles + 1)).tolist()
    return first, second


@dataclass(frozen=True)
class Finding:
    """A measured target. "Not settled" means the data fits both sides of the target."""

    estimate: float
    low: float
    high: float
    target: float
    at_least: bool

    @property
    def verdict(self) -> str:
        above, below = self.low >= self.target, self.high <= self.target
        if not above and not below:
            return "Not settled"
        return "Met" if above == self.at_least else "Missed"


def share(hits: int, total: int, target: float, *, at_least: bool) -> Finding | None:
    if not total:
        return None
    interval = binomtest(hits, total).proportion_ci(0.95)
    return Finding(hits / total, interval.low, interval.high, target, at_least)


def false_alarms(runs: list[Run]) -> Finding | None:
    flagged = sum(any(r.verdict is Verdict.REGRESSED for r in run.results) for run in runs)
    return share(flagged, len(runs), ALPHA, at_least=False)


def detection(runs: list[Run], large: set[str]) -> Finding | None:
    """Of the tests that truly fell by the margin or more, the share reported as worse."""
    found = [
        r.verdict is Verdict.REGRESSED for run in runs for r in run.results if r.test_id in large
    ]
    return share(sum(found), len(found), 1 - BETA, at_least=True)


def saving(runs: list[Run]) -> Finding | None:
    if len(runs) < 2:
        return None
    fixed = 2 * FIXED_RUNS * len(runs[0].results)
    saved = 1 - np.array([run.calls for run in runs]) / fixed
    error = 1.96 * float(saved.std(ddof=1)) / math.sqrt(len(runs))
    mean = float(saved.mean())
    return Finding(mean, mean - error, mean + error, 0.40, at_least=True)
