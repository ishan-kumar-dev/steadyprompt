"""Turns counts into verdicts, and decides when a test needs more runs."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from steadyprompt.models import Counts, Interval, Verdict
from steadyprompt.stats.correction import bonferroni
from steadyprompt.stats.sequential import (
    Design,
    Outcome,
    change_intervals,
    group_sequential,
    operating_characteristics,
)

LOOKS = 6
DETECTION_TARGET = 0.90
REFERENCE_PASS_RATE = 0.90
INTERVAL_CONFIDENCE = 0.95
# Share of `beta` spent on early "no regression" stops; the rest allows for running out of runs.
FUTILITY_SHARE = 0.7
_LARGEST_SEARCH = 400

_VERDICTS = {
    Outcome.REGRESSED: Verdict.REGRESSED,
    Outcome.IMPROVED: Verdict.IMPROVED,
    Outcome.NO_REGRESSION: Verdict.NO_REGRESSION,
}


@dataclass(frozen=True)
class ComparisonPlan:
    """The stopping rule shared by every test in a suite."""

    design: Design
    detection: float  # chance of catching a fall of `margin` from a 90% pass rate

    def decide(
        self, baseline: Counts, candidate: Counts, *, budget_exhausted: bool = False
    ) -> Verdict | None:
        """The verdict, or None if the test needs more runs."""
        runs = baseline.runs
        if runs == candidate.runs and runs in self.design.looks:
            table = self.design.tables[self.design.looks.index(runs)]
            outcome = Outcome(int(table[baseline.passes, candidate.passes]))
            if outcome is not Outcome.CONTINUE:
                return _VERDICTS[outcome]
            if runs == self.design.looks[-1]:
                return Verdict.INCONCLUSIVE
        elif not budget_exhausted:
            if runs != candidate.runs:
                raise ValueError("both versions need equal runs before a decision")
            raise ValueError(f"{runs} runs is not a planned look: {self.design.looks}")
        return Verdict.INCONCLUSIVE if budget_exhausted else None

    def next_batch(self, runs: int) -> int:
        """Runs to add to each version to reach the next look; 0 when finished."""
        return next((look - runs for look in self.design.looks if look > runs), 0)

    def interval(self, baseline: Counts, candidate: Counts) -> Interval:
        """Range for the change in pass rate, at a planned look."""
        if baseline.runs != candidate.runs or baseline.runs not in self.design.looks:
            raise ValueError("an interval needs equal runs at a planned look")
        low, high = change_intervals(baseline.runs, INTERVAL_CONFIDENCE, len(self.design.looks))
        cell = baseline.passes, candidate.passes
        return Interval(low=float(low[cell]), high=float(high[cell]))


def detection_rate(design: Design, margin: float) -> float:
    rates = np.array([max(REFERENCE_PASS_RATE, margin)])
    result = operating_characteristics(design, rates, rates - margin)
    return float(result.probability(Outcome.REGRESSED)[0])


def typical_calls(plan: ComparisonPlan, tests: int) -> int:
    """Average calls for a suite where nothing changed, at a 90% pass rate."""
    rates = np.array([REFERENCE_PASS_RATE])
    result = operating_characteristics(plan.design, rates, rates)
    return round(2 * tests * float(result.expected_runs[0]))


def budget_detection(plan: ComparisonPlan, tests: int, margin: float, max_calls: int) -> float:
    """Chance of catching one regressed test when the whole suite shares `max_calls`.

    Simulated with the runner's rule: each round, tests are funded in suite order while whole
    batches still fit. Same reference case as `ComparisonPlan.detection`.
    """
    suites = 4000
    rng = np.random.default_rng(0)
    rows = np.arange(suites)
    regressed = rng.integers(0, tests, suites)
    baseline_rate = max(REFERENCE_PASS_RATE, margin)
    candidate_rate = np.full((suites, tests), baseline_rate)
    candidate_rate[rows, regressed] -= margin
    passes = np.zeros((2, suites, tests), dtype=np.int64)
    outcome = np.zeros((suites, tests), dtype=np.int8)
    funded = np.ones((suites, tests), dtype=np.bool_)
    remaining = np.full(suites, max_calls)
    previous = 0
    for look, table in zip(plan.design.looks, plan.design.tables, strict=True):
        batch = look - previous
        active = funded & (outcome == Outcome.CONTINUE)
        affordable = remaining // (2 * batch)
        funded = active & (active.cumsum(axis=1) <= affordable[:, None])
        remaining -= 2 * batch * funded.sum(axis=1)
        passes[0] += rng.binomial(batch, baseline_rate, (suites, tests))
        passes[1] += rng.binomial(batch, candidate_rate)
        outcome[funded] = table[passes[0], passes[1]][funded]
        previous = look
    return float((outcome[rows, regressed] == Outcome.REGRESSED).mean())


@lru_cache(maxsize=32)
def plan_comparison(
    tests: int, margin: float, alpha: float, beta: float, max_runs: int | None = None
) -> ComparisonPlan:
    """Smallest design that reaches the detection target, or the best within `max_runs`."""
    per_test = bonferroni(alpha, tests)

    def build(n: int, draft: bool = True) -> ComparisonPlan:
        design = group_sequential(n, LOOKS, per_test, beta * FUTILITY_SHARE, margin, draft=draft)
        return ComparisonPlan(design, detection_rate(design, margin))

    limit = max_runs if max_runs is not None else _LARGEST_SEARCH
    # Double to find a size that works, then search below it.
    size = min(8, limit)
    plan = build(size)
    while plan.detection < DETECTION_TARGET and size < limit:
        size = min(size * 2, limit)
        plan = build(size)
    if plan.detection < DETECTION_TARGET:
        return build(size, draft=False)
    low = size // 2
    while size - low > 1:
        middle = (low + size) // 2
        attempt = build(middle)
        if attempt.detection >= DETECTION_TARGET:
            size = middle
        else:
            low = middle
    # Drafts are slightly optimistic, so confirm the size with full calibration.
    plan = build(size, draft=False)
    while plan.detection < DETECTION_TARGET and size < limit:
        size += 1
        plan = build(size, draft=False)
    return plan
