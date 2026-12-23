import numpy as np
import pytest

from steadyprompt.models import Counts, Verdict
from steadyprompt.stats.policy import (
    ComparisonPlan,
    budget_detection,
    plan_comparison,
    typical_calls,
)


@pytest.fixture(scope="module")
def plan() -> ComparisonPlan:
    return plan_comparison(tests=20, margin=0.30, alpha=0.05, beta=0.10)


def counts(rate: float, runs: int) -> Counts:
    return Counts(passes=round(rate * runs), runs=runs)


@pytest.mark.parametrize(
    ("baseline", "candidate", "expected"),
    [
        (1.0, 0.0, Verdict.REGRESSED),
        (0.0, 1.0, Verdict.IMPROVED),
        (1.0, 1.0, Verdict.NO_REGRESSION),
    ],
)
def test_clear_results_stop_well_before_the_limit(
    plan: ComparisonPlan, baseline: float, candidate: float, expected: Verdict
) -> None:
    for look in plan.design.looks[: len(plan.design.looks) // 2]:
        verdict = plan.decide(counts(baseline, look), counts(candidate, look))
        if verdict is not None:
            break
    assert verdict is expected


def test_unclear_result_continues_then_becomes_inconclusive(plan: ComparisonPlan) -> None:
    look = plan.design.looks[0]
    baseline, candidate = counts(0.9, look), counts(0.6, look)
    assert plan.decide(baseline, candidate) is None
    assert plan.decide(baseline, candidate, budget_exhausted=True) is Verdict.INCONCLUSIVE


def test_final_look_always_gives_a_verdict(plan: ComparisonPlan) -> None:
    n = plan.design.looks[-1]
    assert all(
        plan.decide(Counts(passes=b, runs=n), Counts(passes=c, runs=n)) is not None
        for b in range(n + 1)
        for c in range(n + 1)
    )


def test_deciding_between_planned_looks_is_refused(plan: ComparisonPlan) -> None:
    n = plan.design.looks[0] + 1
    with pytest.raises(ValueError, match="look"):
        plan.decide(counts(1, n), counts(0, n))


def test_deciding_with_unequal_runs_is_refused(plan: ComparisonPlan) -> None:
    look = plan.design.looks[0]
    with pytest.raises(ValueError, match="equal"):
        plan.decide(counts(1, look), counts(1, look - 1))


def test_budget_exhausted_between_looks_is_inconclusive(plan: ComparisonPlan) -> None:
    look = plan.design.looks[0]
    verdict = plan.decide(counts(1, look + 1), counts(0, look), budget_exhausted=True)
    assert verdict is Verdict.INCONCLUSIVE


def test_next_batch_reaches_the_next_look(plan: ComparisonPlan) -> None:
    first, second = plan.design.looks[:2]
    assert plan.next_batch(0) == first
    assert plan.next_batch(first) == second - first
    assert plan.next_batch(plan.design.looks[-1]) == 0


def test_plan_meets_the_detection_target(plan: ComparisonPlan) -> None:
    assert plan.detection >= 0.90


def test_smaller_budget_reports_lower_detection() -> None:
    small = plan_comparison(tests=20, margin=0.30, alpha=0.05, beta=0.10, max_runs=20)
    assert small.design.looks[-1] <= 20
    assert small.detection < 0.90


def test_larger_suites_need_more_runs(plan: ComparisonPlan) -> None:
    single = plan_comparison(tests=1, margin=0.30, alpha=0.05, beta=0.10)
    assert single.design.looks[-1] < plan.design.looks[-1]


def test_interval_describes_candidate_minus_baseline(plan: ComparisonPlan) -> None:
    look = plan.design.looks[-1]
    interval = plan.interval(counts(0.9, look), counts(0.3, look))
    assert interval.low < -0.6 < interval.high < 0
    assert np.isfinite([interval.low, interval.high]).all()


def test_ample_budget_keeps_full_detection(plan: ComparisonPlan) -> None:
    most = 2 * 20 * plan.design.looks[-1]
    assert budget_detection(plan, 20, 0.30, most) == pytest.approx(plan.detection, abs=0.02)


def test_detection_falls_with_the_budget(plan: ComparisonPlan) -> None:
    first_look = 2 * 20 * plan.design.looks[0]
    found = [budget_detection(plan, 20, 0.30, calls) for calls in (1, first_look, 700, 900)]
    assert found[0] == 0
    assert found == sorted(found)
    assert found[1] < 0.2
    assert found[3] > 0.6


def test_typical_calls_match_the_simulated_average(plan: ComparisonPlan) -> None:
    # docs/simulation-results.md: 795 calls for 20 unchanged tests at a 90% pass rate.
    assert typical_calls(plan, 20) == pytest.approx(795, rel=0.02)
