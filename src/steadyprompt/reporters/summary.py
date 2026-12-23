"""What a run means. Shared by every reporter so they always agree."""

from dataclasses import dataclass
from enum import StrEnum

from steadyprompt.models import Run, RunStatus, TestResult, Verdict

# Worst first: the order in which every reporter lists tests.
ORDER = (Verdict.REGRESSED, Verdict.INCONCLUSIVE, Verdict.IMPROVED, Verdict.NO_REGRESSION)


class Outcome(StrEnum):
    REGRESSED = "regressed"
    CLEAR = "no_regression_detected"
    UNCLEAR = "inconclusive"
    INCOMPLETE = "incomplete"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


@dataclass(frozen=True)
class Summary:
    outcome: Outcome
    groups: dict[Verdict, tuple[TestResult, ...]]


def summarise(run: Run) -> Summary:
    groups = {v: tuple(r for r in run.results if r.verdict is v) for v in ORDER}
    if run.status is RunStatus.FAILED:
        outcome = Outcome.FAILED
    elif run.status in (RunStatus.INTERRUPTED, RunStatus.RUNNING):
        outcome = Outcome.INTERRUPTED  # still "running" in the store means it crashed
    elif groups[Verdict.REGRESSED]:
        outcome = Outcome.REGRESSED
    elif run.status is RunStatus.INCOMPLETE:
        outcome = Outcome.INCOMPLETE
    elif groups[Verdict.INCONCLUSIVE]:
        outcome = Outcome.UNCLEAR
    else:
        outcome = Outcome.CLEAR
    return Summary(outcome, groups)


def verdict_text(verdict: Verdict, margin: float) -> str:
    return {
        Verdict.REGRESSED: "Got worse",
        Verdict.IMPROVED: "Got better",
        Verdict.NO_REGRESSION: f"No drop of {margin * 100:.0f}+ points",
        Verdict.INCONCLUSIVE: "Not enough evidence",
    }[verdict]


def cost_text(cost_usd: float | None) -> str:
    if cost_usd is None:
        return "cost unknown"
    if 0 < cost_usd < 0.01:
        return "under $0.01"
    return f"${cost_usd:,.2f}"
