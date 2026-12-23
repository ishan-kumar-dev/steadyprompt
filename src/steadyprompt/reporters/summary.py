"""What a run means. Shared by every reporter so they always agree."""

import re
import unicodedata
from dataclasses import dataclass
from enum import StrEnum

from steadyprompt.models import Run, RunStatus, TestResult, Verdict

# Worst first: the order in which every reporter lists tests.
ORDER = (Verdict.REGRESSED, Verdict.INCONCLUSIVE, Verdict.IMPROVED, Verdict.NO_REGRESSION)


_ESCAPES = re.compile(
    r"(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]"  # colours and cursor movement
    r"|(?:\x1b\]|\x9d)[^\x07\x1b\x9c]*(?:\x07|\x1b\\|\x9c)?"  # window titles and links
)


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


def verdict_text(verdict: Verdict) -> str:
    return {
        Verdict.REGRESSED: "Got worse",
        Verdict.IMPROVED: "Got better",
        Verdict.NO_REGRESSION: "No large drop found",
        Verdict.INCONCLUSIVE: "Not enough evidence",
    }[verdict]


def cost_text(cost_usd: float | None) -> str:
    if cost_usd is None:
        return "cost unknown"
    if 0 < cost_usd < 0.01:
        return "under $0.01"
    return f"${cost_usd:,.2f}"


def safe_text(text: str) -> str:
    """Model output without anything that could control a terminal or reorder characters."""
    text = _ESCAPES.sub("", text).replace("\r\n", "\n")
    return "".join(
        c
        for c in text
        if c in "\n\t"
        or not (
            unicodedata.category(c) in ("Cc", "Cs")
            or "\u202a" <= c <= "\u202e"
            or "\u2066" <= c <= "\u2069"
        )
    )
