"""What a run means. Shared by every reporter so they always agree."""

import re
import unicodedata
from dataclasses import dataclass
from enum import StrEnum

from steadyprompt.models import Run, RunStatus, TestResult, Verdict

# Worst first: the order in which every reporter lists tests.
ORDER = (Verdict.REGRESSED, Verdict.INCONCLUSIVE, Verdict.IMPROVED, Verdict.NO_REGRESSION)


_NAMED_IN_HEADLINE = 3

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


def headline(run: Run, summary: Summary) -> tuple[str, str, list[str]]:
    """Title, tone and explanation."""
    total = len(run.results)
    noun = "test" if total == 1 else "tests"
    worse = summary.groups[Verdict.REGRESSED]
    unclear = summary.groups[Verdict.INCONCLUSIVE]
    match summary.outcome:
        case Outcome.REGRESSED:
            lines = [f"{len(worse)} of {total} {noun} got worse."]
            lines += [
                f"{r.test_id} now passes {r.candidate.pass_rate:.0%} of the time, "
                f"down from {r.baseline.pass_rate:.0%}."
                for r in worse[:_NAMED_IN_HEADLINE]
            ]
            return "Regression confirmed", "worse", lines
        case Outcome.UNCLEAR:
            verb = "is" if len(unclear) == 1 else "are"
            lines = [f"{len(unclear)} of {total} {noun} {verb} still unclear."]
            if run.suite.max_calls and any(r.stopping_reason == "budget" for r in unclear):
                lines.append(
                    f"The {run.suite.max_calls:,}-call budget ran out before they were settled. "
                    "Allow more calls with --budget."
                )
            return "No regression confirmed", "unclear", lines
        case Outcome.CLEAR:
            drop = f"{run.suite.margin * 100:.0f} points or more"
            line = f"No large drop ({drop}) was found in {total} {noun}."
            return "No regression detected", "clear", [line]
        case Outcome.INCOMPLETE:
            return "Run incomplete", "unclear", ["Too many calls to the model failed."]
        case Outcome.INTERRUPTED:
            return "Run interrupted", "unclear", ["These results are partial."]
        case Outcome.FAILED:
            return "Run failed", "worse", [run.error or "The run stopped because of an error."]
