import io
import json
from datetime import UTC, datetime
from typing import Any

import pytest
from rich.console import Console

from steadyprompt.models import (
    Counts,
    Grader,
    Interval,
    PromptVersion,
    Run,
    RunStatus,
    Sample,
    Suite,
    TestCase,
    TestResult,
    Verdict,
    VersionRole,
)
from steadyprompt.reporters.json import to_json
from steadyprompt.reporters.summary import Outcome, summarise
from steadyprompt.reporters.terminal import print_examples, print_run

VERSION = PromptVersion(template="t", model="m", source="main (abc1234)")


def result(
    test_id: str, verdict: Verdict, before: int = 23, after: int = 23, reason: str = "decided"
) -> TestResult:
    return TestResult(
        test_id=test_id,
        baseline=Counts(passes=before, runs=25),
        candidate=Counts(passes=after, runs=25),
        verdict=verdict,
        interval=Interval(low=-0.52, high=-0.14) if verdict is Verdict.REGRESSED else None,
        stopping_reason=reason,
    )


WORSE = result("refund-request", Verdict.REGRESSED, after=14)
UNCLEAR = result("angry-customer", Verdict.INCONCLUSIVE, after=18, reason="budget")
BETTER = result("greeting", Verdict.IMPROVED, before=5, after=24)
SAFE = result("address-change", Verdict.NO_REGRESSION)


def make_run(*results: TestResult, **changes: Any) -> Run:
    rule = (Grader(type="json_valid"),)
    fields: dict[str, Any] = {
        "id": "7f3a",
        "started_at": datetime(2026, 12, 23, tzinfo=UTC),
        "status": RunStatus.COMPLETED,
        "suite": Suite(
            name="s", tests=tuple(TestCase(id=r.test_id, graders=rule) for r in results)
        ),
        "baseline": VERSION,
        "candidate": VERSION,
        "results": results,
        "calls": 1180,
        "cost_usd": 1.4249,
        "tool_version": "0.1.0",
    }
    return Run(**(fields | changes))


def shown(run: Run, *, width: int = 100, encoding: str = "utf-8", color: bool = False) -> str:
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding=encoding, newline="")
    print_run(run, Console(file=stream, width=width, force_terminal=color))
    stream.flush()
    return raw.getvalue().decode(encoding)


def test_a_regression_leads_and_is_explained_in_plain_language() -> None:
    text = shown(make_run(SAFE, BETTER, UNCLEAR, WORSE))
    first = next(line for line in text.splitlines() if line.strip())
    assert "✗ REGRESSION CONFIRMED" in first
    assert "1 of 4 tests got worse" in first
    row = next(line for line in text.splitlines() if "refund-request" in line)
    for part in ("92% → 56%", "-36 pts", "[-52, -14]", "Got worse"):
        assert part in row
    order = [text.index(name) for name in ("refund-request", "angry-customer", "greeting")]
    assert order == sorted(order)
    assert "Not enough evidence" in text
    assert "Got better" in text
    # Tests without a problem are counted, not listed.
    assert "address-change" not in text
    assert "1 test: no large drop found (30+ points)" in text
    assert "1,180 calls" in text
    assert "$1.42" in text
    assert "5% suite-wide error rate" in text
    assert "steadyprompt report 7f3a" in text


@pytest.mark.parametrize(
    ("run", "outcome", "headline"),
    [
        (make_run(WORSE, UNCLEAR), Outcome.REGRESSED, "REGRESSION CONFIRMED"),
        (make_run(SAFE), Outcome.CLEAR, "NO REGRESSION DETECTED"),
        (make_run(SAFE, UNCLEAR), Outcome.UNCLEAR, "NO REGRESSION CONFIRMED"),
        (make_run(SAFE, status=RunStatus.INCOMPLETE), Outcome.INCOMPLETE, "RUN INCOMPLETE"),
        # A confirmed regression still counts when other tests could not finish.
        (make_run(WORSE, status=RunStatus.INCOMPLETE), Outcome.REGRESSED, "REGRESSION CONFIRMED"),
        (make_run(SAFE, status=RunStatus.FAILED, error="bad model"), Outcome.FAILED, "bad model"),
        (make_run(SAFE, status=RunStatus.INTERRUPTED), Outcome.INTERRUPTED, "INTERRUPTED"),
    ],
)
def test_every_outcome_has_a_headline(run: Run, outcome: Outcome, headline: str) -> None:
    assert summarise(run).outcome is outcome
    assert headline in shown(run)
    assert json.loads(to_json(run))["outcome"] == outcome.value


def test_running_out_of_budget_suggests_what_to_do() -> None:
    assert "--budget" in shown(make_run(SAFE, UNCLEAR))


def test_unknown_cost_is_not_shown_as_free() -> None:
    text = shown(make_run(SAFE, cost_usd=None))
    assert "cost unknown" in text
    assert "$" not in text


def test_tiny_cost_is_not_shown_as_zero() -> None:
    assert "under $0.01" in shown(make_run(SAFE, cost_usd=0.0004))


@pytest.mark.parametrize("encoding", ["ascii", "cp1252"])
def test_limited_terminals_get_plain_symbols(encoding: str) -> None:
    text = shown(make_run(WORSE, UNCLEAR, BETTER, SAFE), encoding=encoding)
    assert "92% -> 56%" in text
    assert "x REGRESSION CONFIRMED" in text


def test_narrow_terminals_keep_every_line_inside_the_width() -> None:
    text = shown(make_run(WORSE, UNCLEAR, BETTER, SAFE), width=44)
    assert max(len(line) for line in text.splitlines()) <= 44
    assert "refund-request" in text


def test_no_color_is_respected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    assert "\x1b[31" in shown(make_run(WORSE), color=True) or "31m" in shown(
        make_run(WORSE), color=True
    )
    monkeypatch.setenv("NO_COLOR", "1")
    assert "31m" not in shown(make_run(WORSE), color=True)


def sample(output: str, passed: bool = False, role: VersionRole = VersionRole.CANDIDATE) -> Sample:
    return Sample(
        test_id="refund-request",
        version=role,
        output=output,
        passed=passed,
        grader_detail="json_valid: no",
    )


def examples(*samples: Sample, encoding: str = "utf-8") -> str:
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding=encoding, newline="")
    print_examples(make_run(WORSE, SAFE), samples, Console(file=stream, width=100))
    stream.flush()
    return raw.getvalue().decode(encoding)


def test_examples_show_failing_candidate_outputs_with_reasons() -> None:
    text = examples(
        sample("good answer", passed=True),
        sample("old answer", role=VersionRole.BASELINE),
        sample("bad answer"),
    )
    assert "bad answer" in text
    assert "json_valid: no" in text
    assert "good answer" not in text
    assert "old answer" not in text


def test_model_output_cannot_control_the_terminal() -> None:
    text = examples(sample("a\x1b[2Jb\x1b]0;title\x07c\x9b31md\r[bold]e[/bold]"))
    assert not {"\x1b", "\x07", "\x9b"} & set(text)
    assert "[bold]e[/bold]" in text


def test_output_the_terminal_cannot_encode_does_not_crash() -> None:
    assert "caf" in examples(sample("caf\u00e9 \u4f60"), encoding="ascii")


def test_missing_outputs_are_explained() -> None:
    kept = sample("x").model_copy(update={"output": None, "grader_detail": None})
    assert "not stored" in examples(kept)


def test_json_has_a_schema_version_and_the_whole_run() -> None:
    run = make_run(WORSE, SAFE)
    data = json.loads(to_json(run))
    assert data["schema_version"] == 1
    assert Run.model_validate(data["run"]) == run


def test_json_for_an_unchanged_prompt() -> None:
    assert json.loads(to_json(None)) == {"schema_version": 1, "outcome": "unchanged", "run": None}


def test_identical_outputs_are_shown_once() -> None:
    text = examples(*[sample("same")] * 5, sample("other"))
    assert text.count("same") == 1
    assert "6 failing outputs" in text
    assert "5 times" in text
