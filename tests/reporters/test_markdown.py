from datetime import UTC, datetime
from typing import Any

from steadyprompt.models import (
    Counts,
    Grader,
    Interval,
    PromptVersion,
    Run,
    RunStatus,
    Suite,
    TestCase,
    TestResult,
    Verdict,
)
from steadyprompt.reporters.markdown import to_markdown

VERSION = PromptVersion(template="t", model="m", source="main (abc1234)")


def make_run(*tests: tuple[str, Verdict], **changes: Any) -> Run:
    results = tuple(
        TestResult(
            test_id=name,
            baseline=Counts(passes=23, runs=25),
            candidate=Counts(passes=14, runs=25),
            verdict=verdict,
            interval=Interval(low=-0.52, high=-0.14),
            stopping_reason="decided",
        )
        for name, verdict in tests
    )
    rule = (Grader(type="json_valid"),)
    fields: dict[str, Any] = {
        "id": "7f3a",
        "started_at": datetime(2026, 12, 24, tzinfo=UTC),
        "status": RunStatus.COMPLETED,
        "suite": Suite(name="s", tests=tuple(TestCase(id=n, graders=rule) for n, _ in tests)),
        "baseline": VERSION,
        "candidate": VERSION,
        "results": results,
        "calls": 1180,
        "cost_usd": 1.42,
        "tool_version": "0.1.0",
    }
    return Run(**(fields | changes))


def test_problems_are_in_a_table_and_the_rest_are_counted() -> None:
    text = to_markdown(
        make_run(
            ("safe", Verdict.NO_REGRESSION),
            ("unsure", Verdict.INCONCLUSIVE),
            ("bad", Verdict.REGRESSED),
        )
    )
    assert text.startswith("### ✗ Regression confirmed\n")
    rows = [line for line in text.splitlines() if line.startswith("| ")]
    assert "bad" in rows[1]
    assert "92% → 56%" in rows[1]
    assert "unsure" in rows[2]
    assert len(rows) == 3
    assert "1 test: no large drop found (30+ points)" in text
    assert "1,180 calls" in text
    assert "$1.42" in text


def test_a_clean_run_has_no_table() -> None:
    text = to_markdown(make_run(("safe", Verdict.NO_REGRESSION)))
    assert text.startswith("### ✓ No regression detected\n")
    assert "| " not in text


def test_names_cannot_add_markup_or_break_the_table() -> None:
    name = "a|b\n# <img src=x> [x](http://evil.test) `c` **d**"
    text = to_markdown(make_run((name, Verdict.REGRESSED)))
    row = next(line for line in text.splitlines() if "evil" in line and line.startswith("| "))
    assert "<img" not in text
    assert "](" not in text
    assert "a\\|b" in row
    assert "\\*\\*d" in row


def test_a_failed_run_shows_its_error() -> None:
    run = make_run(("a", Verdict.INCONCLUSIVE), status=RunStatus.FAILED, error="bad model")
    assert "bad model" in to_markdown(run)


def test_an_unchanged_prompt() -> None:
    assert "Nothing changed" in to_markdown(None)


def test_long_suites_are_shortened() -> None:
    run = make_run(*((f"t{i}", Verdict.REGRESSED) for i in range(300)))
    text = to_markdown(run)
    assert text.count("\n| ✗") == 50
    assert "250 more" in text
