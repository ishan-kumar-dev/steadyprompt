from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from steadyprompt.models import (
    Counts,
    Grader,
    Interval,
    PromptVersion,
    Run,
    Sample,
    Suite,
    TestCase,
    TestResult,
    Verdict,
    VersionRole,
)


def make_case(case_id: str = "refund") -> TestCase:
    return TestCase(id=case_id, graders=(Grader(type="contains", options={"value": "x"}),))


def make_version(**changes: Any) -> PromptVersion:
    fields: dict[str, Any] = {
        "template": "Answer: {q}",
        "model": "m1",
        "settings": {"max_tokens": 50},
        "source": "main",
    }
    return PromptVersion(**(fields | changes))


def test_counts_reject_more_passes_than_runs() -> None:
    with pytest.raises(ValidationError, match="passes"):
        Counts(passes=6, runs=5)


def test_counts_pass_rate_is_none_without_runs() -> None:
    assert Counts(passes=0, runs=0).pass_rate is None
    assert Counts(passes=3, runs=4).pass_rate == 0.75


def test_suite_rejects_duplicate_test_ids() -> None:
    with pytest.raises(ValidationError, match="refund"):
        Suite(name="s", tests=(make_case(), make_case()))


def test_suite_rejects_no_tests() -> None:
    with pytest.raises(ValidationError):
        Suite(name="s", tests=())


@pytest.mark.parametrize("field", ["margin", "alpha", "beta"])
@pytest.mark.parametrize("value", [0.0, 1.0, -0.1, 1.5])
def test_suite_rejects_rates_outside_zero_to_one(field: str, value: float) -> None:
    with pytest.raises(ValidationError, match=field):
        Suite.model_validate({"name": "s", "tests": (make_case(),), field: value})


def test_suite_defaults_match_the_statistical_contract() -> None:
    suite = Suite(name="s", tests=(make_case(),))
    assert (suite.margin, suite.alpha, suite.beta) == (0.30, 0.05, 0.10)


@pytest.mark.parametrize(
    "changes",
    [{"template": "New"}, {"model": "m2"}, {"settings": {"max_tokens": 51}}, {"system": "Hi"}],
)
def test_content_hash_covers_prompt_model_and_settings(changes: dict[str, Any]) -> None:
    assert make_version().content_hash != make_version(**changes).content_hash


def test_content_hash_ignores_source_and_key_order() -> None:
    first = make_version(settings={"a": 1, "b": 2}, source="main")
    second = make_version(settings={"b": 2, "a": 1}, source="file.yaml")
    assert first.content_hash == second.content_hash


def test_sample_with_an_error_cannot_have_a_grade() -> None:
    with pytest.raises(ValidationError, match="error"):
        Sample(test_id="t", version=VersionRole.BASELINE, passed=False, error="timeout")


def test_sample_without_an_error_needs_a_grade() -> None:
    with pytest.raises(ValidationError, match="passed"):
        Sample(test_id="t", version=VersionRole.BASELINE)


def test_unknown_verdict_is_rejected() -> None:
    with pytest.raises(ValidationError):
        TestResult.model_validate(
            {
                "test_id": "t",
                "baseline": {"passes": 1, "runs": 1},
                "candidate": {"passes": 1, "runs": 1},
                "verdict": "fine",
            }
        )


def test_interval_rejects_reversed_bounds() -> None:
    with pytest.raises(ValidationError):
        Interval(low=0.2, high=-0.2)


def test_run_round_trips_through_json() -> None:
    run = Run(
        id="7f3a",
        started_at=datetime(2026, 12, 23, tzinfo=UTC),
        suite=Suite(name="s", tests=(make_case(),)),
        baseline=make_version(),
        candidate=make_version(template="New"),
        results=(
            TestResult(
                test_id="t",
                baseline=Counts(passes=9, runs=10),
                candidate=Counts(passes=5, runs=10),
                interval=Interval(low=-0.7, high=-0.1),
                verdict=Verdict.REGRESSED,
            ),
        ),
        tool_version="0.1.0",
    )
    assert Run.model_validate_json(run.model_dump_json()) == run


def test_run_rejects_a_time_without_a_timezone() -> None:
    with pytest.raises(ValidationError):
        Run(
            id="x",
            started_at=datetime(2026, 12, 23),  # noqa: DTZ001
            suite=Suite(name="s", tests=(make_case(),)),
            baseline=make_version(),
            candidate=make_version(),
            tool_version="0",
        )
