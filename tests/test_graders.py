import time
from typing import Any

import pytest

from steadyprompt.graders import GradingError, check_grader, grade
from steadyprompt.models import Grader


def rule(kind: str, **options: Any) -> Grader:
    return Grader(type=kind, options=options)


@pytest.mark.parametrize(
    ("grader", "output", "expected"),
    [
        (rule("equals", value="billing"), " billing\n", True),
        (rule("equals", value="billing"), "Billing", False),
        (rule("equals", value="billing", ignore_case=True), "Billing", True),
        (rule("equals", value="billing"), "", False),
        (rule("contains", value="5 days"), "It takes 5 days.", True),
        (rule("contains", value="5 days"), "It takes a week.", False),
        (rule("contains", value="FIVE", ignore_case=True), "five", True),
        (rule("not_contains", value="sorry"), "Done.", True),
        (rule("not_contains", value="sorry"), "I am sorry.", False),
        (rule("regex", pattern=r"\b\d{3}\b"), "code 123", True),
        (rule("regex", pattern=r"\b\d{3}\b"), "code 12", False),
        (rule("json_valid"), '{"a": 1}', True),
        (rule("json_valid"), "{a: 1}", False),
        (rule("json_valid"), "", False),
        (rule("json_valid"), "NaN", False),
        (rule("json_field", path="category", equals="billing"), '{"category": "billing"}', True),
        (rule("json_field", path="category", equals="billing"), '{"category": "other"}', False),
        (rule("json_field", path="category", equals="billing"), "{}", False),
        (rule("json_field", path="category", equals="billing"), "not json", False),
        (rule("json_field", path="items.1.id", equals=7), '{"items": [{}, {"id": 7}]}', True),
        (rule("json_field", path="items.5", equals=7), '{"items": []}', False),
        (rule("json_field", path="ok", equals=True), '{"ok": 1}', False),
        (rule("json_field", path="missing", equals=None), "{}", False),
        (rule("max_length", limit=5), "12345", True),
        (rule("max_length", limit=5), "123456", False),
    ],
)
def test_rules(grader: Grader, output: str, expected: bool) -> None:
    passed, reason = grade(output, (grader,))
    assert passed is expected
    assert grader.type in reason


def test_every_rule_must_pass() -> None:
    rules = (rule("contains", value="a"), rule("contains", value="z"))
    passed, reason = grade("abc", rules)
    assert not passed
    assert "'z'" in reason


@pytest.mark.parametrize(
    ("grader", "message"),
    [
        (rule("telepathy"), "telepathy"),
        (rule("equals"), "value"),
        (rule("contains", value="x", colour="red"), "colour"),
        (rule("regex", pattern="("), "pattern"),
        (rule("max_length", limit=-1), "limit"),
    ],
)
def test_bad_rules_are_rejected_before_a_run(grader: Grader, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        check_grader(grader)


def test_a_slow_pattern_is_stopped_and_is_not_a_failed_test() -> None:
    slow = rule("regex", pattern=r"^(a+)+$")
    started = time.monotonic()
    with pytest.raises(GradingError, match="too long"):
        grade("a" * 40 + "!", (slow,))
    assert time.monotonic() - started < 10
    assert grade("aaa", (slow,))[0]
