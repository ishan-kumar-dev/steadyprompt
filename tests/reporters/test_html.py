import base64
import hashlib
import json
import re
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest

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
from steadyprompt.reporters import html
from steadyprompt.reporters.html import to_html
from steadyprompt.reporters.json import to_json

OLD = PromptVersion(template="Sort it.\nReply in JSON.", model="m-1", source="main (abc1234)")
NEW = OLD.model_copy(update={"template": "Sort it.\nBe kind.", "source": "working tree"})
HOSTILE = '</pre><script>alert(1)</script><img src=x onerror="alert(2)">'


def result(
    test_id: str, verdict: Verdict, *, runs: int = 25, reason: str = "decided"
) -> TestResult:
    return TestResult(
        test_id=test_id,
        baseline=Counts(passes=runs, runs=runs),
        candidate=Counts(passes=runs // 2, runs=runs),
        verdict=verdict,
        interval=Interval(low=-0.7, high=-0.2) if runs else None,
        stopping_reason=reason,
    )


def make_run(*results: TestResult, **changes: Any) -> Run:
    rule = (Grader(type="contains", options={"value": "yes"}),)
    fields: dict[str, Any] = {
        "id": "7f3a",
        "started_at": datetime(2026, 12, 23, tzinfo=UTC),
        "status": RunStatus.COMPLETED,
        "suite": Suite(
            name="triage",
            tests=tuple(
                TestCase(id=name, variables={"message": "hello"}, graders=rule)
                for name in ([r.test_id for r in results] or ["a"])
            ),
        ),
        "baseline": OLD,
        "candidate": NEW,
        "results": results,
        "calls": 100,
        "cost_usd": 0.5,
        "tool_version": "0.1.0",
    }
    return Run(**(fields | changes))


def sample(output: str | None, *, passed: bool = False, test_id: str = "a") -> Sample:
    return Sample(
        test_id=test_id,
        version=VersionRole.CANDIDATE,
        output=output,
        passed=passed,
        grader_detail="contains: no",
    )


class Page(HTMLParser):
    def __init__(self, text: str) -> None:
        super().__init__()
        self.tags: list[tuple[str, dict[str, str | None]]] = []
        self.words: list[str] = []
        self.feed(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append((tag, dict(attrs)))

    def handle_data(self, data: str) -> None:
        self.words.append(data)

    @property
    def text(self) -> str:
        return " ".join(" ".join(self.words).split())


WORSE = result("a", Verdict.REGRESSED)


def test_model_output_cannot_become_markup() -> None:
    run = make_run(
        WORSE,
        baseline=OLD.model_copy(update={"template": HOSTILE}),
        suite=Suite(
            name=HOSTILE,
            tests=(
                TestCase(
                    id="a", variables={HOSTILE: HOSTILE}, graders=(Grader(type="json_valid"),)
                ),
            ),
        ),
    )
    page = Page(to_html(run, [sample(HOSTILE)]))
    assert [tag for tag, _ in page.tags].count("script") == 1
    assert "img" not in [tag for tag, _ in page.tags]
    assert not [name for _, attrs in page.tags for name in attrs if name.startswith("on")]
    assert "alert(1)" in page.text  # still shown, as text


def test_only_our_script_may_run_and_nothing_is_fetched() -> None:
    text = to_html(make_run(WORSE), [sample("no")])
    page = Page(text)
    policy = next(a["content"] for t, a in page.tags if t == "meta" and "http-equiv" in a)
    assert policy is not None
    script = text.split("<script>")[1].split("</script>")[0]
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    assert policy.startswith("default-src 'none'")
    assert f"script-src 'sha256-{digest}'" in policy
    assert not [
        a for _, a in page.tags if "src" in a or not str(a.get("href", "#")).startswith("#")
    ]
    assert "url(" not in text
    assert "@import" not in text


def test_verdicts_match_the_json_and_are_listed_worst_first() -> None:
    verdicts = [
        Verdict.NO_REGRESSION,
        Verdict.IMPROVED,
        Verdict.INCONCLUSIVE,
        Verdict.REGRESSED,
    ]
    run = make_run(*(result(v.value, v) for v in verdicts))
    tests = [a for t, a in Page(to_html(run, [])).tags if t == "details"]
    names = {
        "worse": "regressed",
        "unclear": "inconclusive",
        "better": "improved",
        "clear": "no_regression_detected",
    }
    shown = {a["data-name"]: names[str(a["data-verdict"])] for a in tests}
    data = json.loads(to_json(run))
    assert shown == {r["test_id"]: r["verdict"] for r in data["run"]["results"]}
    assert [a["data-verdict"] for a in tests] == ["worse", "unclear", "better", "clear"]


@pytest.mark.parametrize(
    ("run", "expected"),
    [
        (make_run(WORSE), "Regression confirmed 1 of 1 test got worse. a now passes 48%"),
        (make_run(result("a", Verdict.NO_REGRESSION)), "No regression detected"),
        (
            make_run(result("a", Verdict.INCONCLUSIVE, reason="run_limit")),
            "No regression confirmed 1 of 1 test is still unclear.",
        ),
        (
            make_run(
                result("a", Verdict.INCONCLUSIVE, runs=0, reason="api_errors"),
                status=RunStatus.INCOMPLETE,
            ),
            "Run incomplete Too many calls to the model failed.",
        ),
        (
            make_run(status=RunStatus.FAILED, error="bad <key>"),
            "bad <key>",
        ),
        (
            make_run(WORSE, status=RunStatus.INTERRUPTED),
            "Run interrupted These results are partial.",
        ),
    ],
)
def test_every_kind_of_run_has_a_page(run: Run, expected: str) -> None:
    assert expected in Page(to_html(run, [])).text


def test_a_test_without_runs_says_so() -> None:
    run = make_run(result("a", Verdict.INCONCLUSIVE, runs=0, reason="budget"))
    assert "No runs" in Page(to_html(run, [])).text


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, "Only the prompt changed."),
        ({"template": OLD.template}, "Nothing changed."),
        ({"template": OLD.template, "model": "m-2"}, "Only the model changed."),
        ({"model": "m-2", "settings": {"max_tokens": 9}}, "Changed: prompt, model and settings."),
        ({"template": OLD.template, "system": "Be brief."}, "Only the system prompt changed."),
    ],
)
def test_what_changed_is_named(changes: dict[str, Any], expected: str) -> None:
    text = Page(to_html(make_run(WORSE, candidate=NEW.model_copy(update=changes)), [])).text
    assert expected in text
    if "model" in changes:
        assert "m-1" in text
        assert "m-2" in text


def test_missing_outputs_and_failed_calls_are_explained() -> None:
    failed = Sample(test_id="a", version=VersionRole.CANDIDATE, error="overloaded")
    text = Page(to_html(make_run(WORSE), [sample(None), failed])).text
    assert "Outputs were not stored for this run." in text
    assert "1 failed call was left out" in text


def test_repeated_outputs_are_grouped_and_long_ones_shortened() -> None:
    text = Page(to_html(make_run(WORSE), [sample("same")] * 3 + [sample("y" * 90_000)])).text
    assert text.count("same") == 1
    assert "(3 times)" in text
    assert "[shortened]" in text
    assert len(text) < 30_000


def test_invisible_direction_characters_are_removed() -> None:
    assert "\u202e" not in to_html(make_run(WORSE), [sample("safe\u202eevil\x00")])
    assert "\x00" not in to_html(make_run(WORSE), [sample("safe\u202eevil\x00")])


def test_unknown_cost_is_not_shown_as_free() -> None:
    assert "cost unknown" in Page(to_html(make_run(WORSE, cost_usd=None), [])).text.lower()


def test_colours_meet_wcag_aa() -> None:
    css = (Path(html.__file__).parent / "assets" / "report.css").read_text(encoding="utf-8")

    def light(colour: str) -> float:
        parts = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        r, g, b = (p / 12.92 if p <= 0.04045 else ((p + 0.055) / 1.055) ** 2.4 for p in parts)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    def contrast(one: str, two: str) -> float:
        low, high = sorted((light(one), light(two)))
        return (high + 0.05) / (low + 0.05)

    themes = [dict(re.findall(r"--(\w+): (#\w{6})", block)) for block in css.split(":root {")[1:3]]
    assert len(themes) == 2
    for theme in themes:
        for text in ("ink", "muted", "worse", "unclear", "better", "clear"):
            for behind in ("page", "surface"):
                assert contrast(theme[text], theme[behind]) >= 4.5
        for text in ("ink", "muted"):
            for behind in ("added", "removed"):
                assert contrast(theme[text], theme[behind]) >= 4.5
        assert contrast(theme["control"], theme["surface"]) >= 3
