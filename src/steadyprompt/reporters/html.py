"""One self-contained page: no outside requests, and safe to open with hostile model output."""

import base64
import difflib
import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined
from markupsafe import Markup

from steadyprompt.models import (
    Grader,
    PromptVersion,
    Run,
    Sample,
    TestCase,
    TestResult,
    Verdict,
    VersionRole,
)
from steadyprompt.reporters.summary import (
    ORDER,
    Outcome,
    Summary,
    cost_text,
    safe_text,
    summarise,
    verdict_text,
)

_FOLDER = Path(__file__).parent
_FAILING_SHOWN = 3
_NAMED_IN_HEADLINE = 3
_LONGEST_TEXT = 4_000

_TONES = {
    Verdict.REGRESSED: "worse",
    Verdict.INCONCLUSIVE: "unclear",
    Verdict.IMPROVED: "better",
    Verdict.NO_REGRESSION: "clear",
}
_FILTERS = {
    Verdict.REGRESSED: "Worse",
    Verdict.INCONCLUSIVE: "Unclear",
    Verdict.IMPROVED: "Better",
    Verdict.NO_REGRESSION: "No large drop",
}
_STOPPED = {
    "budget": "The call budget ran out.",
    "run_limit": "It was still unclear after every planned run.",
    "api_errors": "Too many calls to the model failed.",
    "run_failed": "The run failed before this test was settled.",
    "interrupted": "The run was interrupted before this test was settled.",
}


def _finalize(value: object) -> object:
    return safe_text(value) if type(value) is str else value


_ENVIRONMENT = Environment(
    loader=FileSystemLoader([_FOLDER / "templates", _FOLDER / "assets"]),
    autoescape=True,
    trim_blocks=True,
    undefined=StrictUndefined,
    finalize=_finalize,
)


def _shorten(text: str) -> str:
    return text if len(text) <= _LONGEST_TEXT else text[:_LONGEST_TEXT] + " [shortened]"


def _headline(run: Run, summary: Summary) -> tuple[str, str, list[str]]:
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


def _diff(old: str, new: str) -> list[tuple[str, str, str]]:
    """Sign, style and text for each changed line, with a little context."""
    changes = list(difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=2))
    if not changes:
        return [("", "gap", "Only line endings or a final blank line differ.")]
    lines = []
    for line in changes[3:]:  # after the two file names and the first position marker
        if line.startswith("@@"):
            lines.append(("", "gap", "unchanged lines"))
        elif line.startswith("-"):
            lines.append(("−", "removed", line[1:]))
        else:
            lines.append((line[0], "added" if line[0] == "+" else "", line[1:]))
    return lines


def _changes(old: PromptVersion, new: PromptVersion) -> tuple[str, list[dict[str, Any]]]:
    def settings(version: PromptVersion) -> str:
        return json.dumps(version.settings, indent=2, sort_keys=True, ensure_ascii=False)

    pairs = {
        "prompt": (old.template, new.template),
        "system prompt": (old.system or "", new.system or ""),
        "model": (old.model, new.model),
        "settings": (settings(old), settings(new)),
    }
    changed = {name: pair for name, pair in pairs.items() if pair[0] != pair[1]}
    names = list(changed)
    if not names:
        note = "Nothing changed. Both versions are the same."
    elif len(names) == 1:
        note = f"Only the {names[0]} changed."
    else:
        note = f"Changed: {', '.join(names[:-1])} and {names[-1]}."
    diffs = [{"name": n.capitalize(), "lines": _diff(*pair)} for n, pair in changed.items()]
    return note, diffs


def _rule(grader: Grader) -> str:
    options = ", ".join(
        f"{name} {json.dumps(value, ensure_ascii=False, default=str)}"
        for name, value in grader.options.items()
    )
    return f"{grader.type}: {options}" if options else grader.type


def _outputs(samples: Iterable[Sample], limit: int) -> list[dict[str, Any]]:
    """The most common outputs. Identical ones are counted instead of repeated."""
    counts = Counter((s.grader_detail or "", s.output or "") for s in samples)
    return [
        {"detail": detail, "text": _shorten(output), "times": times}
        for (detail, output), times in counts.most_common(limit)
    ]


def _test(result: TestResult, case: TestCase, samples: list[Sample]) -> dict[str, Any]:
    before, after = result.baseline.pass_rate, result.candidate.pass_rate
    failing = [s for s in samples if s.version is VersionRole.CANDIDATE and s.passed is False]
    passing = [s for s in samples if s.version is VersionRole.BASELINE and s.passed]
    errors = sum(s.error is not None for s in samples)
    stored = all(s.output is not None for s in failing)
    if not result.candidate.runs:
        no_examples = "This test has no runs, so there are no outputs to show."
    elif result.candidate.passes == result.candidate.runs:
        no_examples = "Nothing failed after the change."
    else:
        no_examples = "Outputs were not stored for this run."
    return {
        "name": result.test_id,
        "tone": _TONES[result.verdict],
        "verdict": verdict_text(result.verdict),
        "before": before,
        "after": after,
        "change": None if before is None or after is None else after - before,
        "interval": result.interval,
        "before_count": f"{result.baseline.passes} of {result.baseline.runs}",
        "after_count": f"{result.candidate.passes} of {result.candidate.runs}",
        "stopped": _STOPPED.get(result.stopping_reason or ""),
        "errors": f"{errors} failed call{' was' if errors == 1 else 's were'} left out"
        if errors
        else None,
        "inputs": [(name, _shorten(str(value))) for name, value in case.variables.items()],
        "rules": [_rule(grader) for grader in case.graders],
        "failing": _outputs(failing, _FAILING_SHOWN) if stored else [],
        "passing": _outputs((s for s in passing if s.output is not None), 1),
        "no_examples": no_examples,
    }


def _guide(run: Run) -> list[tuple[str, str, str]]:
    margin = f"{run.suite.margin * 100:.0f}"
    # Measured for the default settings only: docs/simulation-results.md.
    if (run.suite.margin, run.suite.beta) == (0.30, 0.10):
        missed = "About 1 to 2 in 10 drops that size can be missed"
    else:
        missed = "Some drops that size can still be missed"
    return [
        (
            "worse",
            verdict_text(Verdict.REGRESSED),
            "Strong evidence of a drop. If nothing really got worse, the chance of any false "
            f"alarm in the whole suite is at most {run.suite.alpha:.1%}.".replace(".0%", "%"),
        ),
        (
            "clear",
            verdict_text(Verdict.NO_REGRESSION),
            f"The test was built to catch a {margin}-point drop and did not find one. "
            f"{missed}, and smaller drops are missed more often.",
        ),
        (
            "unclear",
            verdict_text(Verdict.INCONCLUSIVE),
            "The test stopped before the answer was clear. Open it to see why.",
        ),
        (
            "",
            "The bars",
            "The dot is the measured change. The bar is a cautious 95% range for the true "
            "change, so it can reach past the drop the test was built to catch.",
        ),
    ]


def to_html(run: Run, samples: Iterable[Sample]) -> str:
    """The whole report as one page."""
    summary = summarise(run)
    title, tone, lines = _headline(run, summary)
    note, diffs = _changes(run.baseline, run.candidate)
    cases = {case.id: case for case in run.suite.tests}
    by_test: dict[str, list[Sample]] = {}
    for sample in samples:
        by_test.setdefault(sample.test_id, []).append(sample)
    limit = f" of {run.suite.max_calls:,}" if run.suite.max_calls is not None else ""
    script = (_FOLDER / "assets" / "report.js").read_text(encoding="utf-8")
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    return _ENVIRONMENT.get_template("report.html.j2").render(
        # The package's own file. The browser runs it only if it matches the hash exactly.
        script=Markup(script),  # noqa: S704
        script_hash=f"sha256-{digest}",
        title=title,
        tone=tone,
        lines=lines,
        suite=run.suite.name,
        facts=[
            ("Suite", run.suite.name),
            ("Before", run.baseline.source),
            ("After", run.candidate.source),
            ("Model", run.candidate.model),
            ("Calls", f"{run.calls:,}{limit}"),
            ("Cost", cost_text(run.cost_usd).capitalize()),
        ],
        change_note=note,
        diffs=diffs,
        filters=[("all", "All", len(run.results))]
        + [(_TONES[v], _FILTERS[v], len(summary.groups[v])) for v in ORDER],
        tests=[
            _test(r, cases[r.test_id], by_test.get(r.test_id, []))
            for v in ORDER
            for r in summary.groups[v]
        ],
        guide=_guide(run),
        run_id=run.id,
        started=f"{run.started_at:%d %B %Y, %H:%M %Z}",
        version=run.tool_version,
    )
