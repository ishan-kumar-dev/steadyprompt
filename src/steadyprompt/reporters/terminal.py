"""Results for people, in a terminal or a plain log."""

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from rich.console import Console
from rich.table import Table
from rich.text import Text

from steadyprompt.models import Run, Sample, TestResult, Verdict, VersionRole
from steadyprompt.reporters.summary import Outcome, Summary, cost_text, summarise, verdict_text

EXAMPLES_PER_TEST = 3
_EXAMPLE_LENGTH = 500
_NARROW = 70

_ESCAPES = re.compile(
    r"(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]"  # colours and cursor movement
    r"|(?:\x1b\]|\x9d)[^\x07\x1b\x9c]*(?:\x07|\x1b\\|\x9c)?"  # window titles and links
)
_STYLES = {
    Verdict.REGRESSED: "red",
    Verdict.IMPROVED: "blue",
    Verdict.NO_REGRESSION: "green",
    Verdict.INCONCLUSIVE: "yellow",
}


@dataclass(frozen=True)
class Symbols:
    worse: str
    better: str
    safe: str
    unclear: str
    arrow: str
    dot: str

    def of(self, verdict: Verdict) -> str:
        return {
            Verdict.REGRESSED: self.worse,
            Verdict.IMPROVED: self.better,
            Verdict.NO_REGRESSION: self.safe,
            Verdict.INCONCLUSIVE: self.unclear,
        }[verdict]


_UNICODE = Symbols("✗", "▲", "✓", "?", "→", "·")
_ASCII = Symbols("x", "^", "+", "?", "->", "-")


def symbols(console: Console) -> Symbols:
    try:
        "✗▲✓→·".encode(console.encoding)
    except (UnicodeEncodeError, LookupError):
        return _ASCII
    return _UNICODE


def clean(text: str, console: Console) -> str:
    """Text that cannot control the terminal, reorder its characters or fail to print."""
    text = _ESCAPES.sub("", text).replace("\r\n", "\n")
    kept = "".join(
        c
        for c in text
        if c in "\n\t"
        or not (
            unicodedata.category(c) in ("Cc", "Cs")
            or "\u202a" <= c <= "\u202e"
            or "\u2066" <= c <= "\u2069"
        )
    )
    return kept.encode(console.encoding, "replace").decode(console.encoding)


def _count(number: int, noun: str = "test") -> str:
    return f"{number:,} {noun}{'' if number == 1 else 's'}"


def _headline(run: Run, summary: Summary, marks: Symbols) -> tuple[str, str, str]:
    """Symbol and title, explanation, and colour."""
    total = len(run.results)
    worse = len(summary.groups[Verdict.REGRESSED])
    unclear = len(summary.groups[Verdict.INCONCLUSIVE])
    return {
        Outcome.REGRESSED: (
            f"{marks.worse} REGRESSION CONFIRMED",
            f"{worse} of {_count(total)} got worse",
            "red",
        ),
        Outcome.CLEAR: (f"{marks.safe} NO REGRESSION DETECTED", f"in {_count(total)}", "green"),
        Outcome.UNCLEAR: (
            f"{marks.unclear} NO REGRESSION CONFIRMED",
            f"but {unclear} of {_count(total)} unclear",
            "yellow",
        ),
        Outcome.INCOMPLETE: ("! RUN INCOMPLETE", "too many calls to the model failed", "yellow"),
        Outcome.FAILED: ("! RUN FAILED", run.error or "", "red"),
        Outcome.INTERRUPTED: ("! RUN INTERRUPTED", "these results are partial", "yellow"),
    }[summary.outcome]


def _rates(result: TestResult, marks: Symbols) -> str:
    before, after = result.baseline.pass_rate, result.candidate.pass_rate
    if before is None or after is None:
        return "no result"
    return f"{before:.0%} {marks.arrow} {after:.0%}"


def _change(result: TestResult) -> str:
    before, after = result.baseline.pass_rate, result.candidate.pass_rate
    if before is None or after is None or result.interval is None:
        return ""
    low, high = result.interval.low * 100, result.interval.high * 100
    return f"{(after - before) * 100:+.0f} pts [{low:.0f}, {high:.0f}]"


def _explanation(result: TestResult, margin: float) -> str:
    if result.stopping_reason == "api_errors":
        return "Too many API errors"
    return verdict_text(result.verdict, margin)


def _print_tests(run: Run, summary: Summary, marks: Symbols, console: Console) -> None:
    listed = [
        r
        for verdict, results in summary.groups.items()
        if verdict is not Verdict.NO_REGRESSION
        for r in results
    ]
    if listed and console.width < _NARROW:
        for result in listed:
            style = _STYLES[result.verdict]
            name = clean(result.test_id, console)
            console.print(Text(f"{marks.of(result.verdict)} {name}", style=style))
            details = (
                _explanation(result, run.suite.margin),
                _rates(result, marks),
                _change(result),
            )
            for detail in filter(None, details):
                console.print(Text(f"  {detail}"))
    elif listed:
        table = Table(box=None, show_header=False, padding=(0, 2, 0, 0))
        table.add_column(no_wrap=True)
        table.add_column(overflow="fold")
        for _ in range(3):
            table.add_column(no_wrap=True)
        for result in listed:
            style = _STYLES[result.verdict]
            table.add_row(
                Text(f"  {marks.of(result.verdict)}", style=style),
                Text(clean(result.test_id, console)),
                Text(_rates(result, marks)),
                Text(_change(result)),
                Text(_explanation(result, run.suite.margin), style=style),
            )
        console.print(table)
    safe = len(summary.groups[Verdict.NO_REGRESSION])
    if safe:
        phrase = verdict_text(Verdict.NO_REGRESSION, run.suite.margin).lower()
        console.print(Text(f"  {marks.safe} {_count(safe)}: {phrase}", style="green"))


def _hints(run: Run, summary: Summary) -> Iterable[str]:
    reasons = {r.stopping_reason for r in summary.groups[Verdict.INCONCLUSIVE]}
    if "budget" in reasons:
        yield "Some tests ran out of calls. Allow more with --budget."
    if "run_limit" in reasons:
        yield "Some tests stayed unclear after every planned run. Check them before deciding."


def print_run(run: Run, console: Console, *, suggest_report: bool = True) -> None:
    summary, marks = summarise(run), symbols(console)
    title, explanation, style = _headline(run, summary, marks)
    console.print(Text(title, style=f"bold {style}"), Text(clean(explanation, console)), sep="   ")
    console.print()
    _print_tests(run, summary, marks, console)
    console.print()
    limit = f" of {run.suite.max_calls:,}" if run.suite.max_calls is not None else ""
    facts = (
        f"{run.calls:,}{limit} calls",
        cost_text(run.cost_usd),
        f"{run.suite.alpha:.0%} suite-wide error rate",
    )
    console.print(Text("  " + f" {marks.dot} ".join(facts), style="dim"))
    for hint in _hints(run, summary):
        console.print(Text(f"  {hint}"))
    if suggest_report and summary.groups[Verdict.REGRESSED]:
        console.print(Text(f"  Next: steadyprompt report {run.id}   to see failing outputs"))


def print_examples(run: Run, samples: Iterable[Sample], console: Console) -> None:
    """Failing outputs from the changed version, for each test that got worse."""
    failures: dict[str, list[Sample]] = {
        r.test_id: [] for r in run.results if r.verdict is Verdict.REGRESSED
    }
    for sample in samples:
        if sample.version is VersionRole.CANDIDATE and sample.passed is False:
            failures.get(sample.test_id, []).append(sample)
    for test_id, found in failures.items():
        console.print()
        title = f"{clean(test_id, console)}: {_count(len(found), 'failing output')}"
        console.print(Text(title, style="bold"))
        if any(sample.output is None for sample in found):
            console.print(Text("  Outputs were not stored for this run."))
            continue
        repeats = Counter((sample.grader_detail, sample.output) for sample in found)
        for (detail, output), times in repeats.most_common(EXAMPLES_PER_TEST):
            reason = clean(detail or "failed", console) + (f" ({times} times)" if times > 1 else "")
            console.print(Text(f"  {reason}", style="red"))
            text = clean(output or "", console)
            if len(text) > _EXAMPLE_LENGTH:
                text = text[:_EXAMPLE_LENGTH] + " [shortened]"
            for line in text.splitlines() or ["(empty)"]:
                console.print(Text(f"    {line}"))
