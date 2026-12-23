"""A short summary for a GitHub job page."""

import re

from steadyprompt.models import Run, TestResult, Verdict
from steadyprompt.reporters.summary import (
    ORDER,
    cost_text,
    headline,
    safe_text,
    summarise,
    verdict_text,
)

_MOST_ROWS = 50
_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|~:@$])")
_MARKS = {"worse": "✗", "unclear": "?", "clear": "✓"}
_VERDICT_MARKS = {
    Verdict.REGRESSED: "✗",
    Verdict.INCONCLUSIVE: "?",
    Verdict.IMPROVED: "▲",
}


def plain(text: str) -> str:
    """Text that Markdown shows as it is, on one line."""
    text = " ".join(safe_text(text).split())
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return _SPECIAL.sub(r"\\\1", text)


def _row(result: TestResult) -> str:
    before, after = result.baseline.pass_rate, result.candidate.pass_rate
    if before is None or after is None:
        rates = change = "no runs"
    else:
        rates, change = f"{before:.0%} → {after:.0%}", f"{(after - before) * 100:+.0f} points"
        if result.interval:
            low, high = result.interval.low * 100, result.interval.high * 100
            change += f" (likely {low:.0f} to {high:.0f})"
    verdict = f"{_VERDICT_MARKS[result.verdict]} {verdict_text(result.verdict)}"
    return f"| {verdict} | {plain(result.test_id)} | {rates} | {change} |"


def to_markdown(run: Run | None) -> str:
    """The run as Markdown. None means the prompt was unchanged, so nothing was run."""
    if run is None:
        return "### ✓ Nothing changed\n\nThe prompt is the same as before, so no calls were made.\n"
    summary = summarise(run)
    title, tone, lines = headline(run, summary)
    listed = [r for v in ORDER if v is not Verdict.NO_REGRESSION for r in summary.groups[v]]
    parts = [f"### {_MARKS[tone]} {title}", "\n\n".join(plain(line) for line in lines)]
    if listed:
        rows = ["| Result | Test | Pass rate | Change |", "|---|---|---|---|"]
        parts.append("\n".join(rows + [_row(r) for r in listed[:_MOST_ROWS]]))
    if len(listed) > _MOST_ROWS:
        parts.append(f"And {len(listed) - _MOST_ROWS:,} more.")
    safe = len(summary.groups[Verdict.NO_REGRESSION])
    if safe and listed:
        phrase = verdict_text(Verdict.NO_REGRESSION).lower()
        noun = "test" if safe == 1 else "tests"
        parts.append(f"✓ {safe:,} {noun}: {phrase} ({run.suite.margin * 100:.0f}+ points)")
    parts.append(
        f"{plain(run.baseline.source)} → {plain(run.candidate.source)}, "
        f"{plain(run.candidate.model)}, {run.calls:,} calls, {cost_text(run.cost_usd)}"
    )
    return "\n\n".join(parts) + "\n"
