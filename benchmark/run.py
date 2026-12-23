"""Measures steadyprompt on real answers. See benchmark/README.md.

`collect` and `compare` spend money with Claude models. Both stop before total spending passes
--max-cost, which is $0 unless set. Models named ollama/... run on this computer for free.
"""

import argparse
import asyncio
import json
import re
import sys
import time
from collections import Counter, deque
from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from benchmark import analysis
from benchmark.analysis import Finding, Pool
from steadyprompt.config import load_config
from steadyprompt.graders import grade
from steadyprompt.models import PromptVersion, Run, RunStatus, Suite, TestCase
from steadyprompt.providers.base import Completion, Provider, ProviderError, Request
from steadyprompt.providers.prices import LOCAL_PREFIX, cost_ceiling
from steadyprompt.providers.router import RoutingProvider
from steadyprompt.runner import build_request, run_comparison
from steadyprompt.stats.policy import plan_comparison, typical_calls
from steadyprompt.versions import resolve_versions

HERE = Path(__file__).parent
DATA = HERE / "data"
RESULTS = HERE.parent / "docs" / "benchmark-results.md"
CLAUDE = "claude-haiku-5-5"  # the model in the suite's prompt files
VERSIONS = ("approved", "reworded", "harmful")
SAMPLES = 200
# Live runs of approved against each of these. With 110, one false alarm still settles the 5%
# target. With 60, not even zero would.
RUNS = {"approved": 110, "harmful": 20}
_MOST_ERRORS = 50


def places(model: str) -> tuple[Path, Path]:
    """Where a model's answers and results are kept, so that models never mix."""
    if model == CLAUDE:
        return DATA, RESULTS
    name = re.sub(r"[^\w.-]+", "-", model.removeprefix(LOCAL_PREFIX))
    return DATA / name, RESULTS.with_name(f"benchmark-results-{name}.md")


def load(model: str = CLAUDE) -> tuple[Suite, dict[str, PromptVersion]]:
    config = load_config(HERE / "suite" / "steadyprompt.yaml")
    versions = {
        name: resolve_versions(replace(config, prompt_path=HERE / "suite" / f"{name}.yaml"))[1]
        for name in VERSIONS
    }
    if model != CLAUDE:
        # output_config is a Claude setting.
        change = {"model": model, "settings": {"max_tokens": 1024}}
        versions = {name: v.model_copy(update=change) for name, v in versions.items()}
    return config.suite, versions


def _read(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _append(path: Path, record: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(record) + "\n")


class CappedProvider:
    """Refuses any call that could take total spending past the limit.

    Each call sets aside the most it could cost. Calls that fail are charged that much,
    because their real cost is unknown.
    """

    def __init__(self, provider: Provider, max_cost: float, data: Path) -> None:
        self._provider = provider
        self._max = max_cost
        self._ledger = data / "spending.jsonl"
        self.spent = sum(row["cost"] for row in _read(self._ledger))
        self._reserved = 0.0

    async def complete(self, request: Request) -> Completion:
        most = cost_ceiling(request)
        if most is None:
            raise ProviderError(f"the price of {request.model} is unknown", fatal=True)
        if self.spent + self._reserved + most > self._max:
            raise ProviderError(f"stopped at the ${self._max:.2f} spending limit", fatal=True)
        self._reserved += most
        cost = most
        try:
            completion = await self._provider.complete(request)
            cost = most if completion.cost_usd is None else completion.cost_usd
            return completion
        finally:
            self._reserved -= most
            self.spent += cost
            _append(self._ledger, {"cost": cost, "at": datetime.now(UTC).isoformat()})


async def collect(
    provider: Provider, data: Path, samples: int, concurrency: int, model: str = CLAUDE
) -> None:
    """Gather answers until every test has `samples` for each version. Can be resumed."""
    suite, versions = load(model)
    have = Counter((row["version"], row["test"]) for row in _read(data / "answers.jsonl"))
    # One of each per round, so that any drift over time affects every version equally.
    jobs = deque(
        (name, case)
        for number in range(samples)
        for case in suite.tests
        for name in versions
        if number >= have[name, case.id]
    )
    total, errors = len(jobs), 0

    async def work() -> None:
        nonlocal errors
        while jobs:
            name, case = jobs.popleft()
            started = time.perf_counter()
            try:
                answer = await provider.complete(build_request(versions[name], case))
            except ProviderError as error:
                errors += 1
                if error.fatal or errors >= _MOST_ERRORS:
                    raise
                jobs.append((name, case))
                continue
            passed, detail = await asyncio.to_thread(grade, answer.text, case.graders)
            row = {
                "version": name,
                "test": case.id,
                "passed": passed,
                "detail": detail,
                "output": answer.text,
                "cost": answer.cost_usd,
                # Time per answer: calls made at the same time share it.
                "seconds": round((time.perf_counter() - started) / concurrency, 3),
            }
            _append(data / "answers.jsonl", row)
            if (done := total - len(jobs)) % 500 == 0:
                print(f"{done:,} of {total:,} calls started", flush=True)

    await _together(work, concurrency)


async def _together(work: Callable[[], Awaitable[None]], concurrency: int) -> None:
    results = await asyncio.gather(*(work() for _ in range(concurrency)), return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result


async def compare(
    provider: Provider, data: Path, runs: dict[str, int], concurrency: int, model: str = CLAUDE
) -> None:
    """Run the real tool again and again. Can be resumed."""
    suite, versions = load(model)
    done = Counter(row["pair"] for row in _read(data / "runs.jsonl"))
    for pair, wanted in runs.items():
        for number in range(done[pair], wanted):
            run = await run_comparison(
                suite, versions["approved"], versions[pair], provider, concurrency=concurrency
            )
            if run.status is not RunStatus.COMPLETED:
                raise ProviderError(run.error or "too many calls failed", fatal=True)
            _append(data / "runs.jsonl", {"pair": pair, "run": run.model_dump(mode="json")})
            print(f"{pair}: run {number + 1} of {wanted}, {run.calls:,} calls", flush=True)


def read_pool(data: Path) -> Pool:
    answers: dict[str, dict[str, list[bool]]] = {}
    for row in _read(data / "answers.jsonl"):
        answers.setdefault(row["version"], {}).setdefault(row["test"], []).append(row["passed"])
    return {v: {t: np.array(a) for t, a in tests.items()} for v, tests in answers.items()}


def read_runs(data: Path) -> dict[str, list[Run]]:
    runs: dict[str, list[Run]] = {pair: [] for pair in RUNS}
    for row in _read(data / "runs.jsonl"):
        runs[row["pair"]].append(Run.model_validate(row["run"]))
    return runs


def estimate(data: Path, model: str = CLAUDE) -> str:
    suite, versions = load(model)
    rows = _read(data / "answers.jsonl")
    plan = plan_comparison(len(suite.tests), suite.margin, suite.alpha, suite.beta)
    collecting = max(0, SAMPLES * len(versions) * len(suite.tests) - len(rows))
    done = Counter(row["pair"] for row in _read(data / "runs.jsonl"))
    left = sum(max(0, wanted - done[pair]) for pair, wanted in RUNS.items())
    comparing = left * typical_calls(plan, len(suite.tests))
    requests: list[TestCase] = list(suite.tests)
    ceilings = [cost_ceiling(build_request(v, t)) or 0 for v in versions.values() for t in requests]
    most = sum(ceilings) / len(ceilings)
    lines = [f"Collect: {collecting:,} calls. Compare: about {comparing:,} calls."]
    if rows:
        cost = sum(row["cost"] or most for row in rows) / len(rows)
        seconds = sum(row["seconds"] for row in rows) / len(rows)
        lines.append(
            f"Expected: ${cost * (collecting + comparing):.2f}, from {len(rows):,} real calls at "
            f"${cost:.6f} each."
        )
        lines.append(
            f"Time: {seconds * collecting / 3600:.1f} hours to collect and "
            f"{seconds * comparing / 3600:.1f} hours to compare."
        )
    lines.append(f"If every reply used all its tokens: ${most * (collecting + comparing):.2f}.")
    spent = sum(row["cost"] for row in _read(data / "spending.jsonl"))
    lines.append(f"Spent so far: ${spent:.2f}.")
    return "\n".join(lines)


def _percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def _average(harm: dict[str, float], large: set[str]) -> str:
    return f"{sum(harm[t] for t in large) / len(large) * 100:.0f}" if large else "no"


def _target(name: str, finding: Finding | None, basis: str) -> str:
    if finding is None:
        return f"| {name} | Not measured | | {basis} | **Not measured** |"
    sign = "at least" if finding.at_least else "at most"
    return (
        f"| {name} | {_percent(finding.estimate)} "
        f"({_percent(finding.low)} to {_percent(finding.high)}) "
        f"| {sign} {finding.target:.0%} | {basis} | **{finding.verdict}** |"
    )


def report(data: Path, model: str = CLAUDE) -> str:
    suite, versions = load(model)
    pool, runs = read_pool(data), read_runs(data)
    harm = analysis.drops(pool, "approved", "harmful")
    reworded = analysis.drops(pool, "approved", "reworded")
    large = {test for test, drop in harm.items() if drop >= analysis.MARGIN}
    same, harmful = runs["approved"], runs["harmful"]
    neighbours, drift = analysis.independence(pool)
    spent = sum(row["cost"] for row in _read(data / "spending.jsonl"))
    answers = min(len(a) for tests in pool.values() for a in tests.values())
    lines = [
        "# Benchmark Results",
        "",
        f"Generated by `uv run python -m benchmark.run --model {model} report`. "
        "Do not edit by hand.",
        "",
        f"Real answers from `{versions['approved'].model}` on one suite of {len(suite.tests)} "
        f"tests: {answers} answers per test for each prompt, then {len(same)} live runs with an "
        f"unchanged prompt and {len(harmful)} with a harmful one. Total cost: ${spent:.2f}.",
        "",
        "## Targets",
        "",
        "Ranges are 95% intervals. **Not settled** means the range includes the target, so this "
        "much data cannot say either way.",
        "",
        "| Target | Measured | Required | From | Result |",
        "|---|---|---|---|---|",
        _target(
            "Drops of 30+ points caught",
            analysis.detection(harmful, large),
            f"{len(large)} tests in {len(harmful)} live runs",
        ),
        _target("False alarms", analysis.false_alarms(same), f"{len(same)} live runs"),
        _target("Fewer calls, unchanged prompt", analysis.saving(same), f"{len(same)} live runs"),
        _target(
            "Fewer calls, harmful prompt", analysis.saving(harmful), f"{len(harmful)} live runs"
        ),
        "",
        "## Compared with other methods",
        "",
        f"Each method was replayed {analysis.REPLAYS:,} times on the same collected answers. "
        "PromptVerdict's rules were rebuilt from its published code with its default settings. "
        "This is not a test of the PromptVerdict tool itself.",
        "",
        "| Prompt change | Method | Suites flagged | Large drops caught | Average calls |",
        "|---|---|---|---|---|",
    ]
    for name, after in (("None", "approved"), ("Reworded", "reworded"), ("Harmful", "harmful")):
        for method, result in analysis.replay(pool, "approved", after).items():
            caught = [result.detected[t] for t in large] if after == "harmful" else []
            shown = _percent(sum(caught) / len(caught)) if caught else "-"
            lines.append(
                f"| {name} | {method} | {_percent(result.flagged)} | {shown} "
                f"| {result.calls:,.0f} |"
            )
    lines += [
        "",
        "## Pass rates",
        "",
        "A drop is a fall from the approved prompt, in points.",
        "",
        "| Test | Approved | Reworded | Drop | Harmful | Drop |",
        "|---|---|---|---|---|---|",
    ]
    for test in pool["approved"]:
        rates = {v: _percent(float(pool[v][test].mean())) for v in VERSIONS}
        lines.append(
            f"| {test} | {rates['approved']} | {rates['reworded']} | {reworded[test] * 100:.0f} "
            f"| {rates['harmful']} | {harm[test] * 100:.0f} |"
        )
    lines += [
        "",
        "## Are the answers independent?",
        "",
        "The statistics assume that each answer is independent and that pass rates hold still. "
        "A small p-value (below 0.05) would be evidence against that.",
        "",
        f"- Each answer unrelated to the one before: p = {neighbours:.3f}",
        f"- No drift between the first and second half: p = {drift:.3f}",
        "",
        "## Limits",
        "",
        "- One model, one suite and one kind of grading. Other prompts may behave differently.",
        "- The harmful prompt was written for this benchmark, so its drops may be larger or "
        "smaller than those in real edits.",
        f"- The large drops average {_average(harm, large)} points. Bigger drops are easier to "
        "catch, so this does not show how well a drop of exactly 30 points is caught.",
        "- Which drops count as large is itself measured, so drops near 30 points may be "
        "sorted wrongly.",
        "- In the reworded rows, a flagged suite is a false alarm only if the drops in the table "
        "above are really zero.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=CLAUDE, help="such as ollama/llama3.2:3b")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("estimate", help="show expected calls and cost, without making calls")
    commands.add_parser("report", help="write the results page in docs, without making calls")
    for name in ("collect", "compare"):
        command = commands.add_parser(name, help="calls the model")
        command.add_argument("--max-cost", type=float, default=0.0, help="total, in dollars")
        command.add_argument("--concurrency", type=int, default=8)
        if name == "collect":
            command.add_argument("--samples", type=int, default=SAMPLES)
    options = parser.parse_args()
    data, results = places(options.model)
    if options.command == "estimate":
        print(estimate(data, options.model))
        return
    if options.command == "report":
        results.write_text(report(data, options.model), encoding="utf-8", newline="\n")
        print(f"Wrote {results}")
        return
    provider = CappedProvider(RoutingProvider(), options.max_cost, data)
    if options.command == "collect":
        job = collect(provider, data, options.samples, options.concurrency, options.model)
    else:
        job = compare(provider, data, RUNS, options.concurrency, options.model)
    try:
        asyncio.run(job)
    except ProviderError as error:
        sys.exit(f"Stopped: {error}. Finished work is saved. Spent ${provider.spent:.2f} in total.")
    print(f"Done. Spent ${provider.spent:.2f} in total.")


if __name__ == "__main__":
    main()
