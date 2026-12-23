"""Runs a comparison: samples both versions, and adds runs only where the result is unclear."""

import asyncio
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

from steadyprompt import __version__
from steadyprompt.graders import GradingError, grade
from steadyprompt.models import (
    Counts,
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
from steadyprompt.providers.base import Provider, ProviderError, Request
from steadyprompt.stats.policy import ComparisonPlan, plan_comparison
from steadyprompt.store import Store
from steadyprompt.versions import render

# Failed calls allowed for one test, after the provider's own retries.
MAX_ERRORS_PER_TEST = 10


@dataclass(frozen=True)
class Progress:
    calls: int
    cost_usd: float | None
    decided: int
    tests: int


@dataclass
class _Tally:
    """Progress of one test."""

    case: TestCase
    requests: dict[VersionRole, Request]
    passes: dict[VersionRole, int] = field(default_factory=lambda: dict.fromkeys(VersionRole, 0))
    runs: dict[VersionRole, int] = field(default_factory=lambda: dict.fromkeys(VersionRole, 0))
    errors: int = 0
    verdict: Verdict | None = None
    reason: str | None = None

    def counts(self, role: VersionRole) -> Counts:
        return Counts(passes=self.passes[role], runs=self.runs[role])

    def give_up(self, reason: str) -> None:
        self.verdict, self.reason = Verdict.INCONCLUSIVE, reason


_Job = tuple[_Tally, VersionRole]


class _Comparison:
    def __init__(
        self,
        run: Run,
        plan: ComparisonPlan,
        provider: Provider,
        store: Store | None,
        workers: int,
        on_progress: Callable[[Progress], None] | None,
    ) -> None:
        self._on_progress = on_progress
        self._run = run
        self._plan = plan
        self._provider = provider
        self._store = store
        self._workers = workers
        self._calls = 0
        self._cost: float | None = 0.0
        self._fatal: str | None = None
        versions = {VersionRole.BASELINE: run.baseline, VersionRole.CANDIDATE: run.candidate}
        self._tallies = [
            _Tally(case, {role: build_request(v, case) for role, v in versions.items()})
            for case in run.suite.tests
        ]

    async def execute(self) -> Run:
        self._save(self._run)
        try:
            await self._sample_until_decided()
        except asyncio.CancelledError:
            self._save(self._finish(RunStatus.INTERRUPTED, "interrupted"))
            raise
        if self._fatal is not None:
            status = RunStatus.FAILED
        elif any(t.reason == "api_errors" for t in self._tallies):
            status = RunStatus.INCOMPLETE
        else:
            status = RunStatus.COMPLETED
        finished = self._finish(status, "run_failed")
        self._save(finished)
        self._report_progress()
        return finished

    async def _sample_until_decided(self) -> None:
        done = 0
        while batch := self._plan.next_batch(done):
            undecided = [t for t in self._tallies if t.verdict is None]
            # A partly finished batch cannot be judged, so only start those that fit.
            affordable = len(undecided)
            if self._run.suite.max_calls is not None:
                affordable = (self._run.suite.max_calls - self._calls) // (2 * batch)
            for tally in undecided[affordable:]:
                tally.give_up("budget")
            active = undecided[:affordable]
            if not active:
                return
            await self._sample(active, batch)
            if self._fatal is not None:
                return
            done += batch
            for tally in active:
                if tally.verdict is None:
                    self._decide(tally)
            self._report_progress()

    def _report_progress(self) -> None:
        if self._on_progress is not None:
            decided = sum(t.verdict is not None for t in self._tallies)
            self._on_progress(Progress(self._calls, self._cost, decided, len(self._tallies)))

    def _decide(self, tally: _Tally) -> None:
        verdict = self._plan.decide(
            tally.counts(VersionRole.BASELINE), tally.counts(VersionRole.CANDIDATE)
        )
        if verdict is not None:
            tally.verdict = verdict
            tally.reason = "run_limit" if verdict is Verdict.INCONCLUSIVE else "decided"

    async def _sample(self, active: list[_Tally], batch: int) -> None:
        # Alternate versions, so that drift in the model affects both equally.
        jobs = deque(
            (tally, role)
            for number in range(batch)
            for tally in active
            for role in (tuple(VersionRole) if number % 2 == 0 else tuple(VersionRole)[::-1])
        )
        async with asyncio.TaskGroup() as group:
            for _ in range(min(self._workers, len(jobs))):
                group.create_task(self._work(jobs))

    async def _work(self, jobs: deque[_Job]) -> None:
        while jobs and self._fatal is None:
            tally, role = jobs.popleft()
            while tally.verdict is None and self._fatal is None:
                graded = await self._call(tally, role)
                self._report_progress()
                if graded:
                    break

    async def _call(self, tally: _Tally, role: VersionRole) -> bool:
        """Make one call. True if it produced a graded sample."""
        if self._run.suite.max_calls is not None and self._calls >= self._run.suite.max_calls:
            tally.give_up("budget")  # earlier errors used up the allowance
            return False
        self._calls += 1  # counted before waiting, so parallel calls cannot overspend
        started = time.perf_counter()
        try:
            completion = await self._provider.complete(tally.requests[role])
        except ProviderError as error:
            self._record(Sample(test_id=tally.case.id, version=role, error=str(error)))
            tally.errors += 1
            if error.fatal:
                self._fatal = self._fatal or str(error)
            elif tally.errors >= MAX_ERRORS_PER_TEST and tally.verdict is None:
                tally.give_up("api_errors")
            return False
        latency = time.perf_counter() - started
        if self._cost is not None:
            self._cost = None if completion.cost_usd is None else self._cost + completion.cost_usd
        try:
            # In a thread, because a slow pattern would block every other call.
            passed, detail = await asyncio.to_thread(grade, completion.text, tally.case.graders)
        except GradingError as error:
            self._fatal = self._fatal or f"test {tally.case.id!r}: {error}"
            return False
        self._record(
            Sample(
                test_id=tally.case.id,
                version=role,
                output=completion.text,
                passed=passed,
                grader_detail=detail,
                input_tokens=completion.input_tokens,
                output_tokens=completion.output_tokens,
                cost_usd=completion.cost_usd,
                latency_seconds=latency,
                stop_reason=completion.stop_reason,
            )
        )
        tally.runs[role] += 1
        tally.passes[role] += passed
        return True

    def _record(self, sample: Sample) -> None:
        if self._store is not None:
            self._store.add_sample(self._run.id, sample)

    def _save(self, run: Run) -> None:
        if self._store is not None:
            self._store.save_run(run)

    def _finish(self, status: RunStatus, undecided_reason: str) -> Run:
        for tally in self._tallies:
            if tally.verdict is None:
                tally.give_up(undecided_reason)
        return self._run.model_copy(
            update={
                "status": status,
                "error": self._fatal,
                "results": tuple(self._result(t) for t in self._tallies),
                "calls": self._calls,
                "cost_usd": self._cost,
            }
        )

    def _result(self, tally: _Tally) -> TestResult:
        baseline = tally.counts(VersionRole.BASELINE)
        candidate = tally.counts(VersionRole.CANDIDATE)
        judged = baseline.runs == candidate.runs and baseline.runs in self._plan.design.looks
        return TestResult(
            test_id=tally.case.id,
            baseline=baseline,
            candidate=candidate,
            verdict=tally.verdict or Verdict.INCONCLUSIVE,
            interval=self._plan.interval(baseline, candidate) if judged else None,
            stopping_reason=tally.reason,
        )


def build_request(version: PromptVersion, case: TestCase) -> Request:
    system, prompt = render(version, case.variables)
    return Request(model=version.model, prompt=prompt, system=system, settings=version.settings)


async def run_comparison(
    suite: Suite,
    baseline: PromptVersion,
    candidate: PromptVersion,
    provider: Provider,
    *,
    store: Store | None = None,
    concurrency: int = 8,
    on_progress: Callable[[Progress], None] | None = None,
) -> Run:
    """Compare two versions. Progress is saved as it happens, including if cancelled.

    `suite.max_calls` limits calls to the provider, which may retry a call internally.
    """
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    plan = plan_comparison(len(suite.tests), suite.margin, suite.alpha, suite.beta)
    run = Run(
        id=uuid.uuid4().hex[:12],
        started_at=datetime.now(UTC),
        suite=suite,
        baseline=baseline,
        candidate=candidate,
        tool_version=__version__,
    )
    return await _Comparison(run, plan, provider, store, concurrency, on_progress).execute()
