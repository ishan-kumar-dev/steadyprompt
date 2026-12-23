import asyncio
from pathlib import Path

import pytest

from steadyprompt.models import (
    Grader,
    PromptVersion,
    Run,
    RunStatus,
    Suite,
    TestCase,
    Verdict,
    VersionRole,
)
from steadyprompt.providers.base import Completion, ProviderError, Request
from steadyprompt.providers.fake import FakeProvider
from steadyprompt.runner import MAX_ERRORS_PER_TEST, Progress, run_comparison
from steadyprompt.store import Store

BASELINE = PromptVersion(template="{{ name }}", model="old", source="main")
CANDIDATE = PromptVersion(template="{{ name }}", model="new", source="working tree")
PASS_RULE = (Grader(type="equals", options={"value": "pass"}),)


def suite(*names: str, max_calls: int | None = None) -> Suite:
    tests = tuple(TestCase(id=n, variables={"name": n}, graders=PASS_RULE) for n in names)
    return Suite(name="s", tests=tests, max_calls=max_calls)


class Recorder:
    """Wraps a provider and records every call."""

    def __init__(self, inner: FakeProvider) -> None:
        self.inner = inner
        self.requests: list[Request] = []

    async def complete(self, request: Request) -> Completion:
        self.requests.append(request)
        return await self.inner.complete(request)

    def count(self, prompt: str) -> int:
        return sum(r.prompt == prompt for r in self.requests)


def broken_test(request: Request) -> float:
    return 0.4 if (request.prompt, request.model) == ("broken", "new") else 0.9


def execute(
    cases: Suite,
    provider: FakeProvider | Recorder,
    store: Store | None = None,
    concurrency: int = 8,
) -> Run:
    return asyncio.run(
        run_comparison(cases, BASELINE, CANDIDATE, provider, store=store, concurrency=concurrency)
    )


def test_a_seeded_regression_is_found_and_the_rest_are_cleared() -> None:
    run = execute(suite("ok", "broken", "fine"), FakeProvider(broken_test, seed=4))
    assert run.status is RunStatus.COMPLETED
    verdicts = {r.test_id: r.verdict for r in run.results}
    assert verdicts == {
        "ok": Verdict.NO_REGRESSION,
        "broken": Verdict.REGRESSED,
        "fine": Verdict.NO_REGRESSION,
    }
    broken = run.results[1]
    assert broken.interval is not None
    assert broken.interval.high < 0
    assert run.cost_usd == 0


def test_only_undecided_tests_get_more_runs() -> None:
    # A total collapse is clear at the first look; a steady test needs a second one.
    def rate(request: Request) -> float:
        return 0.0 if (request.prompt, request.model) == ("collapsed", "new") else 1.0

    provider = Recorder(FakeProvider(rate))
    run = execute(suite("collapsed", "steady"), provider)
    assert [r.verdict for r in run.results] == [Verdict.REGRESSED, Verdict.NO_REGRESSION]
    assert provider.count("collapsed") < provider.count("steady")
    for result in run.results:
        assert provider.count(result.test_id) == result.baseline.runs + result.candidate.runs


def test_versions_are_interleaved() -> None:
    provider = Recorder(FakeProvider(lambda _: 1.0))
    execute(suite("a", "b"), provider, concurrency=1)
    models = [r.model for r in provider.requests if r.prompt == "a"]
    difference = 0
    for model in models:
        difference += 1 if model == "old" else -1
        assert abs(difference) <= 1


@pytest.mark.parametrize("max_calls", [1, 50, 101])
def test_the_budget_is_never_exceeded(max_calls: int) -> None:
    provider = Recorder(FakeProvider(lambda _: 0.5, seed=1, error_rate=0.2, delay=0.001))
    run = execute(suite("a", "b", "c", max_calls=max_calls), provider, concurrency=16)
    assert len(provider.requests) <= max_calls
    assert run.calls == len(provider.requests)
    assert Verdict.INCONCLUSIVE in {r.verdict for r in run.results}
    assert "budget" in {r.stopping_reason for r in run.results}


def test_api_errors_are_never_graded(tmp_path: Path) -> None:
    provider = FakeProvider(lambda _: 1.0, seed=5, error_rate=0.05)
    with Store(tmp_path / "runs.db") as store:
        run = execute(suite("a", "b"), provider, store)
        samples = store.samples(run.id)
    errors = [s for s in samples if s.error]
    assert errors
    assert all(s.passed is None for s in errors)
    assert all(r.baseline.pass_rate == r.candidate.pass_rate == 1 for r in run.results)
    assert run.status is RunStatus.COMPLETED


def test_repeated_api_errors_give_no_verdict_and_an_incomplete_run() -> None:
    provider = Recorder(FakeProvider(lambda _: 1.0, error_rate=1.0))
    run = execute(suite("a"), provider, concurrency=1)
    assert run.status is RunStatus.INCOMPLETE
    assert run.results[0].verdict is Verdict.INCONCLUSIVE
    assert run.results[0].stopping_reason == "api_errors"
    assert len(provider.requests) == MAX_ERRORS_PER_TEST


def test_a_fatal_error_stops_the_run_at_once() -> None:
    class Rejecting:
        calls = 0

        async def complete(self, request: Request) -> Completion:
            self.calls += 1
            raise ProviderError("invalid model", fatal=True)

    provider = Rejecting()
    run = asyncio.run(run_comparison(suite("a"), BASELINE, CANDIDATE, provider, concurrency=2))
    assert run.status is RunStatus.FAILED
    assert run.error == "invalid model"
    assert provider.calls <= 2


def test_a_grading_problem_stops_the_run_and_is_not_a_failed_test() -> None:
    slow = (Grader(type="regex", options={"pattern": r"^(a+)+$"}),)
    cases = Suite(name="s", tests=(TestCase(id="a", variables={"name": "a"}, graders=slow),))

    class Awkward:
        async def complete(self, request: Request) -> Completion:
            return Completion(text="a" * 40 + "!")

    run = asyncio.run(run_comparison(cases, BASELINE, CANDIDATE, Awkward(), concurrency=1))
    assert run.status is RunStatus.FAILED
    assert run.error is not None
    assert "too long" in run.error
    assert run.results[0].baseline.runs == 0


def test_interrupting_saves_progress(tmp_path: Path) -> None:
    async def interrupted(store: Store) -> None:
        provider = FakeProvider(lambda _: 0.5, delay=0.01)
        task = asyncio.create_task(
            run_comparison(suite("a", "b"), BASELINE, CANDIDATE, provider, store=store)
        )
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    with Store(tmp_path / "runs.db") as store:
        asyncio.run(interrupted(store))
        (run_id,) = store.run_ids()
        run = store.get_run(run_id)
        samples = store.samples(run_id)
    assert run.status is RunStatus.INTERRUPTED
    assert samples
    assert sum(r.baseline.runs + r.candidate.runs for r in run.results) == len(samples)


def test_the_stored_run_matches_the_returned_run(tmp_path: Path) -> None:
    with Store(tmp_path / "runs.db") as store:
        run = execute(suite("a"), FakeProvider(lambda _: 0.9, seed=1), store)
        assert store.get_run(run.id) == run
        samples = store.samples(run.id)
    for role, counts in (
        (VersionRole.BASELINE, run.results[0].baseline),
        (VersionRole.CANDIDATE, run.results[0].candidate),
    ):
        graded = [s for s in samples if s.version is role]
        assert (sum(bool(s.passed) for s in graded), len(graded)) == (counts.passes, counts.runs)


def test_cost_is_unknown_if_any_call_has_no_price() -> None:
    class Unpriced:
        async def complete(self, request: Request) -> Completion:
            return Completion(text="pass", cost_usd=None)

    run = asyncio.run(run_comparison(suite("a"), BASELINE, CANDIDATE, Unpriced()))
    assert run.cost_usd is None


def test_progress_is_reported_and_ends_with_everything_decided() -> None:
    seen: list[Progress] = []
    run = asyncio.run(
        run_comparison(
            suite("a", "b"),
            BASELINE,
            CANDIDATE,
            FakeProvider(lambda _: 1.0),
            on_progress=seen.append,
        )
    )
    assert [p.calls for p in seen] == sorted(p.calls for p in seen)
    assert seen[-1] == Progress(calls=run.calls, cost_usd=0, decided=2, tests=2)
