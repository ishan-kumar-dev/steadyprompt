import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

from benchmark import analysis, run
from benchmark.analysis import Finding, Pool, fisher_drop
from steadyprompt.providers.base import ProviderError, Request
from steadyprompt.providers.fake import FakeProvider

REQUEST = Request(model="claude-haiku-5-5", prompt="x", settings={"max_tokens": 1000})


def make_pool(before: float, after: float, *, tests: int = 20, size: int = 200) -> Pool:
    """One test changes from `before` to `after`. The others stay at `before`."""
    rng = np.random.default_rng(1)

    def answers(rate: float) -> analysis.Bools:
        return rng.permutation(np.arange(size) < round(rate * size))

    names = [f"t{i:02}" for i in range(tests)]
    return {
        "approved": {n: answers(before) for n in names},
        "harmful": {n: answers(after if n == "t00" else before) for n in names},
    }


def test_replay_agrees_with_the_simulation_results() -> None:
    # docs/simulation-results.md: 90% -> 60% is caught 90% of the time with about 68% fewer calls.
    results = analysis.replay(make_pool(0.9, 0.6), "approved", "harmful")
    ours, fixed = results["steadyprompt"], results["Fixed-run"]
    assert ours.detected["t00"] == pytest.approx(0.9015, abs=0.025)
    assert fixed.detected["t00"] == pytest.approx(0.906, abs=0.025)
    assert fixed.calls == 2640
    assert 1 - ours.calls / fixed.calls == pytest.approx(0.677, abs=0.03)


def test_replay_of_an_unchanged_prompt_rarely_raises_alarms() -> None:
    results = analysis.replay(make_pool(0.9, 0.9), "approved", "approved")
    assert results["steadyprompt"].flagged <= 0.06
    assert results["Fixed-run"].flagged <= 0.06


def test_promptverdict_rules() -> None:
    results = analysis.replay(make_pool(1.0, 0.0), "approved", "harmful")
    theirs = results["PromptVerdict's rules"]
    # 6/6 against 0/6 gives p = 1/924, well under 0.025, and one retest costs 12 calls.
    assert theirs.detected["t00"] == 1
    assert theirs.calls == 2 * 3 * 20 + 12
    assert fisher_drop(6, 0, 6) == pytest.approx(1 / 924)
    assert fisher_drop(6, 2, 6) == pytest.approx(0.0303, abs=0.0001)


def test_dependent_answers_are_noticed() -> None:
    rng = np.random.default_rng(2)
    fair = {"approved": {f"t{i}": rng.random(200) < 0.7 for i in range(20)}}
    assert min(analysis.independence(fair)) > 0.01
    sticky = {"approved": {f"t{i}": np.repeat(rng.random(50) < 0.7, 4) for i in range(20)}}
    assert analysis.independence(sticky)[0] < 0.01
    drifting = {
        "approved": {f"t{i}": rng.random(200) < np.linspace(0.9, 0.4, 200) for i in range(20)}
    }
    assert analysis.independence(drifting)[1] < 0.01


@pytest.mark.parametrize(
    ("low", "high", "at_least", "verdict"),
    [
        (0.92, 0.99, True, "Met"),
        (0.5, 0.8, True, "Missed"),
        (0.85, 0.95, True, "Not settled"),
        (0.5, 0.8, False, "Met"),
        (0.92, 0.99, False, "Missed"),
    ],
)
def test_targets_are_only_settled_by_enough_data(
    low: float, high: float, at_least: bool, verdict: str
) -> None:
    assert Finding(0.9, low, high, 0.9, at_least).verdict == verdict


def test_the_planned_runs_can_settle_the_false_alarm_target() -> None:
    for alarms in (0, 1):
        finding = analysis.share(alarms, run.RUNS["approved"], 0.05, at_least=False)
        assert finding is not None
        assert finding.verdict == "Met"


def test_spending_never_passes_the_limit(tmp_path: Path) -> None:
    most = run.cost_ceiling(REQUEST)
    assert most is not None

    async def spend(provider: run.CappedProvider) -> int:
        results = await asyncio.gather(
            *(provider.complete(REQUEST) for _ in range(20)), return_exceptions=True
        )
        assert all(isinstance(r, ProviderError) for r in results)
        return sum("spending limit" not in str(r) for r in results)

    # Failed calls are charged in full, because their real cost is unknown.
    broken = FakeProvider(lambda _: 1.0, error_rate=1)
    first = run.CappedProvider(broken, most * 5.5, tmp_path)
    assert asyncio.run(spend(first)) == 5
    assert first.spent <= most * 5.5
    again = run.CappedProvider(broken, most * 5.5, tmp_path)
    assert again.spent == pytest.approx(first.spent)
    assert asyncio.run(spend(again)) == 0


def test_an_unknown_price_is_refused(tmp_path: Path) -> None:
    provider = run.CappedProvider(FakeProvider(lambda _: 1.0), 100, tmp_path)
    with pytest.raises(ProviderError, match="price"):
        asyncio.run(provider.complete(Request(model="unknown", prompt="x")))


def test_collecting_can_be_resumed(tmp_path: Path) -> None:
    provider = FakeProvider(lambda _: 1.0)
    asyncio.run(run.collect(provider, tmp_path, 1, 4))
    asyncio.run(run.collect(provider, tmp_path, 3, 4))
    rows = [json.loads(line) for line in (tmp_path / "answers.jsonl").read_text().splitlines()]
    assert len(rows) == 3 * 3 * 20
    assert {len(a) for tests in run.read_pool(tmp_path).values() for a in tests.values()} == {3}


def test_live_runs_can_be_resumed(tmp_path: Path) -> None:
    provider = FakeProvider(lambda _: 1.0)
    asyncio.run(run.compare(provider, tmp_path, {"approved": 1}, 8))
    asyncio.run(run.compare(provider, tmp_path, {"approved": 2, "harmful": 1}, 8))
    found = run.read_runs(tmp_path)
    assert (len(found["approved"]), len(found["harmful"])) == (2, 1)


def test_a_local_model_changes_only_the_model_and_settings() -> None:
    claude, local = run.load()[1], run.load("ollama/llama3.2:3b")[1]
    for name in run.VERSIONS:
        assert local[name].template == claude[name].template
        assert local[name].model == "ollama/llama3.2:3b"
        assert local[name].settings == {"max_tokens": 1024}


def test_each_model_keeps_its_own_answers_and_results() -> None:
    assert run.places(run.CLAUDE) == (run.DATA, run.RESULTS)
    data, results = run.places("ollama/llama3.2:3b")
    assert data == run.DATA / "llama3.2-3b"
    assert results.name == "benchmark-results-llama3.2-3b.md"


def test_a_local_benchmark_is_free_and_gives_a_time(tmp_path: Path) -> None:
    model = "ollama/llama3.2:3b"
    free = FakeProvider(lambda _: 1.0)
    provider = run.CappedProvider(free, 0, tmp_path)
    asyncio.run(run.collect(provider, tmp_path, 1, 4, model))
    text = run.estimate(tmp_path, model)
    assert "$0.00" in text
    assert "hours" in text


def test_a_report_without_live_runs_says_what_was_not_measured(tmp_path: Path) -> None:
    model = "ollama/llama3.2:3b"
    asyncio.run(run.collect(FakeProvider(lambda _: 1.0), tmp_path, 5, 4, model))
    text = run.report(tmp_path, model)
    assert model in text
    assert text.count("**Not measured**") == 4


def test_every_suite_message_fits_every_prompt() -> None:
    suite, versions = run.load()
    assert len(suite.tests) == 20
    assert len({v.content_hash for v in versions.values()}) == 3
    assert len({v.model for v in versions.values()}) == 1
