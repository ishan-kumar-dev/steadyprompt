import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from steadyprompt.models import (
    Counts,
    Grader,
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
from steadyprompt.store import Store, StoreError

VERSION = PromptVersion(template="t", model="m", source="main")
RUN = Run(
    id="run1",
    started_at=datetime(2026, 12, 23, tzinfo=UTC),
    suite=Suite(
        name="s",
        tests=(TestCase(id="t", graders=(Grader(type="contains", options={"value": "x"}),)),),
    ),
    baseline=VERSION,
    candidate=VERSION,
    tool_version="0.1.0",
)
SAMPLE = Sample(
    test_id="t",
    version=VersionRole.BASELINE,
    output="private text",
    passed=True,
    grader_detail="contains 'private'",
    input_tokens=5,
    cost_usd=0.01,
)
ERROR = Sample(test_id="t", version=VersionRole.CANDIDATE, error="timeout")


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / ".steadyprompt" / "runs.db"


def test_a_finished_run_round_trips(path: Path) -> None:
    counts = Counts(passes=1, runs=1)
    result = TestResult(test_id="t", baseline=counts, candidate=counts, verdict=Verdict.IMPROVED)
    finished = RUN.model_copy(update={"status": RunStatus.COMPLETED, "results": (result,)})
    with Store(path) as store:
        store.save_run(RUN)
        store.add_sample("run1", SAMPLE)
        store.add_sample("run1", ERROR)
        store.save_run(finished)
    with Store(path) as store:
        assert store.get_run("run1") == finished
        assert store.samples("run1") == (SAMPLE, ERROR)
        assert store.run_ids() == ("run1",)


def test_an_interrupted_run_keeps_finished_samples(path: Path) -> None:
    store = Store(path)
    store.save_run(RUN)
    store.add_sample("run1", SAMPLE)
    # No close: a second connection sees what a crash would leave behind.
    with Store(path) as other:
        assert other.get_run("run1").status is RunStatus.RUNNING
        assert other.samples("run1") == (SAMPLE,)
    store.close()


def test_outputs_can_be_left_out(path: Path) -> None:
    with Store(path, store_outputs=False) as store:
        store.save_run(RUN)
        store.add_sample("run1", SAMPLE)
        (kept,) = store.samples("run1")
    assert kept.passed is True
    assert kept.output is None
    assert kept.grader_detail is None
    assert b"private" not in b"".join(f.read_bytes() for f in path.parent.iterdir())


def test_unknown_run_is_reported(path: Path) -> None:
    with Store(path) as store, pytest.raises(StoreError, match="nope"):
        store.get_run("nope")


def test_samples_need_a_known_run(path: Path) -> None:
    with Store(path) as store, pytest.raises(sqlite3.IntegrityError):
        store.add_sample("nope", SAMPLE)


def test_schema_version_is_recorded_and_checked(path: Path) -> None:
    Store(path).close()
    connection = sqlite3.connect(path)
    assert connection.execute("PRAGMA user_version").fetchone()[0] == 1
    connection.execute("PRAGMA user_version = 99")
    connection.close()
    with pytest.raises(StoreError, match="newer"):
        Store(path)


def test_new_store_folder_is_ignored_by_git(path: Path) -> None:
    Store(path).close()
    assert (path.parent / ".gitignore").read_text() == "*\n"
