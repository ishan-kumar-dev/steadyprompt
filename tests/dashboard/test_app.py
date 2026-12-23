import json
import re
import sqlite3
from datetime import UTC, datetime, timedelta
from html import unescape
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient

from steadyprompt.dashboard.app import PAGE_SIZE, create_app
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
from steadyprompt.reporters.html import to_html
from steadyprompt.reporters.json import to_json
from steadyprompt.store import SCHEMA_VERSION, Store

START = datetime(2026, 12, 1, 9, 30, tzinfo=UTC)
HOSTILE = '"><script>alert(1)</script>&/?#'
OLD = PromptVersion(template="old", model="m-1", source="main (abc1234)")
NEW = PromptVersion(template="new", model="m-1", source="working tree")


def make_run(
    number: int = 0,
    *,
    suite: str = "triage",
    tests: tuple[str, ...] = ("refund", "login"),
    verdict: Verdict = Verdict.NO_REGRESSION,
    message: str = "hello",
    **changes: Any,
) -> Run:
    grader = Grader(type="contains", options={"value": "yes"})
    cases = tuple(TestCase(id=t, variables={"message": message}, graders=(grader,)) for t in tests)
    results = tuple(
        TestResult(
            test_id=t,
            baseline=Counts(passes=24, runs=25),
            candidate=Counts(passes=10, runs=25),
            verdict=verdict,
            interval=Interval(low=-0.7, high=-0.2),
            stopping_reason="decided",
        )
        for t in tests
    )
    fields: dict[str, Any] = {
        "id": f"run-{number}",
        "started_at": START + timedelta(hours=number),
        "status": RunStatus.COMPLETED,
        "suite": Suite(name=suite, tests=cases),
        "baseline": OLD,
        "candidate": NEW,
        "results": results,
        "calls": 100,
        "cost_usd": 0.5,
        "tool_version": "0.1.0",
    }
    return Run(**(fields | changes))


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / ".steadyprompt" / "runs.db"


def save(path: Path, *runs: Run) -> None:
    with Store(path) as store:
        for run in runs:
            store.save_run(run)


def client(path: Path, host: str = "127.0.0.1:8340") -> TestClient:
    return TestClient(create_app(path), base_url=f"http://{host}")


def words(html: str) -> str:
    """The visible text, on one line."""
    body = re.sub(r"<(style|script)\b.*?</\1>", " ", html, flags=re.S)
    return " ".join(unescape(re.sub(r"<[^>]+>", " ", body)).split())


@pytest.mark.parametrize("host", ["127.0.0.1:8340", "localhost:8340"])
def test_local_hosts_are_served(path: Path, host: str) -> None:
    assert client(path, host).get("/").status_code == 200


@pytest.mark.parametrize("host", ["evil.example", "127.0.0.1.evil.example", "testserver"])
def test_other_hosts_are_refused(path: Path, host: str) -> None:
    # Otherwise a website could point its own name at this computer and read the prompts.
    save(path, make_run())
    response = client(path, host).get("/")
    assert response.status_code == 400
    assert "triage" not in response.text


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
@pytest.mark.parametrize("url", ["/", "/runs/run-0", "/test?suite=triage&name=refund"])
def test_nothing_can_be_written(path: Path, method: str, url: str) -> None:
    save(path, make_run())
    assert client(path).request(method, url).status_code == 405


@pytest.mark.parametrize("url", ["/docs", "/redoc", "/openapi.json"])
def test_framework_pages_are_off(path: Path, url: str) -> None:
    assert client(path).get(url).status_code == 404


@pytest.mark.parametrize("url", ["/", "/runs/run-0", "/runs/missing", "/nowhere"])
def test_every_page_is_locked_down(path: Path, url: str) -> None:
    save(path, make_run())
    headers = client(path).get(url).headers
    policy = headers["content-security-policy"]
    assert "default-src 'none'" in policy
    assert "frame-ancestors 'none'" in policy
    assert "'unsafe-inline'" not in policy.split("script-src")[1].split(";")[0]
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["cache-control"] == "no-store"
    assert headers["referrer-policy"] == "no-referrer"
    assert headers["cross-origin-resource-policy"] == "same-origin"


def test_viewing_changes_nothing(path: Path) -> None:
    save(path, make_run())
    before = path.read_bytes()
    for url in ("/", "/runs/run-0", "/test?suite=triage&name=refund"):
        assert client(path).get(url).status_code == 200
    assert path.read_bytes() == before


def test_no_runs_yet_says_what_to_do(path: Path) -> None:
    response = client(path).get("/")
    assert response.status_code == 200
    assert "steadyprompt run" in words(response.text)
    assert not path.parent.exists()


def test_runs_appear_without_restarting(path: Path) -> None:
    browser = client(path)
    browser.get("/")
    save(path, make_run())
    assert "/runs/run-0" in browser.get("/").text


def test_runs_are_listed_newest_first(path: Path) -> None:
    save(path, make_run(1), make_run(2, verdict=Verdict.REGRESSED, cost_usd=None))
    page = client(path).get("/").text
    assert page.index("/runs/run-2") < page.index("/runs/run-1")
    text = words(page)
    for expected in (
        "Regression confirmed",
        "2 of 2 tests got worse.",
        "No regression detected",
        "main (abc1234)",
        "working tree",
        "Cost unknown",
        "$0.50",
        "01 December 2026, 11:30 UTC",
    ):
        assert expected in text


def test_runs_can_be_filtered_by_suite(path: Path) -> None:
    save(path, make_run(1), make_run(2, suite=HOSTILE))
    page = client(path).get("/").text
    assert f"/?suite={quote(HOSTILE, safe='')}" in unescape(page)
    filtered = client(path).get("/", params={"suite": HOSTILE}).text
    assert "/runs/run-2" in filtered
    assert "/runs/run-1" not in filtered
    assert 'aria-current="true"' in filtered


def test_an_unknown_suite_is_explained(path: Path) -> None:
    save(path, make_run())
    assert "No runs of this suite" in words(client(path).get("/?suite=gone").text)


def test_long_history_is_split_into_pages(path: Path) -> None:
    save(path, *(make_run(n, tests=("a",)) for n in range(PAGE_SIZE + 1)))
    first, second = (client(path).get(f"/?page={n}").text for n in (1, 2))
    assert first.count('href="/runs/') == PAGE_SIZE
    assert second.count('href="/runs/') == 1
    assert "Older runs" in words(first)
    assert "Newer runs" not in words(first)
    assert "Newer runs" in words(second)
    assert "Older runs" not in words(second)


@pytest.mark.parametrize("url", ["/?page=0", "/?page=x", "/?page=99999999999999999999", "/test"])
def test_bad_addresses_get_a_readable_page(path: Path, url: str) -> None:
    save(path, make_run())
    response = client(path).get(url)
    assert response.status_code == 400
    assert response.headers["content-type"].startswith("text/html")
    assert "All runs" in words(response.text)


@pytest.mark.parametrize("verdict", list(Verdict))
def test_verdicts_match_the_json(path: Path, verdict: Verdict) -> None:
    run = make_run(verdict=verdict)
    save(path, run)
    assert {t["verdict"] for t in json.loads(to_json(run))["run"]["results"]} == {verdict.value}
    page = client(path).get("/runs/run-0").text
    history = client(path).get("/test?suite=triage&name=refund").text
    report = to_html(run, [])
    shown = re.findall(r'<span class="state tone">.*?</svg> (.*?)</span>', report)
    assert re.findall(r'<span class="state tone">.*?</svg> (.*?)</span>', page) == shown
    assert re.findall(r'<span class="state tone">.*?</svg> (.*?)</span>', history) == shown[:1]


def test_run_page_shows_outputs_and_links_to_history(path: Path) -> None:
    save(path, make_run(tests=("a&b",)))
    with Store(path) as store:
        store.add_sample(
            "run-0",
            Sample(
                test_id="a&b",
                version=VersionRole.CANDIDATE,
                output="<b>oops</b>",
                passed=False,
                grader_detail="no match",
            ),
        )
    page = client(path).get("/runs/run-0").text
    assert "&lt;b&gt;oops&lt;/b&gt;" in page
    assert "/test?suite=triage&amp;name=a%26b" in page
    assert "All runs" in words(page)


def test_a_run_without_an_end_is_not_called_interrupted(path: Path) -> None:
    # It may still be going: the store looks the same in both cases.
    save(path, make_run(status=RunStatus.RUNNING, results=()))
    for url in ("/", "/runs/run-0"):
        text = words(client(path).get(url).text)
        assert "Not finished" in text
        assert "Run interrupted" not in text
        # It may have spent money already, but the total is only saved at the end.
        assert "$0.00" not in text
    assert "No results have been saved" in text
    assert "Find a test" not in text


def test_runs_can_be_read_while_another_is_being_written(path: Path) -> None:
    with Store(path) as writing:
        writing.save_run(make_run(1))
        assert "/runs/run-1" in client(path).get("/").text
        writing.save_run(make_run(2))
        assert "/runs/run-2" in client(path).get("/").text


def test_missing_runs_and_tests_are_explained(path: Path) -> None:
    save(path, make_run())
    for url in ("/runs/gone", "/test?suite=triage&name=gone", "/nowhere"):
        response = client(path).get(url)
        assert response.status_code == 404
        assert "All runs" in words(response.text)


def test_history_covers_one_test_of_one_suite(path: Path) -> None:
    save(
        path,
        make_run(1),
        make_run(2, tests=("login",)),
        make_run(3, suite="other"),
        make_run(4, verdict=Verdict.REGRESSED),
        make_run(5, status=RunStatus.RUNNING, results=()),
    )
    page = client(path).get("/test?suite=triage&name=refund").text
    assert re.findall(r"/runs/(run-\d)", page) == ["run-4", "run-1"]
    assert "96% → to 40%" in words(page)


def test_history_marks_runs_from_before_the_test_was_edited(path: Path) -> None:
    save(path, make_run(1, message="old words"), make_run(2, message="new words"))
    page = client(path).get("/test?suite=triage&name=refund").text
    assert words(page).count("Test was different") == 1
    assert page.index("run-2") < page.index("Test was different")


def test_hostile_text_stays_text(path: Path) -> None:
    source = OLD.model_copy(update={"source": HOSTILE})
    save(path, make_run(suite=HOSTILE, tests=(HOSTILE,), baseline=source))
    browser = client(path)
    pages = [
        browser.get("/"),
        browser.get("/runs/run-0"),
        browser.get("/test", params={"suite": HOSTILE, "name": HOSTILE}),
        browser.get("/runs/" + quote(HOSTILE, safe="")),
        browser.get("/", params={"suite": HOSTILE + "x"}),
    ]
    for page in pages:
        assert "<script>alert" not in page.text


def test_a_newer_or_broken_store_is_explained(path: Path) -> None:
    save(path, make_run())
    connection = sqlite3.connect(path)
    connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    connection.close()
    response = client(path).get("/")
    assert response.status_code == 500
    assert "newer version of steadyprompt" in words(response.text)

    broken = path.with_name("broken.db")
    broken.write_bytes(b"not a database" * 100)
    response = client(broken).get("/")
    assert response.status_code == 500
    assert "could not be read" in words(response.text)
