import json
import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from steadyprompt import cli, github
from steadyprompt.providers.fake import FakeProvider

ROOT = Path(__file__).parents[1]
SUITE = """
name: s
prompt: prompt.yaml
tests:
  - {id: "::error::injected", grade: [{type: equals, value: pass}]}
"""


def prompt(text: str) -> str:
    return f"model: claude-haiku-5-5\ntemplate: {text}\n"


def git(folder: Path, *arguments: str) -> str:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
    result = subprocess.run(  # noqa: S603
        ["git", *identity, *arguments],  # noqa: S607
        cwd=folder,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


class Job:
    """A pull request job: a shallow checkout and GitHub's environment variables."""

    def __init__(self, template: Path, folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.origin = folder / "origin"
        self.work = folder / "work"
        self._folder = folder
        self._patch = monkeypatch
        shutil.copytree(template, self.origin)
        self.base = git(self.origin, "rev-parse", "main")

    def commit(self, files: dict[str, str]) -> None:
        for name, text in files.items():
            (self.origin / name).write_text(text, encoding="utf-8")
        git(self.origin, "add", "-A")
        git(self.origin, "commit", "-q", "-m", "x")

    def run(
        self,
        *,
        key: str = "test-key",
        fork: bool = False,
        event: str = "pull_request",
        actor: str = "dev",
        **inputs: str,
    ) -> int:
        source = self.origin.as_uri()
        git(self._folder, "clone", "-q", "--depth=1", "-b", "change", source, "work")
        repository = {"full_name": "someone/fork" if fork else "team/app"}
        payload: dict[str, Any] = {
            "pull_request": {"base": {"sha": self.base}, "head": {"repo": repository}}
        }
        (self._folder / "event.json").write_text(json.dumps(payload), encoding="utf-8")
        variables = {
            "GITHUB_EVENT_NAME": event,
            "GITHUB_EVENT_PATH": str(self._folder / "event.json"),
            "GITHUB_REPOSITORY": "team/app",
            "GITHUB_ACTOR": actor,
            "GITHUB_OUTPUT": str(self._folder / "output"),
            "GITHUB_STEP_SUMMARY": str(self._folder / "summary"),
            "RUNNER_TEMP": str(self._folder),
            "ANTHROPIC_API_KEY": key,
            "STEADYPROMPT_SUITE": "steadyprompt.yaml",
            "STEADYPROMPT_BASELINE": "",
            "STEADYPROMPT_BUDGET": "",
            "STEADYPROMPT_FAIL_ON_INCONCLUSIVE": "false",
            "STEADYPROMPT_STORE_OUTPUTS": "true",
        }
        for name, value in (variables | inputs).items():
            self._patch.setenv(name, value)
        self._patch.chdir(self.work)
        return github.main()

    def read(self, name: str) -> str:
        path = self._folder / name
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        # Markdown escapes punctuation, but a Windows path in the output file must stay as it is.
        return re.sub(r"\\([^a-zA-Z0-9\s])", r"\1", text) if name == "summary" else text


@pytest.fixture(scope="module")
def template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One repository, copied for each test, because git is slow to start on Windows."""
    folder = tmp_path_factory.mktemp("template") / "origin"
    folder.mkdir()
    (folder / "steadyprompt.yaml").write_text(SUITE, encoding="utf-8")
    (folder / "prompt.yaml").write_text(prompt("old"), encoding="utf-8")
    git(folder, "init", "-q", "-b", "main")
    git(folder, "add", "-A")
    git(folder, "commit", "-q", "-m", "x")
    git(folder, "checkout", "-q", "-b", "change")
    return folder


@pytest.fixture
def job(template: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Job:
    return Job(template, tmp_path, monkeypatch)


Use = Callable[[float, float], None]


@pytest.fixture
def use(monkeypatch: pytest.MonkeyPatch) -> Use:
    def choose(old: float, new: float) -> None:
        provider = FakeProvider(lambda r: old if r.prompt == "old" else new)
        monkeypatch.setattr(cli, "make_provider", lambda: provider)

    return choose


@pytest.fixture
def no_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden() -> None:
        raise AssertionError("no calls should be made")

    monkeypatch.setattr(cli, "make_provider", forbidden)


def test_a_regression_fails_the_check(
    job: Job, use: Use, capsys: pytest.CaptureFixture[str]
) -> None:
    use(1, 0)
    job.commit({"prompt.yaml": prompt("new")})
    assert job.run() == 1
    assert "Regression confirmed" in job.read("summary")
    report = Path(job.read("output").strip().removeprefix("report="))
    assert "Regression confirmed" in report.read_text(encoding="utf-8")
    assert "::error title=steadyprompt::Regression confirmed" in capsys.readouterr().out


def test_an_unchanged_prompt_passes_without_calls(job: Job, no_calls: None) -> None:
    job.commit({"other.txt": "x"})
    assert job.run() == 0
    assert "Nothing changed" in job.read("summary")
    assert "report=" not in job.read("output")


def test_a_safe_change_passes(job: Job, use: Use) -> None:
    use(1, 1)
    job.commit({"prompt.yaml": prompt("new")})
    assert job.run() == 0
    assert "No regression detected" in job.read("summary")


@pytest.mark.parametrize("options", [{"fork": True}, {"actor": "dependabot[bot]"}])
def test_pull_requests_without_secrets_are_skipped_and_explained(
    options: dict[str, Any], job: Job, no_calls: None, capsys: pytest.CaptureFixture[str]
) -> None:
    job.commit({"prompt.yaml": prompt("new")})
    assert job.run(key="", **options) == 0
    assert "Not checked" in job.read("summary")
    assert "::warning" in capsys.readouterr().out


def test_a_missing_key_fails_in_your_own_repository(job: Job, no_calls: None) -> None:
    job.commit({"prompt.yaml": prompt("new")})
    assert job.run(key="") == 2
    assert "anthropic-api-key" in job.read("summary")


def test_pull_request_target_is_refused(job: Job, no_calls: None) -> None:
    job.commit({"prompt.yaml": prompt("new")})
    assert job.run(event="pull_request_target") == 2
    assert "pull_request_target" in job.read("summary")


def test_a_new_prompt_has_nothing_to_compare_with(job: Job, no_calls: None) -> None:
    job.commit(
        {
            "added.yaml": prompt("new"),
            "steadyprompt.yaml": SUITE.replace("prompt.yaml", "added.yaml"),
        }
    )
    assert job.run() == 0
    assert "Not checked" in job.read("summary")
    assert "added.yaml" in job.read("summary")


def test_a_named_baseline_is_fetched(job: Job, use: Use) -> None:
    use(1, 0)
    job.commit({"prompt.yaml": prompt("new")})
    assert job.run(event="workflow_dispatch", STEADYPROMPT_BASELINE="main") == 1


def test_a_baseline_file_is_respected(job: Job, use: Use) -> None:
    use(1, 0)
    job.commit(
        {
            "approved.yaml": prompt("old"),
            "prompt.yaml": prompt("new"),
            "steadyprompt.yaml": SUITE + "baseline: {path: approved.yaml}\n",
        }
    )
    assert job.run() == 1
    assert "approved" in job.read("summary")


@pytest.mark.parametrize("ref", ["nope", "--upload-pack=x", "+main:refs/heads/x"])
def test_a_bad_baseline_is_explained(ref: str, job: Job, no_calls: None) -> None:
    job.commit({"prompt.yaml": prompt("new")})
    assert job.run(STEADYPROMPT_BASELINE=ref) == 2
    assert "baseline" in job.read("summary")


def test_a_full_history_is_not_cut_short(job: Job, use: Use) -> None:
    use(1, 1)
    job.commit({"prompt.yaml": prompt("new")})
    git(job.origin, "clone", "-q", "-b", "change", job.origin.as_uri(), str(job.origin / "full"))
    commit = github.find_commit("main", job.origin / "full")
    assert commit == job.base
    assert git(job.origin / "full", "rev-parse", "--is-shallow-repository") == "false"


def test_options_are_passed_on(job: Job, use: Use) -> None:
    use(1, 1)
    job.commit({"prompt.yaml": prompt("new")})
    options = {
        "STEADYPROMPT_BUDGET": "2",
        "STEADYPROMPT_FAIL_ON_INCONCLUSIVE": "true",
        "STEADYPROMPT_STORE_OUTPUTS": "false",
    }
    assert job.run(**options) == 3


def test_a_bad_option_is_an_error_not_a_crash(job: Job, no_calls: None) -> None:
    job.commit({"prompt.yaml": prompt("new")})
    assert job.run(STEADYPROMPT_BUDGET="lots") == 2
    assert "log" in job.read("summary")


def test_output_cannot_issue_workflow_commands(
    job: Job, use: Use, capsys: pytest.CaptureFixture[str]
) -> None:
    use(1, 0)
    job.commit({"prompt.yaml": prompt("new")})
    job.run()
    lines = capsys.readouterr().out.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("::stop-commands::"))
    token = lines[start].removeprefix("::stop-commands::")
    end = lines.index(f"::{token}::")
    assert len(token) >= 32
    assert any("injected" in line for line in lines[start:end])
    outside = lines[:start] + lines[end + 1 :]
    assert all(line.startswith("::error title=steadyprompt::") for line in outside if line)


def test_action_file_matches_the_code() -> None:
    action = yaml.safe_load((ROOT / "action.yml").read_text(encoding="utf-8"))
    steps = action["runs"]["steps"]
    for step in steps:
        if "uses" in step:
            assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", step["uses"])
        # Values from a workflow go through the environment, never into a script.
        assert "${{" not in step.get("run", "")
        assert step.get("shell", "bash") == "bash"
    check = next(step for step in steps if step.get("id") == "check")
    read = set(re.findall(r'"(STEADYPROMPT_\w+)"', Path(github.__file__).read_text("utf-8")))
    assert {name for name in check["env"] if name.startswith("STEADYPROMPT_")} == read
    used = set(re.findall(r"inputs\.([\w-]+)", json.dumps(steps)))
    assert used == set(action["inputs"])
