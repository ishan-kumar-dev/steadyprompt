import shutil
import subprocess
from pathlib import Path

import pytest

from steadyprompt.config import ConfigError, load_config
from steadyprompt.versions import render, resolve_versions

SUITE = """
name: s
prompt: prompts/p.yaml
tests:
  - id: one
    vars: {q: "hello {{ x }}"}
    grade: [{type: contains, value: hi}]
"""
PROMPT = """
model: m1
system: Be brief.
template: "Q: {{ q }}"
settings: {max_tokens: 100}
"""


def git(folder: Path, *arguments: str) -> str:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
    return subprocess.run(  # noqa: S603
        ["git", *identity, *arguments],  # noqa: S607
        cwd=folder,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


@pytest.fixture(scope="module")
def repository(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("repository")
    folder = root / "evals"
    (folder / "prompts").mkdir(parents=True)
    (folder / "suite.yaml").write_text(SUITE, encoding="utf-8")
    (folder / "prompts" / "p.yaml").write_text(PROMPT, encoding="utf-8")
    git(root, "init", "-q", "-b", "main")
    git(root, "add", ".")
    git(root, "commit", "-q", "-m", "first")
    return root


@pytest.fixture
def project(repository: Path, tmp_path: Path) -> Path:
    """A fresh copy of the repository for each test."""
    return Path(shutil.copytree(repository, tmp_path / "copy")) / "evals"


def change_prompt(project: Path, old: str, new: str) -> None:
    (project / "prompts" / "p.yaml").write_text(PROMPT.replace(old, new), encoding="utf-8")


def test_baseline_comes_from_git_and_candidate_from_disk(project: Path) -> None:
    change_prompt(project, "Q:", "Question:")
    before = git(project, "status", "--porcelain")
    baseline, candidate = resolve_versions(load_config(project / "suite.yaml"))
    assert baseline.template == "Q: {{ q }}"
    assert candidate.template == "Question: {{ q }}"
    assert baseline.source.startswith("main (")
    assert git(project, "status", "--porcelain") == before


@pytest.mark.parametrize(
    ("old", "new"), [("m1", "m2"), ("100", "200"), ("Be brief.", "Be long."), ("Q:", "A:")]
)
def test_any_change_gives_a_different_hash(project: Path, old: str, new: str) -> None:
    change_prompt(project, old, new)
    baseline, candidate = resolve_versions(load_config(project / "suite.yaml"))
    assert baseline.content_hash != candidate.content_hash


def test_unchanged_versions_share_a_hash(project: Path) -> None:
    baseline, candidate = resolve_versions(load_config(project / "suite.yaml"))
    assert baseline.content_hash == candidate.content_hash


def test_baseline_can_be_overridden(project: Path) -> None:
    git(project, "tag", "v1")
    baseline, _ = resolve_versions(load_config(project / "suite.yaml"), baseline="v1")
    assert baseline.source.startswith("v1 (")


@pytest.mark.parametrize("ref", ["nope", "--output=stolen", ""])
def test_unknown_or_unsafe_refs_are_reported(project: Path, ref: str) -> None:
    with pytest.raises(ConfigError, match="baseline"):
        resolve_versions(load_config(project / "suite.yaml"), baseline=ref)
    assert not (project / "stolen").exists()


def test_prompt_missing_from_the_baseline_is_reported(project: Path) -> None:
    (project / "suite.yaml").write_text(SUITE.replace("p.yaml", "new.yaml"), encoding="utf-8")
    (project / "prompts" / "new.yaml").write_text(PROMPT, encoding="utf-8")
    with pytest.raises(ConfigError, match=r"new\.yaml.*main"):
        resolve_versions(load_config(project / "suite.yaml"))


def test_missing_variables_are_reported_before_a_run(project: Path) -> None:
    change_prompt(project, "{{ q }}", "{{ other }}")
    with pytest.raises(ConfigError, match=r"one.*other"):
        resolve_versions(load_config(project / "suite.yaml"))


@pytest.mark.parametrize("setting", ["model: x", "messages: []", "stream: true"])
def test_settings_the_tool_controls_are_rejected(project: Path, setting: str) -> None:
    change_prompt(project, "{max_tokens: 100}", "{" + setting + "}")
    with pytest.raises(ConfigError, match="settings"):
        resolve_versions(load_config(project / "suite.yaml"))


def test_rendering_does_not_expand_variable_contents(project: Path) -> None:
    config = load_config(project / "suite.yaml")
    _, candidate = resolve_versions(config)
    system, prompt = render(candidate, config.suite.tests[0].variables)
    assert system == "Be brief."
    assert prompt == "Q: hello {{ x }}"


def test_prompt_can_be_outside_the_suite_folder(project: Path) -> None:
    (project.parent / "shared.yaml").write_text(PROMPT, encoding="utf-8")
    git(project.parent, "add", ".")
    git(project.parent, "commit", "-q", "-m", "second")
    (project / "suite.yaml").write_text(
        SUITE.replace("prompts/p.yaml", "../shared.yaml"), encoding="utf-8"
    )
    baseline, candidate = resolve_versions(load_config(project / "suite.yaml"))
    assert baseline.content_hash == candidate.content_hash
