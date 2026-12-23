import io
import json
import os
from collections.abc import Callable
from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner, Result

from steadyprompt import cli
from steadyprompt.providers.base import Completion, ProviderError, Request
from steadyprompt.providers.fake import FakeProvider
from steadyprompt.runner import Progress

SUITE = """
name: s
prompt: new.yaml
baseline: {path: old.yaml}
tests:
  - {id: one, grade: [{type: equals, value: pass}]}
  - {id: two, grade: [{type: equals, value: pass}]}
"""

Use = Callable[[object], None]


@pytest.fixture(autouse=True)
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "steadyprompt.yaml").write_text(SUITE, encoding="utf-8")
    (tmp_path / "old.yaml").write_text("model: claude-haiku-5-5\ntemplate: old\n", encoding="utf-8")
    (tmp_path / "new.yaml").write_text("model: claude-haiku-5-5\ntemplate: new\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def use(monkeypatch: pytest.MonkeyPatch) -> Use:
    return lambda provider: monkeypatch.setattr(cli, "make_provider", lambda: provider)


def run(*arguments: str) -> Result:
    return CliRunner().invoke(cli.app, list(arguments), env={"COLUMNS": "120"})


def rates(old: float, new: float, **options: float) -> FakeProvider:
    return FakeProvider(lambda r: old if r.prompt == "old" else new, seed=1, **options)  # type: ignore[arg-type]


def test_run_passes_when_nothing_got_worse(use: Use) -> None:
    use(rates(1, 1))
    result = run("run")
    assert result.exit_code == 0, result.output
    assert "NO REGRESSION DETECTED" in result.output


def test_run_fails_on_a_regression(use: Use) -> None:
    use(rates(1, 0))
    result = run("run")
    assert result.exit_code == 1, result.output
    assert "2 of 2 tests got worse" in result.output


def test_inconclusive_warns_unless_told_to_fail(use: Use) -> None:
    use(rates(1, 1))
    assert run("run", "--budget", "4").exit_code == 0
    assert run("run", "--budget", "4", "--fail-on-inconclusive").exit_code == 3


def test_config_errors_exit_with_two(folder: Path) -> None:
    (folder / "steadyprompt.yaml").write_text("name: s", encoding="utf-8")
    for command in ("run", "check"):
        result = run(command)
        assert result.exit_code == 2
        assert "prompt" in result.stderr
        assert "Traceback" not in result.output


def test_api_failures_exit_with_four(use: Use) -> None:
    use(rates(1, 1, error_rate=1))
    result = run("run")
    assert result.exit_code == 4
    assert "RUN INCOMPLETE" in result.output


def test_a_missing_key_says_how_to_fix_it(monkeypatch: pytest.MonkeyPatch, folder: Path) -> None:
    for name in list(os.environ):
        if name.startswith("ANTHROPIC_"):
            monkeypatch.delenv(name)
    for name in ("HOME", "USERPROFILE", "APPDATA"):
        monkeypatch.setenv(name, str(folder))
    result = run("run")
    assert result.exit_code == 4
    line = next(line for line in result.output.splitlines() if "ANTHROPIC_API_KEY" in line)
    assert "ant auth login" in line


def test_the_estimate_appears_before_any_call(use: Use, capsys: pytest.CaptureFixture[str]) -> None:
    printed_before: list[bool] = []

    class Watching:
        async def complete(self, request: Request) -> Completion:
            printed_before.append(estimates > 0)
            raise ProviderError("stop", fatal=True)

    estimates = 0
    original = cli.print_estimate

    def counted(*arguments: object) -> None:
        nonlocal estimates
        original(*arguments)  # type: ignore[arg-type]
        estimates += 1

    use(Watching())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cli, "print_estimate", counted)
        result = run("run")
    assert "At most" in result.output
    assert printed_before
    assert all(printed_before)


def test_check_makes_no_calls_and_shows_the_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden() -> None:
        raise AssertionError("check must not create a provider")

    monkeypatch.setattr(cli, "make_provider", forbidden)
    result = run("check")
    assert result.exit_code == 0, result.output
    assert "2 tests" in result.output
    assert "At most" in result.output
    assert "$" in result.output


def test_check_says_that_a_local_model_is_free(folder: Path) -> None:
    for name in ("old", "new"):
        (folder / f"{name}.yaml").write_text(
            f"model: ollama/m\ntemplate: {name}\n", encoding="utf-8"
        )
    result = run("check")
    assert result.exit_code == 0, result.output
    assert "free, because the model runs on this computer" in result.output
    assert "$" not in result.output


def test_a_small_budget_warns_about_detection() -> None:
    generous = run("check")
    assert "Warning" not in generous.output
    tight = run("check", "--budget", "60")
    assert tight.exit_code == 0
    assert "Warning" in tight.output
    assert "30-point drop" in tight.output


def test_an_unchanged_prompt_costs_nothing(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (folder / "new.yaml").write_text((folder / "old.yaml").read_text(), encoding="utf-8")

    def forbidden() -> None:
        raise AssertionError("no calls are needed")

    monkeypatch.setattr(cli, "make_provider", forbidden)
    result = run("run", "--json", "out.json")
    assert result.exit_code == 0, result.output
    assert "Nothing has changed" in result.output
    assert json.loads((folder / "out.json").read_text())["outcome"] == "unchanged"


def test_an_unchanged_prompt_can_still_be_run(folder: Path, use: Use) -> None:
    (folder / "new.yaml").write_text((folder / "old.yaml").read_text(), encoding="utf-8")
    use(rates(1, 1))
    assert "NO REGRESSION DETECTED" in run("run", "--force").output


def test_json_can_be_written_to_a_file_or_standard_output(use: Use, folder: Path) -> None:
    use(rates(1, 0))
    assert run("run", "--json", "out.json").exit_code == 1
    assert json.loads((folder / "out.json").read_text(encoding="utf-8"))["outcome"] == "regressed"
    piped = run("run", "--json", "-")
    assert json.loads(piped.stdout)["outcome"] == "regressed"
    assert "REGRESSION CONFIRMED" in piped.stderr


def test_report_rebuilds_the_result_from_the_store(use: Use) -> None:
    use(rates(1, 0))
    run("run")
    latest = run("report")
    assert latest.exit_code == 0, latest.output
    assert "REGRESSION CONFIRMED" in latest.output
    assert "equals: output does not equal 'pass'" in latest.output
    run_id = json.loads(run("report", "--json", "-").stdout)["run"]["id"]
    assert run("report", run_id).exit_code == 0


@pytest.mark.parametrize("arguments", [["report"], ["report", "nope"]])
def test_report_explains_a_missing_run(arguments: list[str]) -> None:
    result = run(*arguments)
    assert result.exit_code == 2
    assert "Traceback" not in result.output
    assert not Path(".steadyprompt").exists()


def test_outputs_can_be_left_out(use: Use) -> None:
    use(rates(1, 0))
    run("run", "--no-store-outputs")
    assert "not stored" in run("report").output


def test_progress_is_plain_lines_when_not_interactive(use: Use) -> None:
    use(rates(1, 0))
    result = run("run")
    assert "2 of 2 tests decided" in result.output
    assert "\x1b" not in result.output


def test_init_creates_a_suite_that_passes_check(tmp_path: Path) -> None:
    target = tmp_path / "fresh"
    result = run("init", str(target))
    assert result.exit_code == 0, result.output
    os.chdir(target)
    checked = run("check")
    assert checked.exit_code == 0, checked.output
    assert ".steadyprompt/" in (target / ".gitignore").read_text()


def test_init_never_overwrites_files(folder: Path) -> None:
    before = (folder / "steadyprompt.yaml").read_text()
    result = run("init")
    assert result.exit_code == 2
    assert "already exists" in result.stderr
    assert (folder / "steadyprompt.yaml").read_text() == before
    assert not (folder / "prompts").exists()


def test_init_adds_to_an_existing_gitignore(tmp_path: Path) -> None:
    target = tmp_path / "fresh"
    target.mkdir()
    (target / ".gitignore").write_text("dist/", encoding="utf-8")
    run("init", str(target))
    assert (target / ".gitignore").read_text(encoding="utf-8") == "dist/\n.steadyprompt/\n"


def test_a_crash_is_never_mistaken_for_a_regression(monkeypatch: pytest.MonkeyPatch) -> None:
    def crash(_: object) -> None:
        raise RuntimeError("bug")

    monkeypatch.setattr(cli, "app", crash)
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert stopped.value.code == 4


@pytest.mark.parametrize("encoding", ["ascii", "cp1252"])
def test_live_progress_works_on_limited_terminals(
    encoding: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CI", raising=False)
    stream = io.TextIOWrapper(io.BytesIO(), encoding=encoding)
    console = Console(file=stream, force_terminal=True, legacy_windows=False)
    with cli._progress(console) as reports:
        reports.append(Progress(calls=1, cost_usd=0.5, decided=0, tests=1))


def test_html_can_be_written_by_run_and_report(use: Use, folder: Path) -> None:
    use(rates(1, 0))
    result = run("run", "--html", "a.html")
    assert result.exit_code == 1, result.output
    assert "a.html" in result.output
    assert run("report", "--html", "b.html").exit_code == 0
    first, second = ((folder / f).read_text(encoding="utf-8") for f in ("a.html", "b.html"))
    assert "Regression confirmed" in first
    assert first == second


@pytest.mark.parametrize("option", ["--html", "--json"])
def test_an_unwritable_target_is_caught_before_spending(
    option: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden() -> None:
        raise AssertionError("no calls should be made")

    monkeypatch.setattr(cli, "make_provider", forbidden)
    result = run("run", option, "missing/out.file")
    assert result.exit_code == 2
    assert "missing" in result.stderr


def test_an_unchanged_prompt_says_no_html_was_written(folder: Path) -> None:
    (folder / "new.yaml").write_text((folder / "old.yaml").read_text(), encoding="utf-8")
    result = run("run", "--html", "out.html")
    assert result.exit_code == 0
    assert "no HTML report" in result.output
    assert not (folder / "out.html").exists()


def test_markdown_can_be_written(use: Use, folder: Path) -> None:
    use(rates(1, 0))
    run("run", "--markdown", "out.md")
    assert "Regression confirmed" in (folder / "out.md").read_text(encoding="utf-8")
    (folder / "new.yaml").write_text((folder / "old.yaml").read_text(), encoding="utf-8")
    run("run", "--markdown", "out.md")
    assert "Nothing changed" in (folder / "out.md").read_text(encoding="utf-8")
