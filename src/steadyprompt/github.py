"""Runs a comparison inside a GitHub Actions job. Started by action.yml.

Suite files, prompts and model output may come from an untrusted pull request, so nothing
they contain may act as a git option or as a command to GitHub.
"""

import json
import os
import re
import secrets
import sys
import tempfile
from pathlib import Path
from typing import Any

from steadyprompt import cli
from steadyprompt.config import ConfigError, load_config
from steadyprompt.reporters.markdown import plain
from steadyprompt.versions import MissingBaselineError, resolve_versions, run_git

_PROBLEMS = {
    cli.Exit.REGRESSED: "Regression confirmed. The job summary lists the tests that got worse.",
    cli.Exit.USAGE: "steadyprompt could not start. The log says what to fix.",
    cli.Exit.INCONCLUSIVE: "Some tests are still unclear. The job summary lists them.",
    cli.Exit.NOT_COMPLETED: "The run could not be completed. The log says why.",
}


class _Skip(Exception):
    """Nothing can be compared, and that is not the pull request's fault."""


def _annotate(level: str, message: str) -> None:
    message = message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    print(f"::{level} title=steadyprompt::{message}", flush=True)


def _append(variable: str, text: str) -> None:
    with Path(os.environ[variable]).open("a", encoding="utf-8", newline="\n") as file:
        file.write(text)


def _event() -> dict[str, Any]:
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
    return event if isinstance(event, dict) else {}


def _target_commit(event: dict[str, Any]) -> str | None:
    """The commit that a pull request or merge queue entry would be merged into."""
    if "pull_request" in event:
        return str(event["pull_request"]["base"]["sha"])
    if "merge_group" in event:
        return str(event["merge_group"]["base_sha"])
    return None


def find_commit(ref: str, folder: Path) -> str:
    """The commit for `ref`, fetched if needed. Jobs usually have only the newest commit."""

    def known(name: str) -> str | None:
        found = run_git(
            folder, "rev-parse", "--verify", "--quiet", "--end-of-options", name + "^{commit}"
        )
        return found.strip() if found else None

    if ref.startswith(("-", "+")) or ":" in ref:
        raise ConfigError(f"baseline: {ref!r} is not a branch, tag or commit")
    if re.fullmatch(r"[0-9a-f]{40}", ref) and known(ref):
        return ref
    # Asking for one commit would cut short a full history, so only do so in a shallow copy.
    shallow = (run_git(folder, "rev-parse", "--is-shallow-repository") or "").strip() == "true"
    depth = ["--depth=1"] if shallow else []
    options = ["--quiet", "--no-tags", "--no-recurse-submodules", *depth]
    fetched = run_git(folder, "fetch", *options, "--end-of-options", "origin", ref)
    commit = known("FETCH_HEAD") if fetched is not None else known(f"origin/{ref}") or known(ref)
    if commit is None:
        raise ConfigError(
            f"baseline: {ref!r} could not be fetched. Check the name, and that actions/checkout "
            "runs first. If it uses persist-credentials: false, also set fetch-depth: 0."
        )
    return commit


def _without_secrets(event: dict[str, Any]) -> bool:
    """GitHub gives no secrets to pull requests from forks or from Dependabot."""
    if os.environ["GITHUB_ACTOR"] == "dependabot[bot]":
        return True
    if "pull_request" not in event:
        return False
    source = event["pull_request"]["head"]["repo"]  # None when the fork was deleted
    return source is None or source["full_name"] != os.environ["GITHUB_REPOSITORY"]


def _arguments(report: Path) -> list[str]:
    """The `steadyprompt run` command for this job."""
    if os.environ["GITHUB_EVENT_NAME"] == "pull_request_target":
        raise ConfigError(
            "pull_request_target is not supported, because it gives your API key to code from "
            "forks. Use the pull_request event."
        )
    event = _event()
    suite = os.environ["STEADYPROMPT_SUITE"]
    config = load_config(Path(suite))
    ref = os.environ["STEADYPROMPT_BASELINE"] or None
    if ref is None and config.baseline_path is None:
        ref = _target_commit(event) or config.baseline_ref
    commit = find_commit(ref, config.path.parent) if ref else None
    try:
        approved, changed = resolve_versions(config, commit)
    except MissingBaselineError as error:
        raise _Skip(
            f"This prompt is new, so there is nothing to compare it with. {error}"
        ) from None
    if approved.content_hash != changed.content_hash and not os.environ.get("ANTHROPIC_API_KEY"):
        if _without_secrets(event):
            raise _Skip(
                "The prompt changed, but GitHub does not share the API key with pull requests "
                "from forks or Dependabot. A maintainer can push the change to a branch in this "
                "repository to test it."
            )
        raise ConfigError("the anthropic-api-key input is empty. Add the key as a secret.")
    arguments = ["run", "--html", str(report), "--markdown", os.environ["GITHUB_STEP_SUMMARY"]]
    if commit:
        arguments += ["--baseline", commit]
    if budget := os.environ["STEADYPROMPT_BUDGET"]:
        arguments += ["--budget", budget]
    if os.environ["STEADYPROMPT_FAIL_ON_INCONCLUSIVE"] == "true":
        arguments.append("--fail-on-inconclusive")
    if os.environ["STEADYPROMPT_STORE_OUTPUTS"] != "true":
        arguments.append("--no-store-outputs")
    return [*arguments, "--", suite]


def _run(arguments: list[str]) -> int:
    # GitHub obeys lines that start with "::". Turn that off while untrusted text is printed.
    token = secrets.token_hex(16)
    print(f"::stop-commands::{token}", flush=True)
    try:
        cli.main(arguments)
        code = 0
    except SystemExit as stopped:
        code = stopped.code if isinstance(stopped.code, int) else int(bool(stopped.code))
    finally:
        sys.stderr.flush()
        print(f"\n::{token}::", flush=True)
    return code


def main() -> int:
    os.environ.setdefault("GIT_TERMINAL_PROMPT", "0")
    summary = Path(os.environ["GITHUB_STEP_SUMMARY"])
    report = Path(tempfile.mkdtemp(dir=os.environ["RUNNER_TEMP"])) / "steadyprompt-report.html"
    try:
        arguments = _arguments(report)
    except _Skip as skipped:
        _append("GITHUB_STEP_SUMMARY", f"### ? Not checked\n\n{plain(str(skipped))}\n")
        _annotate("warning", f"Not checked. {skipped}")
        return cli.Exit.OK
    except ConfigError as error:
        _append("GITHUB_STEP_SUMMARY", f"### ! Could not start\n\n{plain(str(error))}\n")
        _annotate("error", str(error))
        return cli.Exit.USAGE
    code = _run(arguments)
    if report.exists():
        _append("GITHUB_OUTPUT", f"report={report}\n")
    if problem := _PROBLEMS.get(cli.Exit(code)):
        _annotate("error", problem)
        if not summary.exists() or not summary.stat().st_size:
            _append("GITHUB_STEP_SUMMARY", f"### ! {problem}\n")
    return code


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    sys.exit(main())
