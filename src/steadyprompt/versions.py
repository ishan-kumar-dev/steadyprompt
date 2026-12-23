"""Finds the baseline and candidate prompts, from git or from files."""

import os
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from jinja2 import StrictUndefined, TemplateError
from jinja2.sandbox import SandboxedEnvironment
from pydantic import ValidationError

from steadyprompt.config import Config, ConfigError, describe, parse_yaml, read_text
from steadyprompt.models import PromptVersion, Suite


class MissingBaselineError(ConfigError):
    """The prompt is new, so the baseline does not have it."""


# Request fields the tool sets itself.
_RESERVED_SETTINGS = {"model", "messages", "stream", "system"}

# Plain text, not HTML: escaping would change the prompt.
_templates = SandboxedEnvironment(undefined=StrictUndefined, autoescape=False)  # noqa: S701


def render(version: PromptVersion, variables: Mapping[str, Any]) -> tuple[str | None, str]:
    """The system prompt and user prompt for one test."""
    system = version.system
    if system is not None:
        system = _templates.from_string(system).render(variables)
    return system, _templates.from_string(version.template).render(variables)


def run_git(folder: Path, *arguments: str) -> str | None:
    """Output of a read-only git command, or None if it fails."""
    try:
        result = subprocess.run(  # noqa: S603
            ["git", *arguments],  # noqa: S607
            cwd=folder,
            capture_output=True,
            check=False,
        )
    except FileNotFoundError:
        raise ConfigError("git is not installed, so the baseline cannot be read from it") from None
    return result.stdout.decode("utf-8") if result.returncode == 0 else None


def _read_fromrun_git(ref: str, path: Path, folder: Path) -> tuple[str, str]:
    # --end-of-options stops a ref such as "--output=x" being read as an option.
    commit = run_git(
        folder, "rev-parse", "--verify", "--quiet", "--end-of-options", ref + "^{commit}"
    )
    if not ref or commit is None:
        raise ConfigError(f"baseline: {ref!r} is not a commit, branch or tag in this repository")
    commit = commit.strip()
    relative = Path(os.path.relpath(path, folder)).as_posix()
    text = run_git(folder, "show", f"{commit}:./{relative}")
    if text is None:
        raise MissingBaselineError(f"{relative}: does not exist in the baseline {ref!r}")
    return text, commit[:7] if ref == commit else f"{ref} ({commit[:7]})"


def _parse(text: str, source: str, name: str) -> PromptVersion:
    data = parse_yaml(text, name)
    if "source" in data:
        raise ConfigError(f"{name}: source: unknown field")
    try:
        version = PromptVersion.model_validate({**data, "source": source})
    except ValidationError as error:
        raise describe(name, error) from None
    reserved = sorted(_RESERVED_SETTINGS & version.settings.keys())
    if reserved:
        raise ConfigError(f"{name}: settings: {', '.join(reserved)} cannot be set here")
    return version


def _check_renders(version: PromptVersion, suite: Suite) -> None:
    for test in suite.tests:
        try:
            render(version, test.variables)
        except TemplateError as error:
            raise ConfigError(
                f"test {test.id!r} does not fit the prompt from {version.source}: {error}"
            ) from None


def resolve_versions(
    config: Config, baseline: str | None = None
) -> tuple[PromptVersion, PromptVersion]:
    """The baseline and candidate. `baseline` is a git ref that overrides the suite file."""
    path = config.prompt_path
    candidate = _parse(read_text(path), "working tree", str(path))
    ref = baseline if baseline is not None else config.baseline_ref
    if ref is not None:
        text, source = _read_fromrun_git(ref, path, config.path.parent)
        approved = _parse(text, source, f"{path.name} at {source}")
    else:
        assert config.baseline_path is not None  # noqa: S101  (set when there is no ref)
        text = read_text(config.baseline_path)
        approved = _parse(text, config.baseline_path.name, str(config.baseline_path))
    for version in (approved, candidate):
        _check_renders(version, config.suite)
    return approved, candidate
