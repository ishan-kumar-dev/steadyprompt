"""Loads and validates suite files."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Self

import yaml
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError, model_validator

from steadyprompt.graders import check_grader
from steadyprompt.models import Grader, Name, Rate, Suite, TestCase

DEFAULT_BASELINE = "main"


class ConfigError(Exception):
    """The user's files need fixing. The message says where."""


class _File(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Baseline(_File):
    ref: Name | None = None
    path: Name | None = None

    @model_validator(mode="after")
    def _one_source(self) -> Self:
        if (self.ref is None) == (self.path is None):
            raise ValueError("give either ref or path")
        return self


class _Budget(_File):
    max_calls: int = Field(gt=0)


def _to_grader(raw: dict[str, Any]) -> Grader:
    if not isinstance(raw.get("type"), str):
        raise ValueError("a rule needs a type")
    grader = Grader(type=raw["type"], options={k: v for k, v in raw.items() if k != "type"})
    check_grader(grader)
    return grader


_Rule = Annotated[dict[str, Any], AfterValidator(_to_grader)]


class _Test(_File):
    id: Name
    vars: dict[str, Any] = Field(default_factory=dict)
    grade: list[_Rule] = Field(min_length=1)


class _SuiteFile(_File):
    name: Name
    prompt: Name
    baseline: _Baseline = Field(default_factory=lambda: _Baseline(ref=DEFAULT_BASELINE))
    budget: _Budget | None = None
    margin: Rate = 0.30
    alpha: Rate = 0.05
    beta: Rate = 0.10
    tests: list[_Test] = Field(min_length=1)


@dataclass(frozen=True)
class Config:
    suite: Suite
    path: Path
    prompt_path: Path
    baseline_ref: str | None  # exactly one of these two is set
    baseline_path: Path | None


def describe(source: str, error: ValidationError) -> ConfigError:
    """Turn a validation error into one line per problem, naming the field."""
    lines = []
    for problem in error.errors():
        field = ".".join(map(str, problem["loc"]))
        reason = problem["msg"].removeprefix("Value error, ")
        lines.append(f"{source}: {field + ': ' if field else ''}{reason}")
    return ConfigError("\n".join(lines))


def parse_yaml(text: str, source: str) -> Mapping[str, Any]:
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise ConfigError(f"{source}: not valid YAML: {error}") from None
    if not isinstance(data, dict):
        raise ConfigError(f"{source}: expected named fields at the top level")
    return data


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ConfigError(f"{path}: file not found") from None
    except (OSError, UnicodeDecodeError) as error:
        raise ConfigError(f"{path}: cannot be read: {error}") from None


def load_config(path: Path) -> Config:
    data = parse_yaml(read_text(path), str(path))
    try:
        file = _SuiteFile.model_validate(data)
        suite = Suite(
            name=file.name,
            tests=tuple(
                TestCase.model_validate({"id": t.id, "variables": t.vars, "graders": t.grade})
                for t in file.tests
            ),
            margin=file.margin,
            alpha=file.alpha,
            beta=file.beta,
            max_calls=file.budget.max_calls if file.budget else None,
        )
    except ValidationError as error:
        raise describe(str(path), error) from None
    folder = path.parent
    return Config(
        suite=suite,
        path=path,
        prompt_path=folder / file.prompt,
        baseline_ref=file.baseline.ref,
        baseline_path=folder / file.baseline.path if file.baseline.path else None,
    )
