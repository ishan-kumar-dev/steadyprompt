"""Domain models. Pure data: no network, disk or clock access."""

import hashlib
import json
from enum import StrEnum
from typing import Annotated, Any, ClassVar, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

Rate = Annotated[float, Field(gt=0, lt=1)]
Name = Annotated[str, Field(min_length=1)]


class Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Verdict(StrEnum):
    REGRESSED = "regressed"
    IMPROVED = "improved"
    NO_REGRESSION = "no_regression_detected"
    INCONCLUSIVE = "inconclusive"


class VersionRole(StrEnum):
    BASELINE = "baseline"
    CANDIDATE = "candidate"


class RunStatus(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    INCOMPLETE = "incomplete"  # some tests have no verdict because of API errors
    INTERRUPTED = "interrupted"
    FAILED = "failed"


class Counts(Model):
    passes: int = Field(ge=0)
    runs: int = Field(ge=0)

    @model_validator(mode="after")
    def _passes_within_runs(self) -> Self:
        if self.passes > self.runs:
            raise ValueError(f"passes ({self.passes}) cannot exceed runs ({self.runs})")
        return self

    @property
    def pass_rate(self) -> float | None:
        return self.passes / self.runs if self.runs else None


class Interval(Model):
    """Range for the change in pass rate, candidate minus baseline."""

    low: float = Field(ge=-1, le=1)
    high: float = Field(ge=-1, le=1)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.low > self.high:
            raise ValueError("low cannot exceed high")
        return self


class Grader(Model):
    type: Name
    options: dict[str, Any] = Field(default_factory=dict)


class TestCase(Model):
    __test__: ClassVar[bool] = False  # not a pytest class

    id: Name
    variables: dict[str, Any] = Field(default_factory=dict)
    graders: tuple[Grader, ...] = Field(min_length=1)


class Suite(Model):
    name: Name
    tests: tuple[TestCase, ...] = Field(min_length=1)
    margin: Rate = 0.30
    alpha: Rate = 0.05
    beta: Rate = 0.10
    max_calls: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        ids = [test.id for test in self.tests]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate test ids: {', '.join(duplicates)}")
        return self


class PromptVersion(Model):
    template: Name
    system: str | None = None
    model: Name
    settings: dict[str, Any] = Field(default_factory=dict)
    source: Name

    @property
    def content_hash(self) -> str:
        """Identifies prompt, model and settings together, wherever they came from."""
        content = json.dumps(
            [self.template, self.system, self.model, self.settings], sort_keys=True
        )
        return hashlib.sha256(content.encode()).hexdigest()


class Sample(Model):
    """One model call. An API error is recorded but is never a failed test."""

    test_id: Name
    version: VersionRole
    output: str | None = None
    passed: bool | None = None
    grader_detail: str | None = None
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cost_usd: float | None = Field(default=None, ge=0)  # None when the price is unknown
    latency_seconds: float = Field(default=0, ge=0)
    stop_reason: str | None = None
    error: str | None = None

    @model_validator(mode="after")
    def _graded_or_failed_to_run(self) -> Self:
        if self.error is not None and self.passed is not None:
            raise ValueError("a sample with an error cannot be graded")
        if self.error is None and self.passed is None:
            raise ValueError("passed is required when there is no error")
        return self


class TestResult(Model):
    __test__: ClassVar[bool] = False  # not a pytest class

    test_id: Name
    baseline: Counts
    candidate: Counts
    verdict: Verdict
    interval: Interval | None = None
    stopping_reason: str | None = None


class Run(Model):
    id: Name
    started_at: AwareDatetime
    status: RunStatus = RunStatus.RUNNING
    error: str | None = None
    suite: Suite
    baseline: PromptVersion
    candidate: PromptVersion
    results: tuple[TestResult, ...] = ()
    calls: int = Field(default=0, ge=0)
    cost_usd: float | None = Field(default=0, ge=0)  # None when any call has no known price
    tool_version: Name
