"""Rule-based grading. Every rule must pass for an output to pass."""

import json
import re
import threading
from multiprocessing import TimeoutError as PoolTimeout
from multiprocessing import get_context
from multiprocessing.pool import Pool
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_validator

from steadyprompt.models import Grader

PATTERN_SECONDS = 2.0

Result = tuple[bool, str]


class GradingError(Exception):
    """A rule could not be applied. This says nothing about the output."""


class _Rule(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    def check(self, output: str) -> Result:
        raise NotImplementedError


class _Text(_Rule):
    value: str = Field(min_length=1)
    ignore_case: bool = False

    def _pair(self, output: str) -> tuple[str, str]:
        if self.ignore_case:
            return output.casefold(), self.value.casefold()
        return output, self.value


class _Equals(_Text):
    type: Literal["equals"]

    def check(self, output: str) -> Result:
        actual, expected = self._pair(output)
        ok = actual.strip() == expected.strip()
        return ok, f"output {'equals' if ok else 'does not equal'} {self.value!r}"


class _Contains(_Text):
    type: Literal["contains"]

    def check(self, output: str) -> Result:
        actual, expected = self._pair(output)
        ok = expected in actual
        return ok, f"{self.value!r} {'found' if ok else 'not found'}"


class _NotContains(_Text):
    type: Literal["not_contains"]

    def check(self, output: str) -> Result:
        actual, expected = self._pair(output)
        ok = expected not in actual
        return ok, f"{self.value!r} {'not found' if ok else 'found'}"


class _Regex(_Rule):
    type: Literal["regex"]
    pattern: str = Field(min_length=1)

    @field_validator("pattern")
    @classmethod
    def _compiles(cls, value: str) -> str:
        try:
            re.compile(value)
        except re.error as error:
            raise ValueError(f"invalid pattern: {error}") from None
        return value

    def check(self, output: str) -> Result:
        ok = _patterns.search(self.pattern, output)
        return ok, f"pattern {self.pattern!r} {'matched' if ok else 'did not match'}"


class _JsonValid(_Rule):
    type: Literal["json_valid"]

    def check(self, output: str) -> Result:
        try:
            _parse_json(output)
        except ValueError as error:
            return False, f"not valid JSON: {error}"
        return True, "valid JSON"


class _JsonField(_Rule):
    type: Literal["json_field"]
    path: str = Field(min_length=1)
    equals: Any

    def check(self, output: str) -> Result:
        try:
            value = _parse_json(output)
        except ValueError as error:
            return False, f"not valid JSON: {error}"
        for part in self.path.split("."):
            if isinstance(value, dict) and part in value:
                value = value[part]
            elif isinstance(value, list) and part.isdecimal() and int(part) < len(value):
                value = value[int(part)]
            else:
                return False, f"{self.path!r} is missing"
        # Python treats True and 1 as equal; JSON does not.
        ok = value == self.equals and isinstance(value, bool) == isinstance(self.equals, bool)
        expected = "" if ok else f", expected {self.equals!r}"
        return ok, f"{self.path!r} is {value!r}{expected}"


class _MaxLength(_Rule):
    type: Literal["max_length"]
    limit: int = Field(ge=1)

    def check(self, output: str) -> Result:
        return len(output) <= self.limit, f"{len(output)} characters, limit {self.limit}"


_AnyRule = Annotated[
    _Equals | _Contains | _NotContains | _Regex | _JsonValid | _JsonField | _MaxLength,
    Field(discriminator="type"),
]
_RULES: TypeAdapter[_AnyRule] = TypeAdapter(_AnyRule)


def _parse_json(text: str) -> Any:
    def reject(constant: str) -> None:
        raise ValueError(f"{constant} is not allowed")

    return json.loads(text, parse_constant=reject)


def _search(pattern: str, text: str) -> bool:
    return re.search(pattern, text) is not None


class _Patterns:
    """Runs patterns in a separate process, because Python cannot stop a slow one in a thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pool: Pool | None = None

    def search(self, pattern: str, text: str) -> bool:
        with self._lock:
            if self._pool is None:
                self._pool = get_context("spawn").Pool(1)
                self._pool.apply(_search, ("", ""))  # exclude start-up from the time limit
            try:
                return self._pool.apply_async(_search, (pattern, text)).get(PATTERN_SECONDS)
            except PoolTimeout:
                self._pool.terminate()
                self._pool = None
                raise GradingError(
                    f"pattern {pattern!r} took too long (over {PATTERN_SECONDS:g}s)"
                ) from None


_patterns = _Patterns()


def _rule(grader: Grader) -> _Rule:
    try:
        return _RULES.validate_python({**grader.options, "type": grader.type})
    except ValidationError as error:
        first = error.errors()[0]
        if first["type"] == "union_tag_invalid":
            known = first["ctx"]["expected_tags"].replace("'", "")
            raise ValueError(f"unknown rule {grader.type!r}. Use one of: {known}") from None
        # The first location is the rule type itself.
        field = ".".join(map(str, first["loc"][1:]))
        raise ValueError(f"{field}: {first['msg']}" if field else first["msg"]) from None


def check_grader(grader: Grader) -> None:
    """Raise ValueError if the rule is unknown or its options are wrong."""
    _rule(grader)


def grade(output: str, graders: tuple[Grader, ...]) -> Result:
    """Whether the output passes, with a reason for each rule applied."""
    reasons = []
    for grader in graders:
        ok, reason = _rule(grader).check(output)
        reasons.append(f"{grader.type}: {reason}")
        if not ok:
            return False, reasons[-1]
    return True, "; ".join(reasons)
