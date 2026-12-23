"""What the runner needs from a model provider."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class Request:
    model: str
    prompt: str
    system: str | None = None
    settings: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Completion:
    text: str
    stop_reason: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None  # None when the price is unknown


class ProviderError(Exception):
    """A call produced no result. `fatal` means every other call would fail the same way."""

    def __init__(self, message: str, *, fatal: bool) -> None:
        super().__init__(message)
        self.fatal = fatal


class Provider(Protocol):
    async def complete(self, request: Request) -> Completion:
        """One independent sample. Must not return a cached result."""
        ...
