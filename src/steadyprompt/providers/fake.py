"""An offline provider with known pass rates, for tests and trying the tool."""

import asyncio
import random
from collections.abc import Callable

from steadyprompt.providers.base import Completion, ProviderError, Request


class FakeProvider:
    """Answers "pass" at the given rate and "fail" otherwise."""

    def __init__(
        self,
        rate: Callable[[Request], float],
        *,
        seed: int = 0,
        error_rate: float = 0,
        delay: float = 0,
    ) -> None:
        self._rate = rate
        self._random = random.Random(seed)  # noqa: S311  (simulation, not security)
        self._error_rate = error_rate
        self._delay = delay

    async def complete(self, request: Request) -> Completion:
        failed = self._random.random() < self._error_rate
        passed = self._random.random() < self._rate(request)
        if self._delay:
            await asyncio.sleep(self._delay)
        if failed:
            raise ProviderError("simulated error", fatal=False)
        return Completion(text="pass" if passed else "fail", stop_reason="end_turn", cost_usd=0)
