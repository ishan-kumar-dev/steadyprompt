"""Sends each call to the provider its model belongs to."""

from collections.abc import Callable

from steadyprompt.providers.base import Completion, Provider, Request
from steadyprompt.providers.prices import LOCAL_PREFIX


def _local() -> Provider:
    from steadyprompt.providers.ollama import OllamaProvider

    return OllamaProvider()


def _claude() -> Provider:
    # The SDK is slow to load, so it is only loaded when a Claude model is used.
    from steadyprompt.providers.anthropic import AnthropicProvider

    return AnthropicProvider()


class RoutingProvider:
    def __init__(
        self, local: Callable[[], Provider] = _local, claude: Callable[[], Provider] = _claude
    ) -> None:
        self._makers = {True: local, False: claude}
        self._made: dict[bool, Provider] = {}

    async def complete(self, request: Request) -> Completion:
        is_local = request.model.startswith(LOCAL_PREFIX)
        if is_local not in self._made:
            self._made[is_local] = self._makers[is_local]()
        return await self._made[is_local].complete(request)
