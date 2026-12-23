"""Claude through the official SDK.

The SDK handles retries and finds credentials itself. Refusal fallbacks are deliberately not
enabled: they would answer with a different model, which would corrupt the comparison.
"""

import re

import anthropic
from anthropic import AsyncAnthropic
from anthropic.types import Message

from steadyprompt.providers.base import Completion, ProviderError, Request

MAX_RETRIES = 4
TIMEOUT_SECONDS = 600.0
# The API requires max_tokens, so this is sent when the prompt file does not set it.
DEFAULT_MAX_TOKENS = 16_000

# US dollars per million input and output tokens, checked 2026-12-23.
# https://platform.claude.com/docs/en/about-claude/pricing
_PRICES = {
    "claude-fable-5-2": (8.0, 40.0),
    "claude-opus-5-6": (4.0, 20.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-6": (2.0, 10.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.1, 0.5),
}
_HAIKU_LONG_PROMPT = 100_000
_HAIKU_LONG_PRICE = (0.5, 2.5)
# Settings known not to change the price per token.
_STANDARD_PRICE_SETTINGS = {"max_tokens", "output_config", "stop_sequences", "thinking"}

_KEY = re.compile(r"sk-ant-[\w-]+")


def _cost(request: Request, message: Message) -> float | None:
    """Cost in dollars, or None rather than a guess."""
    usage = message.usage
    price = _PRICES.get(request.model)
    cached = usage.cache_read_input_tokens or usage.cache_creation_input_tokens
    if price is None or cached or not request.settings.keys() <= _STANDARD_PRICE_SETTINGS:
        return None
    if request.model == "claude-haiku-5-5" and usage.input_tokens > _HAIKU_LONG_PROMPT:
        price = _HAIKU_LONG_PRICE
    return (usage.input_tokens * price[0] + usage.output_tokens * price[1]) / 1_000_000


def _error(message: str, *, fatal: bool) -> ProviderError:
    return ProviderError(_KEY.sub("[key removed]", message), fatal=fatal)


class AnthropicProvider:
    def __init__(self, client: AsyncAnthropic | None = None) -> None:
        self._client = client or AsyncAnthropic(max_retries=MAX_RETRIES, timeout=TIMEOUT_SECONDS)

    async def complete(self, request: Request) -> Completion:
        settings = {"max_tokens": DEFAULT_MAX_TOKENS, **request.settings}
        if request.system is not None:
            settings["system"] = request.system
        # `from None` keeps the original error, which can hold request headers, out of tracebacks.
        try:
            message: Message = await self._client.messages.create(
                model=request.model,
                messages=[{"role": "user", "content": request.prompt}],
                timeout=TIMEOUT_SECONDS,
                **settings,
            )
        except anthropic.RateLimitError as error:
            raise _error(f"rate limited: {error.message}", fatal=False) from None
        except anthropic.APIStatusError as error:
            fatal = error.status_code < 500 and error.status_code not in (408, 409)
            raise _error(f"API error {error.status_code}: {error.message}", fatal=fatal) from None
        except anthropic.APIConnectionError as error:
            raise _error(f"connection problem: {error.message}", fatal=False) from None
        except (anthropic.AnthropicError, TypeError, ValueError) as error:
            # Missing credentials or a setting the SDK does not accept.
            raise _error(str(error), fatal=True) from None
        return Completion(
            text="".join(block.text for block in message.content if block.type == "text"),
            stop_reason=message.stop_reason,
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
            cost_usd=_cost(request, message),
        )
