"""Claude through the official SDK.

The SDK handles retries and finds credentials itself. Refusal fallbacks are deliberately not
enabled: they would answer with a different model, which would corrupt the comparison.
"""

import re

import anthropic
from anthropic import AsyncAnthropic
from anthropic.types import Message

from steadyprompt.providers.base import Completion, ProviderError, Request
from steadyprompt.providers.prices import DEFAULT_MAX_TOKENS, call_cost

MAX_RETRIES = 4
TIMEOUT_SECONDS = 600.0

NO_CREDENTIALS = (
    "No Claude credentials found. Set ANTHROPIC_API_KEY, or sign in with: ant auth login"
)

_KEY = re.compile(r"sk-ant-[\w-]+")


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
            if "authentication method" in str(error):
                raise _error(NO_CREDENTIALS, fatal=True) from None
            # Usually a setting the SDK does not accept.
            raise _error(str(error), fatal=True) from None
        cached = bool(
            message.usage.cache_read_input_tokens or message.usage.cache_creation_input_tokens
        )
        return Completion(
            text="".join(block.text for block in message.content if block.type == "text"),
            stop_reason=message.stop_reason,
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
            cost_usd=call_cost(
                request, message.usage.input_tokens, message.usage.output_tokens, cached=cached
            ),
        )
