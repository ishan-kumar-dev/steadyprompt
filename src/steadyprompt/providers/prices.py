"""What calls cost. Kept apart from the SDK so that estimates stay quick."""

from steadyprompt.providers.base import Request

# The API requires max_tokens, so this is sent when the prompt file does not set it.
DEFAULT_MAX_TOKENS = 16_000

LOCAL_PREFIX = "ollama/"  # models on this computer, which cost nothing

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


def call_cost(
    request: Request, input_tokens: int, output_tokens: int, *, cached: bool = False
) -> float | None:
    """Cost in dollars, or None rather than a guess."""
    if request.model.startswith(LOCAL_PREFIX):
        return 0.0
    price = _PRICES.get(request.model)
    if price is None or cached or not request.settings.keys() <= _STANDARD_PRICE_SETTINGS:
        return None
    if request.model == "claude-haiku-5-5" and input_tokens > _HAIKU_LONG_PROMPT:
        price = _HAIKU_LONG_PRICE
    return (input_tokens * price[0] + output_tokens * price[1]) / 1_000_000


def cost_ceiling(request: Request) -> float | None:
    """Cost if the reply used every allowed token. Counts each input byte as a token."""
    size = len(request.prompt.encode()) + len((request.system or "").encode())
    limit = request.settings.get("max_tokens", DEFAULT_MAX_TOKENS)
    return call_cost(request, size, limit) if isinstance(limit, int) else None
