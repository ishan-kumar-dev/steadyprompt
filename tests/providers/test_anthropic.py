import asyncio
import json
import os
from collections.abc import Callable
from typing import Any

import httpx2
import pytest
from anthropic import AsyncAnthropic, DefaultAsyncHttpxClient

from steadyprompt.providers.anthropic import AnthropicProvider
from steadyprompt.providers.base import Completion, ProviderError, Request

KEY = "sk-ant-secret-value"
Handler = Callable[[httpx2.Request], httpx2.Response]


def message(**changes: Any) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-6",
        "content": [
            {"type": "thinking", "thinking": "hidden", "signature": "s"},
            {"type": "text", "text": "bil"},
            {"type": "text", "text": "ling"},
        ],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 1000, "output_tokens": 100},
    } | changes


def complete(handler: Handler, request: Request | None = None) -> Completion:
    async def call() -> Completion:
        client = AsyncAnthropic(
            api_key=KEY,
            max_retries=0,
            http_client=DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler)),
        )
        return await AnthropicProvider(client).complete(
            request or Request(model="claude-opus-5-6", prompt="Hi")
        )

    return asyncio.run(call())


def replies(status: int = 200, body: dict[str, Any] | None = None) -> Handler:
    return lambda _: httpx2.Response(status, json=body or message())


def failure(status: int, kind: str, text: str) -> Handler:
    return replies(status, {"type": "error", "error": {"type": kind, "message": text}})


def test_success_returns_only_visible_text_and_usage() -> None:
    result = complete(replies())
    assert result.text == "billing"
    assert result.stop_reason == "end_turn"
    assert (result.input_tokens, result.output_tokens) == (1000, 100)
    assert result.cost_usd == pytest.approx(0.004 + 0.002)


def test_only_settings_the_user_wrote_are_sent() -> None:
    sent: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        return httpx2.Response(200, json=message())

    complete(handler)
    settings = {"max_tokens": 50, "output_config": {"effort": "low"}}
    complete(handler, Request(model="m", prompt="Hi", system="Brief", settings=settings))
    plain, custom = sent
    # max_tokens is the one value the API requires.
    assert set(plain) == {"model", "messages", "max_tokens"}
    assert set(custom) == {"model", "messages", "max_tokens", "system", "output_config"}
    assert custom["max_tokens"] == 50


@pytest.mark.parametrize("reason", ["refusal", "max_tokens"])
def test_refusals_and_truncation_are_results_not_errors(reason: str) -> None:
    result = complete(replies(body=message(stop_reason=reason, content=[])))
    assert result.text == ""
    assert result.stop_reason == reason


@pytest.mark.parametrize(
    ("changes", "model"),
    [
        ({}, "claude-unknown"),
        (
            {"usage": {"input_tokens": 1, "output_tokens": 1, "cache_read_input_tokens": 9}},
            "claude-opus-5-6",
        ),
    ],
)
def test_cost_is_unknown_rather_than_wrong(changes: dict[str, Any], model: str) -> None:
    result = complete(replies(body=message(**changes)), Request(model=model, prompt="Hi"))
    assert result.cost_usd is None


def test_long_haiku_prompts_use_the_higher_price() -> None:
    body = message(usage={"input_tokens": 200_000, "output_tokens": 0})
    result = complete(replies(body=body), Request(model="claude-haiku-5-5", prompt="Hi"))
    assert result.cost_usd == pytest.approx(0.10)


@pytest.mark.parametrize(
    ("status", "kind", "fatal"),
    [
        (400, "invalid_request_error", True),
        (401, "authentication_error", True),
        (403, "permission_error", True),
        (404, "not_found_error", True),
        (429, "rate_limit_error", False),
        (500, "api_error", False),
        (529, "overloaded_error", False),
    ],
)
def test_errors_say_whether_trying_again_can_help(status: int, kind: str, fatal: bool) -> None:
    with pytest.raises(ProviderError, match="the reason") as error:
        complete(failure(status, kind, "the reason"))
    assert error.value.fatal is fatal


@pytest.mark.parametrize("kind", [httpx2.ReadTimeout, httpx2.ConnectError])
def test_network_problems_can_be_tried_again(kind: type[httpx2.TransportError]) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise kind("lost", request=request)

    with pytest.raises(ProviderError) as error:
        complete(handler)
    assert not error.value.fatal


def test_unknown_settings_are_reported() -> None:
    request = Request(model="m", prompt="Hi", settings={"tempratura": 1})
    with pytest.raises(ProviderError, match="tempratura") as error:
        complete(replies(), request)
    assert error.value.fatal


def test_the_key_never_appears_in_errors() -> None:
    with pytest.raises(ProviderError) as error:
        complete(failure(401, "authentication_error", f"bad key {KEY}"))
    assert KEY not in str(error.value)
    assert KEY not in repr(error.value)
    assert error.value.__cause__ is None


@pytest.mark.skipif(
    os.environ.get("STEADYPROMPT_LIVE") != "1", reason="set STEADYPROMPT_LIVE=1 to call the API"
)
def test_live_call() -> None:
    async def call() -> Completion:
        request = Request(
            model="claude-haiku-5-5",
            prompt="Reply with the single word: ready",
            settings={"max_tokens": 1024, "output_config": {"effort": "low"}},
        )
        async with AsyncAnthropic() as client:
            return await AnthropicProvider(client).complete(request)

    result = asyncio.run(call())
    assert "ready" in result.text.lower()
    assert result.cost_usd is not None
