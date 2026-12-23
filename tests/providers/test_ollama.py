import asyncio
import json
from collections.abc import Callable
from typing import Any

import httpx2
import pytest

from steadyprompt.providers.base import Completion, ProviderError, Request
from steadyprompt.providers.ollama import OllamaProvider
from steadyprompt.providers.prices import call_cost, cost_ceiling
from steadyprompt.providers.router import RoutingProvider

LOCAL = Request(model="ollama/llama3.2:3b", prompt="Hi")
REPLY = {
    "model": "llama3.2:3b",
    "message": {"role": "assistant", "content": "billing", "thinking": "hidden"},
    "done": True,
    "done_reason": "stop",
    "prompt_eval_count": 30,
    "eval_count": 5,
}


class Server:
    """Stands in for Ollama and records what it was sent."""

    def __init__(
        self,
        chat: Callable[[], httpx2.Response] = lambda: httpx2.Response(200, json=REPLY),
        show: Callable[[], httpx2.Response] = lambda: httpx2.Response(200, json={"details": {}}),
    ) -> None:
        self._replies = {"/api/chat": chat, "/api/show": show}
        self.requests: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        assert (request.url.host, request.url.port) == ("127.0.0.1", 11434)
        self.requests.append((request.url.path, json.loads(request.content)))
        return self._replies[request.url.path]()

    def sent(self, path: str = "/api/chat") -> list[dict[str, Any]]:
        return [body for where, body in self.requests if where == path]


def complete(server: Server, *requests: Request) -> list[Completion]:
    async def call() -> list[Completion]:
        provider = OllamaProvider(httpx2.MockTransport(server))
        return list(await asyncio.gather(*(provider.complete(r) for r in requests or (LOCAL,))))

    return asyncio.run(call())


def failure(server: Server, request: Request = LOCAL) -> ProviderError:
    with pytest.raises(ProviderError) as caught:
        complete(server, request)
    return caught.value


def test_success_returns_only_visible_text_and_usage() -> None:
    [result] = complete(Server())
    assert result == Completion(
        text="billing", stop_reason="stop", input_tokens=30, output_tokens=5, cost_usd=0.0
    )


def test_the_request_is_complete_and_never_shortened() -> None:
    server = Server()
    settings = {"max_tokens": 50, "temperature": 0.7, "format": "json", "think": False}
    complete(server, Request("ollama/llama3.2:3b", "Hi", "Be brief", settings))
    assert server.sent() == [
        {
            "model": "llama3.2:3b",
            "messages": [
                {"role": "system", "content": "Be brief"},
                {"role": "user", "content": "Hi"},
            ],
            "stream": False,
            # Without these, Ollama quietly drops part of a long prompt.
            "truncate": False,
            "shift": False,
            "format": "json",
            "think": False,
            "options": {"num_predict": 50, "temperature": 0.7},
        }
    ]


@pytest.mark.parametrize("setting", ["output_config", "temprature", "seed", "num_predict"])
def test_settings_that_would_be_ignored_or_mislead_are_refused(setting: str) -> None:
    server = Server()
    error = failure(server, Request(LOCAL.model, "Hi", settings={setting: 1}))
    assert error.fatal
    assert setting in str(error)
    assert not server.requests


@pytest.mark.parametrize("name", ["ollama/gpt-oss:120b-cloud", "ollama/glm:cloud"])
def test_cloud_names_are_refused_before_anything_is_sent(name: str) -> None:
    server = Server()
    error = failure(server, Request(name, "secret"))
    assert error.fatal
    assert "cloud" in str(error)
    assert not server.requests


def test_a_renamed_cloud_model_never_sees_the_prompt() -> None:
    remote = httpx2.Response(200, json={"remote_host": "https://ollama.com:443"})
    server = Server(show=lambda: remote)
    error = failure(server)
    assert error.fatal
    assert "cloud" in str(error)
    assert not server.sent()


def test_the_model_is_checked_once() -> None:
    server = Server()
    complete(server, *[LOCAL] * 5)
    assert len(server.sent("/api/show")) == 1
    assert len(server.sent()) == 5


def test_a_missing_model_says_how_to_get_it() -> None:
    error = failure(Server(show=lambda: httpx2.Response(404, json={"error": "not found"})))
    assert error.fatal
    assert "ollama pull llama3.2:3b" in str(error)


def test_ollama_not_running_is_explained() -> None:
    def refuse() -> httpx2.Response:
        raise httpx2.ConnectError("refused")

    error = failure(Server(show=refuse))
    assert error.fatal
    assert "Ollama is not running" in str(error)


@pytest.mark.parametrize(
    ("status", "fatal"), [(400, True), (404, True), (408, False), (500, False), (503, False)]
)
def test_only_errors_that_would_repeat_stop_the_run(status: int, fatal: bool) -> None:
    error = failure(Server(chat=lambda: httpx2.Response(status, json={"error": "went wrong"})))
    assert error.fatal is fatal
    assert "went wrong" in str(error)


@pytest.mark.parametrize("body", [b"not json", b"[]", b'{"done": true}', b'{"message": null}'])
def test_strange_replies_are_errors_not_answers(body: bytes) -> None:
    assert not failure(Server(chat=lambda: httpx2.Response(200, content=body))).fatal


def test_a_timeout_does_not_stop_the_run() -> None:
    def slow() -> httpx2.Response:
        raise httpx2.ReadTimeout("slow")

    assert not failure(Server(chat=slow)).fatal


def test_local_calls_are_free() -> None:
    assert call_cost(LOCAL, 1_000_000, 1_000_000) == 0
    assert cost_ceiling(Request(LOCAL.model, "Hi", settings={"temperature": 1})) == 0
    assert call_cost(Request("llama3.2:3b", "Hi"), 1, 1) is None


class Named:
    def __init__(self, name: str) -> None:
        self._name = name

    async def complete(self, request: Request) -> Completion:
        return Completion(text=self._name)


def test_each_model_goes_to_its_own_provider() -> None:
    made: list[str] = []

    def maker(name: str) -> Callable[[], Named]:
        return lambda: (made.append(name), Named(name))[1]

    async def call(*models: str) -> list[str]:
        provider = RoutingProvider(local=maker("local"), claude=maker("claude"))
        return [(await provider.complete(Request(m, "Hi"))).text for m in models]

    assert asyncio.run(call(LOCAL.model, LOCAL.model)) == ["local", "local"]
    assert made == ["local"]  # Claude's slow SDK is not loaded for nothing
    assert asyncio.run(call(LOCAL.model, "claude-haiku-5-5")) == ["local", "claude"]
