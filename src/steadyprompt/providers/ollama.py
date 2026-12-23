"""Models on this computer, through Ollama. Free, and prompts never leave the machine."""

import asyncio
from typing import Any

import httpx2

from steadyprompt.providers.base import Completion, ProviderError, Request
from steadyprompt.providers.prices import DEFAULT_MAX_TOKENS, LOCAL_PREFIX

ADDRESS = "http://127.0.0.1:11434"
TIMEOUT_SECONDS = 600.0  # includes waiting for other calls, because Ollama often runs one at a time

# Ollama ignores options it does not know, so a typing mistake would go unnoticed.
_OPTIONS = {
    "frequency_penalty",
    "min_p",
    "num_ctx",
    "num_gpu",
    "num_thread",
    "presence_penalty",
    "repeat_last_n",
    "repeat_penalty",
    "stop",
    "temperature",
    "top_k",
    "top_p",
}
_TOP_LEVEL = {"format", "think"}


def _check_settings(settings: set[str]) -> None:
    if "seed" in settings:
        raise ProviderError(
            "seed cannot be used: every run would give the same answer, "
            "so repeating a test would show nothing",
            fatal=True,
        )
    if unknown := sorted(settings - _OPTIONS - _TOP_LEVEL - {"max_tokens"}):
        allowed = ", ".join(sorted(_OPTIONS | _TOP_LEVEL | {"max_tokens"}))
        raise ProviderError(
            f"local models do not support: {', '.join(unknown)}. Use: {allowed}", fatal=True
        )


def _refuse_cloud(model: str) -> ProviderError:
    return ProviderError(
        f"{model} runs in Ollama's cloud, not on this computer. Choose a local model", fatal=True
    )


class OllamaProvider:
    def __init__(self, transport: httpx2.AsyncBaseTransport | None = None) -> None:
        # trust_env is off so that a proxy setting cannot send prompts somewhere else.
        self._client = httpx2.AsyncClient(
            base_url=ADDRESS, timeout=TIMEOUT_SECONDS, trust_env=False, transport=transport
        )
        self._checking = asyncio.Lock()
        self._checked: set[str] = set()

    async def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        try:
            response = await self._client.post(path, json=body)
        except httpx2.ConnectError:
            raise ProviderError(
                "Ollama is not running. Start it and try again", fatal=True
            ) from None
        except httpx2.HTTPError as error:
            raise ProviderError(
                f"connection problem: {error or type(error).__name__}", fatal=False
            ) from None
        try:
            data = response.json()
        except ValueError:
            data = None
        status = response.status_code
        if status != 200:
            detail = data.get("error") if isinstance(data, dict) else None
            raise ProviderError(
                f"Ollama error {status}: {detail or 'no details'}",
                fatal=status < 500 and status not in (408, 429),
            )
        if not isinstance(data, dict):
            raise ProviderError("Ollama sent a reply that could not be read", fatal=False)
        return data

    async def _check_model(self, model: str) -> None:
        """Before any prompt is sent: the model exists, and really runs here."""
        if model.endswith(("-cloud", ":cloud")):
            raise _refuse_cloud(model)
        async with self._checking:
            if model in self._checked:
                return
            try:
                details = await self._post("/api/show", {"model": model})
            except ProviderError as error:
                if "error 404" in str(error):
                    raise ProviderError(
                        f"{model} is not on this computer. Get it with: ollama pull {model}",
                        fatal=True,
                    ) from None
                raise
            if details.get("remote_host") or details.get("remote_model"):
                raise _refuse_cloud(model)
            self._checked.add(model)

    async def complete(self, request: Request) -> Completion:
        settings = dict(request.settings)
        _check_settings(set(settings))
        model = request.model.removeprefix(LOCAL_PREFIX)
        await self._check_model(model)
        messages = [{"role": "user", "content": request.prompt}]
        if request.system is not None:
            messages.insert(0, {"role": "system", "content": request.system})
        limit = settings.pop("max_tokens", DEFAULT_MAX_TOKENS)
        top_level = {name: settings.pop(name) for name in _TOP_LEVEL & settings.keys()}
        reply = await self._post(
            "/api/chat",
            {
                "model": model,
                "messages": messages,
                "stream": False,
                # A prompt that does not fit is then an error, not a quietly shortened prompt.
                "truncate": False,
                "shift": False,
                **top_level,
                "options": {"num_predict": limit, **settings},
            },
        )
        message = reply.get("message")
        text = message.get("content") if isinstance(message, dict) else None
        if not isinstance(text, str):
            raise ProviderError("Ollama sent a reply without an answer", fatal=False)
        return Completion(
            text=text,
            stop_reason=reply.get("done_reason"),
            input_tokens=reply.get("prompt_eval_count", 0),
            output_tokens=reply.get("eval_count", 0),
            cost_usd=0.0,
        )
