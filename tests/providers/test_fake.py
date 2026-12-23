import asyncio
import time

import pytest

from steadyprompt.providers.base import ProviderError, Request
from steadyprompt.providers.fake import FakeProvider

REQUEST = Request(model="m", prompt="p")


async def outputs(provider: FakeProvider, count: int) -> list[str]:
    return [(await provider.complete(REQUEST)).text for _ in range(count)]


def test_reproduces_the_set_pass_rate() -> None:
    results = asyncio.run(outputs(FakeProvider(lambda _: 0.7, seed=1), 5000))
    assert results.count("pass") / 5000 == pytest.approx(0.7, abs=0.03)


def test_same_seed_gives_the_same_outputs() -> None:
    first = asyncio.run(outputs(FakeProvider(lambda _: 0.5, seed=3), 50))
    assert first == asyncio.run(outputs(FakeProvider(lambda _: 0.5, seed=3), 50))


def test_rate_can_depend_on_the_request() -> None:
    provider = FakeProvider(lambda request: 1.0 if request.model == "m" else 0.0)
    assert asyncio.run(outputs(provider, 5)) == ["pass"] * 5


def test_can_simulate_errors() -> None:
    with pytest.raises(ProviderError) as error:
        asyncio.run(outputs(FakeProvider(lambda _: 1.0, error_rate=1.0), 1))
    assert not error.value.fatal


def test_can_simulate_delay() -> None:
    started = time.monotonic()
    asyncio.run(outputs(FakeProvider(lambda _: 1.0, delay=0.05), 1))
    assert time.monotonic() - started >= 0.04
