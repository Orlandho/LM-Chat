# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What the three adapters share through ``_http``: redirects, bad base URLs and redaction."""

from __future__ import annotations

import asyncio
import gc
import logging
import weakref
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from typing import NamedTuple

import aiohttp
import pytest

from orlandodorival.lm_chat.domain import Message, ProviderError, ProviderErrorKind, StreamError, TextDelta
from orlandodorival.lm_chat.providers import ChatRequest, ProviderConfig, ProviderKind
from orlandodorival.lm_chat.providers.anthropic import AnthropicProvider
from orlandodorival.lm_chat.providers.base import ChatProvider, was_cut_off
from orlandodorival.lm_chat.providers.gemini import GeminiProvider
from orlandodorival.lm_chat.providers.openai_compat import OpenAICompatProvider

from .fake_server import SENTINEL_HEADER, SENTINEL_KEY, FakeServer, Script, collect, sse, track

REQUEST = ChatRequest("m", (Message.user("hi"),))


class Adapter(NamedTuple):
    create: Callable[[ProviderConfig], ChatProvider]
    kind: ProviderKind
    path: str

    def at(self, base_url: str) -> ChatProvider:
        headers = (("X-Org", SENTINEL_HEADER),)
        config = ProviderConfig(self.kind, base_url, api_key=SENTINEL_KEY, extra_headers=headers)
        return track(self.create(config))


ADAPTERS = [
    Adapter(OpenAICompatProvider, ProviderKind.OPENAI_COMPAT, "/v1/chat/completions"),
    Adapter(AnthropicProvider, ProviderKind.ANTHROPIC, "/v1/messages"),
    Adapter(GeminiProvider, ProviderKind.GEMINI, "/v1/models/m:streamGenerateContent"),
]
each_adapter = pytest.mark.parametrize("adapter", ADAPTERS, ids=[a.kind.value for a in ADAPTERS])


async def errors_of(provider: ChatProvider) -> list[StreamError | ProviderError]:
    """The errors of a chat request and of a model list."""
    (event,) = await collect(provider, REQUEST)
    assert isinstance(event, StreamError)
    with pytest.raises(ProviderError) as caught:
        await provider.list_models()
    return [event, caught.value]


@pytest.fixture
async def other_host() -> AsyncIterator[FakeServer]:
    server = FakeServer()
    await server.start()
    yield server
    await server.stop()


async def test_the_connection_of_an_answer_that_was_given_up_is_closed_and_not_released(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``release`` would call it good for the next request, with the rest of this answer still in it.

    aiohttp also closes a released connection with unread data, so a request cannot tell the two
    apart: this looks at the call, so that the adapters do not depend on that.
    """
    released: list[aiohttp.ClientResponse] = []
    release = aiohttp.ClientResponse.release

    def spy(response: aiohttp.ClientResponse) -> object:
        released.append(response)
        return release(response)

    monkeypatch.setattr(aiohttp.ClientResponse, "release", spy)
    adapter = ADAPTERS[0]
    hello = sse({"choices": [{"index": 0, "delta": {"content": "Hello"}}]})
    server.script("POST", adapter.path, Script(chunks=[hello], hold_open=True))
    events = adapter.at(server.base_url).stream(REQUEST)
    assert await anext(events) == TextDelta("Hello")
    assert isinstance(events, AsyncGenerator)
    await events.aclose()
    assert released == []
    await asyncio.wait_for(server.disconnected.wait(), 5)


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
@each_adapter
async def test_a_redirect_is_an_error_and_is_not_followed(
    server: FakeServer, other_host: FakeServer, adapter: Adapter, status: int
) -> None:
    target = f"{other_host.base_url}/x?key={SENTINEL_KEY}"
    redirect = Script(status=status, body=f"Moved to {target}", headers={"Location": target})
    server.script("POST", adapter.path, redirect)
    server.script("GET", "/v1/models", redirect)
    for error in await errors_of(adapter.at(server.base_url)):
        assert error.message == (
            f"HTTP {status}: the server sent a redirect, which is not followed; check the base URL"
        )
        assert (error.status, error.retryable) == (status, False)
    assert [r.method for r in server.requests] == ["POST", "GET"]
    assert other_host.requests == []


@pytest.mark.parametrize(
    "base_url",
    [
        f"http://user:{SENTINEL_KEY}@[::1/v1",  # urlsplit raises ValueError
        f"http://user:{SENTINEL_KEY}@localhost:99999/v1",  # only the port is wrong
    ],
    ids=["host", "port"],
)
@each_adapter
async def test_a_base_url_that_is_not_valid_is_a_normal_error(
    adapter: Adapter, base_url: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    provider = adapter.at(base_url)
    for error in await errors_of(provider):
        assert error.message == "the base URL is not a valid URL; check it"
        assert (error.kind, error.retryable) == (ProviderErrorKind.NETWORK, False)
    assert SENTINEL_KEY not in repr(provider) + caplog.text


@pytest.mark.parametrize(
    ("before", "after", "quoted"),
    [
        (f"user:{SENTINEL_KEY}@", "", SENTINEL_KEY),
        ("user:p%40ss%2Fword@", "", "no user:p@ss/word here, nor dXNlcjpwQHNzL3dvcmQ= nor p%40ss%2Fword"),
        ("a-token-as-the-user@", "", "a-token-as-the-user"),
        ("", "/?api-key=in%2Bthe%2Bquery&v=2", "/v1/?api-key=in%2Bthe%2Bquery&v=2, in+the+query"),
    ],
    ids=["password", "escapes", "user", "query"],
)
@each_adapter
async def test_a_key_in_the_base_url_is_not_in_the_error_of_a_server_that_quotes_it(
    server: FakeServer, adapter: Adapter, before: str, after: str, quoted: str
) -> None:
    """Many servers quote the address of a request, or its headers, in the error about it (LMCHAT-106)."""
    refusal = Script(status=404, body=f"nothing at {quoted}")
    for method, path in (("POST", adapter.path), ("GET", "/v1/models"), ("POST", "/v1/"), ("GET", "/v1/")):
        server.script(method, path, refusal)
    base_url = server.base_url.replace("://", f"://{before}") + after
    for error in await errors_of(track(adapter.create(ProviderConfig(adapter.kind, base_url)))):
        assert error.message.startswith("HTTP 404: nothing at ")
        assert "[redacted]" in error.message
        for key in (SENTINEL_KEY, "p@ss", "p%40ss", "dXNlcj", "a-token", "in%2Bthe", "in+the"):
            assert key not in error.message


HALF = {
    ProviderKind.OPENAI_COMPAT: sse({"choices": [{"index": 0, "delta": {"content": "Hel"}}]}),
    ProviderKind.ANTHROPIC: sse({"type": "message_start", "message": {}}, "message_start"),
    ProviderKind.GEMINI: sse({"candidates": [{"content": {"parts": [{"text": "Hel"}]}}]}),
}


@pytest.mark.parametrize("silent", [False, True], ids=["ended", "silent"])
@each_adapter
async def test_an_answer_that_stops_halfway_says_so(
    server: FakeServer, adapter: Adapter, silent: bool
) -> None:
    """It looked like a wrong address, or like a server that nobody started (LMCHAT-167)."""
    chunks: list[bytes | float] = [HALF[adapter.kind], *([5.0] if silent else [])]  # a wait, in seconds
    server.script("POST", adapter.path, Script(chunks=chunks))
    config = ProviderConfig(adapter.kind, server.base_url, request_timeout_s=0.2 if silent else 30.0)
    *_, error = await collect(track(adapter.create(config)), REQUEST)
    assert isinstance(error, StreamError)
    assert was_cut_off(error)
    assert error.kind is (ProviderErrorKind.TIMEOUT if silent else ProviderErrorKind.PROTOCOL)


@each_adapter
async def test_a_page_that_is_no_answer_of_a_model_is_not_half_of_one(
    server: FakeServer, adapter: Adapter
) -> None:
    server.script("POST", adapter.path, Script(body="<html>Welcome</html>"))
    (error,) = await collect(adapter.at(server.base_url), REQUEST)
    assert isinstance(error, StreamError)
    assert not was_cut_off(error)


@pytest.mark.parametrize("cut", [False, True], ids=["refused", "cut"])
@each_adapter
async def test_a_failed_connection_keeps_nothing_in_memory(adapter: Adapter, cut: bool) -> None:
    """Kit warns when an extension that was turned off is still in memory, so nothing may wait for gc.

    Without the fix it fails with Python 3.12 and aiohttp 3.14.4, those of Kit 110.4.2, and not with
    every other pair: the CI job ``test-kit-libraries`` is the one that watches it.
    """

    async def cut_the_answer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.readuntil(b"\r\n\r\n")
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: 999\r\n\r\ndata: "
        )
        await writer.drain()
        writer.close()

    class Host:
        """Stands for the extension: it asks for the models and starts a turn."""

        failures = 0

        async def connect(self, provider: ChatProvider) -> None:
            try:
                await provider.list_models()
            except ProviderError:
                self.failures += 1
            async for event in provider.stream(REQUEST):
                self.failures += isinstance(event, StreamError)

    # By name, as in the default settings: a name can have more than one address to try.
    server = await asyncio.start_server(cut_the_answer, "127.0.0.1", 0)
    provider = adapter.at(f"http://localhost:{server.sockets[0].getsockname()[1]}/v1")
    if not cut:
        server.close()
        await server.wait_closed()
    host = Host()
    left = weakref.ref(host)
    gc.collect()
    gc.disable()
    try:
        await asyncio.create_task(host.connect(provider))
        assert host.failures == 2
        del host
        await asyncio.sleep(0)  # the loop drops the finished task
        assert left() is None
    finally:
        gc.enable()
        server.close()


@each_adapter
async def test_an_error_inside_a_stream_has_no_secrets(server: FakeServer, adapter: Adapter) -> None:
    message = f"bad key {SENTINEL_KEY} and header {SENTINEL_HEADER}"
    payload = {"type": "error", "error": {"type": "api_error", "message": message}}
    server.script("POST", adapter.path, Script(chunks=[sse(payload, event="error")]))
    (error,) = await collect(adapter.at(server.base_url), REQUEST)
    assert isinstance(error, StreamError)
    assert "bad key" in error.message  # the server's text is shown, without the secrets
    assert SENTINEL_KEY not in error.message
    assert SENTINEL_HEADER not in error.message
