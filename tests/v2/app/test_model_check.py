# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``app.model_check``: what "Test" says of a server, with real servers on this computer (LMCHAT-130)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator

import pytest
import pytest_asyncio

from orlandodorival.lm_chat.app.model_check import Found, ServerCheck, check_server, host_of
from orlandodorival.lm_chat.domain import ProviderError, ProviderErrorKind
from orlandodorival.lm_chat.providers import ModelInfo, ProviderConfig, ProviderKind

from ..agent.fakes import FakeProvider
from ..providers.fake_server import FakeServer, Script, nobody

KEY = "placeholder-key-0123456789"
OPENAI_LIST = json.dumps({"data": [{"id": "qwen"}, {"id": "llama3:latest"}]})
ANTHROPIC_LIST = json.dumps({"data": [{"id": "claude-x"}], "has_more": False})
GEMINI_LIST = json.dumps(
    {"models": [{"name": "models/gemini-x", "supportedGenerationMethods": ["generateContent"]}]}
)


@pytest_asyncio.fixture
async def server() -> AsyncGenerator[FakeServer]:
    fake = FakeServer()
    await fake.start()
    yield fake
    await fake.stop()


async def _check(
    server: FakeServer,
    script: Script,
    model: str = "qwen",
    *,
    kind: ProviderKind = ProviderKind.OPENAI_COMPAT,
    key: str = KEY,
) -> ServerCheck:
    server.script("GET", "/v1/models", script)
    result = await asyncio.wait_for(check_server(ProviderConfig(kind, server.base_url, key), model), 30)
    # One sentence, for the user: nothing that the server said, and never the key.
    assert "\n" not in result.text
    assert result.text.endswith(".")
    assert KEY[:12] not in result.text
    # Only the list of models, which costs nothing.
    assert {(request.method, request.path) for request in server.requests} == {("GET", "/v1/models")}
    return result


@pytest.mark.parametrize(
    ("kind", "body", "model"),
    [
        (ProviderKind.OPENAI_COMPAT, OPENAI_LIST, "qwen"),
        (ProviderKind.OPENAI_COMPAT, OPENAI_LIST, "llama3"),  # Ollama adds ":latest"
        (ProviderKind.ANTHROPIC, ANTHROPIC_LIST, "claude-x"),
        (ProviderKind.GEMINI, GEMINI_LIST, "gemini-x"),
    ],
)
async def test_the_server_has_the_model(
    server: FakeServer, kind: ProviderKind, body: str, model: str
) -> None:
    result = await _check(server, Script(body=body), model, kind=kind)
    assert result.found is Found.MODEL
    assert result.text == f"Connected to {host_of(server.base_url)}, which has the model."
    assert result.models


async def test_without_a_model_it_says_which_one_is_used(server: FakeServer) -> None:
    result = await _check(server, Script(body=OPENAI_LIST), "")
    assert result.found is Found.MODEL
    assert result.text.endswith("Without a name, LM Chat uses the first model, qwen.")


async def test_without_a_model_one_that_cannot_chat_is_not_the_one_that_is_used(server: FakeServer) -> None:
    listed = [{"id": "text-embedding-nomic-embed-text-v1.5"}, {"id": "qwen"}]
    result = await _check(server, Script(body=json.dumps({"data": listed})), "")
    assert result.text.endswith("Without a name, LM Chat uses the first model, qwen.")
    result = await _check(server, Script(body=json.dumps({"data": listed[:1]})), "")
    assert (result.found, "no models that can chat" in result.text) == (Found.NO_SUCH_MODEL, True)


@pytest.mark.parametrize(
    ("script", "found", "words"),
    [
        (
            Script(status=401, body=f"wrong key {KEY[:16]}***"),
            Found.KEY_REFUSED,
            "refused the key (HTTP 401)",
        ),
        (Script(status=403, body="no"), Found.NO_LIST, "gives no list of models (HTTP 403)"),
        (
            Script(status=401, body='{"error": {"message": "Missing scopes: api.model.read."}}'),
            Found.NO_LIST,
            "gives no list of models (HTTP 401)",
        ),
        (Script(status=400, body="API key not valid"), Found.KEY_REFUSED, "refused the key (HTTP 400)"),
        (
            Script(body=json.dumps({"data": [{"id": "gemma"}]})),
            Found.NO_SUCH_MODEL,
            "is not in its list",
        ),
        (Script(body='{"data": []}'), Found.NO_SUCH_MODEL, "it lists no models"),
        (Script(status=404, body="no such page"), Found.NO_LIST, "gives no list of models (HTTP 404)"),
        (Script(status=501, body="not here"), Found.NO_LIST, "gives no list of models (HTTP 501)"),
        (Script(status=302, headers={"Location": "/x"}, body=""), Found.NO_LIST, "gives no list of models"),
        (Script(body="<html>Welcome</html>"), Found.NO_LIST, "gives no list of models"),
        (Script(status=503, body="down"), Found.ERROR, "answers with an error (HTTP 503)"),
        (Script(status=429, body="wait"), Found.ERROR, "answers with an error (HTTP 429)"),
    ],
    ids=lambda value: f"{value.status}" if isinstance(value, Script) else "",
)
async def test_the_failures_are_told_apart(
    server: FakeServer, script: Script, found: Found, words: str
) -> None:
    result = await _check(server, script)
    assert result.found is found
    assert words in result.text
    assert host_of(server.base_url) in result.text


async def test_a_server_that_wants_a_key(server: FakeServer) -> None:
    result = await _check(server, Script(status=401, body="who are you"), key="")
    assert (result.found, "wants a key" in result.text) == (Found.KEY_REFUSED, True)


async def test_nobody_answers() -> None:
    address = nobody()
    config = ProviderConfig(ProviderKind.OPENAI_COMPAT, f"http://{address}/v1", KEY)
    result = await asyncio.wait_for(check_server(config, "m"), 30)
    assert result.found is Found.NO_ANSWER
    assert result.text.startswith(f"Nobody answers at {address}.")


async def test_the_time_is_limited(server: FakeServer) -> None:
    server.script("GET", "/v1/models", Script(delay_s=3600))
    config = ProviderConfig(ProviderKind.OPENAI_COMPAT, server.base_url)
    result = await asyncio.wait_for(check_server(config, "m", timeout_s=0.05), 30)
    assert result == ServerCheck(
        Found.NO_ANSWER, f"{host_of(server.base_url)} did not answer in 0.05 seconds."
    )


@pytest.mark.parametrize("how", ["list", "error", "time", "cancel"])
async def test_the_connection_is_closed_however_it_ends(how: str) -> None:
    class Client(FakeProvider):
        closed = 0

        async def list_models(self) -> tuple[ModelInfo, ...]:
            if how == "error":
                raise ProviderError(ProviderErrorKind.NETWORK, "off")
            if how != "list":
                await asyncio.Event().wait()
            return (ModelInfo("m"),)

        async def aclose(self) -> None:
            self.closed += 1

    client = Client()
    config = ProviderConfig(ProviderKind.OPENAI_COMPAT, "http://h/v1")
    limit = 0.01 if how == "time" else 30
    task = asyncio.ensure_future(
        check_server(config, "m", provider_factory=lambda _config: client, timeout_s=limit)
    )
    await asyncio.sleep(0)
    if how == "cancel":
        task.cancel()
    await asyncio.wait([task])
    assert (task.cancelled(), client.closed) == (how == "cancel", 1)


async def test_https_to_a_server_without_it() -> None:
    async def answer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        # All that the client says first is read: Windows cuts a connection that closes with unread bytes.
        head = await reader.readexactly(5)
        await reader.readexactly(int.from_bytes(head[3:]))
        writer.write(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n")
        await reader.read()
        writer.close()

    async with await asyncio.start_server(answer, "127.0.0.1", 0) as plain:
        port = plain.sockets[0].getsockname()[1]
        config = ProviderConfig(ProviderKind.OPENAI_COMPAT, f"https://127.0.0.1:{port}/v1")
        result = await asyncio.wait_for(check_server(config, "m"), 30)
    assert result.found is Found.NO_ANSWER
    assert "no secure connection" in result.text


async def test_a_key_that_no_header_can_have_is_not_the_fault_of_the_server(server: FakeServer) -> None:
    config = ProviderConfig(ProviderKind.OPENAI_COMPAT, server.base_url, "two\nlines")
    result = await asyncio.wait_for(check_server(config, "m"), 30)
    assert result.found is Found.ERROR
    assert "could not be asked" in result.text
    assert not server.requests


async def test_a_proxy_that_cannot_be_used(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTP_PROXY", "socks5://user:placeholder-pw@proxy.example")
    config = ProviderConfig(ProviderKind.OPENAI_COMPAT, "http://models.example/v1")
    result = await asyncio.wait_for(check_server(config, "m"), 30)
    assert result.found is Found.NO_ANSWER
    assert "HTTP_PROXY names a socks5:// proxy" in result.text
    assert "placeholder-pw" not in result.text


@pytest.mark.parametrize(
    ("url", "host"),
    [
        ("http://localhost:1234/v1", "localhost:1234"),
        ("https://api.openai.com:443/v1", "api.openai.com"),
        ("https://user:placeholder-pw@gw.example/key?x=placeholder", "gw.example"),
        ("https://api.openai.com@evil.example/v1", "evil.example"),
        ("http://[::1]:8000/v1", "[::1]:8000"),
        ("http://", "this address"),
        ("http://127\u30020\u30020\u30021/v1", "this address"),  # a dot for some programs, and not for others
        ("https://\u0430pi.openai.com/v1", "xn--pi-6kc.openai.com"),  # the first letter is not an "a"
    ],
)
def test_the_host_that_a_button_names(url: str, host: str) -> None:
    assert host_of(url) == host
