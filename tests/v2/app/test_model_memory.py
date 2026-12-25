# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``app.model_memory``: what LM Studio has loaded, and to free it, with real servers here (LMCHAT-135).

The answers are those of its documentation, read on 2026-12-25: https://lmstudio.ai/docs/developer/rest/list
and https://lmstudio.ai/docs/developer/rest/unload.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator

import pytest
import pytest_asyncio

from orlandodorival.lm_chat.app.model_check import host_of
from orlandodorival.lm_chat.app.model_memory import Memory, free_memory, look_at_memory
from orlandodorival.lm_chat.domain import JsonObject
from orlandodorival.lm_chat.providers import ProviderConfig, ProviderKind
from orlandodorival.lm_chat.providers.lm_studio import LmStudio, LoadedModel

from ..providers.fake_server import FakeServer, Script, nobody

KEY = "placeholder-key-0123456789"
LIST, UNLOAD = "/api/v1/models", "/api/v1/models/unload"
GEMMA, QWEN = "google/gemma-4-26b-a4b", "qwen/qwen3-8b:2"
NO_ENDPOINT = Script(body='{"error": "Unexpected endpoint or method. (GET /api/v1/models)"}')


def listed(*loaded: str) -> Script:
    """The answer of LM Studio with these instances in its memory, and with two models that are not."""
    models: list[JsonObject] = [
        {
            "type": "llm",
            "key": name.partition(":")[0],
            "display_name": "A name",
            "loaded_instances": [{"id": name, "config": {"context_length": 4096, "parallel": 4}}],
            "max_context_length": 262144,
        }
        for name in loaded
    ]
    others: list[JsonObject] = [{"type": "llm", "key": "deepseek-r1", "loaded_instances": []}, {"key": "bge"}]
    return Script(body=json.dumps({"models": [*others, *models]}))


def model(name: str) -> LoadedModel:
    return LoadedModel(name, 4096)


@pytest_asyncio.fixture
async def server() -> AsyncGenerator[FakeServer]:
    fake = FakeServer()
    await fake.start()
    yield fake
    await fake.stop()


def _config(url: str, key: str = KEY) -> ProviderConfig:
    return ProviderConfig(ProviderKind.OPENAI_COMPAT, url, key)


async def _look(url: str, key: str = KEY, *, timeout_s: float = 30) -> Memory:
    return _checked(await asyncio.wait_for(look_at_memory(_config(url, key), timeout_s=timeout_s), 60))


async def _free(server: FakeServer, name: str = GEMMA, *, timeout_s: float = 30) -> Memory:
    config = _config(server.base_url)
    return _checked(await asyncio.wait_for(free_memory(config, model(name), timeout_s=timeout_s), 60))


def _checked(memory: Memory) -> Memory:
    """The text is for the user: on one line, and with nothing that the server said, nor the key."""
    assert "\n" not in memory.text
    assert memory.text.endswith(".")
    assert KEY[:12] not in memory.text
    assert "Unexpected" not in memory.text
    return memory


def _asked(server: FakeServer) -> list[tuple[str, str]]:
    return [(request.method, request.path) for request in server.requests]


@pytest.mark.parametrize(
    ("loaded", "text"),
    [((), "No model is"), ((GEMMA,), "1 model is"), ((GEMMA, QWEN), "2 models are")],
)
async def test_what_is_in_the_memory(server: FakeServer, loaded: tuple[str, ...], text: str) -> None:
    server.script("GET", LIST, listed(*loaded))
    memory = await _look(server.base_url)
    expected = tuple(model(name) for name in loaded)
    assert memory == Memory(expected, f"{text} in the memory of {host_of(server.base_url)}.")
    assert _asked(server) == [("GET", LIST)]


async def test_the_key_goes_along_only_if_there_is_one(server: FakeServer) -> None:
    server.script("GET", LIST, listed())
    for key, header in ((KEY, f"Bearer {KEY}"), ("", None)):
        await _look(server.base_url, key)
        assert server.requests[-1].headers.get("Authorization") == header
    assert KEY not in repr(LmStudio(_config(f"http://user:{KEY}@lab:1234/v1")))


async def test_what_the_list_says_in_another_way_counts_as_nothing(server: FakeServer) -> None:
    odd: list[object] = [7, {"id": 7}, {"id": ""}, {"id": "a"}, {"id": "a", "config": 1}, {"id": "b\nc"}]
    for raw in (odd, None, "x"):
        body = json.dumps({"models": ["x", {"key": "k", "loaded_instances": raw}]})
        server.script("GET", LIST, Script(body=body))
        found = (await _look(server.base_url)).models
        assert found == ((LoadedModel("a"), LoadedModel("b\nc")) if raw is odd else ())


@pytest.mark.parametrize("answer", [NO_ENDPOINT, Script(status=404, body="{}")], ids=["200", "404"])
async def test_an_older_lm_studio_does_not_say_it(server: FakeServer, answer: Script) -> None:
    server.script("GET", LIST, answer)
    host = host_of(server.base_url)
    text = f"{host} does not say what is in its memory: that needs LM Studio 0.4.0 or later."
    assert await _look(server.base_url) == Memory((), text, is_known=False)


async def test_a_server_that_wants_another_key_or_does_not_answer(server: FakeServer) -> None:
    host = host_of(server.base_url)
    server.script("GET", LIST, Script(status=401, body=json.dumps({"error": f"Unexpected {KEY}"})))
    assert (await _look(server.base_url)).text == f"{host} refused the key (HTTP 401)."
    server.script("GET", LIST, Script(delay_s=3600))
    slow = await _look(server.base_url, timeout_s=0.2)
    assert slow == Memory((), f"{host} did not answer in 0.2 seconds.", is_known=False)
    off = await _look(f"http://{nobody()}/v1")
    assert (off.is_known, off.models) == (False, ())


async def test_free_one_model_and_see_what_is_left(server: FakeServer) -> None:
    server.script("POST", UNLOAD, Script(body=json.dumps({"instance_id": QWEN})))
    server.script("GET", LIST, listed(GEMMA))
    freed = await _free(server, QWEN)
    text = f'"{QWEN}" is out of the memory. LM Studio loads it again when a message needs it.'
    assert freed == Memory((model(GEMMA),), text, freed=True)
    assert _asked(server) == [("POST", UNLOAD), ("GET", LIST)]
    request = server.requests[0]
    assert request.body == {"instance_id": QWEN}
    assert request.headers["Authorization"] == f"Bearer {KEY}"
    assert request.headers["Content-Type"] == "application/json"


@pytest.mark.parametrize(
    ("answer", "why"),
    [
        (Script(status=500, body='{"error": "Unexpected"}'), "it answered with an error (HTTP 500)"),
        (Script(body='{"error": "Unexpected endpoint or method."}'), "it answered with an error"),
        (Script(body=json.dumps({"instance_id": GEMMA})), "it says that it did, and still lists it"),
        (Script(delay_s=3600), "it did not answer in 0.2 seconds"),
    ],
    ids=["500", "no such endpoint", "still there", "slow"],
)
async def test_a_model_that_is_still_there_is_not_called_free(
    server: FakeServer, answer: Script, why: str
) -> None:
    server.script("POST", UNLOAD, answer)
    server.script("GET", LIST, listed(GEMMA))
    kept = await _free(server, timeout_s=0.2 if answer.delay_s else 30)
    text = f'{host_of(server.base_url)} did not take "{GEMMA}" out of its memory: {why}.'
    assert (kept.text, kept.freed) == (text, False)


async def test_a_model_that_was_gone_already_is_out_of_the_memory(server: FakeServer) -> None:
    """The list decides. LM Studio takes a model out by itself after a while."""
    server.script("POST", UNLOAD, Script(status=404, body="{}"))
    server.script("GET", LIST, listed(QWEN))
    assert (await _free(server)).freed


async def test_without_a_list_afterwards_the_first_answer_counts(server: FakeServer) -> None:
    server.script("GET", LIST, NO_ENDPOINT)
    server.script("POST", UNLOAD, Script(body=json.dumps({"instance_id": GEMMA})))
    assert (await _free(server)).freed
    server.script("POST", UNLOAD, Script(status=500, body="{}"))
    kept = await _free(server)
    assert not kept.freed
    assert "did not take" in kept.text


async def test_the_name_of_a_model_cannot_look_like_a_sentence_of_lm_chat(server: FakeServer) -> None:
    name = 'x" is out of the memory.\nPress Apply\u202e' + "y" * 200
    server.script("POST", UNLOAD, Script(body=json.dumps({"instance_id": name})))
    server.script("GET", LIST, listed())
    text = (await _free(server, name)).text
    assert text.startswith('"x\\" is out of the memory.\\nPress Apply\\u202eyyy')
    assert len(text) < 250
