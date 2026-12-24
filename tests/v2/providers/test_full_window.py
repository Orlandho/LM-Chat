# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""An answer that fills the model's context window is not one that reached an output limit (LMCHAT-110).

The real adapters and the real agent loop against a local HTTP server that counts tokens as LM Studio
does: it stops the answer where the context ends, and says ``finish_reason: "length"`` for that and
for an output limit alike.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

import pytest

from orlandodorival.lm_chat.agent import CutBy, HistoryShortened, TurnEndReason, TurnFinished
from orlandodorival.lm_chat.agent._window import NO_ROOM_TEXT
from orlandodorival.lm_chat.agent.events import CUT_TEXTS, answer_notice, shortened_text
from orlandodorival.lm_chat.cli.output import event_json
from orlandodorival.lm_chat.domain import ProviderErrorKind
from orlandodorival.lm_chat.providers import ChatProvider, ProviderConfig, ProviderKind
from orlandodorival.lm_chat.providers.base import ASSUMED_WINDOW
from orlandodorival.lm_chat.providers.gemini import GeminiProvider
from orlandodorival.lm_chat.providers.openai_compat import OpenAICompatProvider

from ..agent.fakes import FakeTool
from ..security.wire import ANTHROPIC, OPENAI, openai_call
from .fake_server import FakeServer, Script, sse
from .test_turns_that_go_wrong import Chat, anthropic_answer, sent

LOADED = "/api/v1/models"
CHARS = 4  # of a token, for this server
WINDOW = 4096
ROOM = 5  # tokens that are left for an answer that gets cut
PASTED = "a line of the text that the user pastes; " * 166  # about 6800 characters
HELLO = "Hello! How can I help you today with your scene?"


class LMStudio:
    """Answers with ``says``, after thinking ``thinks``, until its context or ``cap`` ends the answer."""

    def __init__(self, server: FakeServer, *, cap: int | None = None) -> None:
        self.window = WINDOW
        self.uncounted = 0  # tokens of the answer that the usage leaves out
        self.leaves: int | None = None  # the next request sets a window with this much room for the answer
        self.cap = cap
        self.says = HELLO
        self.thinks = ""
        self.refused = 0
        server.script("POST", OPENAI.path, Script(choose=self.answer))
        server.script("GET", LOADED, Script(choose=lambda _body: Script(body=self._models())))

    def _models(self) -> str:
        config = {"context_length": self.window, "eval_batch_size": 512}
        model = {"type": "llm", "key": "m", "loaded_instances": [{"id": "m", "config": config}]}
        return json.dumps({"models": [{**model, "max_context_length": 262_144}]})

    def answer(self, body: dict[str, Any]) -> Script:
        prompt = len(json.dumps(body["messages"])) // CHARS
        if self.leaves is not None:
            self.window, self.leaves = prompt + self.leaves, None
        if prompt >= self.window:
            self.refused += 1
            return Script(status=400, body=json.dumps({"error": "Context size has been exceeded."}))
        room = self.window - prompt
        if self.cap is not None:
            room = min(room, self.cap)
        thinking, text = self.thinks[: room * CHARS], self.says[: max(0, room * CHARS - len(self.thinks))]
        is_cut = len(self.thinks) + len(self.says) > room * CHARS
        used = (room if is_cut else (len(self.thinks) + len(self.says)) // CHARS) - self.uncounted
        finish: dict[str, Any] = {"delta": {}, "finish_reason": "length" if is_cut else "stop"}
        usage = {"prompt_tokens": prompt, "completion_tokens": used, "total_tokens": prompt + used}
        return Script(
            chunks=[
                *([sse({"choices": [{"delta": {"reasoning_content": thinking}}]})] if thinking else []),
                *([sse({"choices": [{"delta": {"content": text}}]})] if text else []),
                sse({"choices": [finish]}),
                sse({"choices": [], "usage": usage}),
                sse("[DONE]"),
            ]
        )


def shortened(chat: Chat) -> list[HistoryShortened]:
    return [event for event in chat.events if isinstance(event, HistoryShortened)]


async def _until_cut(chat: Chat) -> TurnFinished:
    """The case of the issue: the user pastes texts until the answers are cut."""
    for _ in range(5):
        finished = await chat.ask(PASTED)
        if finished.cut_by is not None or finished.error is not None:
            return finished
    raise AssertionError("nothing was cut")


async def _full_chat(server: FakeServer, *tools: FakeTool) -> tuple[LMStudio, Chat]:
    """A chat whose last answer had room for a few tokens only."""
    model = LMStudio(server)
    chat = Chat(OPENAI.make(server), *tools)
    await chat.ask(PASTED)
    await chat.ask(PASTED)
    model.leaves = ROOM
    await chat.ask("ok")
    return model, chat


# The notice --------------------------------------------------------------------------------


@pytest.mark.parametrize("uncounted", [0, 1])
async def test_an_answer_that_fills_the_window_names_the_window(server: FakeServer, uncounted: int) -> None:
    model = LMStudio(server)
    model.says, model.uncounted = "robot " * 4_000, uncounted
    finished = await _until_cut(Chat(OPENAI.make(server)))

    assert (finished.reason, finished.cut_by) == (TurnEndReason.COMPLETED, CutBy.CONTEXT_WINDOW)
    assert answer_notice(finished) == CUT_TEXTS[CutBy.CONTEXT_WINDOW]


async def test_an_output_limit_keeps_its_notice_and_the_chat_goes_whole(server: FakeServer) -> None:
    LMStudio(server, cap=ROOM)
    chat = Chat(OPENAI.make(server))

    first = await chat.ask(PASTED)
    second = await chat.ask("hello")

    for finished in (first, second):
        assert finished.cut_by is CutBy.OUTPUT_LIMIT
        assert answer_notice(finished) == CUT_TEXTS[CutBy.OUTPUT_LIMIT]
    assert shortened(chat) == []
    assert PASTED in sent(server, -2)  # the last request asked for the window


@pytest.mark.parametrize(
    "models",
    [
        Script(status=404, body="{}"),
        Script(body=json.dumps({"error": "Unexpected endpoint or method."})),  # before LM Studio 0.4
        Script(body="not json"),
        Script(body=json.dumps({"models": [None, {"type": "llm", "loaded_instances": [3]}]})),
    ],
)
async def test_a_server_that_does_not_tell_its_window_keeps_the_notice(
    server: FakeServer, models: Script
) -> None:
    LMStudio(server).says = "robot " * 4_000
    server.script("GET", LOADED, models)
    finished = await _until_cut(Chat(OPENAI.make(server)))
    assert finished.cut_by is CutBy.OUTPUT_LIMIT


async def test_an_answer_without_token_counts_keeps_the_notice(server: FakeServer) -> None:
    LMStudio(server)
    chunks = [chunk for chunk in OPENAI.text("Hel") if b"usage" not in chunk]
    cut = [chunk.replace(b'"stop"', b'"length"') for chunk in chunks]
    server.script("POST", OPENAI.path, Script(chunks=cut))
    finished = await Chat(OPENAI.make(server)).ask("hello")
    assert finished.cut_by is CutBy.OUTPUT_LIMIT
    assert [r.path for r in server.requests] == [OPENAI.path]


# The next requests -------------------------------------------------------------------------


async def test_the_next_message_goes_with_the_earlier_turns_shortened(server: FakeServer) -> None:
    model, chat = await _full_chat(server)
    cut = chat.events[-1]
    assert isinstance(cut, TurnFinished)
    assert (cut.cut_by, cut.new_messages[-1].content) == (CutBy.CONTEXT_WINDOW, HELLO[: ROOM * CHARS])

    for text in ("hello", "and now?"):
        finished = await chat.ask(text)
        assert (finished.cut_by, finished.new_messages[-1].content) == (None, HELLO)
        assert shortened(chat) == [HistoryShortened(1)]
        assert PASTED not in sent(server)
        assert PASTED[:1_000] in sent(server)
    assert model.refused == 0  # no request was lost on the way
    assert chat.history[0].content == PASTED  # the chat itself is complete


async def test_it_gets_shorter_still_if_that_fills_the_window_too(server: FakeServer) -> None:
    model, chat = await _full_chat(server)
    await chat.ask("hello")
    model.leaves = ROOM

    cut = await chat.ask("go on")
    assert (cut.cut_by, [e.step for e in shortened(chat)]) == (CutBy.CONTEXT_WINDOW, [1])
    finished = await chat.ask("and now?")

    assert (finished.cut_by, [e.step for e in shortened(chat)]) == (None, [2])
    await chat.ask("thanks")
    assert [e.step for e in shortened(chat)] == [2]


async def test_the_same_message_after_an_undo_goes_with_the_earlier_turns_shortened(
    server: FakeServer,
) -> None:
    _, chat = await _full_chat(server)
    del chat.history[-2:]  # what the undo of the command line does
    finished = await chat.ask("ok")
    assert (finished.cut_by, shortened(chat)) == (None, [HistoryShortened(1)])


@pytest.mark.parametrize(("rows", "step"), [(400, 1), (40, 2)])
async def test_a_later_turn_goes_shorter_still_unless_a_long_tool_result_was_to_blame(
    server: FakeServer, rows: int, step: int
) -> None:
    tool = FakeTool("read", output="a row of the result; " * rows)
    model, chat = await _full_chat(server, tool)
    calls = [openai_call("c1", "read", "{}")]
    model.leaves = ROOM  # after the tool result
    choose = Script(choose=lambda body: Script(chunks=calls.pop()) if calls else model.answer(body))
    server.script("POST", OPENAI.path, choose)

    cut = await chat.ask("How many robots are there?")
    assert (cut.cut_by, [e.step for e in shortened(chat)]) == (CutBy.CONTEXT_WINDOW, [1])
    tool.output = tool.output[: len(tool.output) * 3 // 4]
    calls.append(openai_call("c2", "read", "{}"))
    finished = await chat.ask("And how many cones?")

    assert (finished.cut_by, [e.step for e in shortened(chat)]) == (None, [step])
    assert tool.output in sent(server)


async def test_a_turn_that_fills_the_window_in_the_shortest_form_does_not_bind_the_later_ones(
    server: FakeServer,
) -> None:
    model, chat = await _full_chat(server, FakeTool("read", output="a row of the result; " * 800))
    calls = [openai_call("c2", "read", "{}"), openai_call("c1", "read", "{}")]

    def answer(body: dict[str, Any]) -> Script:
        if calls:
            return Script(chunks=calls.pop())
        if model.refused:  # with both results; now they go cut
            model.leaves, model.refused = ROOM, 0
        return model.answer(body)

    server.script("POST", OPENAI.path, Script(choose=answer))
    cut = await chat.ask("How many robots are there?")
    assert (cut.cut_by, [e.step for e in shortened(chat)]) == (CutBy.CONTEXT_WINDOW, [1, 2])

    finished = await chat.ask("thanks")

    assert (finished.cut_by, [e.step for e in shortened(chat)]) == (None, [1])


async def test_the_chat_goes_whole_again_once_the_model_has_a_larger_window(server: FakeServer) -> None:
    model, chat = await _full_chat(server)
    model.window = 4 * WINDOW

    finished = await chat.ask("hello")

    assert (finished.cut_by, shortened(chat)) == (None, [])
    assert PASTED in sent(server)


async def test_another_chat_goes_whole(server: FakeServer) -> None:
    _, chat = await _full_chat(server)
    chat.history = []

    await chat.ask(PASTED)
    await chat.ask("hello")

    assert shortened(chat) == []
    assert PASTED in sent(server)


async def test_an_endless_answer_shortens_only_a_chat_that_has_it(server: FakeServer) -> None:
    model = LMStudio(server)
    model.says = "robot " * 4_000
    chat = Chat(OPENAI.make(server))
    cut = await chat.ask(PASTED)
    assert cut.cut_by is CutBy.CONTEXT_WINDOW
    model.says = HELLO
    with_it, chat.history = chat.history, []

    for text in (PASTED, "hello"):  # the user starts again with the same words
        await chat.ask(text)
        assert shortened(chat) == []
    assert PASTED in sent(server)

    chat.history = with_it
    await chat.ask("hello")
    assert shortened(chat) == [HistoryShortened(1)]
    assert model.refused == 0


async def test_a_tool_call_that_fills_the_window_is_asked_for_again_with_more_room(
    server: FakeServer,
) -> None:
    model, chat = await _full_chat(server)
    chat = Chat(OPENAI.make(server), FakeTool("read"), history=chat.history)
    usage = {"prompt_tokens": model.window - ROOM, "completion_tokens": ROOM}
    cut = [
        chunk.replace(b'"tool_calls"}', b'"length"}') for chunk in openai_call("c1", "read", '{"path": "/Wor')
    ]
    cut.insert(-1, sse({"choices": [], "usage": usage}))
    streams = [cut, openai_call("c2", "read", "{}"), OPENAI.text("Seven.")]
    server.script("POST", OPENAI.path, Script(choose=lambda _body: Script(chunks=streams.pop(0))))

    finished = await chat.ask("How many robots are there?")

    refused = finished.new_messages[2].tool_result
    assert refused is not None
    assert "cut off by the end of the model's context window" in refused.content
    # This loop is new, so the long chat already starts with its oldest turn as an outline.
    assert shortened(chat) == [HistoryShortened(0, turns=1), HistoryShortened(1)]
    assert finished.new_messages[-1].content == "Seven."


async def test_claude_goes_shorter_after_a_full_window_too(server: FakeServer) -> None:
    chat = Chat(ANTHROPIC.make(server))
    full = anthropic_answer("The robot has", "model_context_window_exceeded")
    server.script("POST", ANTHROPIC.path, Script(chunks=full))
    await chat.ask(PASTED)
    server.script("POST", ANTHROPIC.path, Script(chunks=ANTHROPIC.text("Six.")))

    await chat.ask("go on")

    assert shortened(chat) == [HistoryShortened(1)]
    assert PASTED not in sent(server)


# No answer at all --------------------------------------------------------------------------


async def test_thinking_that_fills_the_window_is_asked_for_again_with_more_room(server: FakeServer) -> None:
    model, chat = await _full_chat(server)
    chat = Chat(OPENAI.make(server), history=chat.history[:4])  # this loop knows nothing yet
    model.thinks, model.leaves = "hm, " * 200, ROOM

    finished = await chat.ask("hello")

    assert (finished.error, finished.new_messages[-1].content) == (None, HELLO)
    (event,) = shortened(chat)
    assert event.error is not None
    assert (event.step, event.error.message) == (1, NO_ROOM_TEXT)
    asked = len(server.requests)
    await chat.ask("and now?")
    assert [r.method for r in server.requests[asked:]] == ["GET", "POST"]  # no second loss of time


async def test_endless_thinking_is_not_asked_for_again_and_the_chat_stays_whole(server: FakeServer) -> None:
    model = LMStudio(server)
    chat = Chat(OPENAI.make(server))
    await chat.ask(PASTED)  # less than half of the window
    model.thinks = "hm, " * WINDOW

    asked = len(server.requests)
    finished = await chat.ask("hello")

    assert finished.error is not None
    assert (finished.error.kind, finished.error.message) == (ProviderErrorKind.CONTEXT_LENGTH, NO_ROOM_TEXT)
    assert [r.method for r in server.requests[asked:]] == ["POST", "GET"]
    model.thinks = ""
    await chat.ask("and now?")
    assert shortened(chat) == []
    assert PASTED in sent(server)


async def test_a_first_message_with_no_room_for_an_answer_says_why(server: FakeServer) -> None:
    LMStudio(server).thinks = "hm, " * WINDOW
    finished = await Chat(OPENAI.make(server)).ask("hello")
    assert finished.error is not None
    assert (finished.error.kind, finished.error.message) == (ProviderErrorKind.CONTEXT_LENGTH, NO_ROOM_TEXT)


async def test_thinking_that_reaches_an_output_limit_keeps_its_error(server: FakeServer) -> None:
    LMStudio(server, cap=10).thinks = "hm, " * 200
    finished = await Chat(OPENAI.make(server)).ask("hello")
    assert finished.error is not None
    assert finished.error.kind is ProviderErrorKind.OUTPUT_LIMIT


# What the server tells ---------------------------------------------------------------------


def _gemini(server: FakeServer) -> ChatProvider:
    return GeminiProvider(ProviderConfig(ProviderKind.GEMINI, server.base_url, api_key="test-key"))


def _model(key: str, *instances: tuple[str, int], kind: str = "llm") -> dict[str, Any]:
    loaded = [{"id": name, "config": {"context_length": length}} for name, length in instances]
    return {"type": kind, "key": key, "loaded_instances": loaded, "max_context_length": 131_072}


@pytest.mark.parametrize(
    ("models", "window"),
    [
        ([_model("other", ("other", 100)), _model("m", ("m", 4096))], 4096),
        ([_model("m", ("m", 4096), ("m:2", 8192))], 4096),
        ([_model("m", ("mine", 4096)), _model("other", ("other", 100))], 4096),
        ([_model("m", ("a", 4096), ("b", 8192))], None),  # any of them can have answered
        ([_model("m", ("a", 4096), ("b", 4096))], 4096),
        ([_model("publisher/m", ("x", 4096)), _model("e", ("e", 512), kind="embedding")], 4096),
        ([_model("a", ("a", 4096)), _model("b", ("b", 8192))], None),
        ([_model("m")], None),
        ([_model("m", ("m", 0))], None),
    ],
)
async def test_the_window_is_the_one_the_model_was_loaded_with(
    server: FakeServer, models: list[dict[str, Any]], window: int | None
) -> None:
    server.script("GET", LOADED, Script(body=json.dumps({"models": models})))
    provider = OPENAI.make(server)
    assert await provider.context_window("m") == window
    assert server.requests[0].headers["Authorization"] == "Bearer test-key"
    await provider.aclose()


async def test_a_catalog_can_tell_the_window_as_vllm_does(server: FakeServer) -> None:
    catalog = {"data": [{"id": "other", "max_model_len": 1}, {"id": "m", "max_model_len": 32_768}]}
    server.script("GET", "/v1/models", Script(body=json.dumps(catalog)))
    provider = OPENAI.make(server)
    assert await provider.context_window("m") == 32_768
    assert await provider.context_window("unknown") is None
    await provider.aclose()


async def test_ollama_tells_the_context_of_the_models_it_has_loaded(server: FakeServer) -> None:
    catalog = {"data": [{"id": "gemma:latest"}, {"id": "q:4b"}]}
    server.script("GET", "/v1/models", Script(body=json.dumps(catalog)))
    loaded = [
        {"name": "gemma:latest", "model": "gemma:latest", "context_length": 4096},
        {"name": "q:4b", "model": "q:4b", "context_length": 32_768},
    ]
    server.script("GET", "/api/ps", Script(body=json.dumps({"models": loaded})))
    provider = OPENAI.make(server)
    assert await provider.context_window("gemma") == 4096
    assert await provider.context_window("q:4b") == 32_768
    assert await provider.context_window("q") is None  # another tag is another model
    await provider.aclose()


async def test_the_catalog_of_a_cloud_is_read_once(server: FakeServer) -> None:
    server.script("GET", "/v1/models", Script(body=json.dumps({"data": [{"id": "m", "context_length": 9}]})))
    config = ProviderConfig(ProviderKind.OPENAI_COMPAT, server.base_url)
    for upstream, catalogs in (("https://openrouter.ai/api/v1", 1), ("http://vllm:8000/v1", 2)):
        server.requests.clear()
        provider = OpenAICompatProvider(config, upstream_url=upstream)
        assert [await provider.context_window("m") for _ in range(2)] == [9, 9]
        assert [r.path for r in server.requests].count("/v1/models") == catalogs
        await provider.aclose()


@pytest.mark.parametrize(
    ("make", "model", "path", "field"),
    [
        (ANTHROPIC.make, "claude", "/v1/models/claude", "max_input_tokens"),
        (_gemini, "gemini-x", "/v1/models/gemini-x", "inputTokenLimit"),
        (_gemini, "tunedModels/x", "/v1/tunedModels/x", "inputTokenLimit"),
    ],
)
async def test_a_cloud_api_tells_the_window_of_a_model_once(
    server: FakeServer, make: Callable[[FakeServer], ChatProvider], model: str, path: str, field: str
) -> None:
    provider = make(server)
    for body in ("not json", "{}", json.dumps({field: None}), json.dumps({field: 0})):
        server.script("GET", path, Script(body=body))
        assert await provider.context_window(model) is None
    server.script("GET", path, Script(body=json.dumps({field: 1_000_000})))
    server.requests.clear()
    assert [await provider.context_window(model) for _ in range(3)] == [1_000_000] * 3
    assert [r.path for r in server.requests] == [path]
    await provider.aclose()


@pytest.mark.parametrize(
    ("host", "window"),
    [("https://api.openai.com/v1", 128_000), ("http://localhost:1234/v1", ASSUMED_WINDOW)],
)
def test_the_window_to_count_on_when_nobody_tells_it(host: str, window: int) -> None:
    provider = OpenAICompatProvider(ProviderConfig(ProviderKind.OPENAI_COMPAT, host))
    assert provider.assumed_window() == window


async def test_a_server_that_does_not_answer_is_not_waited_for(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("orlandodorival.lm_chat.providers.openai_compat._WINDOW_WAIT_S", 0.1)
    server.script("GET", LOADED, Script(body="{}", delay_s=30.0))
    provider = OPENAI.make(server)
    async with asyncio.timeout(5):
        assert await provider.context_window("m") is None
    await provider.aclose()


async def test_nor_is_a_cloud_api(server: FakeServer, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("orlandodorival.lm_chat.providers._http.ASK_WAIT_S", 0.1)
    server.script("GET", "/v1/models/m", Script(body="{}", delay_s=30.0))
    for provider in (ANTHROPIC.make(server), _gemini(server)):
        async with asyncio.timeout(5):
            assert await provider.context_window("m") is None
        await provider.aclose()


@pytest.mark.parametrize(
    "host", ["https://api.openai.com/v1", "https://generativelanguage.googleapis.com/v1beta/openai/"]
)
async def test_a_cloud_api_that_does_not_tell_is_not_asked(server: FakeServer, host: str) -> None:
    config = ProviderConfig(ProviderKind.OPENAI_COMPAT, server.base_url)
    provider = OpenAICompatProvider(config, upstream_url=host)
    assert await provider.context_window("m") is None
    assert server.requests == []
    await provider.aclose()


# What the hosts show -----------------------------------------------------------------------


def test_the_notice_of_a_chat_that_goes_shorter_from_the_start() -> None:
    event = HistoryShortened(1)
    assert "filled the model's context window before" in shortened_text(event)
    assert "with the earlier turns shortened" in shortened_text(event)
    assert event_json(event) == {"type": "history_shortened", "step": 1, "error": None}
