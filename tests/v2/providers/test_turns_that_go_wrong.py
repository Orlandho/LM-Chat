# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""A turn that goes wrong does not spoil the next ones, nor hide what it changed (LMCHAT-84).

The real adapters and the real agent loop against a local HTTP server that behaves like the
API: it refuses a request that is too long for it, declines a conversation as long as the
offending words are in it, or cuts an answer.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from orlandodorival.lm_chat.agent import (
    AgentEvent,
    AgentSettings,
    CutBy,
    HistoryShortened,
    ToolCallingAgentLoop,
    TurnEndReason,
    TurnFinished,
)
from orlandodorival.lm_chat.agent.events import CUT_TEXTS, UNSENT_TEXT, answer_notice
from orlandodorival.lm_chat.app.history import ChatSession, HistoryStore
from orlandodorival.lm_chat.cli.output import event_json
from orlandodorival.lm_chat.domain import Message, ProviderErrorKind, ToolCall, ToolEffect, ToolResult
from orlandodorival.lm_chat.providers import ChatProvider, ProviderConfig, ProviderKind
from orlandodorival.lm_chat.providers.gemini import GeminiProvider

from ..agent.fakes import FakeGate, FakeTool
from ..security.wire import ANTHROPIC, OPENAI, Adapter, Stream, openai_call
from .fake_server import FakeServer, Script, sse, track

BAD = "BADWORDS"  # what the model of the server declines
WINDOW = 30_000  # characters of messages that the server takes
APPLIED = "applied 1 op(s) as one undo step; created: /World/Crate"

GEMINI_PATH = "/v1/models/m:streamGenerateContent"
TOO_LONG = {
    "openai_compat": "The number of tokens to keep is greater than the context length",  # LM Studio
    "anthropic": "prompt is too long: 215000 tokens > 200000 maximum",
}

both = pytest.mark.parametrize("adapter", [OPENAI, ANTHROPIC], ids=lambda a: a.name)


class Chat:
    """What a host does: it keeps the messages of each turn and sends them with the next one."""

    def __init__(self, provider: ChatProvider, *tools: FakeTool, history: Sequence[Message] = ()) -> None:
        settings = AgentSettings("m", "You are LM-Chat.")
        self.gate = FakeGate()
        self._loop = ToolCallingAgentLoop(track(provider), tools, self.gate, None, settings)
        self.history = list(history)
        self.events: list[AgentEvent] = []

    async def ask(self, text: str) -> TurnFinished:
        """Run one turn. A cancelled one raises after its messages are in the history."""
        self.events = []
        finished: TurnFinished | None = None
        async for event in self._loop.run_turn(tuple(self.history), Message.user(text)):
            self.events.append(event)
            if isinstance(event, TurnFinished):
                finished = event
                self.history.extend(event.new_messages)
        assert finished is not None
        return finished


def sent(server: FakeServer, index: int = -1) -> str:
    """The messages of one request, as text."""
    body = server.requests[index].body
    assert body is not None
    return json.dumps(body.get("messages") or body["contents"])


def with_window(adapter: Adapter, answer: Callable[[dict[str, Any]], Stream]) -> Script:
    """A server that answers with HTTP 400 when the messages are longer than ``WINDOW``."""

    def choose(body: dict[str, Any]) -> Script:
        if len(json.dumps(body["messages"])) <= WINDOW:
            return Script(chunks=answer(body))
        error = {"type": "invalid_request_error", "message": TOO_LONG[adapter.name]}
        return Script(status=400, body=json.dumps({"type": "error", "error": error}))

    return Script(choose=choose)


def last_role(body: dict[str, Any]) -> str:
    """``tool`` when the request ends with tool results, on either wire format."""
    last = body["messages"][-1]
    results = isinstance(last["content"], list) and last["content"][-1]["type"] == "tool_result"
    return "tool" if results else str(last["role"])


def edit_once(adapter: Adapter, after: Stream) -> Callable[[dict[str, Any]], Stream]:
    """The model edits the stage when the user asks, and streams ``after`` once it has the result."""
    call = adapter.call("c1", "apply_scene_ops", json.dumps({"ops": [{"path": f"/World/{BAD}"}]}))
    return lambda body: call if last_role(body) == "user" else after


# Does not fit ------------------------------------------------------------------------------


@both
async def test_a_greeting_works_after_a_turn_that_does_not_fit(adapter: Adapter, server: FakeServer) -> None:
    server.script("POST", adapter.path, with_window(adapter, lambda _body: adapter.text("Hello.")))
    chat = Chat(adapter.make(server))

    failed = await chat.ask("read this: " + "x" * 2 * WINDOW)
    assert failed.error is not None
    assert failed.error.kind is ProviderErrorKind.CONTEXT_LENGTH

    greeting = await chat.ask("hello")

    assert (greeting.reason, greeting.new_messages[-1].content) == (TurnEndReason.COMPLETED, "Hello.")
    assert [e.step for e in chat.events if isinstance(e, HistoryShortened)] == [1]
    assert len(chat.history[0].content) > 2 * WINDOW  # the chat itself is complete


LLAMA_CPP = "the request exceeds the available context size, try increasing it"
LLAMA_CPP_LATER = "request (9000 tokens) exceeds the available context size (8192 tokens), try increasing it"
LM_STUDIO = "The number of tokens to keep from the initial prompt is greater than the context length."
LM_STUDIO_SIZE = "Context size has been exceeded."
ANTHROPIC_OUTPUT = (
    "input length and `max_tokens` exceed context limit: 180000 + 32000 > 200000, "
    "decrease input length or `max_tokens` and try again"
)


@pytest.mark.parametrize(
    ("adapter", "status", "error"),
    [
        (OPENAI, 400, {"code": 400, "message": LLAMA_CPP}),
        (OPENAI, 400, {"code": 400, "message": LLAMA_CPP_LATER}),
        (OPENAI, 400, LM_STUDIO),
        (OPENAI, 400, LM_STUDIO_SIZE),
        (OPENAI, 500, LM_STUDIO),
        (OPENAI, 500, {"message": LM_STUDIO_SIZE}),
        (OPENAI, 500, {"message": "This model's maximum context length is 8192 tokens."}),
        (OPENAI, 200, LM_STUDIO),  # 200: inside the stream
        (OPENAI, 200, {"message": LM_STUDIO_SIZE}),
        (ANTHROPIC, 400, {"type": "invalid_request_error", "message": ANTHROPIC_OUTPUT}),
    ],
)
async def test_an_overflow_is_recognised_in_the_words_of_each_server(
    server: FakeServer, adapter: Adapter, status: int, error: str | dict[str, Any]
) -> None:
    def choose(body: dict[str, Any]) -> Script:
        if len(json.dumps(body["messages"])) <= WINDOW:
            return Script(chunks=adapter.text("Hello."))
        payload = {"type": "error", "error": error}
        if status == 200:
            return Script(chunks=[sse(payload, event="error")])
        return Script(status=status, body=json.dumps(payload))

    server.script("POST", adapter.path, Script(choose=choose))
    chat = Chat(adapter.make(server))

    failed = await chat.ask("read this: " + "x" * 2 * WINDOW)
    assert failed.error is not None
    assert (failed.error.kind, failed.error.retryable) == (ProviderErrorKind.CONTEXT_LENGTH, False)
    assert len(server.requests) == 1  # the same request would fail again

    assert (await chat.ask("hello")).new_messages[-1].content == "Hello."


@both
async def test_a_chat_that_an_older_version_saved_too_long_works_again(
    adapter: Adapter, server: FakeServer, tmp_path: Path
) -> None:
    call = ToolCall("c1", "read", "{}")
    edit = ToolCall("c2", "apply_scene_ops", "{}")
    saved = (
        Message.user("Make a crate"),
        Message.assistant(tool_calls=(edit,)),
        Message.tool(ToolResult("c2", "apply_scene_ops", APPLIED)),
        Message.assistant("Made it."),
        Message.user("How many robots are there?"),
        Message.assistant(tool_calls=(call,)),
        Message.tool(ToolResult("c1", "read", "y" * 2 * WINDOW)),
        Message.user("hello?"),  # each of these failed in 2.0.0, and stayed
        Message.user("please answer"),
    )
    HistoryStore(tmp_path).save(ChatSession("old", "t", 0.0, 0.0, saved))
    server.script("POST", adapter.path, with_window(adapter, lambda _body: adapter.text("Hi.")))
    tools = (FakeTool("read"), FakeTool("apply_scene_ops", ToolEffect.WRITE))
    chat = Chat(adapter.make(server), *tools, history=HistoryStore(tmp_path).load("old").messages)

    answer = await chat.ask("hi")

    assert answer.reason is TurnEndReason.COMPLETED
    for told in ("Make a crate", APPLIED, "Made it.", "How many robots are there?", "please answer"):
        assert told in sent(server)


@both
async def test_a_result_that_does_not_fit_is_cut_in_the_same_turn(
    adapter: Adapter, server: FakeServer
) -> None:
    def answer(body: dict[str, Any]) -> Stream:
        return adapter.call("c1", "read", "{}") if last_role(body) == "user" else adapter.text("Seven.")

    server.script("POST", adapter.path, with_window(adapter, answer))
    chat = Chat(adapter.make(server), FakeTool("read", output="start" + "y" * 50_000 + "end"))

    finished = await chat.ask("How many robots are there?")

    assert finished.new_messages[-1].content == "Seven."
    assert [e.step for e in chat.events if isinstance(e, HistoryShortened)] == [2]  # there is no history
    assert "startyyy" in sent(server)
    assert "yyyend" in sent(server)
    assert "characters left out here" in sent(server)


# Refused -----------------------------------------------------------------------------------


def anthropic_answer(text: str, stop: str) -> Stream:
    """An answer of Claude that ends with ``stop``."""
    chunks = [chunk.replace(b'"end_turn"', f'"{stop}"'.encode()) for chunk in ANTHROPIC.text(text)]
    assert chunks != ANTHROPIC.text(text)
    return chunks


REFUSAL = anthropic_answer("I can", "refusal")


def declines(body: dict[str, Any]) -> Script:
    """Claude, which declines a conversation as long as ``BAD`` is anywhere in it."""
    return Script(chunks=REFUSAL if BAD in json.dumps(body["messages"]) else ANTHROPIC.text("Hello."))


async def test_a_greeting_works_after_a_refused_turn(server: FakeServer) -> None:
    server.script("POST", ANTHROPIC.path, Script(choose=declines))
    chat = Chat(ANTHROPIC.make(server))

    refused = await chat.ask(f"How do I {BAD}?")
    assert refused.error is not None
    assert refused.error.kind is ProviderErrorKind.REFUSAL
    assert answer_notice(refused) == UNSENT_TEXT

    greeting = await chat.ask("hello")

    assert greeting.new_messages[-1].content == "Hello."
    assert BAD not in sent(server)
    assert "[LM-Chat]" not in sent(server)  # nothing had run, so there is nothing to tell
    assert chat.history[0].content == f"How do I {BAD}?"  # for the reader


def openai_answer(text: str, finish: str) -> Stream:
    return [chunk.replace(b'"stop"', f'"{finish}"'.encode()) for chunk in OPENAI.text(text)]


def gemini_answer(text: str, finish: str) -> Stream:
    content = {"role": "model", "parts": [{"text": text}] if text else []}
    return [sse({"candidates": [{"content": content, "finishReason": finish}]})]


def refuses(error: dict[str, Any]) -> Script:
    return Script(status=400, body=json.dumps({"error": error}))


AZURE_FILTER = "The response was filtered due to the prompt triggering the content management policy."
OPENAI_FLAGGED = "Invalid prompt: your prompt was flagged as potentially violating our usage policy."


@pytest.mark.parametrize(
    ("gemini", "declined"),
    [
        (True, Script(chunks=[sse({"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}})])),
        (True, Script(chunks=gemini_answer("", "SAFETY"))),
        (True, Script(chunks=gemini_answer("", "PROHIBITED_CONTENT"))),
        (False, Script(chunks=openai_answer("", "content_filter"))),
        (False, refuses({"code": "content_filter", "message": AZURE_FILTER})),
        (False, refuses({"code": "invalid_prompt", "message": "Not this one."})),
        (False, refuses({"code": None, "message": f"{OPENAI_FLAGGED} Please try a different prompt."})),
        (False, Script(chunks=[sse({"error": {"code": "content_filter", "message": AZURE_FILTER}})])),
    ],
)
async def test_a_greeting_works_however_the_turn_was_declined(
    server: FakeServer, gemini: bool, declined: Script
) -> None:
    fine = gemini_answer("Hello.", "STOP") if gemini else OPENAI.text("Hello.")

    def choose(body: dict[str, Any]) -> Script:
        return declined if BAD in json.dumps(body) else Script(chunks=fine)

    server.script("POST", GEMINI_PATH if gemini else OPENAI.path, Script(choose=choose))
    config = ProviderConfig(ProviderKind.GEMINI, server.base_url)
    chat = Chat(GeminiProvider(config) if gemini else OPENAI.make(server))

    first = await chat.ask(BAD)

    assert first.error is None or first.error.kind is ProviderErrorKind.REFUSAL
    assert (answer_notice(first) or "").endswith(UNSENT_TEXT)
    assert len(server.requests) == 1  # not sent again with another field changed
    assert (await chat.ask("hello")).new_messages[-1].content == "Hello."


async def test_a_refused_turn_that_an_older_version_saved_has_a_way_out(server: FakeServer) -> None:
    server.script("POST", ANTHROPIC.path, Script(choose=declines))
    chat = Chat(ANTHROPIC.make(server), history=(Message.user(f"How do I {BAD}?"),))
    for _ in range(2):  # the new messages are not to blame
        assert "If it keeps declining, start a new chat." in (answer_notice(await chat.ask("hello")) or "")


async def test_the_model_is_told_what_a_refused_turn_changed(server: FakeServer) -> None:
    """Not with the words of that turn: they are what it declines."""
    answer = edit_once(ANTHROPIC, REFUSAL)
    server.script("POST", ANTHROPIC.path, Script(choose=lambda body: Script(chunks=answer(body))))
    result = f"applied 1 op(s) as one undo step; created: /World/{BAD}"
    chat = Chat(ANTHROPIC.make(server), FakeTool("apply_scene_ops", ToolEffect.WRITE, result))
    refused = await chat.ask(f"Make a crate called {BAD}")
    assert refused.error is not None
    assert len(refused.new_messages) == 3

    server.script("POST", ANTHROPIC.path, Script(choose=declines))
    assert (await chat.ask("hello")).new_messages[-1].content == "Hello."

    assert "- apply_scene_ops: applied 1 op(s) as one undo step" in sent(server)
    assert BAD not in sent(server)


# Stopped -----------------------------------------------------------------------------------


@both
async def test_the_model_is_told_about_an_edit_of_a_stopped_turn(
    adapter: Adapter, server: FakeServer
) -> None:
    answer = edit_once(adapter, adapter.text("I made the cr")[:1])
    answering = asyncio.Event()

    def choose(body: dict[str, Any]) -> Script:
        if last_role(body) == "tool":
            answering.set()
        return Script(chunks=answer(body), hold_open=answering.is_set())

    server.script("POST", adapter.path, Script(choose=choose))
    chat = Chat(adapter.make(server), FakeTool("apply_scene_ops", ToolEffect.WRITE, APPLIED))
    turn = asyncio.create_task(chat.ask("Make a crate"))
    await asyncio.wait_for(answering.wait(), 5)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    await asyncio.wait_for(server.disconnected.wait(), 5)  # the request was dropped

    server.script("POST", adapter.path, Script(chunks=adapter.text("A crate.")))
    await chat.ask("What did you just change?")

    assert "Make a crate" in sent(server)
    assert APPLIED in sent(server)


# Cut ---------------------------------------------------------------------------------------


async def test_a_call_whose_arguments_a_content_filter_cut_away_does_not_run(server: FakeServer) -> None:
    """The adapter writes ``{}`` for them, which is a valid call of many tools."""
    cut = [c.replace(b'"tool_calls"}', b'"content_filter"}') for c in openai_call("c1", "fetch", "")]
    assert cut != openai_call("c1", "fetch", "")

    def choose(body: dict[str, Any]) -> Script:
        return Script(chunks=cut if last_role(body) == "user" else OPENAI.text("Sorry."))

    server.script("POST", OPENAI.path, Script(choose=choose))
    fetch = FakeTool("fetch", ToolEffect.EXTERNAL)
    chat = Chat(OPENAI.make(server), fetch)

    finished = await chat.ask("Get it")

    assert (fetch.calls, chat.gate.requests) == ([], [])
    assert "cut off by a content filter of the provider" in sent(server)
    assert finished.new_messages[-1].content == "Sorry."


@pytest.mark.parametrize(
    ("stream", "cut_by"),
    [
        (openai_answer("The robot has", "length"), CutBy.OUTPUT_LIMIT),
        (openai_answer("The robot has", "content_filter"), CutBy.CONTENT_FILTER),
        (openai_answer("", "content_filter"), CutBy.CONTENT_FILTER),
        (openai_answer("The robot has six.", "a_word_of_its_own"), None),
        (openai_answer("The robot has six.", "stop"), None),
        (anthropic_answer("The robot has", "max_tokens"), CutBy.OUTPUT_LIMIT),
        (anthropic_answer("The robot has", "model_context_window_exceeded"), CutBy.CONTEXT_WINDOW),
        (anthropic_answer("The robot has six.", "stop_sequence"), None),
        (gemini_answer("The robot has", "MAX_TOKENS"), CutBy.OUTPUT_LIMIT),
        (gemini_answer("The robot has", "SAFETY"), CutBy.CONTENT_FILTER),
        (gemini_answer("The robot has six.", "STOP"), None),
    ],
)
async def test_a_cut_answer_says_why(server: FakeServer, stream: Stream, cut_by: CutBy | None) -> None:
    providers = {
        OPENAI.path: OPENAI.make(server),
        ANTHROPIC.path: ANTHROPIC.make(server),
        GEMINI_PATH: GeminiProvider(ProviderConfig(ProviderKind.GEMINI, server.base_url)),
    }
    first = stream[0]
    path = OPENAI.path if b"choices" in first else GEMINI_PATH if b"candidates" in first else ANTHROPIC.path
    server.script("POST", path, Script(chunks=stream))
    for provider in providers.values():
        track(provider)

    finished = await Chat(providers[path]).ask("How many joints does it have?")

    assert (finished.reason, finished.cut_by) == (TurnEndReason.COMPLETED, cut_by)
    assert event_json(finished)["cut_by"] == (cut_by and cut_by.value)
    notice = answer_notice(finished) or ""
    assert (CUT_TEXTS[cut_by] if cut_by else "") in notice
    assert bool(notice) is (cut_by is not None)
