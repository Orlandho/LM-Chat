# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Broken tool-call arguments never go back to a server in the history (LMCHAT-47).

In a live run the output limit cut a call off, the next request carried the broken JSON,
and LM Studio answered HTTP 500 before starting to generate.
"""

from __future__ import annotations

import json
from typing import Any, NoReturn

import pytest

from orlandodorival.lm_chat.agent import (
    AgentSettings,
    ToolCallFinished,
    ToolCallingAgentLoop,
    TurnEndReason,
    TurnFinished,
)
from orlandodorival.lm_chat.domain import Message, ToolCall, ToolEffect, ToolResult
from orlandodorival.lm_chat.providers import ChatRequest
from orlandodorival.lm_chat.providers._replay import replay_arguments, replay_arguments_json
from orlandodorival.lm_chat.providers.gemini import build_body

from ..agent.fakes import FakeGate, FakeTool
from ..security.wire import ANTHROPIC, OPENAI, Adapter, Replay, anthropic_text, bodies, openai_text
from .fake_server import FakeServer

CUT_OFF = '{"ops":[{"action":"create_prim","path":"/World/Storage"},{"action":"'
BROKEN = [
    CUT_OFF,
    "{not json",
    "[1, 2]",
    '"text"',
    "null",
    '{"a": 1} {"b": 2}',
    '{"a":' * 100_000,
    '{"a": ' + "9" * 5000 + "}",
]


def _refuse(literal: str) -> NoReturn:
    raise AssertionError(f"{literal} is not JSON")


def strict_object(text: str) -> dict[str, Any]:
    """``text`` parsed as other JSON parsers do: without ``NaN`` and ``Infinity``."""
    value = json.loads(text, parse_constant=_refuse)
    assert isinstance(value, dict)
    return value  # pyright: ignore[reportUnknownVariableType]


def _wire_arguments(adapter: Adapter, body: dict[str, Any]) -> dict[str, Any]:
    """The arguments of the only call in the history of ``body``."""
    if adapter is OPENAI:
        (call,) = [c for m in body["messages"] for c in m.get("tool_calls") or ()]
        return strict_object(call["function"]["arguments"])
    assistant = [m for m in body["messages"] if m["role"] == "assistant"]
    (block,) = [b for m in assistant for b in m["content"] if b["type"] == "tool_use"]
    return strict_object(json.dumps(block["input"]))


@pytest.mark.parametrize("arguments", BROKEN, ids=lambda text: str(text)[:20])
def test_broken_arguments_are_replayed_as_an_empty_object(arguments: str) -> None:
    call = ToolCall("c1", "find", arguments)
    assert replay_arguments(call) == {}
    assert replay_arguments_json(call) == "{}"
    assert call.arguments_json == arguments


@pytest.mark.parametrize("arguments", ['{"a": 1.50, "b":"\\u00e9"}', "{ }", '{"a": 1, "a": 2}'])
def test_valid_arguments_keep_the_text_of_the_model(arguments: str) -> None:
    assert replay_arguments_json(ToolCall("c1", "find", arguments)) == arguments


def test_empty_arguments_are_an_empty_object() -> None:
    assert replay_arguments_json(ToolCall("c1", "find", "")) == "{}"


def test_numbers_that_are_not_json_become_text() -> None:
    call = ToolCall("c1", "find", '{"a": NaN, "b": [-Infinity, 1e999, 2.5]}')
    expected = {"a": "NaN", "b": ["-Infinity", "1e999", 2.5]}
    assert replay_arguments(call) == expected
    assert strict_object(replay_arguments_json(call)) == expected


def test_gemini_gets_an_object() -> None:
    history = (
        Message.user("hi"),
        Message.assistant("", tool_calls=(ToolCall("c1", "find", CUT_OFF),)),
        Message.tool(ToolResult("c1", "find", "Error", is_error=True)),
    )
    contents = build_body(ChatRequest(model="m", messages=history))["contents"]
    (call,) = [p["functionCall"] for c in contents for p in c["parts"] if "functionCall" in p]
    assert call["args"] == {}


def _cut_off_stream(adapter: Adapter) -> list[bytes]:
    """The real stream of a call that the output limit ended."""
    chunks = adapter.call("c1", "apply", CUT_OFF)
    done, limit = (
        (b'"tool_calls"}', b'"length"}') if adapter is OPENAI else (b'"tool_use"}', b'"max_tokens"}')
    )
    changed = [chunk.replace(done, limit) for chunk in chunks]
    assert changed != chunks
    return changed


@pytest.mark.parametrize("adapter", [OPENAI, ANTHROPIC], ids=lambda a: a.name)
async def test_a_cut_off_call_does_not_break_the_next_request(adapter: Adapter, server: FakeServer) -> None:
    text = openai_text if adapter is OPENAI else anthropic_text
    tool = FakeTool("apply", ToolEffect.WRITE)
    gate = FakeGate()
    provider = Replay(adapter, server, [_cut_off_stream(adapter), text("ok")])
    loop = ToolCallingAgentLoop(provider, [tool], gate, None, AgentSettings(model="m", system_prompt="s"))
    try:
        events = [event async for event in loop.run_turn((), Message.user("go"))]
    finally:
        await provider.aclose()

    assert _wire_arguments(adapter, bodies(server)[1]) == {}
    assert "cut off by the output token limit" in json.dumps(bodies(server)[1])
    finished = events[-1]
    assert isinstance(finished, TurnFinished)
    assert finished.reason is TurnEndReason.COMPLETED
    # The stored chat keeps what the model wrote.
    assert finished.new_messages[1].tool_calls[0].arguments_json == CUT_OFF
    (result,) = [event.result for event in events if isinstance(event, ToolCallFinished)]
    assert result.is_error
    assert tool.calls == []
    assert gate.requests == []
