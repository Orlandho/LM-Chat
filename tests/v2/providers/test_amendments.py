# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Phase-2 contract amendments in the providers: tool_choice, block order, config repr."""

from __future__ import annotations

from typing import Any

import pytest

from orlandodorival.lm_chat.domain import (
    BlockKind,
    ContentBlock,
    Done,
    Message,
    ReasoningBlock,
    ToolCall,
    ToolChoice,
    ToolEffect,
    ToolResult,
    ToolSpec,
)
from orlandodorival.lm_chat.providers import (
    ChatRequest,
    ProviderConfig,
    ProviderKind,
    anthropic,
    openai_compat,
)
from orlandodorival.lm_chat.providers.base import redact_url

from .fake_server import FakeServer, Script, collect, terminal_of
from .test_anthropic import PATH, START, STOP, block_delta, block_start, block_stop, make, message_delta

TOOL = ToolSpec("get_weather", "Weather.", '{"type": "object"}', ToolEffect.READ)
OTHER = ToolSpec("get_time", "Time.", '{"type": "object"}', ToolEffect.READ)
SIG_A, SIG_B = "c2lnLWE=", "c2lnLWI="


def _request(choice: ToolChoice | None, tools: tuple[ToolSpec, ...] = (TOOL, OTHER)) -> ChatRequest:
    return ChatRequest("m", (Message.user("hi"),), tools, tool_choice=choice)


# tool_choice


@pytest.mark.parametrize(
    ("choice", "wire"),
    [
        (ToolChoice.auto(), "auto"),
        (ToolChoice.none(), "none"),
        (ToolChoice.required(), "required"),
        (ToolChoice.tool("get_time"), {"type": "function", "function": {"name": "get_time"}}),
    ],
)
def test_openai_tool_choice_mapping(choice: ToolChoice, wire: object) -> None:
    assert openai_compat.build_body(_request(choice))["tool_choice"] == wire


@pytest.mark.parametrize(
    ("choice", "wire"),
    [
        (ToolChoice.auto(), {"type": "auto"}),
        (ToolChoice.none(), {"type": "none"}),
        (ToolChoice.required(), {"type": "any"}),
        (ToolChoice.tool("get_time"), {"type": "tool", "name": "get_time"}),
    ],
)
def test_anthropic_tool_choice_mapping(choice: ToolChoice, wire: object) -> None:
    assert anthropic.build_body(_request(choice))["tool_choice"] == wire


def test_tool_choice_is_omitted_by_default_and_without_tools() -> None:
    assert "tool_choice" not in openai_compat.build_body(_request(None))
    assert "tool_choice" not in anthropic.build_body(_request(None))
    assert "tool_choice" not in openai_compat.build_body(_request(ToolChoice.none(), tools=()))
    assert "tool_choice" not in anthropic.build_body(_request(ToolChoice.auto(), tools=()))


def test_anthropic_stub_tools_keep_none_whatever_the_choice() -> None:
    call = ToolCall("t1", "get_weather", "{}")
    history = (
        Message.user("hi"),
        Message.assistant(tool_calls=(call,)),
        Message.tool(ToolResult("t1", "get_weather", "sunny")),
    )
    body = anthropic.build_body(ChatRequest("m", history, (), tool_choice=ToolChoice.auto()))
    assert body["tool_choice"] == {"type": "none"}


@pytest.mark.parametrize("choice", [ToolChoice.required(), ToolChoice.tool("get_weather")])
def test_forcing_a_tool_needs_tools(choice: ToolChoice) -> None:
    with pytest.raises(ValueError, match="needs at least one tool"):
        ChatRequest("m", (Message.user("hi"),), (), tool_choice=choice)


def test_forced_tool_must_be_offered() -> None:
    with pytest.raises(ValueError, match="not offered"):
        _request(ToolChoice.tool("missing"))


# Block order (interleaved thinking)


async def test_interleaved_blocks_keep_their_order_on_the_next_request(server: FakeServer) -> None:
    server.script(
        "POST",
        PATH,
        Script(
            chunks=[
                START,
                block_start(0, {"type": "thinking", "thinking": "", "signature": ""}),
                block_delta(0, {"type": "thinking_delta", "thinking": "plan"}),
                block_delta(0, {"type": "signature_delta", "signature": SIG_A}),
                block_stop(0),
                block_start(1, {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {}}),
                block_delta(1, {"type": "input_json_delta", "partial_json": '{"city": "Oslo"}'}),
                block_stop(1),
                block_start(2, {"type": "thinking", "thinking": "", "signature": ""}),
                block_delta(2, {"type": "thinking_delta", "thinking": "more"}),
                block_delta(2, {"type": "signature_delta", "signature": SIG_B}),
                block_stop(2),
                block_start(3, {"type": "text", "text": ""}),
                block_delta(3, {"type": "text_delta", "text": "Checking."}),
                block_stop(3),
                message_delta("tool_use"),
                STOP,
            ]
        ),
    )
    provider = make(server)
    done = terminal_of(await collect(provider, ChatRequest("claude", (Message.user("q"),), (TOOL,))))
    assert isinstance(done, Done)
    message = done.message
    assert message.blocks == (
        ContentBlock(BlockKind.REASONING, 0),
        ContentBlock(BlockKind.TOOL_CALL, 0),
        ContentBlock(BlockKind.REASONING, 1),
        ContentBlock(BlockKind.TEXT, text="Checking."),
    )

    result = Message.tool(ToolResult("toolu_1", "get_weather", "sunny"))
    server.script("POST", PATH, Script(chunks=[START, message_delta("end_turn"), STOP]))
    await collect(provider, ChatRequest("claude", (Message.user("q"), message, result), (TOOL,)))
    sent: Any = server.requests[-1].body
    assert sent["messages"][1]["content"] == [
        {"type": "thinking", "thinking": "plan", "signature": SIG_A},
        {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Oslo"}},
        {"type": "thinking", "thinking": "more", "signature": SIG_B},
        {"type": "text", "text": "Checking."},
    ]


async def test_canonical_order_records_no_blocks(server: FakeServer) -> None:
    server.script(
        "POST",
        PATH,
        Script(
            chunks=[
                START,
                block_start(0, {"type": "thinking", "thinking": "", "signature": SIG_A}),
                block_stop(0),
                block_start(1, {"type": "text", "text": "A"}),
                block_stop(1),
                block_start(2, {"type": "text", "text": "B"}),
                block_stop(2),
                message_delta("end_turn"),
                STOP,
            ]
        ),
    )
    done = terminal_of(await collect(make(server), ChatRequest("claude", (Message.user("q"),))))
    assert isinstance(done, Done)
    assert done.message.content == "AB"
    assert done.message.blocks == ()


def test_blocks_drop_thinking_in_the_stub_tools_request() -> None:
    call = ToolCall("t1", "get_weather", "{}")
    blocks = (
        ContentBlock(BlockKind.TEXT, text="a"),
        ContentBlock(BlockKind.REASONING, 0),
        ContentBlock(BlockKind.TOOL_CALL, 0),
    )
    assistant = Message.assistant("a", (call,), (ReasoningBlock("r", SIG_A),), blocks)
    history = (Message.user("hi"), assistant, Message.tool(ToolResult("t1", "get_weather", "ok")))
    body = anthropic.build_body(ChatRequest("m", history))
    assert body["messages"][1]["content"] == [
        {"type": "text", "text": "a"},
        {"type": "tool_use", "id": "t1", "name": "get_weather", "input": {}},
    ]


# ProviderConfig repr


def test_provider_config_repr_hides_credentials() -> None:
    secret = "sk-test-not-a-real-key"  # noqa: S105 - placeholder, never a real credential
    config = ProviderConfig(
        ProviderKind.OPENAI_COMPAT,
        f"https://user:{secret}@example.test:8443/v1?key={secret}#{secret}",
        api_key=secret,
        extra_headers=(("Authorization", secret),),
    )
    text = repr(config)
    assert secret not in text
    assert "user" not in text
    assert "https://example.test:8443/v1" in text
    assert "has_api_key=True" in text
    assert "extra_headers=1" in text


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://localhost:1234/v1", "http://localhost:1234/v1"),
        ("https://a:b@host/v1?x=1", "https://host/v1"),
        ("http://[::1]:8080/v1", "http://[::1]:8080/v1"),
        ("http://host:99999/v1", "<invalid url>"),
    ],
)
def test_redact_url(url: str, expected: str) -> None:
    assert redact_url(url) == expected
