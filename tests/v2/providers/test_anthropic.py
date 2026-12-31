# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""AnthropicProvider against a local server."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import socket
from dataclasses import replace

import pytest

from orlandodorival.lm_chat.domain import (
    BlockKind,
    ContentBlock,
    Done,
    FinishReason,
    Message,
    ProviderError,
    ProviderErrorCause,
    ProviderErrorKind,
    ReasoningBlock,
    ReasoningDelta,
    StreamError,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    ToolEffect,
    ToolResult,
    ToolSpec,
    Usage,
)
from orlandodorival.lm_chat.domain.values import JsonObject
from orlandodorival.lm_chat.providers import ChatRequest, ProviderConfig, ProviderKind
from orlandodorival.lm_chat.providers.anthropic import (
    ANTHROPIC_VERSION,
    DEFAULT_MAX_TOKENS,
    AnthropicProvider,
    build_body,
)

from .fake_server import SENTINEL_HEADER, SENTINEL_KEY, FakeServer, Script, collect, sse, terminal_of, track

PATH = "/v1/messages"
TOOL = ToolSpec("get_weather", "Weather.", '{"type": "object", "properties": {}}', ToolEffect.READ)


def config_for(server: FakeServer, **overrides: object) -> ProviderConfig:
    return ProviderConfig(
        ProviderKind.ANTHROPIC,
        server.base_url,
        api_key=SENTINEL_KEY,
        extra_headers=(("X-Org", SENTINEL_HEADER),),
        **overrides,  # type: ignore[arg-type]
    )


def make(server: FakeServer, **overrides: object) -> AnthropicProvider:
    return track(AnthropicProvider(config_for(server, **overrides)))


def request(*messages: Message, **kwargs: object) -> ChatRequest:
    return ChatRequest("claude", messages or (Message.user("hi"),), **kwargs)  # type: ignore[arg-type]


def ev(payload: JsonObject) -> bytes:
    return sse(payload, event=str(payload["type"]))


START = ev(
    {
        "type": "message_start",
        "message": {"id": "m", "content": [], "usage": {"input_tokens": 25, "output_tokens": 1}},
    }
)
STOP = ev({"type": "message_stop"})


def block_start(index: int, block: JsonObject) -> bytes:
    return ev({"type": "content_block_start", "index": index, "content_block": block})


def block_delta(index: int, delta: JsonObject) -> bytes:
    return ev({"type": "content_block_delta", "index": index, "delta": delta})


def block_stop(index: int) -> bytes:
    return ev({"type": "content_block_stop", "index": index})


def message_delta(stop_reason: str, output_tokens: int = 15) -> bytes:
    return ev(
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason},
            "usage": {"output_tokens": output_tokens},
        }
    )


async def test_text_stream_then_one_done(server: FakeServer) -> None:
    server.script(
        "POST",
        PATH,
        Script(
            chunks=[
                START,
                block_start(0, {"type": "text", "text": ""}),
                ev({"type": "ping"}),
                block_delta(0, {"type": "text_delta", "text": "Hel"}),
                block_delta(0, {"type": "text_delta", "text": "lo"}),
                block_stop(0),
                message_delta("end_turn"),
                STOP,
            ]
        ),
    )
    events = await collect(make(server), request())
    done = terminal_of(events)
    assert isinstance(done, Done)
    deltas = [e.text for e in events if isinstance(e, TextDelta)]
    assert deltas == ["Hel", "lo"]
    assert done.message.content == "Hello"
    assert done.finish_reason is FinishReason.STOP
    assert done.usage == Usage(25, 15)


async def test_tool_call_arguments_arrive_through_input_json_delta(server: FakeServer) -> None:
    server.script(
        "POST",
        PATH,
        Script(
            chunks=[
                START,
                block_start(0, {"type": "text", "text": ""}),
                block_delta(0, {"type": "text_delta", "text": "Checking."}),
                block_stop(0),
                block_start(1, {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {}}),
                block_delta(1, {"type": "input_json_delta", "partial_json": ""}),
                block_delta(1, {"type": "input_json_delta", "partial_json": '{"city": "Pa'}),
                block_delta(1, {"type": "input_json_delta", "partial_json": 'ris"}'}),
                block_stop(1),
                block_start(2, {"type": "tool_use", "id": "toolu_2", "name": "noargs", "input": {}}),
                block_delta(2, {"type": "input_json_delta", "partial_json": ""}),
                block_stop(2),
                message_delta("tool_use"),
                STOP,
            ]
        ),
    )
    events = await collect(make(server), request(tools=(TOOL,)))
    done = terminal_of(events)
    assert isinstance(done, Done)
    assert done.message.content == "Checking."
    assert done.message.tool_calls == (
        ToolCall("toolu_1", "get_weather", '{"city": "Paris"}'),
        ToolCall("toolu_2", "noargs", "{}"),
    )
    assert done.finish_reason is FinishReason.TOOL_CALLS
    deltas = [e for e in events if isinstance(e, ToolCallDelta)]
    assert deltas[0] == ToolCallDelta(0, id="toolu_1", name="get_weather")
    assert "".join(d.arguments_fragment for d in deltas if d.index == 0) == '{"city": "Paris"}'


async def test_thinking_signature_round_trips_unchanged(server: FakeServer) -> None:
    signature = "EqQBCgIYAhIM1gbcDa9GJwZA2b3hGgxBdjrk=="
    server.script(
        "POST",
        PATH,
        Script(
            chunks=[
                START,
                block_start(0, {"type": "thinking", "thinking": "", "signature": ""}),
                block_delta(0, {"type": "thinking_delta", "thinking": "Let me "}),
                block_delta(0, {"type": "thinking_delta", "thinking": "think."}),
                block_delta(0, {"type": "signature_delta", "signature": signature}),
                block_stop(0),
                block_start(1, {"type": "text", "text": ""}),
                block_delta(1, {"type": "text_delta", "text": "Done."}),
                block_stop(1),
                message_delta("end_turn"),
                STOP,
            ]
        ),
    )
    provider = make(server)
    events = await collect(provider, request())
    done = terminal_of(events)
    assert isinstance(done, Done)
    assert [e for e in events if isinstance(e, ReasoningDelta)] == [
        ReasoningDelta("Let me ", 0),
        ReasoningDelta("think.", 0),
        ReasoningDelta("", 0, signature),
    ]
    assert done.message.reasoning == (ReasoningBlock("Let me think.", signature),)

    # In the turn that produced it (after the last user message) the block goes back unchanged.
    server.script("POST", PATH, Script(chunks=[START, message_delta("end_turn"), STOP]))
    await collect(provider, request(Message.user("q"), done.message))
    sent = server.requests[-1].body
    assert sent is not None
    assert sent["messages"][1] == {  # type: ignore[index]
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "Let me think.", "signature": signature},
            {"type": "text", "text": "Done."},
        ],
    }

    # A later user turn: the agent rebuilt ``system``, so the earlier turn's thinking would
    # fail the prefix check; it is left out (allowed: oldest blocks may be omitted).
    server.script("POST", PATH, Script(chunks=[START, message_delta("end_turn"), STOP]))
    await collect(provider, request(Message.user("q"), done.message, Message.user("next")))
    sent = server.requests[-1].body
    assert sent is not None
    assert sent["messages"][1] == {  # type: ignore[index]
        "role": "assistant",
        "content": [{"type": "text", "text": "Done."}],
    }


async def test_thinking_is_kept_only_for_the_tool_chain_after_the_last_user_message(
    server: FakeServer,
) -> None:
    old = Message.assistant("Old.", reasoning=(ReasoningBlock("old thought", "sig-old"),))
    call = ToolCall("t1", "get_weather", "{}")
    current = Message.assistant(tool_calls=(call,), reasoning=(ReasoningBlock("now", "sig-now"),))
    history = (
        Message.user("first"),
        old,
        Message.user("second"),
        current,
        Message.tool(ToolResult("t1", "get_weather", "ok")),
    )
    server.script("POST", PATH, Script(chunks=[START, message_delta("end_turn"), STOP]))
    await collect(make(server), ChatRequest("claude", history, tools=(TOOL,)))
    body = server.requests[-1].body
    assert body is not None
    wire = body["messages"]  # type: ignore[index]
    assert wire[1]["content"] == [{"type": "text", "text": "Old."}]  # type: ignore[index]
    assert wire[3]["content"][0] == {  # type: ignore[index]
        "type": "thinking",
        "thinking": "now",
        "signature": "sig-now",
    }


@pytest.mark.parametrize(
    ("wire", "expected"),
    [
        ("end_turn", FinishReason.STOP),
        ("stop_sequence", FinishReason.STOP),
        ("tool_use", FinishReason.TOOL_CALLS),
        ("max_tokens", FinishReason.LENGTH),
        ("model_context_window_exceeded", FinishReason.CONTEXT_WINDOW),
        ("pause_turn", FinishReason.OTHER),
        ("a_later_reason", FinishReason.OTHER),
    ],
)
async def test_stop_reason_mapping(server: FakeServer, wire: str, expected: FinishReason) -> None:
    text = block_start(0, {"type": "text", "text": "partial"})
    server.script("POST", PATH, Script(chunks=[START, text, message_delta(wire), STOP]))
    done = terminal_of(await collect(make(server), request()))
    assert isinstance(done, Done)
    assert done.finish_reason is expected
    assert done.message.content == "partial"


async def test_a_refusal_is_an_error_with_its_explanation(server: FakeServer) -> None:
    details: JsonObject = {"type": "refusal", "category": "cyber", "explanation": f"No. {SENTINEL_KEY}"}
    no_details: JsonObject = {"type": "refusal", "category": None, "explanation": None}
    cases: list[tuple[JsonObject | None, str]] = [
        (details, "the model declined this request (cyber): No. [redacted]"),
        (no_details, "the model declined this request"),
        (None, "the model declined this request"),
    ]
    for stop_details, message in cases:
        stop = ev(
            {
                "type": "message_delta",
                "delta": {"stop_reason": "refusal", "stop_sequence": None, "stop_details": stop_details},
                "usage": {"output_tokens": 3},
            }
        )
        text = block_start(0, {"type": "text", "text": "partial"})
        server.script("POST", PATH, Script(chunks=[START, text, stop, STOP]))
        error = terminal_of(await collect(make(server), request()))
        assert error == StreamError(ProviderErrorKind.REFUSAL, message, usage=Usage(25, 3))


@pytest.mark.parametrize(
    ("reason", "kind"),
    [
        ("model_context_window_exceeded", ProviderErrorKind.CONTEXT_LENGTH),
        ("schema_enforcement_failed", ProviderErrorKind.PROTOCOL),
        ("pause_turn", ProviderErrorKind.PROTOCOL),
        ("end_turn", ProviderErrorKind.PROTOCOL),
    ],
)
async def test_tool_calls_never_run_after_another_stop_reason(
    server: FakeServer, reason: str, kind: ProviderErrorKind
) -> None:
    # The first call is complete, the second one is cut and its block stays open.
    chunks = [
        START,
        block_start(0, {"type": "text", "text": "Checking."}),
        block_stop(0),
        block_start(1, {"type": "tool_use", "id": "t1", "name": "get_weather", "input": {}}),
        block_delta(1, {"type": "input_json_delta", "partial_json": '{"city": "Paris"}'}),
        block_stop(1),
        block_start(2, {"type": "tool_use", "id": "t2", "name": "get_weather", "input": {}}),
        block_delta(2, {"type": "input_json_delta", "partial_json": '{"city": "Li'}),
        message_delta(reason),
        STOP,
    ]
    server.script("POST", PATH, Script(chunks=chunks))
    error = terminal_of(await collect(make(server), request(tools=(TOOL,))))
    assert isinstance(error, StreamError)
    assert (error.kind, error.retryable) == (kind, False)


async def test_a_call_cut_by_max_tokens_goes_back_empty_after_its_thinking(server: FakeServer) -> None:
    chunks = [
        START,
        block_start(0, {"type": "thinking", "thinking": "", "signature": ""}),
        block_delta(0, {"type": "signature_delta", "signature": "sig"}),
        block_stop(0),
        block_start(1, {"type": "tool_use", "id": "t1", "name": "get_weather", "input": {}}),
        block_delta(1, {"type": "input_json_delta", "partial_json": '{"city": "Paris"}'}),
        block_stop(1),
        block_start(2, {"type": "tool_use", "id": "t2", "name": "get_weather", "input": {}}),
        block_delta(2, {"type": "input_json_delta", "partial_json": '{"city": "Li'}),
        message_delta("max_tokens"),
        STOP,
    ]
    server.script("POST", PATH, Script(chunks=chunks))
    done = terminal_of(await collect(make(server), request(tools=(TOOL,))))
    assert isinstance(done, Done)
    assert done.finish_reason is FinishReason.LENGTH  # the agent runs no call of it
    assert [c.arguments_json for c in done.message.tool_calls] == ['{"city": "Paris"}', '{"city": "Li']

    results = [
        Message.tool(ToolResult(c.id, c.name, "Error", is_error=True)) for c in done.message.tool_calls
    ]
    body = build_body(request(Message.user("hi"), done.message, *results, tools=(TOOL,)))
    assert body["messages"][1]["content"] == [
        {"type": "thinking", "thinking": "", "signature": "sig"},
        {"type": "tool_use", "id": "t1", "name": "get_weather", "input": {"city": "Paris"}},
        {"type": "tool_use", "id": "t2", "name": "get_weather", "input": {}},
    ]


async def test_thinking_that_uses_up_max_tokens_is_an_error(server: FakeServer) -> None:
    chunks = [
        START,
        block_start(0, {"type": "thinking", "thinking": "", "signature": ""}),
        block_delta(0, {"type": "thinking_delta", "thinking": ""}),
        block_delta(0, {"type": "signature_delta", "signature": "sig"}),
        block_stop(0),
        message_delta("max_tokens"),
        STOP,
    ]
    server.script("POST", PATH, Script(chunks=chunks))
    error = terminal_of(await collect(make(server), request()))
    assert isinstance(error, StreamError)
    assert error.kind is ProviderErrorKind.OUTPUT_LIMIT
    assert "max_tokens" in error.message
    assert "before any answer" in error.message


async def test_usage_counts_the_cached_prompt(server: FakeServer) -> None:
    usage: JsonObject = {
        "input_tokens": 50,
        "cache_creation_input_tokens": 2000,
        "cache_read_input_tokens": 100_000,
        "output_tokens": 1,
        "inference_geo": "us",
    }
    start = ev({"type": "message_start", "message": {"id": "m", "content": [], "usage": usage}})
    server.script("POST", PATH, Script(chunks=[start, message_delta("end_turn", 503), STOP]))
    done = terminal_of(await collect(make(server), request()))
    assert isinstance(done, Done)
    assert done.usage is not None
    assert done.usage.inference_geo == "us"
    assert replace(done.usage, inference_geo=None) == Usage(
        102_050, 503, cache_read_tokens=100_000, cache_write_tokens=2000
    )


async def test_the_first_output_count_is_not_taken_for_the_final_one(server: FakeServer) -> None:
    # The documented thinking stream has a message_delta without usage.
    delta = ev({"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}})
    server.script("POST", PATH, Script(chunks=[START, delta, STOP]))
    done = terminal_of(await collect(make(server), request()))
    assert isinstance(done, Done)
    assert done.usage == Usage(25, None)


async def test_a_rate_limit_shows_the_wait_and_a_spend_cap_is_not_retryable(server: FakeServer) -> None:
    body = '{"type": "error", "error": {"type": "rate_limit_error", "message": "Slow down"}}'
    server.script("POST", PATH, Script(status=429, body=body, headers={"Retry-After": "37"}))
    error = terminal_of(await collect(make(server), request()))
    assert error == StreamError(
        ProviderErrorKind.RATE_LIMIT,
        "HTTP 429 (retry after 37 s): Slow down",
        429,
        retryable=True,
        retry_after_s=37.0,
    )
    server.script("POST", PATH, Script(status=500, body="{}", headers={"x-should-retry": "false"}))
    error = terminal_of(await collect(make(server), request()))
    assert isinstance(error, StreamError)
    assert (error.kind, error.retryable) == (ProviderErrorKind.SERVER, False)
    capped = (
        '{"type": "error", "error": {"type": "rate_limit_error", "message": "Spend limit",'
        ' "details": {"error_code": "enforced_spend_limit_reached"}}}'
    )
    server.script("POST", PATH, Script(status=429, body=capped, headers={"Retry-After": "soon"}))
    error = terminal_of(await collect(make(server), request()))
    no_credit = ProviderErrorCause.NO_CREDIT
    assert error == StreamError(ProviderErrorKind.RATE_LIMIT, "HTTP 429: Spend limit", 429, cause=no_credit)


async def test_unknown_blocks_and_events_are_ignored(server: FakeServer) -> None:
    server.script(
        "POST",
        PATH,
        Script(
            chunks=[
                START,
                block_start(0, {"type": "future_block", "data": "xyz"}),
                block_stop(0),
                block_start(1, {"type": "server_tool_use", "id": "s", "name": "web_search", "input": {}}),
                block_delta(1, {"type": "input_json_delta", "partial_json": "{}"}),
                block_stop(1),
                ev({"type": "future_event", "x": 1}),
                block_start(2, {"type": "text", "text": "hi"}),
                block_delta(2, {"type": "citations_delta", "citation": {}}),
                message_delta("end_turn"),
                STOP,
            ]
        ),
    )
    done = terminal_of(await collect(make(server), request()))
    assert isinstance(done, Done)
    assert done.message.content == "hi"
    assert done.message.tool_calls == ()
    assert done.message.reasoning == ()


async def test_request_body_and_headers(server: FakeServer) -> None:
    server.script("POST", PATH, Script(chunks=[START, message_delta("end_turn"), STOP]))
    history = (
        Message.system("be brief"),
        Message.user("weather in two cities?"),
        Message.assistant(
            "Checking.",
            tool_calls=(
                ToolCall("t1", "get_weather", '{"city": "Paris"}'),
                ToolCall("t2", "get_weather", "not json"),
            ),
            reasoning=(ReasoningBlock("signed", "sig-1"), ReasoningBlock("unsigned")),
        ),
        Message.tool(ToolResult("t1", "get_weather", "sunny")),
        Message.tool(ToolResult("t2", "get_weather", "bad arguments", is_error=True)),
        Message.assistant("Sunny in Paris."),
        Message.user("thanks"),
    )
    await collect(make(server), ChatRequest("claude", history, tools=(TOOL,), temperature=0.3))
    sent = server.requests[0]
    assert sent.headers["x-api-key"] == SENTINEL_KEY
    assert sent.headers["anthropic-version"] == ANTHROPIC_VERSION
    assert sent.headers["X-Org"] == SENTINEL_HEADER
    assert "Authorization" not in sent.headers
    body = sent.body
    assert body is not None
    assert body["system"] == [{"type": "text", "text": "be brief", "cache_control": {"type": "ephemeral"}}]
    assert body["cache_control"] == {"type": "ephemeral"}  # the API puts it on the last message
    assert json.dumps(body).count("cache_control") == 3  # and the last tool and the system block
    assert body["stream"] is True
    assert "temperature" not in body  # rejected by API version 2026-10-21
    assert body["max_tokens"] == DEFAULT_MAX_TOKENS
    assert body["tools"] == [
        {
            "name": "get_weather",
            "description": "Weather.",
            "input_schema": TOOL.parameters(),
            "cache_control": {"type": "ephemeral"},
        }
    ]
    assert "tool_choice" not in body
    tool_blocks: list[object] = [
        {"type": "text", "text": "Checking."},
        {"type": "tool_use", "id": "t1", "name": "get_weather", "input": {"city": "Paris"}},
        {"type": "tool_use", "id": "t2", "name": "get_weather", "input": {}},
    ]
    tool_turn: dict[str, object] = {"role": "assistant", "content": tool_blocks}
    results = {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": "sunny"},
            {"type": "tool_result", "tool_use_id": "t2", "content": "bad arguments", "is_error": True},
        ],
    }
    # The thinking belongs to a turn before the last user message, so it is left out.
    assert body["messages"] == [
        {"role": "user", "content": "weather in two cities?"},
        tool_turn,
        results,
        {"role": "assistant", "content": [{"type": "text", "text": "Sunny in Paris."}]},
        {"role": "user", "content": "thanks"},
    ]

    # Mid-chain (no later user message): the signed block goes back, the unsigned one never.
    server.script("POST", PATH, Script(chunks=[START, message_delta("end_turn"), STOP]))
    await collect(make(server), ChatRequest("claude", history[:5], tools=(TOOL,)))
    body = server.requests[-1].body
    assert body is not None
    signed = {"type": "thinking", "thinking": "signed", "signature": "sig-1"}
    assert body["messages"] == [
        {"role": "user", "content": "weather in two cities?"},
        {"role": "assistant", "content": [signed, *tool_blocks]},
        results,
    ]


def test_a_new_scene_snapshot_keeps_the_cached_tools() -> None:
    tools = (replace(TOOL, name="first"), replace(TOOL, name="last"))
    before, after = (
        build_body(ChatRequest("claude", (Message.system(text), Message.user("hi")), tools=tools))
        for text in ("snapshot 1", "snapshot 2")
    )
    # The cache is written at a breakpoint only, and its prefix starts with the tools.
    assert before["tools"] == after["tools"]
    assert ["cache_control" in tool for tool in before["tools"]] == [False, True]
    assert before["system"] != after["system"]


def test_the_conversation_is_cached_unless_the_next_request_cannot_read_it() -> None:
    call = Message.assistant(tool_calls=(ToolCall("t1", TOOL.name, "{}"),))
    chain = (Message.user("hi"), call, Message.tool(ToolResult("t1", TOOL.name, "sunny")))
    asks = build_body(ChatRequest("claude", chain, tools=(TOOL,)))
    answers = build_body(ChatRequest("claude", chain[:1]))
    closes = build_body(ChatRequest("claude", chain, closed_tools=(TOOL,)))  # with tool_choice "none"
    stubs = build_body(ChatRequest("claude", chain))
    assert asks["cache_control"] == answers["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in closes
    assert "cache_control" not in stubs
    assert closes["tools"] == asks["tools"]


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (400, '{"type": "error", "error": {"message": "cache_control: Extra inputs are not permitted"}}'),
        (422, '{"detail": [{"type": "extra_forbidden", "loc": ["body", "cache_control"]}]}'),
    ],
)
async def test_a_server_that_refuses_to_cache_the_conversation_still_answers(
    server: FakeServer, status: int, body: str
) -> None:
    """Amazon Bedrock refuses it (``bedrock-runtime``), so a gateway in front of it may too."""
    refusal, answer = (
        Script(status=status, body=body),
        Script(chunks=[START, message_delta("end_turn"), STOP]),
    )
    server.script("POST", PATH, Script(choose=lambda sent: refusal if "cache_control" in sent else answer))
    provider = make(server)
    for _ in range(2):
        assert isinstance(terminal_of(await collect(provider, request())), Done)
    assert ["cache_control" in (sent.body or {}) for sent in server.requests] == [True, False, False]


async def test_another_refusal_is_not_sent_again(server: FakeServer) -> None:
    server.script("POST", PATH, Script(status=400, body='{"error": {"message": "model: unknown"}}'))
    events = await collect(make(server), request())
    assert isinstance(terminal_of(events), StreamError)
    assert len(server.requests) == 1


async def test_max_tokens_always_sent_and_temperature_omitted(server: FakeServer) -> None:
    server.script("POST", PATH, Script(chunks=[START, message_delta("end_turn"), STOP]))
    provider = make(server)
    await collect(provider, request())
    await collect(provider, request(max_output_tokens=77))
    first, second = (r.body for r in server.requests)
    assert first is not None
    assert second is not None
    assert first["max_tokens"] == DEFAULT_MAX_TOKENS
    assert second["max_tokens"] == 77
    assert "temperature" not in first
    assert "system" not in first
    assert "tools" not in first


async def test_final_request_without_tools_keeps_a_valid_history(server: FakeServer) -> None:
    server.script("POST", PATH, Script(chunks=[START, message_delta("end_turn"), STOP]))
    history = (
        Message.user("go"),
        Message.assistant(
            "",
            tool_calls=(ToolCall("t1", "get_weather", "{}"),),
            reasoning=(ReasoningBlock("", "sig-1"),),
        ),
        Message.tool(ToolResult("t1", "get_weather", "ok")),
    )
    await collect(make(server), ChatRequest("claude", history))
    body = server.requests[0].body
    assert body is not None
    assert body["tool_choice"] == {"type": "none"}
    assert body["tools"] == [
        {"name": "get_weather", "description": "get_weather", "input_schema": {"type": "object"}}
    ]
    # The stub tool list differs from the one the thinking was produced with, so every
    # thinking block is left out (allowed by the prefix check; a kept one would fail it).
    assert body["messages"][1] == {  # type: ignore[index]
        "role": "assistant",
        "content": [{"type": "tool_use", "id": "t1", "name": "get_weather", "input": {}}],
    }


@pytest.mark.parametrize("text", ["\n\n", " \t"])
@pytest.mark.parametrize("reasoning", [(), (ReasoningBlock("", "sig"),)], ids=["alone", "thinking"])
def test_an_answer_of_only_whitespace_is_left_out(text: str, reasoning: tuple[ReasoningBlock, ...]) -> None:
    empty = Message.assistant(text, reasoning=reasoning)
    # The thinking of the last answer would be kept; that of the one before is always left out.
    history = (Message.user("a"), empty, Message.user("b"), empty)
    sent = build_body(ChatRequest("claude", history))["messages"]
    assert sent == [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]


@pytest.mark.parametrize("texts", [("\n\n", ""), ("Hello.", "\n\n"), ("\n\n", "Hello.")])
def test_whitespace_text_next_to_other_blocks_is_sent_unchanged(texts: tuple[str, str]) -> None:
    # Thinking after a text is valid only while that text is the same.
    first, second = texts
    answer = Message.assistant(
        first + second,
        tool_calls=(ToolCall("t1", "get_weather", "{}"),),
        reasoning=(ReasoningBlock("", "sig"),),
        blocks=(
            ContentBlock(BlockKind.TEXT, text=first),
            ContentBlock(BlockKind.REASONING, 0),
            ContentBlock(BlockKind.TEXT, text=second),
            ContentBlock(BlockKind.TOOL_CALL, 0),
        ),
    )
    history = (Message.user("a"), answer, Message.tool(ToolResult("t1", "get_weather", "ok")))
    sent = build_body(ChatRequest("claude", history, tools=(TOOL,)))["messages"][1]["content"]
    after = [{"type": "text", "text": second}] if second else []  # an empty text is never sent
    assert sent == [
        {"type": "text", "text": first},
        {"type": "thinking", "thinking": "", "signature": "sig"},
        *after,
        {"type": "tool_use", "id": "t1", "name": "get_weather", "input": {}},
    ]


def test_call_ids_of_another_server_are_sent_as_valid_ones() -> None:
    foreign = ["functions.get_prim:0", "functions:get_prim.0", "llamada-ñ", "t1\n", ""]
    fitting = ["toolu_01A-b", "call_9"]
    ids = foreign + fitting
    history = (
        Message.user("q"),
        Message.assistant("", tool_calls=tuple(ToolCall(i, "get_weather", "{}") for i in ids)),
        *(Message.tool(ToolResult(i, "get_weather", "ok")) for i in ids),
    )
    sent = build_body(ChatRequest("claude", history, tools=(TOOL,)))["messages"]
    calls = [block["id"] for block in sent[1]["content"]]
    assert calls == [block["tool_use_id"] for block in sent[2]["content"]]
    assert all(re.fullmatch(r"[a-zA-Z0-9_-]+", i) for i in calls)
    assert len(set(calls)) == len(ids)
    assert calls[len(foreign) :] == fitting


async def test_redacted_thinking_round_trips_unchanged(server: FakeServer) -> None:
    server.script(
        "POST",
        PATH,
        Script(
            chunks=[
                START,
                block_start(0, {"type": "redacted_thinking", "data": "EmwKAhgBEgy3va=="}),
                block_stop(0),
                block_start(1, {"type": "thinking", "thinking": "", "signature": ""}),
                block_delta(1, {"type": "thinking_delta", "thinking": ""}),
                block_delta(1, {"type": "signature_delta", "signature": "sig-2"}),
                block_stop(1),
                block_start(2, {"type": "tool_use", "id": "t1", "name": "get_weather", "input": {}}),
                block_stop(2),
                message_delta("tool_use"),
                STOP,
            ]
        ),
    )
    provider = make(server)
    done = terminal_of(await collect(provider, request(tools=(TOOL,))))
    assert isinstance(done, Done)
    assert len(done.message.reasoning) == 2
    assert done.message.reasoning[0].text == ""

    server.script("POST", PATH, Script(chunks=[START, message_delta("end_turn"), STOP]))
    history = (Message.user("q"), done.message, Message.tool(ToolResult("t1", "get_weather", "ok")))
    await collect(provider, ChatRequest("claude", history, tools=(TOOL,)))
    sent = server.requests[-1].body
    assert sent is not None
    assert sent["messages"][1]["content"][:2] == [  # type: ignore[index]
        {"type": "redacted_thinking", "data": "EmwKAhgBEgy3va=="},
        {"type": "thinking", "thinking": "", "signature": "sig-2"},
    ]


async def test_redacted_thinking_without_data_is_a_protocol_error(server: FakeServer) -> None:
    server.script(
        "POST",
        PATH,
        Script(
            chunks=[START, block_start(0, {"type": "redacted_thinking"}), message_delta("end_turn"), STOP]
        ),
    )
    done = terminal_of(await collect(make(server), request()))
    assert isinstance(done, StreamError)
    assert done.kind is ProviderErrorKind.PROTOCOL


def test_repr_hides_userinfo_and_query() -> None:
    config = ProviderConfig(ProviderKind.ANTHROPIC, "https://user:pw@api.example.com:8443/v1?key=k#f")
    assert repr(AnthropicProvider(config)) == "AnthropicProvider(base_url='https://api.example.com:8443/v1')"


@pytest.mark.parametrize(
    ("status", "body", "kind", "retryable"),
    [
        (
            401,
            '{"type": "error", "error": {"type": "authentication_error", "message": "bad key"}}',
            ProviderErrorKind.AUTH,
            False,
        ),
        (403, "{}", ProviderErrorKind.AUTH, False),
        (404, "{}", ProviderErrorKind.NOT_FOUND, False),
        (
            400,
            '{"error": {"type": "invalid_request_error", "message": "nope"}}',
            ProviderErrorKind.BAD_REQUEST,
            False,
        ),
        (422, "{}", ProviderErrorKind.BAD_REQUEST, False),
        (
            400,
            '{"error": {"type": "invalid_request_error", "message": "prompt is too long: 9 > 8"}}',
            ProviderErrorKind.CONTEXT_LENGTH,
            False,
        ),
        (429, "{}", ProviderErrorKind.RATE_LIMIT, True),
        (500, "oops", ProviderErrorKind.SERVER, True),
        (
            529,
            '{"error": {"type": "overloaded_error", "message": "Overloaded"}}',
            ProviderErrorKind.SERVER,
            True,
        ),
    ],
)
async def test_http_errors_become_one_stream_error(
    server: FakeServer, status: int, body: str, kind: ProviderErrorKind, retryable: bool
) -> None:
    server.script("POST", PATH, Script(status=status, body=body))
    events = await collect(make(server), request())
    error = terminal_of(events)
    assert isinstance(error, StreamError)
    assert (error.kind, error.retryable, error.status) == (kind, retryable, status)
    assert events == [error]


async def test_connection_refused() -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    provider = track(AnthropicProvider(ProviderConfig(ProviderKind.ANTHROPIC, f"http://127.0.0.1:{port}/v1")))
    error = terminal_of(await collect(provider, request()))
    assert isinstance(error, StreamError)
    assert (error.kind, error.retryable) == (ProviderErrorKind.NETWORK, True)


async def test_timeout(server: FakeServer) -> None:
    server.script("POST", PATH, Script(chunks=[START], hold_open=False, delay_s=2.0))
    error = terminal_of(await collect(make(server, request_timeout_s=0.2), request()))
    assert isinstance(error, StreamError)
    assert (error.kind, error.retryable) == (ProviderErrorKind.TIMEOUT, True)


@pytest.mark.parametrize(
    "chunks",
    [
        [b"data: {broken\n\n"],
        [b'event: message_start\ndata: "str"\n\n'],
        [START, block_delta(0, {"type": "text_delta", "text": "x"})],  # delta for a block never started
        [START, block_start(0, {"type": "text", "text": "x"})],  # closes before message_stop
    ],
)
async def test_malformed_streams(server: FakeServer, chunks: list[bytes | float]) -> None:
    server.script("POST", PATH, Script(chunks=chunks))
    error = terminal_of(await collect(make(server), request()))
    assert isinstance(error, StreamError)
    assert (error.kind, error.retryable) == (ProviderErrorKind.PROTOCOL, False)


async def test_error_event_inside_a_stream(server: FakeServer) -> None:
    payload: JsonObject = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    server.script(
        "POST",
        PATH,
        Script(chunks=[START, block_start(0, {"type": "text", "text": "par"}), ev(payload)]),
    )
    events = await collect(make(server), request())
    error = terminal_of(events)
    assert isinstance(error, StreamError)
    assert (error.kind, error.retryable) == (ProviderErrorKind.SERVER, True)
    assert events[0] == TextDelta("par")


async def test_closing_the_iterator_releases_the_connection(server: FakeServer) -> None:
    server.script(
        "POST",
        PATH,
        Script(chunks=[START, block_start(0, {"type": "text", "text": "a"})], hold_open=True),
    )
    stream = make(server).stream(request())
    assert await anext(stream) == TextDelta("a")
    await stream.aclose()  # type: ignore[attr-defined]
    await asyncio.wait_for(server.disconnected.wait(), 5)


async def test_provider_aclose_ends_an_open_stream_with_one_error(server: FakeServer) -> None:
    server.script("POST", PATH, Script(chunks=[START], hold_open=True))
    provider = make(server)

    async def run() -> list[object]:
        return [e async for e in provider.stream(request())]

    task = asyncio.ensure_future(run())
    await asyncio.wait_for(server.started.wait(), 5)
    await asyncio.sleep(0.1)
    await provider.aclose()
    events = await asyncio.wait_for(task, 5)
    assert len(events) == 1
    assert isinstance(events[0], StreamError)
    await asyncio.wait_for(server.disconnected.wait(), 5)


async def test_list_models_paginates(server: FakeServer) -> None:
    page1 = (
        '{"data": [{"id": "claude-a", "display_name": "A", "max_input_tokens": 200000},'
        ' {"id": "claude-b", "display_name": "B", "max_input_tokens": null}],'
        ' "has_more": true, "last_id": "claude-b"}'
    )
    page2 = '{"data": [{"id": "claude-c"}], "has_more": false, "last_id": "claude-c"}'
    server.script("GET", "/v1/models", Script(bodies=[page1, page2]))
    models = await make(server).list_models()
    assert [(m.id, m.display_name, m.context_length) for m in models] == [
        ("claude-a", "A", 200000),
        ("claude-b", "B", None),
        ("claude-c", None, None),
    ]
    first, second = server.requests
    assert first.headers["x-api-key"] == SENTINEL_KEY
    assert first.headers["anthropic-version"] == ANTHROPIC_VERSION
    assert first.query == {"limit": "1000"}
    assert second.query == {"limit": "1000", "after_id": "claude-b"}


async def test_list_models_stops_after_a_page_limit(server: FakeServer) -> None:
    forever = '{"data": [{"id": "a"}], "has_more": true, "last_id": "a"}'
    server.script("GET", "/v1/models", Script(bodies=[forever]))
    models = await make(server).list_models()
    assert 1 < len(server.requests) <= 20
    assert len(models) == len(server.requests)


async def test_list_models_failure_raises_provider_error(server: FakeServer) -> None:
    server.script("GET", "/v1/models", Script(status=401, body='{"error": {"message": "no"}}'))
    with pytest.raises(ProviderError) as info:
        await make(server).list_models()
    assert (info.value.kind, info.value.status, info.value.retryable) == (ProviderErrorKind.AUTH, 401, False)


async def test_secrets_never_leak(server: FakeServer, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    message = f"key {SENTINEL_KEY} header {SENTINEL_HEADER}"
    leak = f'{{"error": {{"type": "authentication_error", "message": "{message}"}}}}'
    server.script("POST", PATH, Script(status=401, body=leak))
    server.script("GET", "/v1/models", Script(status=401, body=leak))
    provider = make(server)
    config = config_for(server)
    events = await collect(provider, request())
    with pytest.raises(ProviderError) as info:
        await provider.list_models()
    for text in (repr(config), repr(provider), repr(events), repr(info.value), str(info.value), caplog.text):
        assert SENTINEL_KEY not in text
        assert SENTINEL_HEADER not in text
