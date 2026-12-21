# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""OpenAICompatProvider against a local server."""

from __future__ import annotations

import asyncio
import logging
import socket

import pytest

from orlandodorival.lm_chat.domain import (
    Done,
    FinishReason,
    Message,
    ProviderError,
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
from orlandodorival.lm_chat.providers import ChatRequest, ProviderConfig, ProviderKind, openai_compat
from orlandodorival.lm_chat.providers.openai_compat import OpenAICompatProvider, build_body, dialect_for

from .fake_server import SENTINEL_HEADER, SENTINEL_KEY, FakeServer, Script, collect, sse, terminal_of, track

PATH = "/v1/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
TOOL = ToolSpec("get_weather", "Weather.", '{"type": "object", "properties": {}}', ToolEffect.READ)


def config_for(server: FakeServer, **overrides: object) -> ProviderConfig:
    return ProviderConfig(
        ProviderKind.OPENAI_COMPAT,
        server.base_url,
        api_key=SENTINEL_KEY,
        extra_headers=(("X-Org", SENTINEL_HEADER),),
        **overrides,  # type: ignore[arg-type]
    )


def make(server: FakeServer, **overrides: object) -> OpenAICompatProvider:
    return track(OpenAICompatProvider(config_for(server, **overrides)))


def chunk(delta: dict[str, object], finish: str | None = None) -> bytes:
    return sse({"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})


def request(*messages: Message, **kwargs: object) -> ChatRequest:
    return ChatRequest("m", messages or (Message.user("hi"),), **kwargs)  # type: ignore[arg-type]


async def test_text_stream_then_one_done(server: FakeServer) -> None:
    server.script(
        "POST",
        PATH,
        Script(
            chunks=[
                chunk({"role": "assistant", "content": ""}),
                chunk({"content": "Hel"}),
                chunk({"content": "lo"}),
                chunk({}, "stop"),
                sse({"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}}),
                sse("[DONE]"),
            ]
        ),
    )
    provider = make(server)
    events = await collect(provider, request())
    done = terminal_of(events)
    assert isinstance(done, Done)
    deltas = [e.text for e in events if isinstance(e, TextDelta)]
    assert deltas == ["Hel", "lo"]
    assert done.message.content == "".join(deltas)
    assert done.finish_reason is FinishReason.STOP
    assert done.usage == Usage(5, 2)
    await provider.aclose()


async def test_tool_calls_split_across_chunks(server: FakeServer) -> None:
    def call(index: int, **fn: str) -> dict[str, object]:
        return {"index": index, "function": fn}

    first = {
        "index": 0,
        "id": "call_a",
        "type": "function",
        "function": {"name": "get_weather", "arguments": ""},
    }
    second = {"index": 1, "id": "call_b", "type": "function", "function": {"name": "find", "arguments": ""}}
    server.script(
        "POST",
        PATH,
        Script(
            chunks=[
                chunk({"tool_calls": [first]}),
                chunk({"tool_calls": [call(0, arguments='{"city": "Pa')]}),
                chunk({"tool_calls": [second]}),
                chunk({"tool_calls": [call(0, arguments='ris"}'), call(1, arguments='{"q": 1}')]}),
                chunk({}, "tool_calls"),
                sse("[DONE]"),
            ]
        ),
    )
    events = await collect(make(server), request(tools=(TOOL,)))
    done = terminal_of(events)
    assert isinstance(done, Done)
    assert done.message.tool_calls == (
        ToolCall("call_a", "get_weather", '{"city": "Paris"}'),
        ToolCall("call_b", "find", '{"q": 1}'),
    )
    assert done.finish_reason is FinishReason.TOOL_CALLS
    first_delta = next(e for e in events if isinstance(e, ToolCallDelta))
    assert (first_delta.index, first_delta.id, first_delta.name) == (0, "call_a", "get_weather")


async def test_gemini_thought_signature_is_kept_on_the_first_call(server: FakeServer) -> None:
    """Gemini 3 puts ``extra_content.google.thought_signature`` on the first parallel call."""
    first = {
        "index": 0,
        "id": "g1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": "{}"},
        "extra_content": {"google": {"thought_signature": "c2lnLWdlbWluaQ=="}},
    }
    second = {"index": 1, "id": "g2", "type": "function", "function": {"name": "find", "arguments": "{}"}}
    server.script(
        "POST",
        PATH,
        Script(chunks=[chunk({"tool_calls": [first, second]}), chunk({}, "tool_calls"), sse("[DONE]")]),
    )
    done = terminal_of(await collect(make(server), request(tools=(TOOL,))))
    assert isinstance(done, Done)
    assert done.message.tool_calls == (
        ToolCall("g1", "get_weather", "{}", "c2lnLWdlbWluaQ=="),
        ToolCall("g2", "find", "{}"),
    )


def test_thought_signature_is_sent_back_to_gemini_only() -> None:
    calls = (ToolCall("g1", "get_weather", "{}", "c2ln"), ToolCall("g2", "find", "{}"))
    history = (
        Message.user("q"),
        Message.assistant(tool_calls=calls),
        Message.tool(ToolResult("g1", "get_weather", "ok")),
        Message.tool(ToolResult("g2", "find", "ok")),
    )
    gemini = build_body(request(*history), dialect_for(GEMINI_URL))
    wire_calls = gemini["messages"][1]["tool_calls"]
    assert wire_calls[0]["extra_content"] == {"google": {"thought_signature": "c2ln"}}
    assert "extra_content" not in wire_calls[1]
    # Other servers never get the Gemini-only field (some reject unknown fields).
    for url in ("https://api.openai.com/v1", "http://localhost:1234/v1"):
        other = build_body(request(*history), dialect_for(url))
        assert all("extra_content" not in c for c in other["messages"][1]["tool_calls"])


async def test_tool_calls_without_index_and_with_stop_finish(server: FakeServer) -> None:
    def whole(call_id: str, name: str) -> dict[str, object]:
        return {"id": call_id, "function": {"name": name, "arguments": "{}"}}

    server.script(
        "POST",
        PATH,
        Script(
            chunks=[
                chunk({"tool_calls": [whole("x1", "a")]}),
                chunk({"tool_calls": [whole("x2", "b")]}, "stop"),
                sse("[DONE]"),
            ]
        ),
    )
    done = terminal_of(await collect(make(server), request()))
    assert isinstance(done, Done)
    assert [c.id for c in done.message.tool_calls] == ["x1", "x2"]
    assert done.finish_reason is FinishReason.TOOL_CALLS


async def test_generated_call_ids_are_unique_across_responses(server: FakeServer) -> None:
    calls = [{"index": i, "function": {"name": "a", "arguments": "{}"}} for i in range(2)]
    ids: list[str] = []
    for _ in range(2):
        server.script("POST", PATH, Script(chunks=[chunk({"tool_calls": calls}, "stop"), sse("[DONE]")]))
        done = terminal_of(await collect(make(server), request()))
        assert isinstance(done, Done)
        ids.extend(c.id for c in done.message.tool_calls)
    assert len(set(ids)) == 4


@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
async def test_reasoning_deltas(server: FakeServer, field: str) -> None:
    server.script(
        "POST",
        PATH,
        Script(
            chunks=[
                chunk({field: "think "}),
                chunk({field: "more"}),
                chunk({"content": "ok"}, "stop"),
                sse("[DONE]"),
            ]
        ),
    )
    events = await collect(make(server), request())
    done = terminal_of(events)
    assert isinstance(done, Done)
    assert [e for e in events if isinstance(e, ReasoningDelta)] == [
        ReasoningDelta("think ", 0),
        ReasoningDelta("more", 0),
    ]
    assert done.message.reasoning == (ReasoningBlock("think more"),)
    assert done.message.content == "ok"


@pytest.mark.parametrize(
    ("wire", "expected"),
    [
        ("stop", FinishReason.STOP),
        ("tool_calls", FinishReason.TOOL_CALLS),
        ("length", FinishReason.LENGTH),
        ("content_filter", FinishReason.REFUSAL),
        ("something_new", FinishReason.OTHER),
    ],
)
async def test_finish_reason_mapping(server: FakeServer, wire: str, expected: FinishReason) -> None:
    server.script("POST", PATH, Script(chunks=[chunk({"content": "x"}, wire), sse("[DONE]")]))
    done = terminal_of(await collect(make(server), request()))
    assert isinstance(done, Done)
    assert done.finish_reason is expected


async def test_close_without_done_is_accepted_after_finish_reason(server: FakeServer) -> None:
    server.script("POST", PATH, Script(chunks=[chunk({"content": "x"}, "stop")]))
    done = terminal_of(await collect(make(server), request()))
    assert isinstance(done, Done)


async def test_request_body_and_headers(server: FakeServer) -> None:
    server.script("POST", PATH, Script(chunks=[sse("[DONE]")]))
    history = (
        Message.system("be brief"),
        Message.user("weather?"),
        Message.assistant("", tool_calls=(ToolCall("c1", "get_weather", '{"city": "Paris"}'),)),
        Message.tool(ToolResult("c1", "get_weather", "sunny")),
        Message.assistant("It is sunny.", reasoning=(ReasoningBlock("secret thoughts", "sig"),)),
        Message.user("thanks"),
    )
    await collect(
        make(server), ChatRequest("gpt", history, tools=(TOOL,), temperature=0.2, max_output_tokens=64)
    )
    sent = server.requests[0]
    assert sent.headers["Authorization"] == f"Bearer {SENTINEL_KEY}"
    assert sent.headers["X-Org"] == SENTINEL_HEADER
    body = sent.body
    assert body is not None
    assert body["stream"] is True
    assert body["temperature"] == 0.2
    assert body["max_tokens"] == 64
    messages = body["messages"]
    assert isinstance(messages, list)
    assert messages[0] == {"role": "system", "content": "be brief"}
    assert messages[2] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
            }
        ],
    }
    assert messages[3] == {"role": "tool", "tool_call_id": "c1", "content": "sunny"}
    assert messages[4] == {"role": "assistant", "content": "It is sunny."}
    assert body["tools"] == [
        {
            "type": "function",
            "function": {"name": "get_weather", "description": "Weather.", "parameters": TOOL.parameters()},
        }
    ]


async def test_optional_fields_are_omitted_and_no_key_means_no_auth_header(server: FakeServer) -> None:
    server.script("POST", PATH, Script(chunks=[sse("[DONE]")]))
    provider = OpenAICompatProvider(ProviderConfig(ProviderKind.OPENAI_COMPAT, server.base_url + "/"))
    await collect(provider, request())
    sent = server.requests[0]
    assert "Authorization" not in sent.headers
    assert sent.body is not None
    optional = {"temperature", "max_tokens", "max_completion_tokens", "tools", "stream_options"}
    assert not optional & sent.body.keys()


USAGE_ON = {"include_usage": True}


@pytest.mark.parametrize(
    ("base_url", "fields"),
    [
        ("https://api.openai.com/v1", {"max_completion_tokens": 9, "stream_options": USAGE_ON}),
        (GEMINI_URL, {"max_tokens": 9, "stream_options": USAGE_ON}),
        ("http://localhost:1234/v1", {"max_tokens": 9}),  # LM Studio
        ("http://localhost:11434/v1", {"max_tokens": 9}),  # Ollama
        ("https://api.openai.com.example.net/v1", {"max_tokens": 9}),  # host must match exactly
    ],
)
def test_fields_that_depend_on_the_server(base_url: str, fields: dict[str, object]) -> None:
    body = build_body(request(max_output_tokens=9), dialect_for(base_url))
    optional = {"max_tokens", "max_completion_tokens", "stream_options"}
    assert {k: v for k, v in body.items() if k in optional} == fields


async def test_explicit_null_error_field_is_not_an_error(server: FakeServer) -> None:
    server.script(
        "POST",
        PATH,
        Script(
            chunks=[
                sse({"error": None, "choices": [{"index": 0, "delta": {"content": "ok"}}]}),
                chunk({}, "stop"),
            ]
        ),
    )
    done = terminal_of(await collect(make(server), request()))
    assert isinstance(done, Done)
    assert done.message.content == "ok"


async def test_usage_chunk_with_empty_choices(server: FakeServer) -> None:
    usage: dict[str, object] = {
        "choices": [],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
    }
    server.script(
        "POST", PATH, Script(chunks=[chunk({"content": "x"}), chunk({}, "stop"), sse(usage), sse("[DONE]")])
    )
    done = terminal_of(await collect(make(server), request()))
    assert isinstance(done, Done)
    assert done.usage == Usage(7, 3)


async def test_gemini_model_ids_lose_the_models_prefix(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    gemini = dialect_for(GEMINI_URL)

    def fake_dialect_for(_url: str) -> object:
        return gemini

    monkeypatch.setattr(openai_compat, "dialect_for", fake_dialect_for)
    body = '{"object": "list", "data": [{"id": "models/gemini-x", "owned_by": "google"}, {"id": "other"}]}'
    server.script("GET", "/v1/models", Script(body=body))
    models = await make(server).list_models()
    assert [m.id for m in models] == ["gemini-x", "other"]


def test_repr_hides_userinfo_and_query() -> None:
    config = ProviderConfig(ProviderKind.OPENAI_COMPAT, "http://u:p@[::1]:1234/v1?api_key=k")
    assert repr(OpenAICompatProvider(config)) == "OpenAICompatProvider(base_url='http://[::1]:1234/v1')"


@pytest.mark.parametrize(
    ("status", "body", "kind", "retryable"),
    [
        (401, '{"error": {"message": "bad key"}}', ProviderErrorKind.AUTH, False),
        (403, "{}", ProviderErrorKind.AUTH, False),
        (404, "{}", ProviderErrorKind.NOT_FOUND, False),
        (400, '{"error": {"message": "nope"}}', ProviderErrorKind.BAD_REQUEST, False),
        (422, "{}", ProviderErrorKind.BAD_REQUEST, False),
        (
            400,
            '{"error": {"code": "context_length_exceeded", "message": "too long"}}',
            ProviderErrorKind.CONTEXT_LENGTH,
            False,
        ),
        (429, "{}", ProviderErrorKind.RATE_LIMIT, True),
        (500, "oops", ProviderErrorKind.SERVER, True),
        (503, "{}", ProviderErrorKind.SERVER, True),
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


async def test_connection_refused(server: FakeServer) -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    provider = OpenAICompatProvider(ProviderConfig(ProviderKind.OPENAI_COMPAT, f"http://127.0.0.1:{port}/v1"))
    error = terminal_of(await collect(provider, request()))
    assert isinstance(error, StreamError)
    assert (error.kind, error.retryable) == (ProviderErrorKind.NETWORK, True)
    await provider.aclose()


async def test_timeout_before_first_byte(server: FakeServer) -> None:
    server.script("POST", PATH, Script(chunks=[sse("[DONE]")], delay_s=2.0))
    error = terminal_of(await collect(make(server, request_timeout_s=0.2), request()))
    assert isinstance(error, StreamError)
    assert (error.kind, error.retryable) == (ProviderErrorKind.TIMEOUT, True)


async def test_timeout_in_the_middle_of_a_stream(server: FakeServer) -> None:
    server.script("POST", PATH, Script(chunks=[chunk({"content": "a"}), 2.0, sse("[DONE]")]))
    events = await collect(make(server, request_timeout_s=0.2), request())
    error = terminal_of(events)
    assert isinstance(error, StreamError)
    assert error.kind is ProviderErrorKind.TIMEOUT
    assert events[0] == TextDelta("a")


@pytest.mark.parametrize(
    "chunks",
    [
        [b"data: {not json}\n\n"],
        [b'data: ["a list"]\n\n'],
        [b"data: \xff\xfe\n\n"],
        [chunk({"content": "x"})],  # closes without a finish reason or [DONE]
        [
            chunk({"tool_calls": [{"index": 0, "id": "a", "function": {"arguments": "{}"}}]}, "tool_calls"),
            sse("[DONE]"),
        ],
    ],
)
async def test_malformed_streams(server: FakeServer, chunks: list[bytes | float]) -> None:
    server.script("POST", PATH, Script(chunks=chunks))
    error = terminal_of(await collect(make(server), request()))
    assert isinstance(error, StreamError)
    assert (error.kind, error.retryable) == (ProviderErrorKind.PROTOCOL, False)


async def test_error_payload_inside_a_stream(server: FakeServer) -> None:
    payload = {"error": {"message": "slow down", "type": "rate_limit_error"}}
    server.script("POST", PATH, Script(chunks=[chunk({"content": "a"}), sse(payload)]))
    error = terminal_of(await collect(make(server), request()))
    assert isinstance(error, StreamError)
    assert (error.kind, error.message) == (ProviderErrorKind.RATE_LIMIT, "slow down")


async def test_closing_the_iterator_releases_the_connection(server: FakeServer) -> None:
    server.script("POST", PATH, Script(chunks=[chunk({"content": "a"})], hold_open=True))
    provider = make(server)
    stream = provider.stream(request())
    assert await anext(stream) == TextDelta("a")
    await stream.aclose()  # type: ignore[attr-defined]
    await asyncio.wait_for(server.disconnected.wait(), 5)
    await provider.aclose()


async def test_cancelling_the_consumer_releases_the_connection(server: FakeServer) -> None:
    server.script("POST", PATH, Script(chunks=[chunk({"content": "a"})], hold_open=True))
    provider = make(server)

    async def consume() -> None:
        async for _ in provider.stream(request()):
            pass

    task = asyncio.ensure_future(consume())
    await asyncio.wait_for(server.started.wait(), 5)
    await asyncio.sleep(0.1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.wait_for(server.disconnected.wait(), 5)
    await provider.aclose()


async def test_aclose_is_idempotent_and_the_provider_is_reusable(server: FakeServer) -> None:
    server.script("POST", PATH, Script(chunks=[chunk({"content": "a"}, "stop"), sse("[DONE]")]))
    provider = make(server)
    await provider.aclose()
    await provider.aclose()
    assert isinstance(terminal_of(await collect(provider, request())), Done)
    await provider.aclose()
    await provider.aclose()


async def test_list_models(server: FakeServer) -> None:
    body = (
        '{"object": "list", "data": [{"id": "a", "context_length": 4096}, {"id": "b", "name": "Bee"},'
        ' {"id": "c", "max_context_length": 0}, {"nothing": 1}]}'
    )
    server.script("GET", "/v1/models", Script(body=body))
    models = await make(server).list_models()
    assert [(m.id, m.display_name, m.context_length) for m in models] == [
        ("a", None, 4096),
        ("b", "Bee", None),
        ("c", None, None),
    ]
    assert server.requests[0].headers["Authorization"] == f"Bearer {SENTINEL_KEY}"


@pytest.mark.parametrize(
    ("script", "kind"),
    [
        (Script(status=401, body="{}"), ProviderErrorKind.AUTH),
        (Script(status=500, body="{}"), ProviderErrorKind.SERVER),
        (Script(body="not json"), ProviderErrorKind.PROTOCOL),
        (Script(body='{"data": 3}'), ProviderErrorKind.PROTOCOL),
        (Script(body="[]"), ProviderErrorKind.PROTOCOL),
        (Script(body="{}", delay_s=2.0), ProviderErrorKind.TIMEOUT),
    ],
)
async def test_list_models_failures_raise_provider_error(
    server: FakeServer, script: Script, kind: ProviderErrorKind
) -> None:
    server.script("GET", "/v1/models", script)
    with pytest.raises(ProviderError) as info:
        await make(server, request_timeout_s=0.3).list_models()
    assert info.value.kind is kind


async def test_list_models_connection_refused() -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    provider = OpenAICompatProvider(ProviderConfig(ProviderKind.OPENAI_COMPAT, f"http://127.0.0.1:{port}/v1"))
    with pytest.raises(ProviderError) as info:
        await provider.list_models()
    assert info.value.kind is ProviderErrorKind.NETWORK
    await provider.aclose()


async def test_secrets_never_leak(server: FakeServer, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    leak = f'{{"error": {{"message": "invalid key {SENTINEL_KEY} / {SENTINEL_HEADER}"}}}}'
    server.script("POST", PATH, Script(status=401, body=leak))
    server.script("GET", "/v1/models", Script(status=401, body=leak))
    provider = make(server)
    config = config_for(server)
    events = await collect(provider, request())
    with pytest.raises(ProviderError) as info:
        await provider.list_models()
    texts = [repr(config), repr(provider), repr(events), repr(info.value), str(info.value), caplog.text]
    texts += [repr(info.value.message)]
    for text in texts:
        assert SENTINEL_KEY not in text
        assert SENTINEL_HEADER not in text
    error = events[0]
    assert isinstance(error, StreamError)
    assert "[redacted]" in error.message
    await provider.aclose()


@pytest.mark.parametrize("body", ["plain", "json"])
async def test_a_secret_cut_by_the_error_text_limit_does_not_leak_its_start(
    server: FakeServer, body: str
) -> None:
    # The key starts 5 characters before the 300-character limit of the error text.
    message = "~" * 295 + SENTINEL_KEY
    text = message if body == "plain" else f'{{"error": {{"message": "{message}"}}}}'
    server.script("POST", PATH, Script(status=401, body=text))
    provider = make(server)
    events = await collect(provider, request())
    error = terminal_of(events)
    assert isinstance(error, StreamError)
    assert SENTINEL_KEY[:5] not in error.message
    assert error.message.startswith("HTTP 401: " + "~" * 295 + "[reda")
    await provider.aclose()
