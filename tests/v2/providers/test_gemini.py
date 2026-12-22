# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""GeminiProvider against a local server that speaks ``streamGenerateContent``.

The chunks follow the documented ``GenerateContentResponse`` shape, CRLF line endings
included, as the Gemini API sends them.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import socket
from typing import Any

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
    ToolChoice,
    ToolEffect,
    ToolResult,
    ToolSpec,
    Usage,
)
from orlandodorival.lm_chat.domain.values import JsonObject, JsonValue
from orlandodorival.lm_chat.providers import ChatRequest, ProviderConfig, ProviderKind
from orlandodorival.lm_chat.providers.gemini import (
    GeminiProvider,
    build_body,
    function_declaration,
    stream_path,
    to_gemini_schema,
)
from orlandodorival.lm_chat.tools.scene_tools import MAX_OPS_PER_BATCH, make_scene_tools

from ..tools.fake_scene import FakeScene
from .fake_server import SENTINEL_HEADER, SENTINEL_KEY, FakeServer, Script, collect, terminal_of, track

MODEL = "gemini-test"
PATH = f"/v1/models/{MODEL}:streamGenerateContent"
WEATHER = ToolSpec(
    "get_weather",
    "Current weather for a city.",
    '{"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}',
    ToolEffect.READ,
)
USAGE: JsonObject = {
    "promptTokenCount": 12,
    "candidatesTokenCount": 3,
    "thoughtsTokenCount": 40,
    "totalTokenCount": 55,
}


def config_for(server: FakeServer, **overrides: object) -> ProviderConfig:
    return ProviderConfig(
        ProviderKind.GEMINI,
        server.base_url,
        api_key=SENTINEL_KEY,
        extra_headers=(("X-Org", SENTINEL_HEADER),),
        **overrides,  # type: ignore[arg-type]
    )


def make(server: FakeServer, **overrides: object) -> GeminiProvider:
    return track(GeminiProvider(config_for(server, **overrides)))


def request(*messages: Message, **kwargs: object) -> ChatRequest:
    return ChatRequest(MODEL, messages or (Message.user("hi"),), **kwargs)  # type: ignore[arg-type]


def gsse(payload: JsonObject) -> bytes:
    """One SSE event with Gemini's CRLF line endings."""
    return f"data: {json.dumps(payload)}\r\n\r\n".encode()


def chunk(*parts: JsonObject, finish: str | None = None, usage: JsonObject | None = None) -> bytes:
    """One ``GenerateContentResponse`` chunk with a single candidate."""
    candidate: JsonObject = {"content": {"role": "model", "parts": list(parts)}, "index": 0}
    if finish is not None:
        candidate["finishReason"] = finish
    payload: JsonObject = {"candidates": [candidate], "modelVersion": MODEL, "responseId": "r-1"}
    if usage is not None:
        payload["usageMetadata"] = usage
    return gsse(payload)


def call_part(
    name: str, args: JsonObject, signature: str | None = None, call_id: str | None = None
) -> JsonObject:
    function: JsonObject = {"name": name, "args": args}
    if call_id is not None:
        function["id"] = call_id
    part: JsonObject = {"functionCall": function}
    if signature is not None:
        part["thoughtSignature"] = signature
    return part


def sent(server: FakeServer, index: int = -1) -> dict[str, Any]:
    body = server.requests[index].body
    assert body is not None
    return body


async def done_of(server: FakeServer, *chunks: bytes) -> Done:
    server.script("POST", PATH, Script(chunks=list(chunks)))
    result = terminal_of(await collect(make(server), request()))
    assert isinstance(result, Done)
    return result


# --- Streaming ------------------------------------------------------------------------


async def test_text_stream_then_one_done(server: FakeServer) -> None:
    server.script(
        "POST",
        PATH,
        Script(
            chunks=[
                chunk({"text": "Hel"}, usage={"promptTokenCount": 12}),
                chunk({"text": "lo"}),
                chunk({"text": ""}, finish="STOP", usage=USAGE),
            ]
        ),
    )
    events = await collect(make(server), request())
    done = terminal_of(events)
    assert isinstance(done, Done)
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["Hel", "lo"]
    assert done.message == Message.assistant("Hello")
    assert done.finish_reason is FinishReason.STOP
    assert done.usage == Usage(12, 43)  # output = candidates + thoughts


async def test_usage_after_the_finish_chunk_is_counted(server: FakeServer) -> None:
    done = await done_of(
        server,
        chunk({"text": "ok"}, finish="STOP"),
        gsse({"usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 1}}),
    )
    assert done.usage == Usage(5, 1)


async def test_request_url_headers_and_body(server: FakeServer) -> None:
    server.script("POST", PATH, Script(chunks=[chunk({"text": "x"}, finish="STOP")]))
    messages = (Message.system("Be brief."), Message.user("Weather in Paris?"))
    req = request(
        *messages, tools=(WEATHER,), tool_choice=ToolChoice.auto(), max_output_tokens=256, temperature=0.2
    )
    await collect(make(server), req)
    recorded = server.requests[0]
    assert (recorded.method, recorded.path, recorded.query) == ("POST", PATH, {"alt": "sse"})
    assert recorded.headers["x-goog-api-key"] == SENTINEL_KEY
    assert recorded.headers["X-Org"] == SENTINEL_HEADER
    assert recorded.headers["Accept"] == "text/event-stream"
    assert "Authorization" not in recorded.headers
    assert sent(server) == {
        "contents": [{"role": "user", "parts": [{"text": "Weather in Paris?"}]}],
        "systemInstruction": {"parts": [{"text": "Be brief."}]},
        "tools": [
            {
                "functionDeclarations": [
                    {
                        "name": "get_weather",
                        "description": "Current weather for a city.",
                        "parameters": {
                            "type": "OBJECT",
                            "properties": {"city": {"type": "STRING"}},
                            "required": ["city"],
                        },
                    }
                ]
            }
        ],
        "toolConfig": {"functionCallingConfig": {"mode": "AUTO"}},
        "generationConfig": {"maxOutputTokens": 256, "temperature": 0.2},
    }


async def test_minimal_request_sends_only_contents(server: FakeServer) -> None:
    server.script("POST", PATH, Script(chunks=[chunk({"text": "x"}, finish="STOP")]))
    provider = track(GeminiProvider(ProviderConfig(ProviderKind.GEMINI, server.base_url)))
    await collect(provider, request())
    assert sent(server) == {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}
    assert "x-goog-api-key" not in server.requests[0].headers


def test_stream_path() -> None:
    assert (
        stream_path("gemini-3.5-flash-lite") == "models/gemini-3.5-flash-lite:streamGenerateContent?alt=sse"
    )
    assert stream_path("models/gemini-x") == "models/gemini-x:streamGenerateContent?alt=sse"
    assert stream_path("tunedModels/my model") == "tunedModels/my%20model:streamGenerateContent?alt=sse"


# --- Function calls -----------------------------------------------------------------------


async def test_single_function_call(server: FakeServer) -> None:
    server.script(
        "POST",
        PATH,
        Script(
            chunks=[chunk(call_part("get_weather", {"city": "Paris"}, "sigA"), finish="STOP", usage=USAGE)]
        ),
    )
    events = await collect(make(server), request(tools=(WEATHER,)))
    done = terminal_of(events)
    assert isinstance(done, Done)
    arguments = '{"city": "Paris"}'
    (call,) = done.message.tool_calls
    assert call.id.startswith("gemini_call_")
    assert events[0] == ToolCallDelta(0, id=call.id, name="get_weather", arguments_fragment=arguments)
    assert call == ToolCall(call.id, "get_weather", arguments, "sigA")
    assert done.message.content == ""
    assert done.finish_reason is FinishReason.TOOL_CALLS


async def test_parallel_function_calls_only_the_first_is_signed(server: FakeServer) -> None:
    done = await done_of(
        server,
        chunk({"text": "Checking both."}),
        chunk(
            call_part("get_weather", {"city": "Paris"}, "sigA", call_id="fc-1"),
            call_part("get_weather", {"city": "London"}, call_id="fc-2"),
            finish="STOP",
        ),
    )
    assert done.message.content == "Checking both."
    assert done.message.tool_calls == (
        ToolCall("fc-1", "get_weather", '{"city": "Paris"}', "sigA"),
        ToolCall("fc-2", "get_weather", '{"city": "London"}', None),
    )
    assert done.finish_reason is FinishReason.TOOL_CALLS


async def test_function_call_without_args(server: FakeServer) -> None:
    done = await done_of(server, chunk({"functionCall": {"name": "scene_snapshot"}}, finish="STOP"))
    (call,) = done.message.tool_calls
    assert (call.name, call.arguments_json) == ("scene_snapshot", "{}")


async def test_generated_call_ids_are_unique_across_responses(server: FakeServer) -> None:
    parts = (call_part("get_weather", {"city": "Oslo"}), call_part("get_weather", {"city": "Rome"}))
    first = await done_of(server, chunk(*parts, finish="STOP"))
    second = await done_of(server, chunk(*parts, finish="STOP"))
    ids = [c.id for done in (first, second) for c in done.message.tool_calls]
    assert len(set(ids)) == 4
    assert all(re.fullmatch(r"[A-Za-z0-9_-]{1,40}", i) for i in ids)  # valid for other providers too


async def test_function_response_round_trip(server: FakeServer) -> None:
    first = await done_of(
        server,
        chunk(
            call_part("get_weather", {"city": "Paris"}, "sigA"),
            call_part("get_weather", {"city": "London"}, call_id="fc-2"),
            finish="STOP",
        ),
    )
    paris, london = first.message.tool_calls
    history = (
        Message.user("Weather in Paris and London?"),
        first.message,
        Message.tool(ToolResult(paris.id, paris.name, "15C")),
        Message.tool(ToolResult(london.id, london.name, "city not found", is_error=True)),
    )
    server.script("POST", PATH, Script(chunks=[chunk({"text": "Paris is 15C."}, finish="STOP")]))
    await collect(make(server), request(*history, tools=(WEATHER,)))
    assert sent(server)["contents"] == [
        {"role": "user", "parts": [{"text": "Weather in Paris and London?"}]},
        {
            "role": "model",
            "parts": [
                {
                    "functionCall": {"name": "get_weather", "args": {"city": "Paris"}},
                    "thoughtSignature": "sigA",
                },
                {"functionCall": {"name": "get_weather", "args": {"city": "London"}, "id": "fc-2"}},
            ],
        },
        {
            "role": "user",
            "parts": [
                {"functionResponse": {"name": "get_weather", "response": {"output": "15C"}}},
                {
                    "functionResponse": {
                        "name": "get_weather",
                        "id": "fc-2",
                        "response": {"error": "city not found"},
                    }
                },
            ],
        },
    ]


async def test_text_signatures_round_trip_in_place(server: FakeServer) -> None:
    done = await done_of(
        server,
        chunk({"text": "It is "}),
        chunk({"text": "sunny.", "thoughtSignature": "sigText"}),
        chunk({"text": " Anything else?"}),
        chunk({"text": "", "thoughtSignature": "sigEnd"}, finish="STOP"),
    )
    assert done.message.content == "It is sunny. Anything else?"
    server.script("POST", PATH, Script(chunks=[chunk({"text": "ok"}, finish="STOP")]))
    await collect(make(server), request(Message.user("Weather?"), done.message, Message.user("No.")))
    assert sent(server)["contents"][1] == {
        "role": "model",
        "parts": [
            {"text": "It is "},
            {"text": "sunny.", "thoughtSignature": "sigText"},
            {"text": " Anything else?"},
            {"text": "", "thoughtSignature": "sigEnd"},
        ],
    }


async def test_thought_signature_round_trip_across_steps(server: FakeServer) -> None:
    step1 = await done_of(server, chunk(call_part("get_weather", {"city": "Paris"}, "sig1"), finish="STOP"))
    step2 = await done_of(server, chunk(call_part("get_weather", {"city": "Rome"}, "sig2"), finish="STOP"))
    history = (
        Message.user("Compare Paris and Rome."),
        step1.message,
        Message.tool(ToolResult(step1.message.tool_calls[0].id, "get_weather", "15C")),
        step2.message,
        Message.tool(ToolResult(step2.message.tool_calls[0].id, "get_weather", "20C")),
    )
    server.script("POST", PATH, Script(chunks=[chunk({"text": "Rome is warmer."}, finish="STOP")]))
    await collect(make(server), request(*history, tools=(WEATHER,)))
    model_turns = [c for c in sent(server)["contents"] if c["role"] == "model"]
    assert [turn["parts"][0]["thoughtSignature"] for turn in model_turns] == ["sig1", "sig2"]


async def test_thought_parts_stream_as_reasoning_and_are_not_sent_back(server: FakeServer) -> None:
    server.script(
        "POST",
        PATH,
        Script(
            chunks=[
                chunk({"text": "Plan: look it up.", "thought": True}),
                chunk({"text": "Done."}, finish="STOP"),
            ]
        ),
    )
    events = await collect(make(server), request())
    done = terminal_of(events)
    assert isinstance(done, Done)
    assert events[0] == ReasoningDelta("Plan: look it up.", index=0)
    assert done.message.reasoning == (ReasoningBlock("Plan: look it up."),)
    assert done.message.content == "Done."
    assert build_body(request(Message.user("q"), done.message, Message.user("again")))["contents"][1] == {
        "role": "model",
        "parts": [{"text": "Done."}],
    }


def test_other_providers_reasoning_is_not_sent() -> None:
    claude = Message.assistant("Answer.", reasoning=(ReasoningBlock("thinking", "anthropic-signature"),))
    body = build_body(request(Message.user("q"), claude, Message.user("more")))
    assert body["contents"][1] == {"role": "model", "parts": [{"text": "Answer."}]}


def test_consecutive_user_turns_merge_and_empty_turns_drop() -> None:
    call = ToolCall("gemini_call_0", "get_weather", '{"city": "Oslo"}', "sig")
    body = build_body(
        request(
            Message.user("Oslo?"),
            Message.assistant(tool_calls=(call,)),
            Message.tool(ToolResult(call.id, call.name, "2C")),
            Message.user("And now?"),
            Message.assistant(""),
            Message.user("Hello?"),
            tools=(WEATHER,),
        )
    )
    assert [(c["role"], len(c["parts"])) for c in body["contents"]] == [
        ("user", 1),
        ("model", 1),
        ("user", 3),
    ]


def test_invalid_argument_json_from_history_goes_as_an_empty_object() -> None:
    call = ToolCall("x1", "get_weather", "{not json", None)
    body = build_body(request(Message.user("q"), Message.assistant(tool_calls=(call,)), tools=(WEATHER,)))
    assert body["contents"][1]["parts"] == [{"functionCall": {"name": "get_weather", "args": {}, "id": "x1"}}]


@pytest.mark.parametrize(
    ("choice", "config"),
    [
        (ToolChoice.auto(), {"mode": "AUTO"}),
        (ToolChoice.none(), {"mode": "NONE"}),
        (ToolChoice.required(), {"mode": "ANY"}),
        (ToolChoice.tool("get_weather"), {"mode": "ANY", "allowedFunctionNames": ["get_weather"]}),
    ],
)
def test_tool_choice_mapping(choice: ToolChoice, config: JsonObject) -> None:
    body = build_body(request(tools=(WEATHER,), tool_choice=choice))
    assert body["toolConfig"] == {"functionCallingConfig": config}


def test_no_tool_config_without_a_choice() -> None:
    assert "toolConfig" not in build_body(request(tools=(WEATHER,)))


def test_final_request_without_tools_declares_used_tools_with_mode_none() -> None:
    call = ToolCall("gemini_call_0", "get_weather", '{"city": "Oslo"}', "sig")
    history = (
        Message.user("Oslo?"),
        Message.assistant(tool_calls=(call,)),
        Message.tool(ToolResult(call.id, call.name, "2C")),
    )
    body = build_body(request(*history))
    assert body["tools"] == [
        {"functionDeclarations": [{"name": "get_weather", "description": "get_weather"}]}
    ]
    assert body["toolConfig"] == {"functionCallingConfig": {"mode": "NONE"}}
    assert body["contents"][1]["parts"][0]["thoughtSignature"] == "sig"


# --- Tool schemas -------------------------------------------------------------------------


def test_every_scene_tool_schema_converts() -> None:
    for tool in make_scene_tools(FakeScene()):
        declaration = function_declaration(tool.spec)
        assert "parametersJsonSchema" not in declaration, tool.spec.name
        parameters: Any = declaration.get("parameters", {"type": "OBJECT"})
        assert parameters["type"] == "OBJECT"


def test_scene_ops_schema_keeps_one_branch_per_op() -> None:
    (apply,) = [t for t in make_scene_tools(FakeScene()) if t.spec.name == "apply_scene_ops"]
    converted = to_gemini_schema(apply.spec.parameters())
    assert converted is not None
    ops: Any = converted["properties"]
    assert ops["ops"]["type"] == "ARRAY"
    assert (ops["ops"]["minItems"], ops["ops"]["maxItems"]) == (1, MAX_OPS_PER_BATCH)
    assert list(ops["ops"]["items"]) == ["anyOf"]
    branches = {branch["properties"]["op"]["enum"][0]: branch for branch in ops["ops"]["items"]["anyOf"]}
    assert len(branches) == 7
    assert branches["bind_material"] == {
        "type": "OBJECT",
        "properties": {
            "op": {"type": "STRING", "enum": ["bind_material"]},
            "path": {"type": "STRING"},
            "material_path": {"type": "STRING"},
        },
        "required": ["op", "path", "material_path"],
    }
    assert branches["set_transform"]["required"] == ["op", "path"]
    assert branches["set_transform"]["properties"]["translate"] == {
        "type": "ARRAY",
        "items": {"type": "NUMBER"},
        "minItems": 3,
        "maxItems": 3,
    }
    assert branches["set_attribute"]["properties"]["value"] == {
        "anyOf": [
            {"type": "BOOLEAN"},
            {"type": "NUMBER"},
            {"type": "STRING"},
            {"type": "ARRAY", "items": {"type": "NUMBER"}},
        ],
        "description": "bool, number, string or array of numbers",
    }
    assert "additionalProperties" not in json.dumps(converted)


def test_schema_conversion_keywords() -> None:
    schema: JsonObject = {
        "type": "object",
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$defs": {"Unit": {"type": "string", "enum": ["C", "F"], "description": "Unit."}},
        "properties": {
            "unit": {"$ref": "#/$defs/Unit"},
            "note": {"type": ["string", "null"], "maxLength": 80, "format": "uri"},
            "when": {"type": "string", "format": "date-time"},
            "mode": {"const": "fast"},
            "level": {"type": "integer", "enum": [1, 2, 3], "exclusiveMinimum": 0, "default": 2},
            "ratio": {"oneOf": [{"type": "number", "minimum": 0}, {"type": "null"}]},
            "tags": {"type": "array", "items": {"type": "string"}, "uniqueItems": True},
            "point": {
                "type": "object",
                "properties": {"x": {"type": "number", "format": "double"}},
                "required": ["x", "y"],
                "additionalProperties": False,
            },
        },
        "required": ["unit", "missing"],
    }
    assert to_gemini_schema(schema) == {
        "type": "OBJECT",
        "properties": {
            "unit": {"type": "STRING", "enum": ["C", "F"], "description": "Unit."},
            "note": {"type": "STRING", "maxLength": 80, "nullable": True},
            "when": {"type": "STRING", "format": "date-time"},
            "mode": {"type": "STRING", "enum": ["fast"]},
            "level": {"type": "INTEGER", "description": "Allowed values: 1, 2, 3", "default": 2},
            "ratio": {"type": "NUMBER", "minimum": 0, "nullable": True},
            "tags": {"type": "ARRAY", "items": {"type": "STRING"}},
            "point": {
                "type": "OBJECT",
                "properties": {"x": {"type": "NUMBER", "format": "double"}},
                "required": ["x"],
            },
        },
        "required": ["unit"],
    }


def test_single_all_of_is_inlined() -> None:
    schema: JsonObject = {
        "type": "object",
        "definitions": {"P": {"type": "object", "properties": {"x": {"type": "number"}}}},
        "properties": {"p": {"allOf": [{"$ref": "#/definitions/P"}], "description": "A point."}},
    }
    converted = to_gemini_schema(schema)
    assert converted is not None
    assert converted["properties"] == {
        "p": {"type": "OBJECT", "properties": {"x": {"type": "NUMBER"}}, "description": "A point."}
    }


@pytest.mark.parametrize(
    "prop",
    [
        {},  # any value
        {"type": "object"},  # free-form object
        {"type": "object", "additionalProperties": {"type": "number"}},  # a map
        {"type": "array", "items": [{"type": "string"}]},  # tuple
        {"type": "array", "prefixItems": [{"type": "string"}]},
        {"$ref": "https://example.com/schema.json"},
        {"$ref": "#/$defs/Missing"},
        {"$ref": "#/$defs/Node"},  # recursive
        {"allOf": [{"type": "string"}, {"maxLength": 3}]},
        {"type": "null"},
        {"type": ["null"]},
        {"type": "date"},
        {"type": [1]},
        {"anyOf": [{"type": "null"}]},
        {"enum": [1, 2]},
        True,
    ],
)
def test_inexpressible_schemas_fall_back_to_json_schema(prop: JsonValue) -> None:
    schema: JsonObject = {
        "type": "object",
        "$defs": {"Node": {"type": "object", "properties": {"next": {"$ref": "#/$defs/Node"}}}},
        "properties": {"value": prop},
    }
    assert to_gemini_schema(schema) is None
    spec = ToolSpec("t", "T.", json.dumps(schema), ToolEffect.READ)
    assert function_declaration(spec) == {"name": "t", "description": "T.", "parametersJsonSchema": schema}


BASE: JsonObject = {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}
OWN: JsonObject = {"properties": {"name": {"type": "string"}}, "required": ["name"]}


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "object", "$defs": {"Base": BASE}, "allOf": [{"$ref": "#/$defs/Base"}], **OWN},
        {"type": "object", "$defs": {"Base": BASE}, "$ref": "#/$defs/Base", **OWN},
        {
            "type": "object",
            "properties": {
                "target": {"type": "object", **OWN, "anyOf": [BASE, {"type": "object", **OWN}]},
            },
        },
        {"type": "object", "properties": {"v": {"type": "string", "oneOf": [{"type": "string"}]}}},
        {"type": "object", "properties": {"v": {"anyOf": [BASE], "oneOf": [BASE]}}},
        {"type": "object", "properties": {"v": {"anyOf": [{"type": "string"}], "enum": ["a"]}}},
        {"type": "object", "required": ["undeclared"]},
    ],
    ids=["allOf+properties", "ref+properties", "anyOf+properties", "type", "two", "enum", "required"],
)
def test_keywords_beside_a_combinator_are_never_dropped(schema: JsonObject) -> None:
    spec = ToolSpec("t", "T.", json.dumps(schema), ToolEffect.READ)
    assert function_declaration(spec) == {"name": "t", "description": "T.", "parametersJsonSchema": schema}


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "object"},
        {"type": "object", "properties": {}, "required": []},
        {"type": "object", "additionalProperties": False},
    ],
)
def test_tools_without_arguments_declare_no_parameters(schema: JsonObject) -> None:
    spec = ToolSpec("ping", "", json.dumps(schema), ToolEffect.READ)
    assert function_declaration(spec) == {"name": "ping"}


def test_top_level_map_falls_back() -> None:
    schema: JsonObject = {"type": "object", "additionalProperties": {"type": "string"}}
    spec = ToolSpec("t", "T.", json.dumps(schema), ToolEffect.READ)
    assert function_declaration(spec)["parametersJsonSchema"] == schema


# --- Finish reasons, blocks and errors ----------------------------------------------------


@pytest.mark.parametrize(
    ("wire", "expected"),
    [
        ("STOP", FinishReason.STOP),
        ("MAX_TOKENS", FinishReason.LENGTH),
        ("SAFETY", FinishReason.REFUSAL),
        ("RECITATION", FinishReason.REFUSAL),
        ("PROHIBITED_CONTENT", FinishReason.REFUSAL),
        ("SPII", FinishReason.REFUSAL),
        ("ESCALATION", FinishReason.REFUSAL),
        ("PUP_LIMITED_DISABLED", FinishReason.REFUSAL),
        ("CONTINUATION", FinishReason.LENGTH),
        ("LANGUAGE", FinishReason.OTHER),
        ("OTHER", FinishReason.OTHER),
        ("A_REASON_ADDED_LATER", FinishReason.OTHER),
    ],
)
async def test_finish_reason_mapping(server: FakeServer, wire: str, expected: FinishReason) -> None:
    done = await done_of(server, chunk({"text": "partial"}, finish=wire))
    assert done.finish_reason is expected
    assert done.message.content == "partial"


async def test_thinking_that_uses_up_the_output_limit_is_an_error(server: FakeServer) -> None:
    usage: JsonObject = {"promptTokenCount": 9, "thoughtsTokenCount": 64}
    thought: JsonObject = {"text": "hmm", "thought": True}
    chunks = [chunk(thought), chunk({"text": ""}, finish="MAX_TOKENS", usage=usage)]
    server.script("POST", PATH, Script(chunks=chunks))
    error = terminal_of(await collect(make(server), request()))
    assert isinstance(error, StreamError)
    assert (error.kind, error.retryable) == (ProviderErrorKind.OUTPUT_LIMIT, False)
    assert error.usage == Usage(9, 64)  # billed all the same


async def test_a_call_before_the_output_limit_is_not_an_error(server: FakeServer) -> None:
    done = await done_of(server, chunk(call_part("get_weather", {}), finish="MAX_TOKENS"))
    assert done.finish_reason is FinishReason.LENGTH
    assert len(done.message.tool_calls) == 1


@pytest.mark.parametrize(
    ("wire", "kind"),
    [
        ("MALFORMED_FUNCTION_CALL", ProviderErrorKind.PROTOCOL),
        ("UNEXPECTED_TOOL_CALL", ProviderErrorKind.PROTOCOL),
        ("TOO_MANY_TOOL_CALLS", ProviderErrorKind.PROTOCOL),
        ("MISSING_THOUGHT_SIGNATURE", ProviderErrorKind.BAD_REQUEST),
    ],
)
async def test_unusable_finish_reasons_become_errors(
    server: FakeServer, wire: str, kind: ProviderErrorKind
) -> None:
    candidate: JsonObject = {"content": {"parts": []}, "finishReason": wire, "finishMessage": "detail here"}
    server.script("POST", PATH, Script(chunks=[gsse({"candidates": [candidate]})]))
    error = terminal_of(await collect(make(server), request()))
    assert isinstance(error, StreamError)
    assert (error.kind, error.retryable) == (kind, False)
    assert error.message == f"Gemini stopped the response ({wire}): detail here"


async def test_blocked_prompt_is_a_clear_error(server: FakeServer) -> None:
    payload: JsonObject = {
        "promptFeedback": {
            "blockReason": "SAFETY",
            "safetyRatings": [{"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "probability": "HIGH"}],
        },
        "usageMetadata": {"promptTokenCount": 9, "totalTokenCount": 9},
    }
    server.script("POST", PATH, Script(chunks=[gsse(payload)]))
    events = await collect(make(server), request())
    error = terminal_of(events)
    assert isinstance(error, StreamError)
    assert (error.kind, error.retryable) == (ProviderErrorKind.REFUSAL, False)
    assert error.message == "Gemini blocked the prompt (SAFETY)"
    assert events == [error]


async def test_safety_stop_mid_answer_keeps_the_text(server: FakeServer) -> None:
    done = await done_of(
        server,
        chunk({"text": "Here is"}),
        gsse(
            {
                "candidates": [
                    {
                        "content": {"parts": []},
                        "finishReason": "SAFETY",
                        "safetyRatings": [{"category": "HARM_CATEGORY_HARASSMENT", "probability": "HIGH"}],
                    }
                ]
            }
        ),
    )
    assert (done.message.content, done.finish_reason) == ("Here is", FinishReason.REFUSAL)


async def test_finish_message_is_logged_without_secrets(
    server: FakeServer, caplog: pytest.LogCaptureFixture
) -> None:
    candidate: JsonObject = {
        "content": {"parts": [{"text": "partial"}]},
        "finishReason": "ESCALATION",
        "finishMessage": f"rule 7 {SENTINEL_KEY}",
    }
    with caplog.at_level(logging.WARNING):
        done = await done_of(server, gsse({"candidates": [candidate]}))
    assert done.finish_reason is FinishReason.REFUSAL
    assert "Gemini stopped the response (ESCALATION): rule 7 [redacted]" in caplog.text
    assert SENTINEL_KEY not in caplog.text


def gemini_error(code: int, status: str, message: str) -> str:
    return json.dumps({"error": {"code": code, "message": message, "status": status}})


# Message confirmed for 400 (https://firebase.google.com/docs/ai-logic/error-codes) and seen
# live with 401.
INVALID_KEY = "API key not valid. Please pass a valid API key."
# UNCONFIRMED in the API reference: wording quoted on Google's developer forum
# (https://discuss.ai.google.dev/t/70784); the JSON envelope is the standard one.
TOO_LONG = "The input token count (35868) exceeds the maximum number of tokens allowed (32768)."
# UNCONFIRMED shape: only the reason API_KEY_INVALID, with a message we do not know.
KEY_REASON_ONLY = json.dumps(
    {"error": {"code": 400, "message": "Bad key", "details": [{"reason": "API_KEY_INVALID"}]}}
)


@pytest.mark.parametrize(
    ("status", "body", "kind", "retryable"),
    [
        (400, gemini_error(400, "INVALID_ARGUMENT", "bad schema"), ProviderErrorKind.BAD_REQUEST, False),
        (400, gemini_error(400, "INVALID_ARGUMENT", INVALID_KEY), ProviderErrorKind.AUTH, False),
        (401, gemini_error(401, "UNAUTHENTICATED", INVALID_KEY), ProviderErrorKind.AUTH, False),
        (400, KEY_REASON_ONLY, ProviderErrorKind.AUTH, False),
        (400, gemini_error(400, "INVALID_ARGUMENT", TOO_LONG), ProviderErrorKind.CONTEXT_LENGTH, False),
        (403, gemini_error(403, "PERMISSION_DENIED", "API key not valid"), ProviderErrorKind.AUTH, False),
        (404, gemini_error(404, "NOT_FOUND", "models/x is not found"), ProviderErrorKind.NOT_FOUND, False),
        (429, gemini_error(429, "RESOURCE_EXHAUSTED", "quota"), ProviderErrorKind.RATE_LIMIT, True),
        (500, gemini_error(500, "INTERNAL", "oops"), ProviderErrorKind.SERVER, True),
        (503, gemini_error(503, "UNAVAILABLE", "overloaded"), ProviderErrorKind.SERVER, True),
        (504, gemini_error(504, "DEADLINE_EXCEEDED", "slow"), ProviderErrorKind.TIMEOUT, True),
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
    assert error.message.startswith(f"HTTP {status}: ")
    assert events == [error]


async def test_rate_limit_is_retryable_and_a_retry_succeeds(server: FakeServer) -> None:
    provider = make(server)
    server.script("POST", PATH, Script(status=429, body=gemini_error(429, "RESOURCE_EXHAUSTED", "quota")))
    first = terminal_of(await collect(provider, request()))
    assert isinstance(first, StreamError)
    assert (first.kind, first.retryable, first.status) == (ProviderErrorKind.RATE_LIMIT, True, 429)
    server.script("POST", PATH, Script(chunks=[chunk({"text": "ok"}, finish="STOP")]))
    second = terminal_of(await collect(provider, request()))
    assert isinstance(second, Done)
    assert len(server.requests) == 2


@pytest.mark.parametrize(
    ("error", "kind", "retryable", "status"),
    [
        (
            {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"},
            ProviderErrorKind.RATE_LIMIT,
            True,
            429,
        ),
        ({"code": 500, "message": "oops", "status": "INTERNAL"}, ProviderErrorKind.SERVER, True, 500),
        ({"message": INVALID_KEY}, ProviderErrorKind.AUTH, False, None),
        ({"message": TOO_LONG}, ProviderErrorKind.CONTEXT_LENGTH, False, None),
        ({"message": "odd"}, ProviderErrorKind.UNKNOWN, False, None),
    ],
)
async def test_error_inside_a_stream(
    server: FakeServer, error: JsonObject, kind: ProviderErrorKind, retryable: bool, status: int | None
) -> None:
    server.script("POST", PATH, Script(chunks=[chunk({"text": "par"}), gsse({"error": error})]))
    events = await collect(make(server), request())
    result = terminal_of(events)
    assert isinstance(result, StreamError)
    assert (result.kind, result.retryable, result.status) == (kind, retryable, status)
    assert events[0] == TextDelta("par")


@pytest.mark.parametrize(
    "chunks",
    [
        [b"data: {broken\r\n\r\n"],
        [b'data: ["a list"]\r\n\r\n'],
        [chunk({"functionCall": {"args": {}}}, finish="STOP")],  # no name
        [chunk({"functionCall": {"name": "f", "args": "x=1"}}, finish="STOP")],  # args not an object
        [chunk({"text": "cut off"})],  # closes before a finishReason
        [b": only a comment\r\n\r\n"],
    ],
)
async def test_malformed_streams(server: FakeServer, chunks: list[bytes | float]) -> None:
    server.script("POST", PATH, Script(chunks=chunks))
    error = terminal_of(await collect(make(server), request()))
    assert isinstance(error, StreamError)
    assert (error.kind, error.retryable) == (ProviderErrorKind.PROTOCOL, False)


async def test_unknown_parts_and_fields_are_ignored(server: FakeServer) -> None:
    done = await done_of(
        server,
        chunk({"executableCode": {"language": "PYTHON", "code": "1+1"}}, {"text": "2"}),
        chunk(
            {"inlineData": {"mimeType": "image/png", "data": "AA=="}, "thoughtSignature": "sigImg"},
            finish="STOP",
        ),
    )
    assert done.message.content == "2"
    assert done.message.reasoning == (ReasoningBlock("", "gemini_signed_part:sigImg"),)


async def test_connection_refused() -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    provider = track(GeminiProvider(ProviderConfig(ProviderKind.GEMINI, f"http://127.0.0.1:{port}/v1beta")))
    error = terminal_of(await collect(provider, request()))
    assert isinstance(error, StreamError)
    assert (error.kind, error.retryable) == (ProviderErrorKind.NETWORK, True)


async def test_timeout(server: FakeServer) -> None:
    server.script("POST", PATH, Script(chunks=[chunk({"text": "x"})], delay_s=2.0))
    error = terminal_of(await collect(make(server, request_timeout_s=0.2), request()))
    assert isinstance(error, StreamError)
    assert (error.kind, error.retryable) == (ProviderErrorKind.TIMEOUT, True)


# --- Cancellation and closing -----------------------------------------------------------


async def test_cancelling_mid_stream_propagates_and_releases_the_connection(server: FakeServer) -> None:
    server.script("POST", PATH, Script(chunks=[chunk({"text": "a"})], hold_open=True))
    provider = make(server)
    first = asyncio.Event()
    seen: list[object] = []

    async def consume() -> None:
        async for event in provider.stream(request()):
            seen.append(event)
            first.set()

    task = asyncio.ensure_future(consume())
    await asyncio.wait_for(first.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert seen == [TextDelta("a")]
    await asyncio.wait_for(server.disconnected.wait(), 5)


async def test_closing_the_iterator_releases_the_connection(server: FakeServer) -> None:
    server.script("POST", PATH, Script(chunks=[chunk({"text": "a"})], hold_open=True))
    stream = make(server).stream(request())
    assert await anext(stream) == TextDelta("a")
    await stream.aclose()  # type: ignore[attr-defined]
    await asyncio.wait_for(server.disconnected.wait(), 5)


async def test_provider_aclose_ends_an_open_stream_with_one_error(server: FakeServer) -> None:
    server.script("POST", PATH, Script(chunks=[chunk({"text": "a"})], hold_open=True))
    provider = make(server)

    async def run() -> list[object]:
        return [e async for e in provider.stream(request())]

    task = asyncio.ensure_future(run())
    await asyncio.wait_for(server.started.wait(), 5)
    await asyncio.sleep(0.1)
    await provider.aclose()
    events = await asyncio.wait_for(task, 5)
    assert events[0] == TextDelta("a")
    assert isinstance(events[-1], StreamError)
    await asyncio.wait_for(server.disconnected.wait(), 5)


# --- Model catalog --------------------------------------------------------------------


async def test_list_models_paginates_and_keeps_chat_models(server: FakeServer) -> None:
    page1 = json.dumps(
        {
            "models": [
                {
                    "name": "models/gemini-a",
                    "displayName": "Gemini A",
                    "inputTokenLimit": 1048576,
                    "supportedGenerationMethods": ["generateContent", "countTokens"],
                },
                {"name": "models/embedding-x", "supportedGenerationMethods": ["embedContent"]},
            ],
            "nextPageToken": "page-2",
        }
    )
    page2 = json.dumps({"models": [{"name": "models/gemini-b"}, {"displayName": "nameless"}]})
    server.script("GET", "/v1/models", Script(bodies=[page1, page2]))
    models = await make(server).list_models()
    assert [(m.id, m.display_name, m.context_length) for m in models] == [
        ("gemini-a", "Gemini A", 1048576),
        ("gemini-b", None, None),
    ]
    first, second = server.requests
    assert first.headers["x-goog-api-key"] == SENTINEL_KEY
    assert first.query == {"pageSize": "1000"}
    assert second.query == {"pageSize": "1000", "pageToken": "page-2"}


async def test_list_models_stops_after_a_page_limit(server: FakeServer) -> None:
    forever = json.dumps({"models": [{"name": "models/a"}], "nextPageToken": "again"})
    server.script("GET", "/v1/models", Script(bodies=[forever]))
    models = await make(server).list_models()
    assert 1 < len(server.requests) <= 20
    assert len(models) == len(server.requests)


@pytest.mark.parametrize(
    ("status", "body", "kind"),
    [
        (403, gemini_error(403, "PERMISSION_DENIED", "no"), ProviderErrorKind.AUTH),
        (200, '{"models": "nope"}', ProviderErrorKind.PROTOCOL),
    ],
)
async def test_list_models_failure_raises_provider_error(
    server: FakeServer, status: int, body: str, kind: ProviderErrorKind
) -> None:
    server.script("GET", "/v1/models", Script(status=status, body=body))
    with pytest.raises(ProviderError) as info:
        await make(server).list_models()
    assert info.value.kind is kind


# --- Secrets ------------------------------------------------------------------------------


def test_repr_hides_userinfo_and_query() -> None:
    config = ProviderConfig(ProviderKind.GEMINI, "https://user:pw@api.example.com:8443/v1beta?key=k#f")
    assert repr(GeminiProvider(config)) == "GeminiProvider(base_url='https://api.example.com:8443/v1beta')"


async def test_secrets_never_leak(server: FakeServer, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    leak = gemini_error(400, "INVALID_ARGUMENT", f"key {SENTINEL_KEY} header {SENTINEL_HEADER}")
    server.script("POST", PATH, Script(status=400, body=leak))
    server.script("GET", "/v1/models", Script(status=400, body=leak))
    provider = make(server)
    config = config_for(server)
    events = await collect(provider, request())
    with pytest.raises(ProviderError) as info:
        await provider.list_models()
    for text in (repr(config), repr(provider), repr(events), repr(info.value), str(info.value), caplog.text):
        assert SENTINEL_KEY not in text
        assert SENTINEL_HEADER not in text
    for recorded in server.requests:  # the key travels only in the header, never in the URL
        assert SENTINEL_KEY not in recorded.path
        assert SENTINEL_KEY not in json.dumps(recorded.query)
        assert "key" not in recorded.query


async def test_secret_in_a_finish_message_is_redacted(server: FakeServer) -> None:
    candidate: JsonObject = {
        "finishReason": "MALFORMED_FUNCTION_CALL",
        "finishMessage": f"echo {SENTINEL_KEY}",
    }
    server.script("POST", PATH, Script(chunks=[gsse({"candidates": [candidate]})]))
    error = terminal_of(await collect(make(server), request()))
    assert isinstance(error, StreamError)
    assert SENTINEL_KEY not in error.message
