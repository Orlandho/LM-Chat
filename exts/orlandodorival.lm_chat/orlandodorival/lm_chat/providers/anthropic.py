# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Adapter for the Anthropic Messages API.

Owner: work piece (a), providers.

Protocol references:
    - Streaming events (``message_start``, ``content_block_*``, ``message_delta``,
      ``message_stop``, ``ping``, ``error``; ``text_delta``, ``input_json_delta``,
      ``thinking_delta``, ``signature_delta``; ``stop_reason`` values):
      https://platform.claude.com/docs/en/build-with-claude/streaming
    - ``anthropic-version`` value and ``GET /v1/models`` shape (``data``, ``display_name``,
      ``max_input_tokens``, ``has_more``, ``last_id``, ``after_id``):
      https://platform.claude.com/docs/en/api/models/list
    - Error types (``invalid_request_error``, ``authentication_error``, ``rate_limit_error``,
      ``overloaded_error`` ...): https://platform.claude.com/docs/en/api/errors
    - Tool definitions (``input_schema``) and ``tool_choice``:
      https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools

Deliberate choices:
    - Extended thinking is never requested, but thinking blocks the model returns are
      kept with their signature and sent back unchanged. ``redacted_thinking`` blocks
      and server-tool blocks are not representable in the domain model and are dropped.
    - A request with an empty tool list whose history contains tool calls declares those
      tools with an empty schema and ``tool_choice: none``. The agent makes such a request
      for its final answer; this keeps the history valid for the API.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterable
from typing import Any

from ..domain.events import (
    Done,
    FinishReason,
    ReasoningDelta,
    StreamEvent,
    TextDelta,
    ToolCallDelta,
    Usage,
)
from ..domain.messages import Message, ReasoningBlock, Role, ToolCall, ToolResult
from ..domain.values import JsonObject, parse_json_object
from ._http import (
    HttpClient,
    HttpFailure,
    StreamParser,
    as_dict,
    as_int,
    as_list,
    failure_from_error_payload,
    parse_event_json,
    protocol_failure,
    stream_events,
    to_provider_error,
)
from ._sse import SseEvent
from .base import ChatProvider, ChatRequest, ModelInfo, ProviderConfig

# Value used in the API reference examples (https://platform.claude.com/docs/en/api/models/list).
ANTHROPIC_VERSION = "2026-10-21"

# ``max_tokens`` is required by the API; used when ``ChatRequest.max_output_tokens`` is None.
DEFAULT_MAX_TOKENS = 8192

_MAX_MODEL_PAGES = 20
_MODELS_PAGE_SIZE = 1000

_STOP_REASONS = {
    "end_turn": FinishReason.STOP,
    "stop_sequence": FinishReason.STOP,
    "tool_use": FinishReason.TOOL_CALLS,
    "max_tokens": FinishReason.LENGTH,
    "refusal": FinishReason.REFUSAL,
}


def _tool_result_block(result: ToolResult) -> dict[str, Any]:
    block: dict[str, Any] = {"type": "tool_result", "tool_use_id": result.call_id, "content": result.content}
    if result.is_error:
        block["is_error"] = True
    return block


def _wire_messages(messages: tuple[Message, ...]) -> tuple[str, list[dict[str, Any]], dict[str, None]]:
    """Map messages to ``(system, wire messages, tool names used in the history)``.

    Consecutive TOOL messages become one user turn of ``tool_result`` blocks.
    """
    system = ""
    wire: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    used_tools: dict[str, None] = {}
    for message in messages:
        if message.tool_result is not None:
            results.append(_tool_result_block(message.tool_result))
            continue
        if results:
            wire.append({"role": "user", "content": results})
            results = []
        if message.role == Role.SYSTEM:
            system = message.content
        elif message.role == Role.USER:
            wire.append({"role": "user", "content": message.content})
        else:
            used_tools.update(dict.fromkeys(c.name for c in message.tool_calls))
            if blocks := _assistant_blocks(message):
                wire.append({"role": "assistant", "content": blocks})
    if results:
        wire.append({"role": "user", "content": results})
    return system, wire, used_tools


def build_body(request: ChatRequest) -> dict[str, Any]:
    """Build the JSON body of a streaming ``/messages`` request."""
    system, wire, used_tools = _wire_messages(request.messages)
    body: dict[str, Any] = {
        "model": request.model,
        "max_tokens": request.max_output_tokens or DEFAULT_MAX_TOKENS,
        "messages": list(wire),
        "stream": True,
    }
    if system:
        body["system"] = system
    if request.tools:
        body["tools"] = [
            {"name": t.name, "description": t.description, "input_schema": t.parameters()}
            for t in request.tools
        ]
    elif used_tools:
        body["tools"] = [
            {"name": name, "description": name, "input_schema": {"type": "object"}} for name in used_tools
        ]
        body["tool_choice"] = {"type": "none"}
    if request.temperature is not None:
        body["temperature"] = request.temperature
    return body


def _assistant_blocks(message: Message) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = [
        {"type": "thinking", "thinking": r.text, "signature": r.signature}
        for r in message.reasoning
        if r.signature  # unsigned reasoning would be rejected by the API
    ]
    if message.content:
        blocks.append({"type": "text", "text": message.content})
    blocks.extend(
        {"type": "tool_use", "id": c.id, "name": c.name, "input": _tool_input(c)} for c in message.tool_calls
    )
    return blocks


def _tool_input(call: ToolCall) -> JsonObject:
    try:
        return parse_json_object(call.arguments_json or "{}")
    except ValueError:
        return {}


class _Block:
    """Mutable state of one content block while it streams."""

    __slots__ = ("id", "initial_input", "kind", "name", "ordinal", "parts", "signature")

    def __init__(self, kind: str, ordinal: int = 0) -> None:
        self.kind = kind  # "text" | "tool" | "thinking" | "ignored"
        self.ordinal = ordinal  # position among blocks of the same kind
        self.id = ""
        self.name = ""
        self.parts: list[str] = []
        self.initial_input = ""
        self.signature = ""


class _AnthropicParser(StreamParser):
    """Accumulates Messages stream events into one assistant message."""

    def __init__(self, secrets: tuple[str, ...]) -> None:
        self._secrets = secrets
        self._blocks: dict[int, _Block] = {}
        self._counts = {"tool": 0, "thinking": 0}
        self._stop: FinishReason | None = None
        self._input_tokens: int | None = None
        self._output_tokens: int | None = None

    def feed(self, event: SseEvent) -> Iterable[StreamEvent]:
        """Consume one SSE event."""
        payload = parse_event_json(event.data)
        kind = payload.get("type")
        if not isinstance(kind, str):
            kind = event.event
        if kind == "message_start":
            self._usage(as_dict(as_dict(payload.get("message")).get("usage")))
        elif kind == "content_block_start":
            return self._block_start(payload)
        elif kind == "content_block_delta":
            return self._block_delta(payload)
        elif kind == "message_delta":
            reason = as_dict(payload.get("delta")).get("stop_reason")
            if isinstance(reason, str):
                self._stop = _STOP_REASONS.get(reason, FinishReason.OTHER)
            self._usage(as_dict(payload.get("usage")))
        elif kind == "message_stop":
            return [self._done()]
        elif kind == "error":
            raise failure_from_error_payload(payload.get("error"), self._secrets)
        # "ping", "content_block_stop" and event types added later need no action.
        return []

    def end_of_stream(self) -> Iterable[StreamEvent]:
        """A stream that closes before ``message_stop`` is incomplete."""
        raise protocol_failure("stream ended before message_stop")

    def _usage(self, usage: JsonObject) -> None:
        tokens_in = as_int(usage.get("input_tokens"))
        tokens_out = as_int(usage.get("output_tokens"))
        if tokens_in is not None:
            self._input_tokens = tokens_in
        if tokens_out is not None:
            self._output_tokens = tokens_out

    def _block_start(self, payload: JsonObject) -> list[StreamEvent]:
        index = as_int(payload.get("index"))
        if index is None:
            raise protocol_failure("content_block_start has no index")
        content = as_dict(payload.get("content_block"))
        kind = content.get("type")
        if kind == "text":
            block = _Block("text")
            text = content.get("text")
            if isinstance(text, str) and text:
                block.parts.append(text)
                self._blocks[index] = block
                return [TextDelta(text)]
        elif kind == "tool_use":
            block = _Block("tool", self._take("tool"))
            block.id = _str(content.get("id"))
            block.name = _str(content.get("name"))
            initial = content.get("input")
            if isinstance(initial, dict) and initial:
                block.initial_input = json.dumps(initial)
            self._blocks[index] = block
            return [ToolCallDelta(block.ordinal, id=block.id or None, name=block.name or None)]
        elif kind == "thinking":
            block = _Block("thinking", self._take("thinking"))
        else:
            block = _Block("ignored")
        self._blocks[index] = block
        return []

    def _take(self, kind: str) -> int:
        ordinal = self._counts[kind]
        self._counts[kind] = ordinal + 1
        return ordinal

    def _block_delta(self, payload: JsonObject) -> list[StreamEvent]:
        index = as_int(payload.get("index"))
        block = self._blocks.get(index) if index is not None else None
        if block is None:
            raise protocol_failure("content_block_delta for an unknown block")
        delta = as_dict(payload.get("delta"))
        kind = delta.get("type")
        if kind == "text_delta" and block.kind == "text":
            text = _str(delta.get("text"))
            block.parts.append(text)
            return [TextDelta(text)] if text else []
        if kind == "input_json_delta" and block.kind == "tool":
            fragment = _str(delta.get("partial_json"))
            block.parts.append(fragment)
            return [ToolCallDelta(block.ordinal, arguments_fragment=fragment)] if fragment else []
        if kind == "thinking_delta" and block.kind == "thinking":
            text = _str(delta.get("thinking"))
            block.parts.append(text)
            return [ReasoningDelta(text, index=block.ordinal)] if text else []
        if kind == "signature_delta" and block.kind == "thinking":
            block.signature = _str(delta.get("signature"))
            return [ReasoningDelta("", index=block.ordinal, signature=block.signature)]
        return []  # citations and other delta kinds are not part of the domain model

    def _done(self) -> Done:
        text: list[str] = []
        calls: list[ToolCall] = []
        reasoning: list[ReasoningBlock] = []
        for _, block in sorted(self._blocks.items()):
            joined = "".join(block.parts)
            if block.kind == "text":
                text.append(joined)
            elif block.kind == "tool":
                calls.append(ToolCall(block.id, block.name, joined or block.initial_input or "{}"))
            elif block.kind == "thinking":
                reasoning.append(ReasoningBlock(joined, block.signature or None))
        message = Message.assistant("".join(text), tool_calls=tuple(calls), reasoning=tuple(reasoning))
        finish = self._stop or (FinishReason.TOOL_CALLS if calls else FinishReason.STOP)
        usage = Usage(self._input_tokens, self._output_tokens)
        return Done(message, finish, usage)


def _str(value: object) -> str:
    return value if isinstance(value, str) else ""


class AnthropicProvider(ChatProvider):
    """``POST {base_url}/messages`` with ``stream: true``; ``GET {base_url}/models``.

    Maps the first SYSTEM message to the top-level ``system`` field, TOOL messages to
    ``tool_result`` blocks in a user turn, and keeps reasoning signatures unchanged.
    """

    def __init__(self, config: ProviderConfig) -> None:
        self._config = config
        headers = {"anthropic-version": ANTHROPIC_VERSION}
        if config.api_key:
            headers["x-api-key"] = config.api_key
        self._http = HttpClient(config, headers)

    def __repr__(self) -> str:
        return f"AnthropicProvider(base_url={self._config.base_url!r})"

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        """See ``ChatProvider.stream``."""
        body: dict[str, Any] = build_body(request)
        parser = _AnthropicParser(self._http.secrets)
        return stream_events(self._http, self._config, "messages", body, parser)

    async def list_models(self) -> tuple[ModelInfo, ...]:
        """See ``ChatProvider.list_models``."""
        models: list[ModelInfo] = []
        after: str | None = None
        try:
            for _ in range(_MAX_MODEL_PAGES):
                params = {"limit": str(_MODELS_PAGE_SIZE)}
                if after is not None:
                    params["after_id"] = after
                payload = await self._http.get_json("models", params)
                entries = payload.get("data")
                if not isinstance(entries, list):
                    raise protocol_failure("model list has no 'data' array")
                for raw in as_list(entries):
                    entry = as_dict(raw)
                    model_id = entry.get("id")
                    if isinstance(model_id, str) and model_id:
                        name = entry.get("display_name")
                        limit = as_int(entry.get("max_input_tokens"))
                        models.append(
                            ModelInfo(
                                model_id, name if isinstance(name, str) and name else None, limit or None
                            )
                        )
                last = payload.get("last_id")
                if payload.get("has_more") is True and isinstance(last, str) and last:
                    after = last
                else:
                    break
        except HttpFailure as failure:
            raise to_provider_error(failure) from None
        return tuple(models)

    async def aclose(self) -> None:
        """See ``ChatProvider.aclose``."""
        await self._http.aclose()
