# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Adapter for the Anthropic Messages API.

Owner: work piece (a), providers.

Protocol references:
    - ``anthropic-version`` values (``2026-10-21`` is the latest; on it ``temperature``,
      ``top_p`` and ``top_k`` are removed and any of them is a 400 on every model):
      https://platform.claude.com/docs/en/api/versioning
    - Streaming events (``message_start``, ``content_block_*``, ``message_delta`` with
      cumulative ``usage``, ``message_stop``, ``ping``, ``error``; ``text_delta``,
      ``input_json_delta``, ``thinking_delta``, ``signature_delta``; ``redacted_thinking``
      blocks arrive whole in ``content_block_start``; unknown event types must be ignored):
      https://platform.claude.com/docs/en/build-with-claude/streaming
    - ``stop_reason`` values: https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons
    - ``GET /v1/models`` (``limit`` 1-1000, ``after_id``, ``has_more``, ``last_id``,
      ``display_name``, ``max_input_tokens``): https://platform.claude.com/docs/en/api/models/list
    - Error types (``invalid_request_error``, ``authentication_error``, ``rate_limit_error``,
      ``overloaded_error`` ...): https://platform.claude.com/docs/en/api/errors
    - Tool definitions (``input_schema``) and ``tool_choice`` (``none`` is accepted on every
      model): https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools
    - Thinking blocks: pass them back unchanged, empty text included; within a tool-use
      turn they are required; outside tool use, prior turns' thinking may be left out,
      but not a block between two that are kept; ``redacted_thinking`` must be returned
      too: https://platform.claude.com/docs/en/build-with-claude/thinking
    - Prefix check (Claude Opus 5.5, Sonnet 5.5, Haiku 5.5, Fable 5.1/5.2, Mythos 5.1/5.2):
      a change to ``system`` or ``tools`` invalidates every earlier thinking block; leaving
      out all thinking blocks is allowed; to turn tools off for one request the docs say
      to keep ``tools`` and send ``tool_choice: none``:
      https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks
      https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/change-tools-or-instructions

Deliberate choices:
    - ``ChatRequest.temperature`` is not sent: API version 2026-10-21 rejects it.
    - Thinking goes back only for the assistant messages after the last USER message.
      The agent rebuilds ``system`` (with a fresh scene snapshot) on every user turn, and
      on models with the prefix check that change invalidates every earlier thinking
      block (a 400 error on some). The tool-use chain in progress was produced under the
      current ``system`` and ``tools``, so its thinking stays valid; earlier turns are
      left out, consistently, so the kept run of blocks is never broken.
    - No ``thinking`` parameter is sent. Models whose default is adaptive thinking (all
      Claude 5 models) still think and return thinking blocks; with the default display
      their text is empty and the ``signature`` carries the content. They are kept and
      sent back unchanged. A ``redacted_thinking`` block is kept as a ``ReasoningBlock``
      with empty text whose ``signature`` is ``"redacted_thinking:" + data``, an encoding
      private to this adapter, and is sent back as the original block. Server-tool blocks
      are not representable in the domain model and are dropped.
    - A request with an empty tool list whose history contains tool calls declares those
      tools with an empty schema and ``tool_choice: none``: the agent makes such a request
      for its final answer, and the API has rejected tool blocks in a request without
      tools ("Requests which include tool_use or tool_result blocks must define tools",
      https://github.com/anthropics/anthropic-sdk-python/issues/494; the current reference
      neither states nor rules out this check). That ``tools`` array differs from the one
      the earlier thinking blocks were produced with, so they would fail the prefix check;
      in that request every thinking block is left out.
    - Block order: when the model interleaves blocks (thinking after text or a tool
      call), the parsed message records the order in ``Message.blocks`` and the next
      request sends the blocks back in that order. Adjacent text blocks are merged.
    - ``ChatRequest.tool_choice`` maps to ``auto`` / ``none`` / ``any`` / ``tool`` and is
      sent only with a non-empty tool list.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterable
from dataclasses import replace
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
from ..domain.messages import (
    BlockKind,
    ContentBlock,
    Message,
    ReasoningBlock,
    Role,
    ToolCall,
    ToolResult,
)
from ..domain.tools import ToolChoice, ToolChoiceMode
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
    safe_url,
    stream_events,
    to_provider_error,
)
from ._sse import SseEvent
from .base import ChatProvider, ChatRequest, ModelInfo, ProviderConfig

# Latest API version (https://platform.claude.com/docs/en/api/versioning).
ANTHROPIC_VERSION = "2026-10-21"

# ``max_tokens`` is required by the API; used when ``ChatRequest.max_output_tokens`` is None.
# Thinking tokens count against it. Every model on the Claude API allows at least 64K
# output tokens (https://platform.claude.com/docs/en/models/overview).
DEFAULT_MAX_TOKENS = 32_000

_MAX_MODEL_PAGES = 20
_MODELS_PAGE_SIZE = 1000

_STOP_REASONS = {
    "end_turn": FinishReason.STOP,
    "stop_sequence": FinishReason.STOP,
    "tool_use": FinishReason.TOOL_CALLS,
    "max_tokens": FinishReason.LENGTH,
    "model_context_window_exceeded": FinishReason.LENGTH,
    "refusal": FinishReason.REFUSAL,
}

# Marks a ReasoningBlock signature that holds a redacted_thinking block's ``data``.
# Thinking signatures are base64, which has no ':', so the two cannot collide.
_REDACTED_PREFIX = "redacted_thinking:"


def _tool_result_block(result: ToolResult) -> dict[str, Any]:
    block: dict[str, Any] = {"type": "tool_result", "tool_use_id": result.call_id, "content": result.content}
    if result.is_error:
        block["is_error"] = True
    return block


def _wire_messages(messages: tuple[Message, ...], *, keep_thinking: bool) -> tuple[str, list[dict[str, Any]]]:
    """Map messages to ``(system, wire messages)``.

    Consecutive TOOL messages become one user turn of ``tool_result`` blocks. Thinking
    is sent only for assistant messages after the last USER message (the tool-use chain
    in progress, where the docs require it); earlier turns go without it.
    """
    system = ""
    wire: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    last_user = max((i for i, m in enumerate(messages) if m.role == Role.USER), default=-1)
    for position, message in enumerate(messages):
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
        elif blocks := _assistant_blocks(message, keep_thinking=keep_thinking and position > last_user):
            wire.append({"role": "assistant", "content": blocks})
    if results:
        wire.append({"role": "user", "content": results})
    return system, wire


def build_body(request: ChatRequest) -> dict[str, Any]:
    """Build the JSON body of a streaming ``/messages`` request."""
    used_tools = dict.fromkeys(c.name for m in request.messages for c in m.tool_calls)
    stub_tools = not request.tools and bool(used_tools)
    system, wire = _wire_messages(request.messages, keep_thinking=not stub_tools)
    body: dict[str, Any] = {
        "model": request.model,
        "max_tokens": request.max_output_tokens or DEFAULT_MAX_TOKENS,
        "messages": wire,
        "stream": True,
    }
    if system:
        body["system"] = system
    if request.tools:
        body["tools"] = [
            {"name": t.name, "description": t.description, "input_schema": t.parameters()}
            for t in request.tools
        ]
        if request.tool_choice is not None:
            body["tool_choice"] = _tool_choice(request.tool_choice)
    elif stub_tools:
        body["tools"] = [
            {"name": name, "description": name, "input_schema": {"type": "object"}} for name in used_tools
        ]
        body["tool_choice"] = {"type": "none"}
    return body


def _thinking_block(reasoning: ReasoningBlock) -> dict[str, Any] | None:
    signature = reasoning.signature
    if not signature:
        return None  # unsigned reasoning would be rejected by the API
    if signature.startswith(_REDACTED_PREFIX):
        return {"type": "redacted_thinking", "data": signature[len(_REDACTED_PREFIX) :]}
    return {"type": "thinking", "thinking": reasoning.text, "signature": signature}


def _tool_choice(choice: ToolChoice) -> dict[str, Any]:
    """Map a ``ToolChoice`` to the API's ``tool_choice`` object.

    ``any`` and ``tool`` are refused by some models and with manual extended thinking
    (https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools); the
    API's error then reaches the caller as a ``StreamError``.
    """
    if choice.mode == ToolChoiceMode.TOOL:
        return {"type": "tool", "name": choice.tool_name}
    if choice.mode == ToolChoiceMode.REQUIRED:
        return {"type": "any"}
    return {"type": choice.mode.value}  # "auto" or "none"


def _assistant_blocks(message: Message, *, keep_thinking: bool) -> list[dict[str, Any]]:
    """Wire blocks of an assistant message, in ``Message.ordered_blocks`` order.

    Interleaved thinking must go back in the order the model produced it, so the
    adapter follows ``Message.blocks`` when the parser recorded one.
    """
    blocks: list[dict[str, Any]] = []
    for item in message.ordered_blocks():
        if item.kind == BlockKind.REASONING:
            wire = _thinking_block(message.reasoning[item.index]) if keep_thinking else None
            if wire is not None:
                blocks.append(wire)
        elif item.kind == BlockKind.TEXT:
            if item.text:  # the API rejects empty text blocks
                blocks.append({"type": "text", "text": item.text})
        else:
            call = message.tool_calls[item.index]
            blocks.append({"type": "tool_use", "id": call.id, "name": call.name, "input": _tool_input(call)})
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
            text = _str(content.get("thinking"))
            block.signature = _str(content.get("signature"))
            self._blocks[index] = block
            if text or block.signature:
                block.parts.append(text)
                return [ReasoningDelta(text, index=block.ordinal, signature=block.signature or None)]
            return []
        elif kind == "redacted_thinking":
            block = _Block("thinking", self._take("thinking"))
            data = _str(content.get("data"))
            self._blocks[index] = block
            if not data:
                raise protocol_failure("redacted_thinking block has no data")
            block.signature = _REDACTED_PREFIX + data
            return [ReasoningDelta("", index=block.ordinal, signature=block.signature)]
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
        order: list[ContentBlock] = []
        for _, block in sorted(self._blocks.items()):
            joined = "".join(block.parts)
            if block.kind == "text":
                text.append(joined)
                if not joined:
                    continue
                if order and order[-1].kind == BlockKind.TEXT:  # adjacent text blocks merge
                    order[-1] = ContentBlock(BlockKind.TEXT, text=order[-1].text + joined)
                else:
                    order.append(ContentBlock(BlockKind.TEXT, text=joined))
            elif block.kind == "tool":
                order.append(ContentBlock(BlockKind.TOOL_CALL, len(calls)))
                calls.append(ToolCall(block.id, block.name, joined or block.initial_input or "{}"))
            elif block.kind == "thinking":
                order.append(ContentBlock(BlockKind.REASONING, len(reasoning)))
                reasoning.append(ReasoningBlock(joined, block.signature or None))
        message = Message.assistant("".join(text), tool_calls=tuple(calls), reasoning=tuple(reasoning))
        if tuple(order) != message.ordered_blocks():
            # Interleaved blocks (thinking after text or a tool call): keep the order.
            message = replace(message, blocks=tuple(order))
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
        return f"AnthropicProvider(base_url={safe_url(self._config.base_url)!r})"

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
