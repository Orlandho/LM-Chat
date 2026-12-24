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
      One model, by its id or an alias: https://platform.claude.com/docs/en/api/models/retrieve
    - Error types (``invalid_request_error``, ``authentication_error``, ``rate_limit_error``,
      ``overloaded_error`` ...): https://platform.claude.com/docs/en/api/errors
    - Tool definitions (``input_schema``) and ``tool_choice`` (``none`` is accepted on every
      model): https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools
    - Thinking blocks: pass them back unchanged, empty text included; within a tool-use
      turn they are required; outside tool use, prior turns' thinking may be left out,
      but not a block between two that are kept; ``redacted_thinking`` must be returned
      too: https://platform.claude.com/docs/en/build-with-claude/thinking
    - ``usage``: ``input_tokens`` leaves out the cached part of the prompt, which is in
      ``cache_creation_input_tokens`` and ``cache_read_input_tokens``:
      https://platform.claude.com/docs/en/build-with-claude/prompt-caching
      ``output_tokens`` includes thinking:
      https://platform.claude.com/docs/en/build-with-claude/thinking/pricing
    - Refusals (``stop_details`` with ``category`` and ``explanation``, both nullable;
      partial output must be discarded):
      https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback
    - Prefix check (Claude Opus 5.5/5.6, Sonnet 5.5/5.6, Haiku 5.5, Fable 5.1/5.2,
      Mythos 5.1/5.2; always a 400 on Opus 5.6 and Sonnet 5.6): a change to ``system`` or
      ``tools`` invalidates every earlier thinking block; leaving out all thinking blocks
      is allowed; to turn tools off for one request the docs say to keep ``tools`` and
      send ``tool_choice: none``:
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
    - Three of the four ``cache_control`` breakpoints that a request may have are used: the last
      tool, the ``system`` block, and one at the top level of the body ("automatic caching"),
      which the API puts on the last block of the conversation. The cached prefix follows the
      order ``tools``, ``system``, ``messages``.
      Within a turn nothing before the new messages changes, so each request reads the one
      before from the 5-minute cache and writes only what is new. On a new user turn, the fresh
      scene snapshot changes ``system`` if the stage changed: the tools are still read, and the
      rest is written again. If it did not change, the messages are read too, up to the last
      turn if that one had thinking, which does not go back. When the agent leaves out more of
      a long conversation (``agent/_budget.py``), the messages from that point on are written
      again, once.
      Writing costs 1.25 times the input price and reading a tenth or less, so one later request
      pays for it; a breakpoint itself is free. What the last request of a turn wrote is lost if
      the stage changes or the user waits for more than five minutes. A prefix below the model's
      minimum length is not cached, without an error:
      https://platform.claude.com/docs/en/build-with-claude/prompt-caching
      The breakpoint is the automatic one, and not one on the last block here, because it does the
      same and leaves the messages as they are. The API looks for what was written at most 20
      blocks before a breakpoint, and counts the calls of one answer as one block, and their
      results too. So a round adds four at most (thinking, text, calls and results).
      The API that Claude has on Amazon Bedrock (``bedrock-runtime``) refuses the field at the top
      level with a 400, says the page on prompt caching, and other servers with this wire format may
      too. If a refusal names the field, the request goes again without it, and so do the later ones:
      the conversation is then not cached.
    - ``ChatRequest.closed_tools`` (the agent's final request, after its tool budget) are
      declared exactly as before with ``tool_choice: none``, so the thinking of the turn
      stays valid and is sent, and a cached ``tools`` and ``system`` prefix is still read. The
      cached messages are not, because another ``tool_choice`` invalidates them. For the same
      reason the next turn could not read those of this request, so it does not write them.
    - ``ChatRequest.closing_note`` is a text block after the ``tool_result`` blocks of the
      same user message. The docs require that order (text before them is a 400 error), and
      nothing before the turn's thinking changes, so it stays valid. They also warn that
      text after tool results can bring empty answers. A ``role: "system"`` message is the
      other documented place, but older models refuse it:
      https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls
      https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons
      https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages
    - A request with neither ``tools`` nor ``closed_tools`` whose history contains tool
      calls declares those tools with an empty schema and ``tool_choice: none``: the API
      has rejected tool blocks in a request without tools ("Requests which include
      tool_use or tool_result blocks must define tools",
      https://github.com/anthropics/anthropic-sdk-python/issues/494; the current reference
      neither states nor rules out this check). That ``tools`` array differs from the one
      the earlier thinking blocks were produced with, so they would fail the prefix check;
      in that request every thinking block is left out.
    - Block order: when the model interleaves blocks (thinking after text or a tool
      call), the parsed message records the order in ``Message.blocks`` and the next
      request sends the blocks back in that order. Adjacent text blocks are merged.
    - Text of only whitespace goes back as the model wrote it, because a change of the text
      before a thinking block fails the prefix check. The exception is an answer that is
      nothing but whitespace text: it is left out whole, and the API joins the user messages
      around it (https://platform.claude.com/docs/en/api/messages/create). Seen on the live
      API on 2026-12-22 with claude-haiku-5-5, claude-sonnet-5-6 and claude-opus-5-6: that
      answer is a 400, and so is one with only empty text; whitespace text next to other text
      or a tool call is accepted. Not tested: thinking next to whitespace text. With no tool
      call, such an answer is left out too: it ends its turn, so no thinking comes after it.
    - Tool-call ids must match ``^[a-zA-Z0-9_-]+$`` (same page; claude-haiku-5-5 refused
      another one on 2026-12-22). After a change of provider the history can hold others,
      such as ``functions.get_prim:0``: see ``_call_id``.
    - ``ChatRequest.tool_choice`` maps to ``auto`` / ``none`` / ``any`` / ``tool`` and is
      sent only with a non-empty tool list.
    - Tool calls count only when ``stop_reason`` is ``tool_use``, as the docs ask: after any
      other stop they can be cut off. A response that is not usable ends with a
      ``StreamError`` that says why, not with a ``Done`` that looks like an answer: a
      refusal, ``schema_enforcement_failed``, calls without ``tool_use``, and a token or
      context limit reached before any text (thinking can use up ``max_tokens``). Text cut
      by a limit is still a ``Done``, with ``LENGTH`` or ``CONTEXT_WINDOW``, and so are calls cut
      by ``max_tokens``: the agent runs none of them and answers each with an error result, as
      the docs ask for incomplete input of a non-strict tool. They do not say what to send as the ``input`` of
      that call; it goes back empty. The page on stop reasons suggests another way, a retry
      of the request with a higher ``max_tokens``; the error result was chosen here, so that
      the model can send a shorter call. This is not confirmed with the live API yet. The
      thinking blocks of its message are kept: they all come before the call, and a change
      invalidates only the thinking after it:
      https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons
      https://platform.claude.com/docs/en/agents-and-tools/tool-use/fine-grained-tool-streaming
      https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks
    - ``Usage.output_tokens`` comes only from ``message_delta``. The count in
      ``message_start`` is a first partial one, so without a later one it stays unknown.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import AsyncGenerator, AsyncIterator, Iterable
from contextlib import aclosing
from dataclasses import replace
from http import HTTPStatus
from typing import Any
from urllib.parse import quote

from ..domain.errors import ProviderErrorKind
from ..domain.events import (
    Done,
    FinishReason,
    ReasoningDelta,
    StreamError,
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
from ..domain.values import JsonObject
from ._http import (
    HttpClient,
    HttpFailure,
    StreamParser,
    as_dict,
    as_int,
    as_list,
    failure_from_error_payload,
    output_limit_failure,
    parse_event_json,
    protocol_failure,
    redact,
    stream_events,
    to_provider_error,
)
from ._replay import replay_arguments
from ._sse import SseEvent
from .base import ChatProvider, ChatRequest, ModelInfo, ProviderConfig, redact_url

_LOG = logging.getLogger(__name__)

# Latest API version (https://platform.claude.com/docs/en/api/versioning).
ANTHROPIC_VERSION = "2026-10-21"

# ``max_tokens`` is required by the API; used when ``ChatRequest.max_output_tokens`` is None.
# Thinking tokens count against it. Every model on the Claude API allows at least 64K
# output tokens (https://platform.claude.com/docs/en/models/overview).
DEFAULT_MAX_TOKENS = 32_000

_MAX_MODEL_PAGES = 20
_MODELS_PAGE_SIZE = 1000
_MAX_EXPLANATION = 300

_STOP_REASONS = {
    "end_turn": FinishReason.STOP,
    "stop_sequence": FinishReason.STOP,
    "tool_use": FinishReason.TOOL_CALLS,
    "max_tokens": FinishReason.LENGTH,
    "model_context_window_exceeded": FinishReason.CONTEXT_WINDOW,
}
_USAGE_FIELDS = (
    "input_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
    "output_tokens",
)

# Marks a ReasoningBlock signature that holds a redacted_thinking block's ``data``.
# Thinking signatures are base64, which has no ':', so the two cannot collide.
_REDACTED_PREFIX = "redacted_thinking:"

_VALID_CALL_ID = re.compile(r"[a-zA-Z0-9_-]+")


def _call_id(call_id: str) -> str:
    """``call_id``, or an id made from its digest when the API would refuse it.

    The same id always gives the same digest, so a call and its result still match, and two
    different ids do not become one. An id that the other server used for several calls stays
    shared by them.
    """
    if _VALID_CALL_ID.fullmatch(call_id):
        return call_id
    return f"call_{hashlib.sha256(call_id.encode('utf-8', 'surrogatepass')).hexdigest()[:32]}"


def _tool_result_block(result: ToolResult) -> dict[str, Any]:
    block: dict[str, Any] = {
        "type": "tool_result",
        "tool_use_id": _call_id(result.call_id),
        "content": result.content,
    }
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
    declared = request.tools or request.closed_tools
    stub_tools = not declared and bool(used_tools)
    system, wire = _wire_messages(request.messages, keep_thinking=not stub_tools)
    if request.closing_note:  # the last wire message is then the one with the tool results
        wire[-1]["content"].append({"type": "text", "text": request.closing_note})
    body: dict[str, Any] = {
        "model": request.model,
        "max_tokens": request.max_output_tokens or DEFAULT_MAX_TOKENS,
        "messages": wire,
        "stream": True,
    }
    if not (request.closed_tools or stub_tools):
        body["cache_control"] = {"type": "ephemeral"}
    if system:
        body["system"] = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
    if declared:
        tools: list[dict[str, Any]] = [
            {"name": t.name, "description": t.description, "input_schema": t.parameters()} for t in declared
        ]
        tools[-1]["cache_control"] = {"type": "ephemeral"}
        body["tools"] = tools
        if request.closed_tools:
            body["tool_choice"] = {"type": "none"}
        elif request.tool_choice is not None:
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
    if message.content and not message.content.strip() and not message.tool_calls:
        return []  # only whitespace text, which the API refuses (with thinking: not tested)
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
            blocks.append(
                {
                    "type": "tool_use",
                    "id": _call_id(call.id),
                    "name": call.name,
                    "input": replay_arguments(call),
                }
            )
    return blocks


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
        self._stop = ""  # the raw ``stop_reason``
        self._stop_details: JsonObject = {}
        self._geo: str | None = None
        self._tokens: dict[str, int] = {}  # the last value of each ``usage`` field

    def feed(self, event: SseEvent) -> Iterable[StreamEvent]:
        """Consume one SSE event."""
        payload = parse_event_json(event.data)
        kind = payload.get("type")
        if not isinstance(kind, str):
            kind = event.event
        if kind == "message_start":
            self._usage(as_dict(as_dict(payload.get("message")).get("usage")))
            self._tokens.pop("output_tokens", None)
        elif kind == "content_block_start":
            return self._block_start(payload)
        elif kind == "content_block_delta":
            return self._block_delta(payload)
        elif kind == "message_delta":
            delta = as_dict(payload.get("delta"))
            self._stop = _str(delta.get("stop_reason")) or self._stop
            self._stop_details = as_dict(delta.get("stop_details")) or self._stop_details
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
        """Keep the reported counts. They are cumulative, and any event may leave some out."""
        for name in _USAGE_FIELDS:
            count = as_int(usage.get(name))
            if count is not None:
                self._tokens[name] = count
        self._geo = _str(usage.get("inference_geo")) or self._geo

    def _total_usage(self) -> Usage:
        uncached = self._tokens.get("input_tokens")
        read = self._tokens.get("cache_read_input_tokens", 0)
        written = self._tokens.get("cache_creation_input_tokens", 0)
        total = None if uncached is None else uncached + read + written
        return Usage(total, self._tokens.get("output_tokens"), read, written, self._geo)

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
        try:
            self._check_usable(message)
        except HttpFailure as failure:
            failure.usage = self._total_usage()  # billed all the same
            raise
        if tuple(order) != message.ordered_blocks():
            # Interleaved blocks (thinking after text or a tool call): keep the order.
            message = replace(message, blocks=tuple(order))
        return Done(message, _STOP_REASONS.get(self._stop, FinishReason.OTHER), self._total_usage())

    def _check_usable(self, message: Message) -> None:
        """Raise when the stop reason says that the response is no answer (see the module docstring)."""
        if self._stop == "refusal":
            raise HttpFailure(ProviderErrorKind.REFUSAL, self._refusal_text())
        if self._stop == "schema_enforcement_failed":
            raise protocol_failure("the model's output did not match a tool or output schema; discarded")
        cut_calls = bool(message.tool_calls) and self._stop != "tool_use"
        if self._stop == "max_tokens":
            if message.content or cut_calls:  # the agent runs no call of a LENGTH answer
                return
            raise output_limit_failure(self._total_usage())
        if self._stop == "model_context_window_exceeded":
            if message.content and not cut_calls:
                return
            what = "in a tool call" if cut_calls else "before any answer"
            text = f"the response filled the model's context window {what}"
            raise HttpFailure(ProviderErrorKind.CONTEXT_LENGTH, text)
        if cut_calls:
            raise protocol_failure(f"tool calls with stop_reason {self._stop[:40]!r} were not run")

    def _refusal_text(self) -> str:
        category = _str(self._stop_details.get("category"))
        explanation = redact(_str(self._stop_details.get("explanation")), self._secrets)
        text = "the model declined this request" + (f" ({category[:40]})" if category else "")
        return text + (f": {explanation[:_MAX_EXPLANATION]}" if explanation else "")


def _str(value: object) -> str:
    return value if isinstance(value, str) else ""


def _refuses_cache_control(event: StreamEvent) -> bool:
    """Whether the server answered, before any output, that it does not take that field."""
    return (
        isinstance(event, StreamError)
        and event.kind is ProviderErrorKind.BAD_REQUEST
        and event.status in (HTTPStatus.BAD_REQUEST, HTTPStatus.UNPROCESSABLE_ENTITY)
        and "cache_control" in event.message
    )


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
        self._windows: dict[str, int] = {}
        self._caches_conversation = True

    def __repr__(self) -> str:
        return f"AnthropicProvider(base_url={redact_url(self._config.base_url)!r})"

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        """See ``ChatProvider.stream``."""
        return self._stream(request)

    async def _stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        """Send ``request``, and once more without the top-level ``cache_control`` if that was refused."""
        body = build_body(request)
        if self._caches_conversation and "cache_control" in body:
            refused = False
            async with aclosing(self._send(body)) as events:
                async for event in events:
                    refused = _refuses_cache_control(event)  # always the last event
                    if not refused:
                        yield event
            if not refused:
                return
            _LOG.info("%r refuses the top-level cache_control: the conversation is not cached", self)
            self._caches_conversation = False
        body.pop("cache_control", None)
        async with aclosing(self._send(body)) as events:
            async for event in events:
                yield event

    def _send(self, body: dict[str, Any]) -> AsyncGenerator[StreamEvent, None]:
        return stream_events(self._http, self._config, "messages", body, _AnthropicParser(self._http.secrets))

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

    async def context_window(self, model: str) -> int | None:
        """See ``ChatProvider.context_window``. An answer is kept: it is a fixed limit of the model."""
        if model not in self._windows:
            limit = as_int((await self._http.ask(f"models/{quote(model, safe='')}")).get("max_input_tokens"))
            if limit is not None and limit > 0:
                self._windows[model] = limit
        return self._windows.get(model)

    async def aclose(self) -> None:
        """See ``ChatProvider.aclose``."""
        await self._http.aclose()
