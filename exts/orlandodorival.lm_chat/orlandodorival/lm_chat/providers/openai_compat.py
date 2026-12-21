# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Adapter for OpenAI-compatible Chat Completions endpoints.

Covers LM Studio and Ollama (``/v1``), OpenAI, and Gemini through its OpenAI
compatibility endpoint. Owner: work piece (a), providers.

Protocol references:
    - Request fields (``max_completion_tokens``; ``max_tokens`` deprecated and not
      compatible with o-series models; ``stream_options.include_usage``):
      https://developers.openai.com/api/reference/resources/chat
    - Chunk objects (``delta.tool_calls[].index/id/type/function``, ``finish_reason``
      values, empty ``choices`` in the usage chunk):
      https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events
    - Gemini (base URL ``https://generativelanguage.googleapis.com/v1beta/openai/``, bearer
      key, bare model names such as ``gemini-...`` in requests, ``stream_options`` example):
      https://aistudio.google.com/docs/openai
    - LM Studio (supported fields include ``max_tokens``; ``stream_options`` and
      ``max_completion_tokens`` are not listed):
      https://lmstudio.ai/docs/developer/openai-compat/chat-completions
    - Ollama (``max_tokens`` and ``stream_options.include_usage`` listed,
      ``max_completion_tokens`` not): https://docs.ollama.com/api/openai-compatibility

Deliberate choices:
    - Fields that only some servers document are sent per host (``_Dialect``): to
      ``api.openai.com`` the output cap goes as ``max_completion_tokens`` and
      ``stream_options.include_usage`` is set; Gemini gets ``stream_options`` too; every
      other server (LM Studio, Ollama, unknown) gets ``max_tokens`` and no
      ``stream_options``, so usage is read only when the server sends it unasked.
    - Gemini's ``/models`` returns ids of the form ``models/<name>``; ``list_models``
      strips that prefix so the id is the bare name its chat endpoint documents.
    - Reasoning from earlier turns is not sent back: this wire format has no standard
      field for it, and some servers reject unknown message fields.
    - Gemini 3 thought signatures: a tool call may carry
      ``extra_content.google.thought_signature`` (in parallel calls, only the first).
      It is kept in ``ToolCall.signature`` and sent back the same way, to the Gemini
      host only. Gemini 3 rejects a function call of the current turn without its
      signature (400). Sources: Gemini 3 supports thought signatures in chat
      completions (https://ai.google.dev/gemini-api/docs/openai); required for Gemini 3
      function calling, first call only
      (https://docs.cloud.google.com/vertex-ai/generative-ai/docs/thought-signatures); the
      ``extra_content.google.thought_signature`` field
      (https://docs.cloud.google.com/vertex-ai/generative-ai/docs/migrate/openai/overview).
    - Only the first choice (``choices[0]``) is read.
    - ``ChatRequest.tool_choice`` is sent only with a non-empty tool list, as "auto",
      "none", "required" or ``{"type": "function", "function": {"name": ...}}``
      (https://developers.openai.com/api/reference/resources/chat). Local servers may
      ignore it.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from ..domain.events import (
    Done,
    FinishReason,
    ReasoningDelta,
    StreamEvent,
    TextDelta,
    ToolCallDelta,
    Usage,
)
from ..domain.messages import Message, ReasoningBlock, Role, ToolCall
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
    parse_event_json,
    protocol_failure,
    safe_url,
    stream_events,
    to_provider_error,
)
from ._sse import SseEvent
from .base import ChatProvider, ChatRequest, ModelInfo, ProviderConfig

_FINISH_REASONS = {
    "stop": FinishReason.STOP,
    "tool_calls": FinishReason.TOOL_CALLS,
    "function_call": FinishReason.TOOL_CALLS,  # legacy name of tool_calls
    "length": FinishReason.LENGTH,
    "content_filter": FinishReason.REFUSAL,
}

# Optional catalog fields some servers add; none is part of the OpenAI schema.
_CONTEXT_KEYS = ("context_length", "max_context_length", "context_window", "max_model_len")

_OPENAI_HOST = "api.openai.com"
_GEMINI_HOST = "generativelanguage.googleapis.com"
_GEMINI_MODEL_PREFIX = "models/"


@dataclass(frozen=True, slots=True)
class _Dialect:
    """Request fields that depend on the server (see the module docstring)."""

    max_tokens_field: str = "max_tokens"
    include_usage: bool = False
    strip_model_prefix: str = ""
    send_thought_signatures: bool = False


def dialect_for(base_url: str) -> _Dialect:
    """Pick the dialect from the host of ``base_url``."""
    host = (urlsplit(base_url).hostname or "").lower()
    if host == _OPENAI_HOST:
        return _Dialect(max_tokens_field="max_completion_tokens", include_usage=True)
    if host == _GEMINI_HOST:
        return _Dialect(
            include_usage=True, strip_model_prefix=_GEMINI_MODEL_PREFIX, send_thought_signatures=True
        )
    return _Dialect()


def build_body(request: ChatRequest, dialect: _Dialect | None = None) -> dict[str, Any]:
    """Build the JSON body of a streaming ``/chat/completions`` request."""
    dialect = dialect or _Dialect()
    body: dict[str, Any] = {
        "model": request.model,
        "messages": [_wire_message(m, dialect.send_thought_signatures) for m in request.messages],
        "stream": True,
    }
    if dialect.include_usage:
        body["stream_options"] = {"include_usage": True}
    if request.tools:
        body["tools"] = [
            {
                "type": "function",
                "function": {"name": t.name, "description": t.description, "parameters": t.parameters()},
            }
            for t in request.tools
        ]
        if request.tool_choice is not None:
            body["tool_choice"] = _tool_choice(request.tool_choice)
    if request.temperature is not None:
        body["temperature"] = request.temperature
    if request.max_output_tokens is not None:
        body[dialect.max_tokens_field] = request.max_output_tokens
    return body


def _tool_choice(choice: ToolChoice) -> str | dict[str, Any]:
    """Map a ``ToolChoice`` to ``tool_choice``: "auto", "none", "required" or a named function."""
    if choice.mode == ToolChoiceMode.TOOL:
        return {"type": "function", "function": {"name": choice.tool_name}}
    return choice.mode.value


def _wire_message(message: Message, send_signatures: bool = False) -> dict[str, Any]:
    if message.role == Role.TOOL and message.tool_result is not None:
        return {
            "role": "tool",
            "tool_call_id": message.tool_result.call_id,
            "content": message.tool_result.content,
        }
    wire: dict[str, Any] = {"role": message.role.value, "content": message.content}
    if message.tool_calls:
        wire["content"] = message.content or None
        wire["tool_calls"] = [_wire_call(call, send_signatures) for call in message.tool_calls]
    return wire


def _wire_call(call: ToolCall, send_signature: bool) -> dict[str, Any]:
    wire: dict[str, Any] = {
        "id": call.id,
        "type": "function",
        "function": {"name": call.name, "arguments": call.arguments_json},
    }
    if send_signature and call.signature is not None:
        wire["extra_content"] = {"google": {"thought_signature": call.signature}}
    return wire


class _CallAcc:
    """Mutable state of one tool call while it streams."""

    __slots__ = ("args", "id", "name", "signature")

    def __init__(self) -> None:
        self.id = ""
        self.name = ""
        self.args: list[str] = []
        self.signature: str | None = None


class _OpenAIParser(StreamParser):
    """Accumulates ``chat.completion.chunk`` events into one assistant message."""

    def __init__(self, secrets: tuple[str, ...]) -> None:
        self._secrets = secrets
        self._id_prefix = f"call_{uuid4().hex[:12]}_"  # for calls without an id; unique per response
        self._text: list[str] = []
        self._reasoning: list[str] = []
        self._calls: dict[int, _CallAcc] = {}
        self._finish: FinishReason | None = None
        self._usage: Usage | None = None

    def feed(self, event: SseEvent) -> Iterable[StreamEvent]:
        """Consume one SSE event."""
        data = event.data.strip()
        if data == "[DONE]":
            return [self._done()]
        chunk = parse_event_json(data)
        error = chunk.get("error")
        if error is not None:  # an explicit "error": null is not an error
            raise failure_from_error_payload(error, self._secrets)
        self._read_usage(chunk)
        choices = as_list(chunk.get("choices"))
        if not choices:
            return []
        choice = as_dict(choices[0])
        out: list[StreamEvent] = []
        delta = as_dict(choice.get("delta"))
        content = delta.get("content")
        if isinstance(content, str) and content:
            self._text.append(content)
            out.append(TextDelta(content))
        for key in ("reasoning_content", "reasoning"):
            reasoning = delta.get(key)
            if isinstance(reasoning, str) and reasoning:
                self._reasoning.append(reasoning)
                out.append(ReasoningDelta(reasoning, index=0))
                break
        for raw in as_list(delta.get("tool_calls")):
            out.append(self._tool_call(as_dict(raw)))
        reason = choice.get("finish_reason")
        if isinstance(reason, str):
            self._finish = _FINISH_REASONS.get(reason, FinishReason.OTHER)
        return out

    def end_of_stream(self) -> Iterable[StreamEvent]:
        """Accept a close without ``[DONE]`` only when the server already sent a finish reason."""
        if self._finish is None:
            raise protocol_failure("stream ended before the response was complete")
        return [self._done()]

    def _read_usage(self, chunk: JsonObject) -> None:
        usage = chunk.get("usage")
        if isinstance(usage, dict):
            u = as_dict(usage)
            self._usage = Usage(as_int(u.get("prompt_tokens")), as_int(u.get("completion_tokens")))

    def _tool_call(self, raw: JsonObject) -> ToolCallDelta:
        raw_id = raw.get("id")
        call_id = raw_id if isinstance(raw_id, str) else ""
        slot = self._slot(as_int(raw.get("index")), call_id)
        acc = self._calls.setdefault(slot, _CallAcc())
        function = as_dict(raw.get("function"))
        name = function.get("name")
        arguments = function.get("arguments")
        if isinstance(arguments, dict | list):  # a few servers send parsed JSON
            arguments = json.dumps(arguments)
        fragment = arguments if isinstance(arguments, str) else ""
        new_id = call_id if call_id and not acc.id else None
        new_name = name if isinstance(name, str) and name and not acc.name else None
        if new_id:
            acc.id = new_id
        if new_name:
            acc.name = new_name
        if fragment:
            acc.args.append(fragment)
        google = as_dict(as_dict(raw.get("extra_content")).get("google"))
        signature = google.get("thought_signature")
        if isinstance(signature, str) and signature:
            acc.signature = signature
        return ToolCallDelta(slot, id=new_id, name=new_name, arguments_fragment=fragment)

    def _slot(self, index: int | None, call_id: str) -> int:
        """Pick the call a fragment belongs to.

        Servers number calls with ``index``; some omit it, or reuse one index for
        several calls. A different non-empty id always starts a new call.
        """
        last = max(self._calls) if self._calls else None
        if index is None:
            if last is None:
                return 0
            known = self._calls[last].id
            return last + 1 if call_id and known and call_id != known else last
        existing = self._calls.get(index)
        if existing is not None and call_id and existing.id and existing.id != call_id:
            return (last if last is not None else index) + 1
        return index

    def _done(self) -> Done:
        calls = tuple(self._complete(slot, acc) for slot, acc in sorted(self._calls.items()))
        reasoning_text = "".join(self._reasoning)
        reasoning = (ReasoningBlock(reasoning_text),) if reasoning_text else ()
        message = Message.assistant("".join(self._text), tool_calls=calls, reasoning=reasoning)
        finish = self._finish or (FinishReason.TOOL_CALLS if calls else FinishReason.STOP)
        if calls and finish is FinishReason.STOP:
            finish = FinishReason.TOOL_CALLS  # some servers report "stop" alongside tool calls
        return Done(message, finish, self._usage)

    def _complete(self, slot: int, acc: _CallAcc) -> ToolCall:
        if not acc.name:
            raise protocol_failure("a tool call has no name")
        return ToolCall(
            acc.id or f"{self._id_prefix}{slot}", acc.name, "".join(acc.args) or "{}", acc.signature
        )


class OpenAICompatProvider(ChatProvider):
    """``POST {base_url}/chat/completions`` with ``stream: true``; ``GET {base_url}/models``.

    ``upstream_url`` names the real server when ``base_url`` is a proxy in front of it: the
    request dialect is then the one of that server, not the one of the proxy's host.
    """

    def __init__(self, config: ProviderConfig, *, upstream_url: str | None = None) -> None:
        self._config = config
        self._dialect = dialect_for(upstream_url or config.base_url)
        headers: dict[str, str] = {}
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"
        self._http = HttpClient(config, headers)

    def __repr__(self) -> str:
        return f"OpenAICompatProvider(base_url={safe_url(self._config.base_url)!r})"

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        """See ``ChatProvider.stream``."""
        body: dict[str, Any] = build_body(request, self._dialect)
        parser = _OpenAIParser(self._http.secrets)
        return stream_events(self._http, self._config, "chat/completions", body, parser)

    async def list_models(self) -> tuple[ModelInfo, ...]:
        """See ``ChatProvider.list_models``."""
        try:
            payload = await self._http.get_json("models")
            entries = payload.get("data")
            if not isinstance(entries, list):
                raise protocol_failure("model list has no 'data' array")
        except HttpFailure as failure:
            raise to_provider_error(failure) from None
        models: list[ModelInfo] = []
        prefix = self._dialect.strip_model_prefix
        for raw in entries:
            entry = as_dict(raw)
            model_id = entry.get("id")
            if isinstance(model_id, str) and prefix and model_id.startswith(prefix):
                model_id = model_id[len(prefix) :]
            if isinstance(model_id, str) and model_id:
                models.append(ModelInfo(model_id, _display_name(entry), _context_length(entry)))
        return tuple(models)

    async def aclose(self) -> None:
        """See ``ChatProvider.aclose``."""
        await self._http.aclose()


def _display_name(entry: JsonObject) -> str | None:
    for key in ("display_name", "name"):
        value = entry.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _context_length(entry: JsonObject) -> int | None:
    for key in _CONTEXT_KEYS:
        value = as_int(entry.get(key))
        if value is not None and value > 0:
            return value
    return None
