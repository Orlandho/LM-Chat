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
    - LM Studio (supported fields include ``max_tokens``; ``max_completion_tokens`` is not
      listed): https://lmstudio.ai/docs/developer/openai-compat/chat-completions.
      ``stream_options.include_usage`` is missing from that page, but the API changelog adds
      it in LM Studio 0.3.18 and corrects its counts in 0.3.19:
      https://lmstudio.ai/docs/developer/api-changelog
    - Ollama (``max_tokens`` and ``stream_options.include_usage`` listed,
      ``max_completion_tokens`` not): https://docs.ollama.com/api/openai-compatibility

Deliberate choices:
    - Fields that only some servers document are sent per host (``_Dialect``): to
      ``api.openai.com`` the output cap goes as ``max_completion_tokens``, to every other
      server as ``max_tokens``.
    - Every server is asked for token usage (``stream_options.include_usage``). One that is
      neither OpenAI nor Gemini (LM Studio, Ollama, unknown) may be too old or too strict
      for the option, and the wording of a refusal is not standard. So any 400 or 422 from
      it is tried once more without the option. If that request is accepted, the provider
      stops asking until it is replaced; if not, the error of the second request is
      reported and the next request asks again. Usage that never arrives is None, never 0.
    - OpenAI only: from GPT-5.4 on, Chat Completions takes tools only with
      ``reasoning_effort: "none"``, and the default of current models is "medium". Older
      models do not know that value, so it is not sent at once: a request with tools that is
      refused (400 or 422) is tried once more with it. Once that is accepted, the requests of
      that model with ``tools`` or ``closed_tools`` have it from the start.
      OpenAI documents no error code for this refusal, so any refusal counts.
      Some models take tools only in the Responses API, which this adapter does not use. Two
      refusals with different messages add that to the error. Read on 2026-12-22, and
      tested against a scripted server only:
      https://developers.openai.com/api/docs/guides/migrate-to-responses
      https://developers.openai.com/api/docs/guides/reasoning
      https://developers.openai.com/api/docs/models/gpt-6-luna
      https://developers.openai.com/api/docs/changelog
      https://developers.openai.com/api/docs/guides/error-codes
    - ``finish_reason`` is "length" for the output limit and, in LM Studio and vLLM, for the end of
      the context window too. ``context_window`` lets the agent loop tell them apart. LM Studio
      gives the context it loaded a model with in its own API, from version 0.4.0:
      https://lmstudio.ai/docs/developer/rest/list. The model catalog of vLLM has ``max_model_len``,
      and that of OpenRouter ``context_length``. Ollama lists the models that are loaded, with
      their ``context_length``, in ``/api/ps``. It matters there, because Ollama does not refuse a
      conversation that is too long: it drops the oldest messages without a word
      (https://github.com/ollama/ollama/blob/main/api/types.go and ``server/routes.go`` next to it).
    - OpenAI does not tell the window of a model. Its documentation gives "from the low 100k range up
      to one million tokens", and 128,000 as the smallest one of a model that is still listed. So
      ``assumed_window`` is that for OpenAI (read on 2026-12-24):
      https://developers.openai.com/api/docs/guides/prompt-engineering
      https://developers.openai.com/api/docs/models/gpt-5.2-chat-latest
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
    - An answer that ends with ``length`` before any text or tool call (reasoning can use up
      the limit) is a ``StreamError`` of kind OUTPUT_LIMIT, not an empty ``Done``.
    - Only the first choice (``choices[0]``) is read.
    - ``ChatRequest.tool_choice`` is sent only with a non-empty tool list, as "auto",
      "none", "required" or ``{"type": "function", "function": {"name": ...}}``
      (https://developers.openai.com/api/reference/resources/chat). Local servers may
      ignore it.
    - ``ChatRequest.closing_note`` goes at the end of the first ``system`` message, which is
      created if there is none. A message of its own is not safe: the chat templates of some
      local models (Mistral Small 3.2, Ministral 3, Mistral Nemo) want strict user/assistant
      turns, tool messages aside, and refuse a ``user`` message after the tool results; others
      refuse a second ``system`` message. Nemo's template leaves out the system prompt while a
      tool loop runs, so that model does not see the note; it still gets no tools.
    - A turn that failed stays in the history without an answer, so the next ``user`` message
      follows another one, or tool results. The same templates refuse that in every later
      request of the chat. The request then has ``_NO_ANSWER`` as the answer of the failed
      turn; the stored chat does not change. An answer with no text and no calls is sent as
      ``_NO_ANSWER`` too, because Ministral 3's template refuses an empty one.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterable
from contextlib import aclosing
from dataclasses import dataclass, replace
from http import HTTPStatus
from typing import Any, TypeGuard
from urllib.parse import urlsplit
from uuid import uuid4

from ..domain.errors import ProviderError, ProviderErrorKind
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
from ..domain.messages import Message, ReasoningBlock, Role, ToolCall
from ..domain.tools import ToolChoice, ToolChoiceMode, ToolSpec
from ..domain.values import JsonObject
from . import lm_studio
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
    stream_events,
    to_provider_error,
)
from ._replay import replay_arguments_json
from ._sse import SseEvent
from .base import ASSUMED_WINDOW, ChatProvider, ChatRequest, ModelInfo, ProviderConfig, redact_url

_LOG = logging.getLogger(__name__)

_FINISH_REASONS = {
    "stop": FinishReason.STOP,
    "tool_calls": FinishReason.TOOL_CALLS,
    "function_call": FinishReason.TOOL_CALLS,  # legacy name of tool_calls
    "length": FinishReason.LENGTH,
    "content_filter": FinishReason.REFUSAL,
}

# Optional catalog fields some servers add; none is part of the OpenAI schema.
_CONTEXT_KEYS = ("context_length", "max_context_length", "context_window", "max_model_len")

_OLLAMA_LOADED = "../api/ps"  # next to the "/v1" of the base URL
# ``owned_by`` of Ollama's own models in ``GET /v1/models``; that of another author is their name:
# https://docs.ollama.com/api/openai-compatibility (read on 2026-12-30).
_OLLAMA_OWNER = "library"
_WINDOW_WAIT_S = 3.0  # the user waits for this after an answer that was cut

_NO_ANSWER = "(This turn ended without an answer.)"

_OPENAI_HOST = "api.openai.com"
_GEMINI_HOST = "generativelanguage.googleapis.com"
_GEMINI_MODEL_PREFIX = "models/"

_RESPONSES_HINT = (
    "This model may need the Responses API to use tools, which this adapter does not support; "
    "OpenAI's documentation (2026-12-22) names gpt-6-luna and gpt-6-sol among the models that work without it"
)


@dataclass(frozen=True, slots=True)
class _Dialect:
    """Request fields that depend on the server (see the module docstring)."""

    max_tokens_field: str = "max_tokens"
    include_usage: bool = True
    usage_may_be_refused: bool = True
    reasoning_may_block_tools: bool = False
    reasoning_effort: str = ""  # not sent when empty
    strip_model_prefix: str = ""
    send_thought_signatures: bool = False
    may_tell_window: bool = True  # whether to ask for the context window of a model
    assumed_window: int = ASSUMED_WINDOW


def dialect_for(base_url: str) -> _Dialect:
    """Pick the dialect from the host of ``base_url``."""
    try:
        host = (urlsplit(base_url).hostname or "").lower()
    except ValueError:  # not a valid URL; the first request fails and says so
        return _Dialect()
    if host == _OPENAI_HOST:
        return _Dialect(
            max_tokens_field="max_completion_tokens",
            usage_may_be_refused=False,
            reasoning_may_block_tools=True,
            may_tell_window=False,
            assumed_window=128_000,
        )
    if host == _GEMINI_HOST:
        return _Dialect(
            usage_may_be_refused=False,
            strip_model_prefix=_GEMINI_MODEL_PREFIX,
            send_thought_signatures=True,
            may_tell_window=False,
        )
    return _Dialect()


def _refused(event: StreamEvent) -> TypeGuard[StreamError]:
    """Whether the server answered that the request itself is wrong, before any output."""
    return (
        isinstance(event, StreamError)
        and event.kind is ProviderErrorKind.BAD_REQUEST
        and event.status in (HTTPStatus.BAD_REQUEST, HTTPStatus.UNPROCESSABLE_ENTITY)
    )


def _tools_refused(first: StreamError, second: StreamError) -> StreamError:
    """The error to show when tools were refused with the default reasoning and without reasoning.

    The same message twice means that reasoning was not the cause: it is shown as it is.
    A second refusal that is about ``reasoning_effort`` only says that the model cannot turn
    reasoning off. The first one is about the request itself.
    """
    if first.message == second.message:
        return second
    shown = first if "reasoning_effort" in second.message else second
    return replace(shown, message=f"{shown.message.rstrip('.')}. {_RESPONSES_HINT}")


def build_body(request: ChatRequest, dialect: _Dialect | None = None) -> dict[str, Any]:
    """Build the JSON body of a streaming ``/chat/completions`` request."""
    dialect = dialect or _Dialect()
    body: dict[str, Any] = {
        "model": request.model,
        "messages": [
            _wire_message(m, dialect.send_thought_signatures)
            for m in _answered(_with_note(request.messages, request.closing_note))
        ],
        "stream": True,
    }
    if dialect.include_usage:
        body["stream_options"] = {"include_usage": True}
    if request.tools:
        body["tools"] = [
            {
                "type": "function",
                "function": {"name": t.name, "description": t.description, "parameters": _wire_schema(t)},
            }
            for t in request.tools
        ]
        if request.tool_choice is not None:
            body["tool_choice"] = _tool_choice(request.tool_choice)
    if dialect.reasoning_effort:
        body["reasoning_effort"] = dialect.reasoning_effort
    if request.temperature is not None:
        body["temperature"] = request.temperature
    if request.max_output_tokens is not None:
        body[dialect.max_tokens_field] = request.max_output_tokens
    return body


def _wire_schema(tool: ToolSpec) -> JsonObject:
    """The parameters of ``tool``, always with ``properties``.

    An MCP server may leave it out for a tool without parameters. LM Studio, and OpenAI's own API, then
    answer every request with status 400, so one such tool would leave the chat without answers.
    """
    schema = tool.parameters()
    return schema if isinstance(schema.get("properties"), dict) else {**schema, "properties": {}}


def _with_note(messages: tuple[Message, ...], note: str) -> tuple[Message, ...]:
    """``messages`` with ``note`` at the end of the system message, the only first one there can be."""
    if not note:
        return messages
    if messages[0].role != Role.SYSTEM:
        return (Message.system(note), *messages)
    system = "\n\n".join(text for text in (messages[0].content, note) if text)
    return (Message.system(system), *messages[1:])


def _answered(messages: Iterable[Message]) -> Iterable[Message]:
    """``messages`` with ``_NO_ANSWER`` for each earlier turn whose answer is missing or empty."""
    previous: Role | None = None
    for message in messages:
        if message.role == Role.USER and previous in (Role.USER, Role.TOOL):
            yield Message.assistant(_NO_ANSWER)
        empty = message.role == Role.ASSISTANT and not message.tool_calls and not message.content.strip()
        yield Message.assistant(_NO_ANSWER) if empty else message
        previous = message.role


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
        "function": {"name": call.name, "arguments": replay_arguments_json(call)},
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

    def __init__(self, secrets: tuple[str, ...], names_its_model: Callable[[], bool]) -> None:
        self._secrets = secrets
        self._names_its_model = names_its_model
        self._model = ""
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
        if isinstance(model := chunk.get("model"), str):
            self._model = model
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
        """Keep the last usage that holds a count: a null or empty one says nothing."""
        usage = as_dict(chunk.get("usage"))
        tokens = Usage(as_int(usage.get("prompt_tokens")), as_int(usage.get("completion_tokens")))
        if tokens != Usage():
            self._usage = tokens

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
        if finish is FinishReason.LENGTH and not (message.content or calls):
            raise output_limit_failure(self._usage)
        return Done(message, finish, self._usage, self._model if self._names_its_model() else "")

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
        self._tools_without_reasoning: set[str] = set()  # models that take tools only that way
        self._is_cloud = (upstream_url or config.base_url).startswith("https://")
        self._cloud_windows: dict[str, int] = {}
        headers: dict[str, str] = {}
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"
        self._http = HttpClient(config, headers)
        self._in_lm_studio = False  # as far as its lists said by now

    def __repr__(self) -> str:
        return f"OpenAICompatProvider(base_url={redact_url(self._config.base_url)!r})"

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        """See ``ChatProvider.stream``."""
        return self._stream(request)

    async def _stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        """Send ``request``, and once more with one field changed if that may be what was refused."""
        dialect = self._dialect
        if (request.tools or request.closed_tools) and request.model in self._tools_without_reasoning:
            dialect = replace(dialect, reasoning_effort="none")
        refusal: StreamError | None = None
        async with aclosing(self._send(request, dialect)) as events:
            async for event in events:
                if _refused(event):
                    refusal = event  # always the last event
                else:
                    yield event
        if refusal is None:
            return
        if dialect.include_usage and dialect.usage_may_be_refused:
            changed = replace(dialect, include_usage=False)
        elif request.tools and dialect.reasoning_may_block_tools and not dialect.reasoning_effort:
            changed = replace(dialect, reasoning_effort="none")
        else:
            yield refusal
            return
        async with aclosing(self._send(request, changed)) as events:
            async for event in events:
                if not isinstance(event, StreamError):
                    self._remember(request.model, changed)  # accepted: that field was the problem
                if changed.reasoning_effort and _refused(event):
                    yield _tools_refused(refusal, event)
                else:
                    yield event

    def _remember(self, model: str, accepted: _Dialect) -> None:
        """Send the next requests as the one that was ``accepted`` after a refusal."""
        if accepted.reasoning_effort:
            if model not in self._tools_without_reasoning:
                self._tools_without_reasoning.add(model)
                _LOG.info("%r: model %r takes tools only without reasoning", self, model)
        elif self._dialect.include_usage:
            self._dialect = replace(self._dialect, include_usage=False)
            _LOG.info("%r refuses stream_options: token usage will be unknown", self)

    def _send(self, request: ChatRequest, dialect: _Dialect) -> AsyncGenerator[StreamEvent, None]:
        parser = _OpenAIParser(self._http.secrets, lambda: self._in_lm_studio)
        return stream_events(
            self._http, self._config, "chat/completions", build_body(request, dialect), parser
        )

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
                owner = entry.get("owned_by")
                name, length = _display_name(entry), _context_length(entry)
                in_lm_studio, in_ollama = owner == lm_studio.OWNER, owner == _OLLAMA_OWNER
                models.append(ModelInfo(model_id, name, length, in_lm_studio, in_ollama))
                self._in_lm_studio = self._in_lm_studio or in_lm_studio
        return tuple(models)

    async def context_window(self, model: str) -> int | None:
        """See ``ChatProvider.context_window``.

        LM Studio and Ollama tell how they loaded the model in their own APIs only. Other servers may
        give it in the model catalog (vLLM does).
        """
        if not self._dialect.may_tell_window:
            return None
        try:
            async with asyncio.timeout(_WINDOW_WAIT_S):
                return (
                    self._cloud_windows.get(model)
                    or await self._loaded_window(model)
                    or await self._catalog_window(model)
                    or await self._ollama_window(model)
                )
        except TimeoutError:
            return None

    def assumed_window(self) -> int:
        """See ``ChatProvider.assumed_window``."""
        return self._dialect.assumed_window

    async def _loaded_window(self, model: str) -> int | None:
        try:
            payload = await self._http.get_json(lm_studio.MODELS)
        except HttpFailure:
            return None
        loaded = as_list(payload.get("models"))
        self._in_lm_studio = self._in_lm_studio or bool(loaded)
        return _window_of(loaded, model)

    async def _catalog_window(self, model: str) -> int | None:
        """What the catalog says. That of a cloud is kept: it can be long, and nobody loads models there."""
        try:
            models = await self.list_models()
        except ProviderError:
            return None
        window = next((entry.context_length for entry in models if entry.id == model), None)
        if window is not None and self._is_cloud:
            self._cloud_windows[model] = window
        return window

    async def _ollama_window(self, model: str) -> int | None:
        """The context of ``model`` if Ollama has it loaded, which it does with the first request."""
        try:
            payload = await self._http.get_json(_OLLAMA_LOADED)
        except HttpFailure:
            return None
        names = (model, f"{model}:latest")  # Ollama adds that tag to a name without one
        for entry in (as_dict(raw) for raw in as_list(payload.get("models"))):
            if entry.get("model") in names or entry.get("name") in names:
                return _context_length(entry)
        return None

    async def aclose(self) -> None:
        """See ``ChatProvider.aclose``."""
        await self._http.aclose()


def _display_name(entry: JsonObject) -> str | None:
    for key in ("display_name", "name"):
        value = entry.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _window_of(models: list[object], model: str) -> int | None:
    """The context of the loaded ``model`` in LM Studio's list; None if that is not certain.

    A request can name a loaded instance, a model that has some, or, in older versions, anything:
    then the loaded model answers. So the first of those that is there counts, if all its
    instances have the same context.
    """
    by_id: set[int] = set()
    by_key: set[int] = set()
    loaded: set[int] = set()
    for entry in (as_dict(raw) for raw in models):
        if entry.get("type") != "llm":
            continue
        for instance in (as_dict(raw) for raw in as_list(entry.get("loaded_instances"))):
            length = as_int(as_dict(instance.get("config")).get("context_length"))
            if length is None or length <= 0:
                continue
            loaded.add(length)
            if entry.get("key") == model:
                by_key.add(length)
            if instance.get("id") == model:
                by_id.add(length)
    lengths = by_id or by_key or loaded
    return lengths.pop() if len(lengths) == 1 else None


def _context_length(entry: JsonObject) -> int | None:
    for key in _CONTEXT_KEYS:
        value = as_int(entry.get(key))
        if value is not None and value > 0:
            return value
    return None
