# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Adapter for the Gemini API, spoken natively (``generateContent``), over plain aiohttp.

Owner: work piece (a), providers. No Google SDK: the core stays light enough for Kit.

Protocol references (Gemini API docs, ``https://aistudio.google.com``):
    - ``POST v1beta/{model=models/*}:streamGenerateContent?alt=sse``: request body
      (``contents``, ``systemInstruction``, ``tools``, ``toolConfig``,
      ``generationConfig``), ``Content`` / ``Part`` (``text``, ``thought``,
      ``thoughtSignature``, ``functionCall {name, id, args}``,
      ``functionResponse {name, id, response}``), ``Schema`` (an OpenAPI 3.0 subset with
      upper-case types; no ``additionalProperties``, ``$ref``, ``oneOf`` or ``const``),
      ``FunctionDeclaration.parametersJsonSchema`` (plain JSON Schema, instead of
      ``parameters``), ``FunctionCallingConfig`` modes ``AUTO`` / ``ANY`` / ``NONE``
      with ``allowedFunctionNames``, ``Candidate.finishReason`` / ``finishMessage``,
      ``promptFeedback.blockReason`` (no candidates come back then) and
      ``usageMetadata``: /api-reference/generate-content/stream-generate-content
    - Authentication with the ``x-goog-api-key`` header (the key never goes in the URL):
      /docs/migrate-to-interactions (generateContent REST examples)
    - ``GET v1beta/models`` (``pageSize`` up to 1000, ``pageToken``, ``nextPageToken``;
      ``Model.name`` is ``models/{id}``, ``displayName``, ``inputTokenLimit``,
      ``supportedGenerationMethods``): /api-reference/models/list-models. One model:
      ``GET v1beta/{name=models/*}`` (https://ai.google.dev/api/models)
    - Thought signatures in ``generateContent``:
      https://docs.cloud.google.com/vertex-ai/generative-ai/docs/thought-signatures. On
      Gemini 3 and later the first ``functionCall`` part of each step carries one (only
      the first of parallel calls); it must go back in the exact part it came in, or
      the request fails with a 400. This is checked for every step since the last user
      message that is not a ``functionResponse``. A response without calls may carry one
      on its last part; returning it is recommended, not enforced. Signed parts must not
      be merged with other parts.
    - Gemini 3.6 and later ignore ``temperature`` and plan to reject it:
      /docs/whats-new-gemini-3.6#api-changes-and-parameter-updates

Deliberate choices:
    - ``ToolCall.signature`` holds a call's ``thoughtSignature`` unchanged, the same
      token the OpenAI-compatible route stores there, so a conversation can switch
      between the two Gemini routes.
    - A signature on a text part is kept as a ``ReasoningBlock`` with empty text whose
      ``signature`` starts with a prefix private to this adapter (Gemini signatures are
      base64, which has no ':'), placed in ``Message.blocks`` where the part was:
      ``_SIGNED_TEXT`` means "the signature of the TEXT block just before it" (the
      parser keeps that part's text as its own TEXT block); ``_SIGNED_EMPTY`` means "an
      empty text part with this signature" (common in streaming). Both go back in the
      same place. Any other reasoning (thought summaries, other providers' thinking)
      is not sent.
    - ``functionCall.id`` is kept when the API sends one. Otherwise the call gets an id
      starting with ``_GENERATED_ID`` (the domain needs one), which is never sent back
      to Gemini. It is unique across responses, because it is saved in the history and
      goes to another provider if the conversation continues there.
    - Tool results go back as ``functionResponse`` with ``response: {"output": ...}``,
      or ``{"error": ...}`` when the tool failed. Consecutive user-role turns (tool
      results, then user text) are merged into one ``user`` content.
    - ``ChatRequest.closing_note`` goes at the end of ``systemInstruction``. The docs advise
      against instructions in parts after a function response (unexpected behavior, such as
      thought leakage). They suggest the end of the response text instead, but there the
      app's words would pass for tool output:
      https://aistudio.google.com/docs/whats-new-gemini-3.5 ("Inline instructions")
    - Tool schemas are converted to the ``Schema`` subset (``to_gemini_schema``).
      Keywords that only narrow what is valid are left out: the tool validates its
      arguments again. A schema the subset cannot express goes unchanged as
      ``parametersJsonSchema``.
    - A request with an empty tool list whose history contains tool calls (the agent's
      final request) declares those tools without parameters and sets mode ``NONE``,
      which the docs define as "same as when not passing any function declarations".
    - ``ChatRequest.temperature`` is sent when set (``generationConfig.temperature``), as
      the port defines; leave it unset for Gemini 3.6 and later.
    - The stream ends with ``Done`` once it closes after a ``finishReason``, so a usage
      chunk after the finish is still counted. ``STOP`` is ``TOOL_CALLS`` when the
      response has calls; ``MAX_TOKENS`` and ``CONTINUATION`` are ``LENGTH``, or a
      ``StreamError`` of kind OUTPUT_LIMIT when no text or call came before the limit
      (thoughts count towards it); safety and policy reasons are ``REFUSAL``. ``Done`` has
      no field for ``finishMessage``, so it is logged (redacted) when the reason is not
      ``STOP``. Reasons that mean the
      response is unusable (a malformed or unexpected call, a missing thought signature)
      end it with a ``StreamError``, as does a blocked prompt.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Iterable
from dataclasses import replace
from http import HTTPStatus
from typing import Any, cast
from urllib.parse import quote
from uuid import uuid4

from ..domain.errors import ProviderErrorKind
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
from ..domain.tools import ToolChoice, ToolChoiceMode, ToolSpec
from ..domain.values import JsonObject, JsonValue
from ._http import (
    HttpClient,
    HttpFailure,
    StreamParser,
    as_dict,
    as_int,
    as_list,
    failure_from_error_payload,
    failure_from_status,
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

_MAX_MODEL_PAGES = 20
_MODELS_PAGE_SIZE = 1000
_MAX_FINISH_MESSAGE = 300

# ReasoningBlock signature prefixes written by this adapter (see the module docstring).
_SIGNED_TEXT = "gemini_signed_text:"
_SIGNED_EMPTY = "gemini_signed_part:"

# Ids given to calls that came without ``functionCall.id``; never sent to the API.
_GENERATED_ID = "gemini_call_"

_FINISH_REASONS = {
    "STOP": FinishReason.STOP,
    "MAX_TOKENS": FinishReason.LENGTH,
    "SAFETY": FinishReason.REFUSAL,
    "RECITATION": FinishReason.REFUSAL,
    "BLOCKLIST": FinishReason.REFUSAL,
    "PROHIBITED_CONTENT": FinishReason.REFUSAL,
    "SPII": FinishReason.REFUSAL,
    "IMAGE_SAFETY": FinishReason.REFUSAL,
    "IMAGE_PROHIBITED_CONTENT": FinishReason.REFUSAL,
    "IMAGE_RECITATION": FinishReason.REFUSAL,
    "ESCALATION": FinishReason.REFUSAL,
    "PUP_LIMITED_DISABLED": FinishReason.REFUSAL,  # account limited by the use policy
    "CONTINUATION": FinishReason.LENGTH,  # per-request token limit; not continued here
}

# Finish reasons after which the response cannot be used as an answer.
_ERROR_FINISH = {
    "MALFORMED_FUNCTION_CALL": ProviderErrorKind.PROTOCOL,
    "MALFORMED_RESPONSE": ProviderErrorKind.PROTOCOL,
    "UNEXPECTED_TOOL_CALL": ProviderErrorKind.PROTOCOL,
    "TOO_MANY_TOOL_CALLS": ProviderErrorKind.PROTOCOL,
    "MISSING_THOUGHT_SIGNATURE": ProviderErrorKind.BAD_REQUEST,
}

# --- Tool schemas -------------------------------------------------------------------

_SCHEMA_TYPES = {
    "string": "STRING",
    "number": "NUMBER",
    "integer": "INTEGER",
    "boolean": "BOOLEAN",
    "array": "ARRAY",
    "object": "OBJECT",
}
_FORMATS = {
    "STRING": frozenset({"enum", "date-time"}),
    "NUMBER": frozenset({"float", "double"}),
    "INTEGER": frozenset({"int32", "int64"}),
}
_COPIED = {
    "STRING": ("minLength", "maxLength", "pattern"),
    "NUMBER": ("minimum", "maximum"),
    "INTEGER": ("minimum", "maximum"),
    "ARRAY": ("minItems", "maxItems"),
    "OBJECT": ("minProperties", "maxProperties"),
}
# Keywords that carry structure the subset cannot express. Keywords that only narrow
# what is valid (``not``, ``if``, ``uniqueItems``, ``multipleOf`` ...) are dropped.
_STRUCTURAL = ("patternProperties", "prefixItems", "dependentSchemas", "unevaluatedProperties")
# Keywords allowed next to ``$ref``, ``allOf``, ``anyOf`` or ``oneOf``. They only annotate
# or hold definitions. Anything else there would be lost by inlining, so the schema goes
# unchanged instead.
_COMBINATOR_SIBLINGS = frozenset(
    {
        "$anchor",
        "$comment",
        "$defs",
        "$id",
        "$schema",
        "default",
        "definitions",
        "deprecated",
        "description",
        "examples",
        "readOnly",
        "title",
        "writeOnly",
    }
)
_COMBINATORS = ("$ref", "allOf", "anyOf", "oneOf")
_MAX_SCHEMA_DEPTH = 32


class _Unsupported(Exception):
    """A JSON Schema construct the Gemini ``Schema`` subset cannot express."""


def to_gemini_schema(schema: JsonObject) -> JsonObject | None:
    """Convert a JSON Schema to the ``Schema`` subset of ``FunctionDeclaration.parameters``.

    Types become upper case; a list of types becomes ``anyOf`` (``"null"`` becomes
    ``nullable``) with each branch keeping only its own keywords; ``oneOf`` becomes
    ``anyOf``; a string ``const`` becomes a one-value ``enum``; local ``$ref``
    (``#/$defs/...``, ``#/definitions/...``) is inlined. Keywords the subset lacks and
    that only narrow what is valid are dropped; a non-string ``enum`` is moved into the
    description. Returns None when the schema needs something the subset cannot
    express: an untyped node, an empty ``object``, a map (``additionalProperties`` with
    a schema), tuple items, a non-local or recursive ``$ref``, ``allOf`` with more than
    one schema, or a ``$ref`` / ``allOf`` / ``anyOf`` / ``oneOf`` next to anything but
    annotations (sibling ``properties``, ``required``, a second combinator ...).
    """
    try:
        return _convert(schema, schema, 0)
    except _Unsupported:
        return None


def _convert(node: object, root: JsonObject, depth: int, *, branch: bool = False) -> JsonObject:
    """Convert one node. Only a ``branch`` of ``anyOf`` may be ``null`` (marked ``NULL``)."""
    if depth > _MAX_SCHEMA_DEPTH or not isinstance(node, dict):
        raise _Unsupported
    obj = cast("JsonObject", node)
    if any(key in obj for key in _STRUCTURAL):
        raise _Unsupported
    combinator = next((key for key in _COMBINATORS if key in obj), None)
    if combinator is not None:
        return _annotated(_combined(obj, combinator, root, depth), obj)
    raw = obj.get("type")
    if isinstance(raw, list):
        names = [t for t in as_list(raw) if isinstance(t, str)]
        if not names or len(names) != len(as_list(raw)):
            raise _Unsupported
        typed: list[JsonObject] = [
            {"type": "NULL"} if t == "null" else _typed(obj, t, root, depth) for t in names
        ]
        return _annotated(_union(typed), obj)
    if raw is None:
        raw = _inferred_type(obj)
    if not isinstance(raw, str):
        raise _Unsupported
    if raw == "null":
        if branch:
            return {"type": "NULL"}
        raise _Unsupported
    return _annotated(_typed(obj, raw, root, depth), obj)


def _combined(obj: JsonObject, combinator: str, root: JsonObject, depth: int) -> JsonObject:
    """Inline the ``combinator`` of ``obj``, which must have only annotations beside it."""
    if any(key != combinator and key not in _COMBINATOR_SIBLINGS for key in obj):
        raise _Unsupported
    value = obj[combinator]
    if combinator == "$ref":
        return _convert(_resolve(value, root), root, depth + 1)
    parts = as_list(value)
    if combinator == "allOf":
        if len(parts) != 1:
            raise _Unsupported
        return _convert(parts[0], root, depth + 1)
    return _union([_convert(part, root, depth + 1, branch=True) for part in parts])


def _union(branches: list[JsonObject]) -> JsonObject:
    """``anyOf`` of ``branches``; a ``NULL`` branch becomes ``nullable``."""
    rest = [b for b in branches if b.get("type") != "NULL"]
    if not rest:
        raise _Unsupported
    result: JsonObject = dict(rest[0]) if len(rest) == 1 else {"anyOf": cast("list[JsonValue]", rest)}
    if len(rest) != len(branches):
        result["nullable"] = True
    return result


def _inferred_type(obj: JsonObject) -> str | None:
    if "properties" in obj:
        return "object"
    if "items" in obj:
        return "array"
    enum = obj.get("enum")
    if isinstance(enum, list) and enum and all(isinstance(v, str) for v in as_list(enum)):
        return "string"
    if isinstance(obj.get("const"), str):
        return "string"
    return None


def _typed(obj: JsonObject, json_type: str, root: JsonObject, depth: int) -> JsonObject:
    """The ``Schema`` for ``obj`` read as type ``json_type`` (one branch of a type list)."""
    gemini_type = _SCHEMA_TYPES.get(json_type)
    if gemini_type is None:
        raise _Unsupported
    out: JsonObject = {"type": gemini_type}
    if obj.get("nullable") is True:
        out["nullable"] = True
    fmt = obj.get("format")
    if isinstance(fmt, str) and fmt in _FORMATS.get(gemini_type, frozenset()):
        out["format"] = fmt
    for key in _COPIED.get(gemini_type, ()):
        value = obj.get(key)
        if isinstance(value, int | float | str) and not isinstance(value, bool):
            out[key] = value
    if gemini_type == "STRING":
        out.update(_string_enum(obj))
    elif gemini_type == "ARRAY":
        items = obj.get("items")
        if isinstance(items, list):
            raise _Unsupported  # tuple validation
        if items is not None:
            out["items"] = _convert(items, root, depth + 1)
    elif gemini_type == "OBJECT":
        out.update(_object_members(obj, root, depth))
    return out


def _string_enum(obj: JsonObject) -> JsonObject:
    enum = obj.get("enum")
    if isinstance(enum, list) and enum and all(isinstance(v, str) for v in as_list(enum)):
        return {"enum": cast("list[JsonValue]", list(as_list(enum)))}
    const = obj.get("const")
    return {"enum": [const]} if isinstance(const, str) else {}


def _object_members(obj: JsonObject, root: JsonObject, depth: int) -> JsonObject:
    """``properties`` and ``required`` of an OBJECT."""
    extra = obj.get("additionalProperties")
    if isinstance(extra, dict) and extra:
        raise _Unsupported  # a map: its values have a schema, its keys are free
    properties = as_dict(obj.get("properties"))
    if not properties:
        raise _Unsupported  # a free-form object: the subset cannot say "any keys"
    members: JsonObject = {
        "properties": {name: _convert(sub, root, depth + 1) for name, sub in properties.items()}
    }
    required: list[JsonValue] = [
        r for r in as_list(obj.get("required")) if isinstance(r, str) and r in properties
    ]
    if required:
        members["required"] = required
    return members


def _annotated(out: JsonObject, obj: JsonObject) -> JsonObject:
    """``out`` plus the description and default of the JSON Schema node ``obj``."""
    result = dict(out)
    notes: list[str] = []
    description = obj.get("description")
    if isinstance(description, str) and description:
        notes.append(description)
    enum = obj.get("enum")
    if isinstance(enum, list) and enum and "enum" not in result:
        notes.append("Allowed values: " + ", ".join(json.dumps(v) for v in as_list(enum)))
    if notes:
        result["description"] = " ".join(notes)
    if "default" in obj:
        result["default"] = obj["default"]
    return result


def _resolve(ref: object, root: JsonObject) -> object:
    """Follow a local JSON pointer such as ``#/$defs/Point``."""
    if not isinstance(ref, str) or not ref.startswith("#/"):
        raise _Unsupported
    node: object = root
    for token in ref[2:].split("/"):
        step = as_dict(node).get(token.replace("~1", "/").replace("~0", "~"))
        if step is None:
            raise _Unsupported
        node = step
    return node


def _takes_no_arguments(schema: JsonObject) -> bool:
    if schema.get("type", "object") != "object" or as_dict(schema.get("properties")):
        return False
    if schema.get("required"):  # arguments required without a declared property
        return False
    extra = schema.get("additionalProperties")
    if isinstance(extra, dict) and extra:
        return False
    return not any(key in schema for key in ("$ref", "anyOf", "oneOf", "allOf", "patternProperties"))


def function_declaration(spec: ToolSpec) -> JsonObject:
    """A ``FunctionDeclaration`` for ``spec`` (``parameters``, else ``parametersJsonSchema``)."""
    declaration: JsonObject = {"name": spec.name}
    if spec.description:
        declaration["description"] = spec.description
    schema = spec.parameters()
    if _takes_no_arguments(schema):
        return declaration
    converted = to_gemini_schema(schema)
    if converted is not None and converted.get("type") == "OBJECT":
        declaration["parameters"] = converted
    else:
        declaration["parametersJsonSchema"] = schema
    return declaration


# --- Request body ---------------------------------------------------------------------


def build_body(request: ChatRequest) -> dict[str, Any]:
    """Build the JSON body of a ``streamGenerateContent`` request."""
    system, contents = _contents(request.messages)
    system = "\n\n".join(text for text in (system, request.closing_note) if text)
    body: dict[str, Any] = {"contents": contents}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    used_tools = dict.fromkeys(c.name for m in request.messages for c in m.tool_calls)
    if request.tools:
        body["tools"] = [{"functionDeclarations": [function_declaration(t) for t in request.tools]}]
        if request.tool_choice is not None:
            body["toolConfig"] = {"functionCallingConfig": _calling_config(request.tool_choice)}
    elif used_tools:
        body["tools"] = [{"functionDeclarations": [{"name": n, "description": n} for n in used_tools]}]
        body["toolConfig"] = {"functionCallingConfig": {"mode": "NONE"}}
    generation: dict[str, Any] = {}
    if request.max_output_tokens is not None:
        generation["maxOutputTokens"] = request.max_output_tokens
    if request.temperature is not None:
        generation["temperature"] = request.temperature
    if generation:
        body["generationConfig"] = generation
    return body


def _calling_config(choice: ToolChoice) -> dict[str, Any]:
    if choice.mode == ToolChoiceMode.TOOL:
        return {"mode": "ANY", "allowedFunctionNames": [choice.tool_name]}
    if choice.mode == ToolChoiceMode.REQUIRED:
        return {"mode": "ANY"}
    return {"mode": choice.mode.value.upper()}  # "AUTO" or "NONE"


def _contents(messages: tuple[Message, ...]) -> tuple[str, list[dict[str, Any]]]:
    """Map messages to ``(system instruction, contents)``."""
    system = ""
    contents: list[dict[str, Any]] = []

    def add(role: str, parts: list[dict[str, Any]]) -> None:
        if not parts:
            return
        if role == "user" and contents and contents[-1]["role"] == "user":
            contents[-1]["parts"].extend(parts)
        else:
            contents.append({"role": role, "parts": parts})

    for message in messages:
        if message.role == Role.SYSTEM:
            system = message.content
        elif message.role == Role.USER:
            add("user", [{"text": message.content}])
        elif message.tool_result is not None:
            add("user", [_function_response(message.tool_result)])
        else:
            add("model", _model_parts(message))
    return system, contents


def _function_response(result: ToolResult) -> dict[str, Any]:
    response: dict[str, Any] = {"name": result.tool_name}
    if _sent_id(result.call_id):
        response["id"] = result.call_id
    response["response"] = {"error" if result.is_error else "output": result.content}
    return {"functionResponse": response}


def _sent_id(call_id: str) -> bool:
    return bool(call_id) and not call_id.startswith(_GENERATED_ID)


def _model_parts(message: Message) -> list[dict[str, Any]]:
    """Parts of an assistant message, in ``Message.ordered_blocks`` order."""
    parts: list[dict[str, Any]] = []
    last_text: dict[str, Any] | None = None  # the part made from the TEXT block just before
    for item in message.ordered_blocks():
        part: dict[str, Any] | None = None
        if item.kind == BlockKind.TEXT:
            if item.text:
                part = {"text": item.text}
        elif item.kind == BlockKind.TOOL_CALL:
            part = _call_part(message.tool_calls[item.index])
        else:
            signature = message.reasoning[item.index].signature or ""
            if signature.startswith(_SIGNED_TEXT) and last_text is not None:
                last_text["thoughtSignature"] = signature[len(_SIGNED_TEXT) :]
            elif signature.startswith(_SIGNED_TEXT):
                part = {"text": "", "thoughtSignature": signature[len(_SIGNED_TEXT) :]}
            elif signature.startswith(_SIGNED_EMPTY):
                part = {"text": "", "thoughtSignature": signature[len(_SIGNED_EMPTY) :]}
        last_text = part if item.kind == BlockKind.TEXT else None
        if part is not None:
            parts.append(part)
    return parts


def _call_part(call: ToolCall) -> dict[str, Any]:
    function: dict[str, Any] = {"name": call.name, "args": replay_arguments(call)}
    if _sent_id(call.id):
        function["id"] = call.id
    part: dict[str, Any] = {"functionCall": function}
    if call.signature:
        part["thoughtSignature"] = call.signature
    return part


def stream_path(model: str) -> str:
    """Path of the streaming call for ``model``, relative to the base URL.

    A bare id (``gemini-3.5-flash-lite``) goes under ``models/``; a resource name
    (``models/...``, ``tunedModels/...``) is used as given.
    """
    return f"{_resource_path(model)}:streamGenerateContent?alt=sse"


def _resource_path(model: str) -> str:
    return quote(model if "/" in model else f"models/{model}", safe="/")


# --- Response stream ------------------------------------------------------------------


class _GeminiParser(StreamParser):
    """Accumulates ``GenerateContentResponse`` chunks into one assistant message."""

    def __init__(self, secrets: tuple[str, ...]) -> None:
        self._secrets = secrets
        self._id_prefix = f"{_GENERATED_ID}{uuid4().hex[:12]}_"  # unique per response
        self._order: list[ContentBlock] = []
        self._content: list[str] = []
        self._open_text: list[str] = []  # text not yet closed into a TEXT block
        self._calls: list[ToolCall] = []
        self._reasoning: list[ReasoningBlock] = []
        self._open_thought: list[str] = []
        self._thought_index: int | None = None
        self._finish: str | None = None
        self._input_tokens: int | None = None
        self._output_tokens: int | None = None

    def feed(self, event: SseEvent) -> Iterable[StreamEvent]:
        """Consume one SSE event (one ``GenerateContentResponse``)."""
        payload = parse_event_json(event.data)
        if "error" in payload:
            raise self._error(payload.get("error"))
        blocked = as_dict(payload.get("promptFeedback")).get("blockReason")
        if isinstance(blocked, str) and blocked:
            raise HttpFailure(ProviderErrorKind.REFUSAL, f"Gemini blocked the prompt ({blocked})")
        self._usage(as_dict(payload.get("usageMetadata")))
        candidates = as_list(payload.get("candidates"))
        if not candidates:
            return []
        candidate = as_dict(candidates[0])
        events: list[StreamEvent] = []
        for raw in as_list(as_dict(candidate.get("content")).get("parts")):
            events.extend(self._part(as_dict(raw)))
        reason = candidate.get("finishReason")
        if isinstance(reason, str) and reason:
            self._finish = reason
            detail = candidate.get("finishMessage")
            kind = _ERROR_FINISH.get(reason)
            if kind is not None:
                raise HttpFailure(kind, self._finish_text(reason, detail))
            if reason != "STOP" and detail:
                _LOG.warning("%s", self._finish_text(reason, detail))
        return events

    def end_of_stream(self) -> Iterable[StreamEvent]:
        """The stream closed: complete when a finish reason came, else truncated."""
        if self._finish is None:
            raise protocol_failure("stream ended before a finishReason")
        return [self._done()]

    def _error(self, error: object) -> HttpFailure:
        obj = as_dict(error)
        code = as_int(obj.get("code"))
        if code is not None and code >= HTTPStatus.BAD_REQUEST:  # an HTTP status, as in the error body
            return failure_from_status(code, json.dumps({"error": obj}), self._secrets)
        return failure_from_error_payload(obj, self._secrets)

    def _finish_text(self, reason: str, message: object) -> str:
        detail = redact(message, self._secrets)[:_MAX_FINISH_MESSAGE] if isinstance(message, str) else ""
        return f"Gemini stopped the response ({reason})" + (f": {detail}" if detail else "")

    def _usage(self, usage: JsonObject) -> None:
        prompt = as_int(usage.get("promptTokenCount"))
        candidates = as_int(usage.get("candidatesTokenCount"))
        thoughts = as_int(usage.get("thoughtsTokenCount"))
        if prompt is not None:
            self._input_tokens = prompt
        if candidates is not None or thoughts is not None:
            self._output_tokens = (candidates or 0) + (thoughts or 0)

    def _part(self, part: JsonObject) -> list[StreamEvent]:
        raw_signature = part.get("thoughtSignature")
        signature = raw_signature if isinstance(raw_signature, str) and raw_signature else None
        call = part.get("functionCall")
        if isinstance(call, dict):
            return [self._call(cast("JsonObject", call), signature)]
        text = part.get("text")
        if isinstance(text, str) and part.get("thought") is True:
            return self._thought(text, signature)
        if isinstance(text, str):
            return self._text(text, signature)
        if signature is not None:  # a part kind outside the domain model; keep its signature
            self._add_signature(_SIGNED_EMPTY + signature)
        return []

    def _text(self, text: str, signature: str | None) -> list[StreamEvent]:
        self._close_thought()
        if text:
            self._content.append(text)
        if signature is None:
            self._open_text.append(text)
        else:
            # A signed part keeps its own TEXT block so its signature goes back on it.
            self._close_text()
            if text:
                self._order.append(ContentBlock(BlockKind.TEXT, text=text))
            self._add_signature((_SIGNED_TEXT if text else _SIGNED_EMPTY) + signature)
        return [TextDelta(text)] if text else []

    def _thought(self, text: str, signature: str | None) -> list[StreamEvent]:
        self._close_text()
        if self._thought_index is None:
            self._thought_index = len(self._reasoning)
            self._order.append(ContentBlock(BlockKind.REASONING, self._thought_index))
            self._reasoning.append(ReasoningBlock(""))
        index = self._thought_index
        self._open_thought.append(text)
        if signature is not None:
            self._close_thought()
            self._add_signature(_SIGNED_EMPTY + signature)
        return [ReasoningDelta(text, index=index)] if text else []

    def _call(self, call: JsonObject, signature: str | None) -> StreamEvent:
        name = call.get("name")
        if not isinstance(name, str) or not name:
            raise protocol_failure("functionCall part has no name")
        args = call.get("args")
        if args is not None and not isinstance(args, dict):
            raise protocol_failure("functionCall args is not a JSON object")
        self._close_text()
        self._close_thought()
        ordinal = len(self._calls)
        raw_id = call.get("id")
        call_id = raw_id if isinstance(raw_id, str) and raw_id else f"{self._id_prefix}{ordinal}"
        arguments = json.dumps(args or {})
        self._order.append(ContentBlock(BlockKind.TOOL_CALL, ordinal))
        self._calls.append(ToolCall(call_id, name, arguments, signature))
        return ToolCallDelta(ordinal, id=call_id, name=name, arguments_fragment=arguments)

    def _add_signature(self, signature: str) -> None:
        self._order.append(ContentBlock(BlockKind.REASONING, len(self._reasoning)))
        self._reasoning.append(ReasoningBlock("", signature))

    def _close_text(self) -> None:
        joined = "".join(self._open_text)
        self._open_text = []
        if joined:
            self._order.append(ContentBlock(BlockKind.TEXT, text=joined))

    def _close_thought(self) -> None:
        if self._thought_index is not None:
            self._reasoning[self._thought_index] = ReasoningBlock("".join(self._open_thought))
        self._thought_index = None
        self._open_thought = []

    def _done(self) -> Done:
        self._close_text()
        self._close_thought()
        message = Message.assistant(
            "".join(self._content), tool_calls=tuple(self._calls), reasoning=tuple(self._reasoning)
        )
        if tuple(self._order) != message.ordered_blocks():
            message = replace(message, blocks=tuple(self._order))
        reason = self._finish or "STOP"
        finish = _FINISH_REASONS.get(reason, FinishReason.OTHER)
        if finish == FinishReason.STOP and self._calls:
            finish = FinishReason.TOOL_CALLS
        usage = Usage(self._input_tokens, self._output_tokens)
        if finish == FinishReason.LENGTH and not (message.content or message.tool_calls):
            raise output_limit_failure(usage)
        return Done(message, finish, usage)


# --- Provider ---------------------------------------------------------------------------


class GeminiProvider(ChatProvider):
    """``POST {base_url}/models/{model}:streamGenerateContent?alt=sse``; ``GET {base_url}/models``.

    ``base_url`` is the API version root, e.g. ``https://generativelanguage.googleapis.com/v1beta``.
    The key goes in the ``x-goog-api-key`` header only.
    """

    def __init__(self, config: ProviderConfig) -> None:
        self._config = config
        headers: dict[str, str] = {}
        if config.api_key:
            headers["x-goog-api-key"] = config.api_key
        self._http = HttpClient(config, headers)
        self._windows: dict[str, int] = {}

    def __repr__(self) -> str:
        return f"GeminiProvider(base_url={redact_url(self._config.base_url)!r})"

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        """See ``ChatProvider.stream``."""
        body = build_body(request)
        parser = _GeminiParser(self._http.secrets)
        return stream_events(self._http, self._config, stream_path(request.model), body, parser)

    async def list_models(self) -> tuple[ModelInfo, ...]:
        """See ``ChatProvider.list_models``. Only models that can ``generateContent``."""
        models: list[ModelInfo] = []
        token: str | None = None
        try:
            for _ in range(_MAX_MODEL_PAGES):
                params = {"pageSize": str(_MODELS_PAGE_SIZE)}
                if token is not None:
                    params["pageToken"] = token
                payload = await self._http.get_json("models", params)
                entries = payload.get("models", [])
                if not isinstance(entries, list):
                    raise protocol_failure("model list 'models' is not an array")
                for raw in as_list(entries):
                    info = _model_info(as_dict(raw))
                    if info is not None:
                        models.append(info)
                next_token = payload.get("nextPageToken")
                if isinstance(next_token, str) and next_token:
                    token = next_token
                else:
                    break
        except HttpFailure as failure:
            raise to_provider_error(failure) from None
        return tuple(models)

    async def context_window(self, model: str) -> int | None:
        """See ``ChatProvider.context_window``. The API only gives the limit of the request, which is less.

        An answer is kept: it is a fixed limit of the model.
        """
        if model not in self._windows:
            limit = as_int((await self._http.ask(_resource_path(model))).get("inputTokenLimit"))
            if limit is not None and limit > 0:
                self._windows[model] = limit
        return self._windows.get(model)

    async def aclose(self) -> None:
        """See ``ChatProvider.aclose``."""
        await self._http.aclose()


def _model_info(entry: JsonObject) -> ModelInfo | None:
    name = entry.get("name")
    if not isinstance(name, str) or not name:
        return None
    methods = entry.get("supportedGenerationMethods")
    if isinstance(methods, list) and "generateContent" not in as_list(methods):
        return None  # embedding and other non-chat models
    model_id = name.removeprefix("models/")
    display = entry.get("displayName")
    limit = as_int(entry.get("inputTokenLimit"))
    return ModelInfo(model_id, display if isinstance(display, str) and display else None, limit or None)
