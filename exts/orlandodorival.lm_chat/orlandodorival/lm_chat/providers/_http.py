# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Shared HTTP plumbing for the provider adapters (aiohttp).

Owns the client session, the failure taxonomy of ADR-006 / work piece (a), and secret
redaction. Adapters never see an aiohttp exception: they get ``HttpFailure``. Requests go
through the proxy that the environment names (``_proxy``).
Owner: work piece (a).
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
from collections.abc import AsyncGenerator, Iterable, Mapping
from contextlib import aclosing
from dataclasses import replace
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from http import HTTPStatus
from typing import Any, Protocol, cast
from urllib.parse import urljoin, urlsplit

import aiohttp

from ..domain.errors import ProviderError, ProviderErrorCause, ProviderErrorKind
from ..domain.events import Done, StreamError, StreamEvent, Usage
from ..domain.redaction import redact, url_secrets
from ..domain.values import JsonObject
from ._proxy import Proxy, ProxyError, proxy_for
from ._sse import SseEvent, SseProtocolError, iter_sse
from .base import CUT_OFF, ProviderConfig

_LOG = logging.getLogger(__name__)

_MAX_ERROR_TEXT = 300
_MAX_ERROR_BODY = 64 * 1024
_MAX_JSON_BODY = 8 * 1024 * 1024
ASK_WAIT_S = 3.0

_STATUS_KINDS: dict[int, ProviderErrorKind] = {
    HTTPStatus.UNAUTHORIZED: ProviderErrorKind.AUTH,
    HTTPStatus.PAYMENT_REQUIRED: ProviderErrorKind.AUTH,
    HTTPStatus.FORBIDDEN: ProviderErrorKind.AUTH,
    HTTPStatus.NOT_FOUND: ProviderErrorKind.NOT_FOUND,
    HTTPStatus.TOO_MANY_REQUESTS: ProviderErrorKind.RATE_LIMIT,
    HTTPStatus.REQUEST_TIMEOUT: ProviderErrorKind.TIMEOUT,
    HTTPStatus.GATEWAY_TIMEOUT: ProviderErrorKind.TIMEOUT,
}
_RETRYABLE = frozenset({ProviderErrorKind.RATE_LIMIT, ProviderErrorKind.SERVER, ProviderErrorKind.TIMEOUT})

# These say outright that the request does not fit, so they count whatever the status.
_OVERFLOW_MARKERS = (
    "context_length_exceeded",
    "maximum context length is",
    "prompt is too long",
    "exceeds the context",
    "input is too long",
    # Gemini: "The input token count (N) exceeds the maximum number of tokens allowed (M)."
    # Not in the API reference; wording from errors quoted on Google's developer forum:
    # https://discuss.ai.google.dev/t/70784
    "exceeds the maximum number of tokens allowed",
    # llama.cpp server: "the request exceeds the available context size, try increasing it"; later
    # builds put token counts in it: https://github.com/ggml-org/llama.cpp/issues/17284
    "exceeds the available context size",
    # LM Studio: "The number of tokens to keep from the initial prompt is greater than the context
    # length." https://github.com/zed-industries/zed/issues/33938 and
    # https://github.com/lmstudio-ai/mlx-engine/issues/208
    "greater than the context length",
    # LM Studio too, by memory: no source found, and not seen live.
    "context size has been exceeded",
    # Anthropic: "input length and `max_tokens` exceed context limit: ..."
    # https://github.com/strands-agents/sdk-python/pull/1078
    "exceed context limit",
)
# These only mention it. That is enough when the server refused the request, but a server that
# broke down (5xx) can say them too.
_CONTEXT_MARKERS = (
    *_OVERFLOW_MARKERS,
    "context length",
    "context window",
    "maximum context",
    "too many tokens",
)

# A prompt that a content filter stopped, by ``error.code`` (Azure: ``content_filter``,
# https://learn.microsoft.com/azure/ai-foundry/openai/concepts/content-filter) or by OpenAI's exact
# wording (https://community.openai.com/t/1391512).
_REFUSAL_CODES = ("content_filter", "invalid_prompt")
_REFUSAL_TEXT = "invalid prompt: your prompt was flagged as potentially violating our usage policy"

# LM Studio says with 400, and not with 404, that it does not have the model, or that none is loaded:
# https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/619 (read on 2026-12-30).
_NO_SUCH_MODEL = "model_not_found"

# Gemini answers an invalid key with 400 (https://firebase.google.com/docs/ai-logic/error-codes)
# or 401 (seen live), so the status alone is not enough.
_INVALID_KEY_MARKERS = ("api key not valid", "api_key_invalid")

# A 429 can also mean that a spend cap or the balance is used up; waiting a moment does not
# help then. The codes are from https://platform.claude.com/docs/en/api/errors and
# https://developers.openai.com/api/docs/guides/error-codes. Gemini documents no code for
# it, so the others match the wording.
_MONEY_CODES = (
    "enforced_spend_limit_reached",
    "insufficient_quota",
    "credit_balance_exhausted",
    "spend_limit_exceeded",
    "organization_usage_limit_exceeded",
    # Anthropic, 400: "Your credit balance is too low to access the Anthropic API."
    "credit balance is too low",
)
# A server that does not accept a request can quote it, with what the user wrote. So these count only where
# the request itself was fine.
_MONEY_MARKERS = (
    "spend cap",
    "spending cap",
    "spend limit",
    "spending limit",
    "credit balance",
    "prepaid credits",
    "prepayment credits",
)

# The model cannot call tools, and every message of LM Chat offers some. Nobody has a code for it, so these
# match the wording: Ollama, 400, "... does not support tools"; Gemini and Vertex AI, 400, "Function calling
# is not enabled for ..." and "... does not support function calling"; OpenRouter, 404, "No endpoints found
# that support tool use" and "... that support the provided 'tool_choice' value"
# (https://github.com/BerriAI/litellm/issues/61835); vLLM, 400, '"auto" tool choice requires
# --enable-auto-tool-choice ...' (https://github.com/anomalyco/opencode/issues/35432). Read on 2026-12-30.
_NO_TOOLS_MARKERS = (
    "does not support tool",
    "does not support function call",
    "function calling is not enabled",
    "found that support tool use",
    "support the provided 'tool_choice'",
    "requires --enable-auto-tool-choice",
)
_MAY_BE_ABOUT_TOOLS = (ProviderErrorKind.BAD_REQUEST, ProviderErrorKind.NOT_FOUND)
# OpenAI knows the key, and the key may not do this. Its code is ``missing_scope``, and the text "Missing
# scopes: api.model.read". It comes with 401 or with 403 (https://community.openai.com/t/760242 and
# https://community.openai.com/t/1371602, read on 2026-12-31).
_NOT_ALLOWED_MARKERS = ("missing_scope", "missing scopes:")
_ENDED = "stream ended before"  # the adapters say it of bytes that end without the end of the answer
_STATUS = re.compile(r"[45][0-9]{2}")  # some servers put the HTTP status in ``error.code``
_SECONDS = re.compile(r"[0-9]{1,6}(?:\.[0-9]{1,9})?")


class HttpFailure(Exception):
    """A failed HTTP exchange, already normalized and free of secrets."""

    def __init__(
        self,
        kind: ProviderErrorKind,
        message: str,
        *,
        status: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.status = status
        self.retryable = retryable
        self.usage: Usage | None = None  # set by a parser that rejects a finished response
        self.retry_after_s: float | None = None
        self.cause: ProviderErrorCause | None = None


def protocol_failure(message: str) -> HttpFailure:
    """Build the failure for malformed SSE or JSON."""
    return HttpFailure(ProviderErrorKind.PROTOCOL, message)


def output_limit_failure(usage: Usage | None) -> HttpFailure:
    """Build the failure for a response that hit the output limit with no text and no tool call.

    ``usage`` is what the response used: it is billed all the same.
    """
    text = "the response reached the output token limit (max_tokens) before any answer; thinking counts too"
    failure = HttpFailure(ProviderErrorKind.OUTPUT_LIMIT, text)
    failure.usage = usage
    return failure


def to_stream_error(failure: HttpFailure) -> StreamError:
    """Convert a failure into the terminal stream event."""
    return StreamError(
        failure.kind,
        failure.message,
        status=failure.status,
        retryable=failure.retryable,
        usage=failure.usage,
        retry_after_s=failure.retry_after_s,
        cause=failure.cause,
    )


def to_provider_error(failure: HttpFailure) -> ProviderError:
    """Convert a failure into the exception raised by ``list_models``."""
    return ProviderError(
        failure.kind,
        failure.message,
        status=failure.status,
        retryable=failure.retryable,
        cause=failure.cause,
    )


def parse_event_json(data: str) -> JsonObject:
    """Parse the ``data`` of one SSE event as a JSON object.

    Raises:
        HttpFailure: PROTOCOL failure when it is not a JSON object.
    """
    try:
        parsed: object = json.loads(data)
    except (ValueError, RecursionError):  # RecursionError: nested too deeply
        raise protocol_failure("stream event is not valid JSON") from None
    if not isinstance(parsed, dict):
        raise protocol_failure("stream event is not a JSON object")
    return cast("JsonObject", parsed)


def as_dict(value: object) -> JsonObject:
    """Return ``value`` when it is a JSON object, else an empty dict."""
    return cast("JsonObject", value) if isinstance(value, dict) else {}


def as_list(value: object) -> list[object]:
    """Return ``value`` when it is a JSON array, else an empty list."""
    return cast("list[object]", value) if isinstance(value, list) else []


def as_int(value: object) -> int | None:
    """Return ``value`` when it is a real int (not a bool), else None."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def failure_from_error_payload(error: object, secrets: tuple[str, ...]) -> HttpFailure:
    """Classify an error object sent inside a 200 stream (both wire formats).

    Anthropic: https://platform.claude.com/docs/en/api/errors (``error.type`` values).
    OpenAI-style servers send ``{"error": {"message", "type", "code"}}``, and LM Studio can
    send ``{"error": "<text>"}``.
    """
    obj = as_dict(error)
    raw_type = obj.get("type")
    raw_code = obj.get("code")
    label = f"{raw_type or ''} {raw_code or ''}".lower()
    status = int(str(raw_code)) if _STATUS.fullmatch(str(raw_code)) else 0
    broken = status >= HTTPStatus.INTERNAL_SERVER_ERROR
    broken = broken or any(w in label for w in ("overloaded", "api_error", "server_error"))
    text = redact(_message_of(error), secrets)[:_MAX_ERROR_TEXT]
    if looks_like_invalid_key(f"{label} {text}"):
        kind, retryable = ProviderErrorKind.AUTH, False
    elif looks_like_refusal(error):
        kind, retryable = ProviderErrorKind.REFUSAL, False
    elif "rate_limit" in label or status == HTTPStatus.TOO_MANY_REQUESTS:
        # Before the next one: "too many tokens per minute" is not about the context.
        kind, retryable = ProviderErrorKind.RATE_LIMIT, True
    elif looks_like_context_overflow(f"{label} {text}", outright=broken):
        kind, retryable = ProviderErrorKind.CONTEXT_LENGTH, False
    elif any(w in label for w in ("authentication", "permission", "invalid_api_key", "billing")):
        kind, retryable = ProviderErrorKind.AUTH, False
    elif "not_found" in label:
        kind, retryable = ProviderErrorKind.NOT_FOUND, False
    elif "invalid_request" in label or "request_too_large" in label:
        kind, retryable = ProviderErrorKind.BAD_REQUEST, False
    elif "timeout" in label:
        kind, retryable = ProviderErrorKind.TIMEOUT, True
    elif broken:
        kind, retryable = ProviderErrorKind.SERVER, True
    else:
        kind, retryable = ProviderErrorKind.UNKNOWN, False
    cause = _cause(kind, json.dumps(obj))
    retryable = retryable and cause is not ProviderErrorCause.NO_CREDIT
    failure = HttpFailure(kind, text or "the server reported an error mid-stream", retryable=retryable)
    failure.cause = cause
    return failure


def secrets_of(config: ProviderConfig) -> tuple[str, ...]:
    """Values that must never appear in messages, logs or events."""
    values = [config.api_key, *(v for _, v in config.extra_headers), *url_secrets(config.base_url)]
    return tuple(v for v in values if v)


def looks_like_context_overflow(text: str, *, outright: bool = False) -> bool:
    """True when an error body says the prompt exceeded the context window.

    ``outright``: a mere mention of the context window does not count.
    """
    lowered = text.lower()
    return any(marker in lowered for marker in (_OVERFLOW_MARKERS if outright else _CONTEXT_MARKERS))


def looks_like_refusal(error: object) -> bool:
    """True when the ``error`` of a body says that a content filter stopped the prompt."""
    return as_dict(error).get("code") in _REFUSAL_CODES or _REFUSAL_TEXT in _message_of(error).lower()


def looks_like_invalid_key(text: str) -> bool:
    """True when an error body says the API key itself was rejected."""
    lowered = text.lower()
    return any(marker in lowered for marker in _INVALID_KEY_MARKERS)


def _cause(kind: ProviderErrorKind, body: str) -> ProviderErrorCause | None:
    """What an error body says beyond ``kind`` (``ProviderErrorCause``)."""
    lowered = body.lower()
    words = _MONEY_CODES if kind is ProviderErrorKind.BAD_REQUEST else (*_MONEY_CODES, *_MONEY_MARKERS)
    if any(marker in lowered for marker in words):
        return ProviderErrorCause.NO_CREDIT
    if kind is ProviderErrorKind.AUTH and any(marker in lowered for marker in _NOT_ALLOWED_MARKERS):
        return ProviderErrorCause.NOT_ALLOWED
    if kind in _MAY_BE_ABOUT_TOOLS and any(marker in lowered for marker in _NO_TOOLS_MARKERS):
        return ProviderErrorCause.NO_TOOLS
    return None


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _seconds_until(date: str) -> float | None:
    """The whole seconds until an HTTP date, rounded up. None for a past date or text that is not a date."""
    try:
        when = parsedate_to_datetime(date)
    except (ValueError, OverflowError):
        return None
    if when.tzinfo is None:  # the old asctime format has no zone; HTTP dates are in UTC
        when = when.replace(tzinfo=UTC)
    seconds = math.ceil((when - _utc_now()).total_seconds())
    return float(seconds) if seconds > 0 else None


def _retry_after(header: str, body: str) -> float | None:
    """The wait in seconds from ``Retry-After``, or from a ``google.rpc.RetryInfo`` in a Gemini body.

    That one looks like ``"retryDelay": "37s"``. The header holds seconds or a date.
    """
    if _SECONDS.fullmatch(header):
        return float(header)
    wait = _seconds_until(header)
    if wait is not None:
        return wait
    try:
        parsed: object = json.loads(body)
    except (ValueError, RecursionError):
        return None
    for detail in as_list(as_dict(as_dict(parsed).get("error")).get("details")):
        delay = as_dict(detail).get("retryDelay")
        if isinstance(delay, str) and delay.endswith("s") and _SECONDS.fullmatch(delay[:-1]):
            return float(delay[:-1])
    return None


def failure_from_status(
    status: int,
    body: str,
    secrets: tuple[str, ...],
    retry_after: str = "",
    should_retry: str = "",
) -> HttpFailure:
    """Classify a non-2xx response (table in the work breakdown, piece (a)).

    ``retry_after`` and ``should_retry`` are the ``Retry-After`` and ``x-should-retry``
    headers. The wait also goes into the message; "false" means no retry.
    """
    if status < HTTPStatus.BAD_REQUEST:  # a redirect; its body can hold a full URL, so it is not shown
        text = f"HTTP {status}: the server sent a redirect, which is not followed; check the base URL"
        return HttpFailure(ProviderErrorKind.UNKNOWN, text, status=status)
    # LMCHAT-20: redact first, then cut. Cutting first left the start of a secret that
    # straddled the cut, where ``redact`` could no longer find it.
    detail = redact(_error_text(body), secrets)[:_MAX_ERROR_TEXT]
    suffix = f": {detail}" if detail else ""
    kind = ProviderErrorKind.AUTH if looks_like_invalid_key(body) else _STATUS_KINDS.get(status)
    if kind is None:
        broken = status >= HTTPStatus.INTERNAL_SERVER_ERROR  # includes Anthropic 529 (overloaded)
        if status == HTTPStatus.BAD_REQUEST and looks_like_refusal(_error_in(body)):
            kind = ProviderErrorKind.REFUSAL
        elif status == HTTPStatus.BAD_REQUEST and as_dict(_error_in(body)).get("code") == _NO_SUCH_MODEL:
            kind = ProviderErrorKind.NOT_FOUND
        elif looks_like_context_overflow(_blamed_part(body) if broken else body, outright=broken):
            # With a 5xx too: LM Studio can wrap this error in a 500, which would be sent again as it
            # is and fail again (a third party says so: https://kingy.ai/ai-fix-finder/fix-lmstudio-context-500/).
            kind = ProviderErrorKind.CONTEXT_LENGTH
        else:
            kind = ProviderErrorKind.SERVER if broken else ProviderErrorKind.BAD_REQUEST
    cause = ProviderErrorCause.NO_CREDIT if status == HTTPStatus.PAYMENT_REQUIRED else _cause(kind, body)
    may_retry = should_retry.lower() != "false" and cause is not ProviderErrorCause.NO_CREDIT
    wait = _retry_after(retry_after, body)
    note = "" if wait is None else f" (retry after {wait:g} s)"
    retryable = kind in _RETRYABLE and may_retry
    failure = HttpFailure(kind, f"HTTP {status}{note}{suffix}", status=status, retryable=retryable)
    failure.retry_after_s, failure.cause = wait, cause
    return failure


def failure_from_exception(
    exc: BaseException, config: ProviderConfig, proxy: Proxy | None = None
) -> HttpFailure:
    """Classify a transport exception. ``CancelledError`` must not reach this."""
    _forget_frames(exc)
    if isinstance(exc, aiohttp.InvalidURL):  # before ``_endpoint``, which may not be able to parse it either
        return HttpFailure(ProviderErrorKind.NETWORK, "the base URL is not a valid URL; check it")
    where = _endpoint(config)
    if proxy is not None:
        if isinstance(exc, aiohttp.ClientHttpProxyError):  # its answer to the request for a tunnel
            return _proxy_refusal(exc.status, config, proxy)
        if isinstance(exc, aiohttp.ClientProxyConnectionError):
            where = proxy.name
        else:
            where = f"{where} through {proxy.name}"
    if isinstance(exc, TimeoutError):  # asyncio.TimeoutError is TimeoutError on 3.11+
        return HttpFailure(ProviderErrorKind.TIMEOUT, f"request to {where} timed out", retryable=True)
    if isinstance(exc, aiohttp.ClientError):
        return HttpFailure(
            ProviderErrorKind.NETWORK,
            f"cannot reach {where} ({type(exc).__name__})",
            retryable=True,
        )
    return HttpFailure(ProviderErrorKind.UNKNOWN, f"unexpected {type(exc).__name__} talking to {where}")


def _proxy_refusal(status: int, config: ProviderConfig, proxy: Proxy) -> HttpFailure:
    """The proxy answered instead of the server. A 5xx can pass, as one of the server's can."""
    if status == HTTPStatus.PROXY_AUTHENTICATION_REQUIRED:
        text = f"{proxy.name} asks for a user and a password, or does not accept the ones in its address"
    else:
        text = f"{proxy.name} did not connect to {_endpoint(config)}"
    retryable = status >= HTTPStatus.INTERNAL_SERVER_ERROR
    return HttpFailure(
        ProviderErrorKind.NETWORK, f"{text} (HTTP {status})", status=status, retryable=retryable
    )


def _forget_frames(exc: BaseException) -> None:
    """Let go of the frames behind ``exc``; nobody logs its traceback.

    When a connection is refused or lost, code under aiohttp keeps the exception in a variable of a
    frame, or in an object that a frame holds, and the exception keeps that frame. A frame also keeps
    its callers, so that circle would hold the whole extension until Python's garbage collector runs,
    and Kit logs that an extension which was just turned off is still in memory.
    """
    seen: set[int] = set()
    link: BaseException | None = exc
    while link is not None and id(link) not in seen:
        seen.add(id(link))
        link.__traceback__ = None
        link = link.__cause__ or link.__context__


def _endpoint(config: ProviderConfig) -> str:
    """Host and port only: never userinfo, path or query."""
    parts = urlsplit(config.base_url)
    host = parts.hostname or "?"
    try:
        port = parts.port
    except ValueError:
        port = None
    return f"{host}:{port}" if port else host


def _error_text(body: str) -> str:
    """Pick the human message out of an error body; fall back to the whole body.

    Not cut here: the caller redacts secrets before it cuts the text.
    """
    body = body.strip()
    if not body:
        return ""
    try:
        parsed: object = json.loads(body)
    except (ValueError, RecursionError):
        return body
    message = _message_in(parsed)
    return message if message else body


def _blamed_part(body: str) -> str:
    """The ``error`` and the message of an error body, without the rest: it can repeat the request."""
    return f"{json.dumps(_error_in(body))} {_error_text(body)}"


def _message_in(parsed: object) -> str:
    obj = as_dict(parsed)
    return _message_of(obj.get("error")) or _message_of(obj)


def _message_of(error: object) -> str:
    """The text of an ``error``, which is an object with a ``message`` or the text itself."""
    message = error if isinstance(error, str) else as_dict(error).get("message")
    return message if isinstance(message, str) else ""


def _error_in(body: str) -> object:
    """The ``error`` of a JSON body; None when there is none."""
    try:
        return as_dict(json.loads(body)).get("error")
    except (ValueError, RecursionError):
        return None


class HttpClient:
    """Lazily created aiohttp session bound to one ``ProviderConfig``.

    Redirects are not followed: aiohttp would send the keys in custom headers (``x-api-key``)
    to the new host too, and turn a POST into a GET after a 302.
    """

    def __init__(self, config: ProviderConfig, default_headers: Mapping[str, str]) -> None:
        self._config = config
        self._proxy: Proxy | None = None
        self._proxy_problem = ""
        try:
            self._proxy = proxy_for(config.base_url)
        except ProxyError as exc:  # told by each request: creating a provider does not fail
            self._proxy_problem = str(exc)
        self._secrets = (*secrets_of(config), *(self._proxy.secrets if self._proxy is not None else ()))
        self._headers = {**default_headers, **dict(config.extra_headers)}
        self._session: aiohttp.ClientSession | None = None
        self._generation = 0
        self._open: set[aiohttp.ClientResponse] = set()

    @property
    def generation(self) -> int:
        """Incremented each time ``aclose`` closes a live session."""
        return self._generation

    @property
    def secrets(self) -> tuple[str, ...]:
        """Secret values to scrub from any text built from server output."""
        return self._secrets

    def url(self, path: str) -> str:
        """Join ``path`` to the configured base URL. "../" goes up from its last part."""
        base = f"{self._config.base_url.rstrip('/')}/"
        return urljoin(base, path) if path.startswith("../") else base + path.lstrip("/")

    def _routed(self, headers: dict[str, str]) -> dict[str, Any]:
        """The arguments of a request with ``headers``: those, and the proxy if there is one.

        Raises:
            HttpFailure: the environment names a proxy that cannot be used.
        """
        if self._proxy_problem:
            raise HttpFailure(ProviderErrorKind.NETWORK, self._proxy_problem)
        proxy = self._proxy
        if proxy is None:
            return {"headers": headers}
        return {
            "headers": {**headers, **proxy.request_headers},
            "proxy": proxy.url,
            "proxy_headers": proxy.connect_headers,
        }

    def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    async def open_stream(self, path: str, body: Mapping[str, Any]) -> aiohttp.ClientResponse:
        """POST ``body`` as JSON and return the open 2xx response.

        The caller owns the response and must ``release()`` it. ``sock_read`` bounds
        the wait for the first byte and the silence between chunks; a long answer is
        not cut off while data keeps flowing.

        Raises:
            HttpFailure: transport failure or a non-2xx status.
        """
        timeout = aiohttp.ClientTimeout(
            total=None,
            connect=self._config.connect_timeout_s,
            sock_read=self._config.request_timeout_s,
        )
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream", **self._headers}
        routed = self._routed(headers)
        try:
            response = await self._get_session().post(
                self.url(path),
                data=json.dumps(body),
                timeout=timeout,
                allow_redirects=False,
                **routed,
            )
        except Exception as exc:
            raise failure_from_exception(exc, self._config, self._proxy) from None
        if response.status >= HTTPStatus.MULTIPLE_CHOICES:
            try:
                raise await self._status_failure(response)
            finally:
                response.release()
        _LOG.debug("POST %s -> %d", path, response.status)
        self._open.add(response)
        return response

    def forget(self, response: aiohttp.ClientResponse) -> None:
        """Stop tracking a response the caller has finished with."""
        self._open.discard(response)

    async def get_json(self, path: str, params: Mapping[str, str] | None = None) -> JsonObject:
        """GET ``path`` and return the JSON object body.

        Raises:
            HttpFailure: transport failure, non-2xx status, or a body that is not a JSON object.
        """
        return await self._json("GET", path, params=params)

    async def post_json(self, path: str, body: JsonObject) -> JsonObject:
        """POST ``body`` as JSON and return the JSON object that comes back whole. Raises as ``get_json``."""
        return await self._json("POST", path, data=json.dumps(body))

    async def _json(
        self, method: str, path: str, params: Mapping[str, str] | None = None, data: str | None = None
    ) -> JsonObject:
        timeout = aiohttp.ClientTimeout(
            total=self._config.request_timeout_s, connect=self._config.connect_timeout_s
        )
        content_type = {} if data is None else {"Content-Type": "application/json"}
        headers = {**content_type, "Accept": "application/json", **self._headers}
        routed = self._routed(headers)
        try:
            async with self._get_session().request(
                method,
                self.url(path),
                params=params,
                data=data,
                timeout=timeout,
                allow_redirects=False,
                **routed,
            ) as response:
                if response.status >= HTTPStatus.MULTIPLE_CHOICES:
                    raise await self._status_failure(response)
                raw, truncated = await _read_capped(response, _MAX_JSON_BODY)
        except HttpFailure:
            raise
        except Exception as exc:
            raise failure_from_exception(exc, self._config, self._proxy) from None
        if truncated:
            raise protocol_failure("response body is too large")
        try:
            parsed: object = json.loads(raw)
        except (ValueError, RecursionError):
            raise protocol_failure("response is not valid JSON") from None
        if not isinstance(parsed, dict):
            raise protocol_failure("response is not a JSON object")
        return cast("JsonObject", parsed)

    async def ask(self, path: str) -> JsonObject:
        """The JSON object at ``path``, or an empty one if it does not come within ``ASK_WAIT_S``.

        For what is good to know but not worth an error, while the user waits.
        """
        try:
            async with asyncio.timeout(ASK_WAIT_S):
                return await self.get_json(path)
        except (HttpFailure, TimeoutError):
            return {}

    async def _status_failure(self, response: aiohttp.ClientResponse) -> HttpFailure:
        if self._proxy is not None and response.status == HTTPStatus.PROXY_AUTHENTICATION_REQUIRED:
            return _proxy_refusal(response.status, self._config, self._proxy)
        try:
            raw, _ = await _read_capped(response, _MAX_ERROR_BODY)
            text = raw.decode("utf-8", errors="replace")
        except (aiohttp.ClientError, TimeoutError):
            text = ""
        retry_after = response.headers.get("Retry-After", "")
        should_retry = response.headers.get("x-should-retry", "")
        return failure_from_status(response.status, text, self._secrets, retry_after, should_retry)

    async def aclose(self) -> None:
        """Close the session. Idempotent."""
        session, self._session = self._session, None
        if session is not None:
            self._generation += 1
            # Closing the session alone does not end a read that is waiting for data.
            for response in list(self._open):
                response.close()
            self._open.clear()
            await session.close()


class StreamParser(Protocol):
    """Wire-format state machine that turns SSE events into stream events."""

    def feed(self, event: SseEvent) -> Iterable[StreamEvent]:
        """Consume one SSE event. Yield display deltas, then a terminal event when the stream is over.

        Raises:
            HttpFailure: the event is malformed.
        """
        ...

    def end_of_stream(self) -> Iterable[StreamEvent]:
        """Called when the bytes end without a terminal event; must yield exactly one."""
        ...


async def stream_events(
    http: HttpClient, config: ProviderConfig, path: str, body: Mapping[str, Any], parser: StreamParser
) -> AsyncGenerator[StreamEvent, None]:
    """Run one streaming request and yield events, ending with exactly one terminal event.

    Never raises for transport or protocol failures (they become ``StreamError``);
    ``CancelledError`` and early close release the connection and propagate.
    """
    response: aiohttp.ClientResponse | None = None
    fully_read = began = False
    generation = http.generation
    try:
        response = await http.open_stream(path, body)
        began = response.content_type == "text/event-stream"  # else it may be no server of models
        async with aclosing(iter_sse(response.content.iter_any())) as events:
            async for sse in events:
                began = True
                for event in parser.feed(sse):
                    yield event
                    if isinstance(event, Done | StreamError):
                        return
        fully_read = True
        for event in parser.end_of_stream():
            yield event
    except Exception as exc:
        if http.generation != generation:
            yield StreamError(ProviderErrorKind.NETWORK, "the provider was closed during the request")
        else:
            error = to_stream_error(_failure_of(exc, config))
            lost = began and (_ENDED in error.message or not isinstance(exc, HttpFailure | SseProtocolError))
            yield _cut_off(error) if lost else error
    finally:
        if response is not None:
            http.forget(response)
            if fully_read:
                response.release()
            else:
                response.close()


def _cut_off(error: StreamError) -> StreamError:
    """``error``, which ended an answer that had begun, with words that say so (``was_cut_off``)."""
    return replace(error, message=f"{CUT_OFF}: {error.message}")


def _failure_of(exc: Exception, config: ProviderConfig) -> HttpFailure:
    if isinstance(exc, HttpFailure):
        return exc
    if isinstance(exc, SseProtocolError):
        return protocol_failure(str(exc))
    return failure_from_exception(exc, config)


async def _read_capped(response: aiohttp.ClientResponse, limit: int) -> tuple[bytes, bool]:
    """Read the body up to ``limit`` bytes. Returns the bytes and whether more remained."""
    parts: list[bytes] = []
    size = 0
    async for chunk in response.content.iter_any():
        size += len(chunk)
        parts.append(chunk)
        if size > limit:
            return b"".join(parts)[:limit], True
    return b"".join(parts), False
