# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What an error response says about trying again: the wait, and when it is about money.

Also the words that must not turn an error into another one (LMCHAT-84).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from orlandodorival.lm_chat.domain import JsonObject, JsonValue, ProviderErrorCause, ProviderErrorKind
from orlandodorival.lm_chat.providers import _http
from orlandodorival.lm_chat.providers._http import (
    failure_from_error_payload,
    failure_from_status,
    to_provider_error,
    to_stream_error,
)

NOW = datetime(2026, 12, 21, 9, 59, 29, 500_000, tzinfo=UTC)


def _gemini(delay: str) -> str:
    details = [{"@type": "x/google.rpc.Help"}, {"@type": "x/google.rpc.RetryInfo", "retryDelay": delay}]
    return json.dumps({"error": {"code": 429, "message": "quota", "details": details}})


@pytest.mark.parametrize(
    ("header", "body", "wait"),
    [
        ("37", "{}", 37.0),
        ("0.5", "", 0.5),
        ("0", "{}", 0.0),
        ("Mon, 21 Dec 2026 10:00:00 GMT", "{}", 31.0),  # 30.5 s, rounded up
        ("Mon, 21 Dec 2026 11:00:00 +0100", "{}", 31.0),
        ("Monday, 21-Dec-26 10:00:00 GMT", "{}", 31.0),
        ("Mon Dec 21 10:00:00 2026", "{}", 31.0),  # no zone: UTC
        ("Mon, 21 Dec 2026 10:00:00 GMT", _gemini("37s"), 31.0),
        ("Mon, 21 Dec 2026 09:59:29 GMT", "{}", None),  # in the past
        ("Sun Nov  6 08:49:37 1994", "{}", None),
        ("Sun Nov  6 08:49:37 1994", _gemini("37s"), 37.0),
        ("Mon, 32 Dec 2026 10:00:00 GMT", "{}", None),
        ("Mon, 21 Dec 2026 10:00:00 +99999999999999", "{}", None),
        ("tomorrow", "{}", None),
        ("-3", "{}", None),
        ("", _gemini("37s"), 37.0),
        ("", _gemini("37.250s"), 37.25),
        ("5", _gemini("37s"), 5.0),
        ("", _gemini("soon"), None),
        ("", '["error"]', None),
        ("", "not json", None),
    ],
)
def test_the_wait_that_the_server_asks_for(
    monkeypatch: pytest.MonkeyPatch, header: str, body: str, wait: float | None
) -> None:
    monkeypatch.setattr(_http, "_utc_now", lambda: NOW)
    failure = failure_from_status(429, body, (), header)
    assert failure.retry_after_s == wait
    assert ("retry after" in failure.message) == (wait is not None)
    assert failure.retryable


@pytest.mark.parametrize(
    "error",
    [
        {"type": "rate_limit_error", "details": {"error_code": "enforced_spend_limit_reached"}},
        {"type": "insufficient_quota", "code": "credit_balance_exhausted", "message": "rate_limit"},
        {"type": "insufficient_quota", "code": "insufficient_quota"},
        {"type": "rate_limit_error", "code": "organization_spend_limit_exceeded"},
        {"type": "rate_limit_error", "code": "project_spend_limit_exceeded"},
        {"type": "rate_limit_error", "code": "api_key_spend_limit_exceeded"},
        {"type": "rate_limit_error", "code": "organization_usage_limit_exceeded"},
        {"status": "RESOURCE_EXHAUSTED", "message": "Your project has exceeded its monthly spending cap."},
        {"status": "RESOURCE_EXHAUSTED", "message": "Your prepayment credits are depleted."},
        {"type": "rate_limit_error", "message": "Your credit balance is too low"},
    ],
)
def test_a_spend_cap_or_an_empty_balance_is_never_retryable(error: JsonObject) -> None:
    failure = failure_from_status(429, json.dumps({"error": error}), ())
    assert (failure.kind, failure.retryable) == (ProviderErrorKind.RATE_LIMIT, False)
    in_a_stream = failure_from_error_payload(error, ())
    assert not in_a_stream.retryable
    for found in (failure, in_a_stream):
        assert to_stream_error(found).cause is ProviderErrorCause.NO_CREDIT
        assert to_provider_error(found).cause is ProviderErrorCause.NO_CREDIT


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (402, {"message": "Insufficient Balance"}),
        (
            400,
            {"type": "invalid_request_error", "message": "Your credit balance is too low to use it"},
        ),
    ],
)
def test_an_empty_balance_has_its_cause_with_any_status(status: int, error: JsonObject) -> None:
    failure = failure_from_status(status, json.dumps({"error": error}), ())
    assert (failure.cause, failure.retryable) == (ProviderErrorCause.NO_CREDIT, False)


@pytest.mark.parametrize("status", [401, 403])
def test_a_key_that_may_not_do_this_has_that_cause(status: int) -> None:
    """LMCHAT-167. OpenAI says it with either status, and another key is not what is missing."""
    error = {"message": "You have insufficient permissions for this operation.", "code": "missing_scope"}
    failure = failure_from_status(status, json.dumps({"error": error}), ())
    assert (failure.kind, failure.cause) == (ProviderErrorKind.AUTH, ProviderErrorCause.NOT_ALLOWED)


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (400, "registry.ollama.ai/library/gemma:2b does not support tools"),
        (400, "Function calling is not enabled for models/gemma-3-27b-it"),
        (404, 'No endpoints found that support tool use. Try disabling "apply_scene_ops".'),
        (404, "No endpoints found that support the provided 'tool_choice' value."),
        (400, '"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set'),
    ],
)
def test_a_model_that_cannot_use_tools_has_that_cause(status: int, message: str) -> None:
    """LMCHAT-167. The request is right, and another model helps."""
    failure = failure_from_status(status, json.dumps({"error": {"message": message}}), ())
    assert failure.cause is ProviderErrorCause.NO_TOOLS


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (400, "invalid schema for tool apply_scene_ops"),
        (404, "The model gemma does not exist"),
        (400, "Invalid 'messages[1].content': 'Draw the spending limit and the credit balance'"),
        (400, "Unknown name: 'missing scopes: none'"),
        (401, "Incorrect API key provided"),
        (500, "gemma:2b does not support tools"),  # the server broke: nobody knows what is so
    ],
)
def test_other_errors_have_no_cause(status: int, message: str) -> None:
    assert failure_from_status(status, json.dumps({"error": {"message": message}}), ()).cause is None


def test_a_plain_rate_limit_inside_a_stream_is_retryable() -> None:
    assert failure_from_error_payload({"type": "rate_limit_error", "message": "Slow down"}, ()).retryable
    assert failure_from_error_payload({"code": "rate_limit_exceeded"}, ()).retryable


@pytest.mark.parametrize(
    ("status", "message", "kind"),
    [
        (500, "context canceled", ProviderErrorKind.SERVER),
        (500, "failed to allocate the context window", ProviderErrorKind.SERVER),
        (503, "still loading the model with a context length of 8192", ProviderErrorKind.SERVER),
        (500, "too many tokens in flight", ProviderErrorKind.SERVER),
        (429, "too many tokens per minute", ProviderErrorKind.RATE_LIMIT),
    ],
)
def test_a_mention_of_the_context_or_of_tokens_is_not_an_overflow(
    status: int, message: str, kind: ProviderErrorKind
) -> None:
    failure = failure_from_status(status, json.dumps({"error": {"message": message}}), ())
    assert (failure.kind, failure.retryable) == (kind, True)


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        ({"type": "rate_limit_error", "message": "too many tokens per minute"}, ProviderErrorKind.RATE_LIMIT),
        ({"code": 429, "message": "too many tokens per minute"}, ProviderErrorKind.RATE_LIMIT),
        ({"code": "429", "message": "too many tokens per minute"}, ProviderErrorKind.RATE_LIMIT),
        ({"type": "overloaded_error", "message": "too many tokens in flight"}, ProviderErrorKind.SERVER),
        ({"type": "server_error", "message": "no memory for the context window"}, ProviderErrorKind.SERVER),
        ({"code": 503, "message": "loading, context length 8192"}, ProviderErrorKind.SERVER),
    ],
)
def test_a_temporary_error_inside_a_stream_is_not_an_overflow(
    error: JsonObject, kind: ProviderErrorKind
) -> None:
    failure = failure_from_error_payload(error, ())
    assert (failure.kind, failure.retryable) == (kind, True)


def test_a_server_error_that_repeats_the_request_or_names_a_filter_is_still_temporary() -> None:
    echo = {"error": {"message": "bad gateway"}, "request": {"content": "why is my prompt is too long?"}}
    filtered = {"error": {"code": "content_filter", "message": "the filter did not answer"}}
    for body in (echo, filtered):
        failure = failure_from_status(502, json.dumps(body), ())
        assert (failure.kind, failure.retryable) == (ProviderErrorKind.SERVER, True)
    for field in ("code", "type"):
        coded = {"error": {field: "context_length_exceeded", "message": "see the log"}}
        failure = failure_from_status(500, json.dumps(coded), ())
        assert (failure.kind, failure.retryable) == (ProviderErrorKind.CONTEXT_LENGTH, False)


@pytest.mark.parametrize(
    "error",
    [
        {"code": "invalid_value", "message": "content_filter is not a valid field"},
        {"code": 400, "message": "Invalid prompt: the messages must alternate"},
        {"type": "content_filter", "message": "no such option"},
        "usage policy",
    ],
)
def test_loose_words_about_a_filter_are_not_a_refusal(error: JsonValue) -> None:
    assert failure_from_status(400, json.dumps({"error": error}), ()).kind is ProviderErrorKind.BAD_REQUEST
    assert failure_from_error_payload(error, ()).kind is ProviderErrorKind.UNKNOWN
