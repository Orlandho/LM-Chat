# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What an error response says about trying again: the wait, and when it is about money."""

from __future__ import annotations

import json

import pytest

from orlandodorival.lm_chat.domain import JsonObject, ProviderErrorKind
from orlandodorival.lm_chat.providers._http import failure_from_error_payload, failure_from_status


def _gemini(delay: str) -> str:
    details = [{"@type": "x/google.rpc.Help"}, {"@type": "x/google.rpc.RetryInfo", "retryDelay": delay}]
    return json.dumps({"error": {"code": 429, "message": "quota", "details": details}})


@pytest.mark.parametrize(
    ("header", "body", "wait"),
    [
        ("37", "{}", 37.0),
        ("0.5", "", 0.5),
        ("0", "{}", 0.0),
        ("Mon, 21 Dec 2026 10:00:00 GMT", "{}", None),
        ("-3", "{}", None),
        ("", _gemini("37s"), 37.0),
        ("", _gemini("37.250s"), 37.25),
        ("5", _gemini("37s"), 5.0),
        ("", _gemini("soon"), None),
        ("", '["error"]', None),
        ("", "not json", None),
    ],
)
def test_the_wait_that_the_server_asks_for(header: str, body: str, wait: float | None) -> None:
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
    assert not failure_from_error_payload(error, ()).retryable  # the same inside a 200 stream


def test_a_plain_rate_limit_inside_a_stream_is_retryable() -> None:
    assert failure_from_error_payload({"type": "rate_limit_error", "message": "Slow down"}, ()).retryable
    assert failure_from_error_payload({"code": "rate_limit_exceeded"}, ()).retryable
