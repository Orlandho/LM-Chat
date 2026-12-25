# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""When a failed provider request is sent again, after what wait, and when with less in it.

Only an answer of the server that says "not now" is retried: a rate limit, an overload or
another temporary server error. A lost connection or a timeout on this side is not: the
server may still be working on (and billing) the request. The caller makes sure that the
failed request had no output.
"""

from __future__ import annotations

from ..domain.errors import ProviderErrorKind
from ..domain.events import StreamError
from ..providers.base import ChatRequest

# Used when the server names no wait; one entry per retry.
RETRY_DELAYS_S = (2.0, 8.0)
MAX_RETRIES = len(RETRY_DELAYS_S)
# A longer wait is left to the user, who sees it in the error.
MAX_RETRY_WAIT_S = 60.0


def retry_delay(error: StreamError, retry: int) -> float | None:
    """Seconds to wait before retry number ``retry`` (from 1), or None when there is none."""
    from_server = error.status is not None or error.kind in (
        ProviderErrorKind.RATE_LIMIT,
        ProviderErrorKind.SERVER,
    )
    if retry > MAX_RETRIES or not (error.retryable and from_server):
        return None
    if error.retry_after_s is None:
        return RETRY_DELAYS_S[retry - 1]
    return error.retry_after_s if error.retry_after_s <= MAX_RETRY_WAIT_S else None


def refuses_temperature(error: StreamError, request: ChatRequest) -> bool:
    """Whether ``request`` may be accepted without its temperature: many models that think take none.

    No API has a code for that. OpenAI's text is "Unsupported value: 'temperature' does not support ...".
    """
    is_refused = error.kind is ProviderErrorKind.BAD_REQUEST and "temperature" in error.message.lower()
    return is_refused and request.temperature is not None
