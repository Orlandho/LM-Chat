# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""A ``ChatProvider`` wrapper that measures each request and enforces the budgets.

It caps ``max_output_tokens`` per request, refuses a request whose worst case would go
over the run's cost cap, and rewrites the fixture's absolute path to its file name, so
that no local path (and user name) is sent or recorded and requests are the same on
every machine.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from dataclasses import dataclass, replace
from http import HTTPStatus
from pathlib import Path

from orlandodorival.lm_chat.domain.errors import ProviderErrorKind
from orlandodorival.lm_chat.domain.events import Done, StreamError, StreamEvent
from orlandodorival.lm_chat.domain.messages import Message, Role
from orlandodorival.lm_chat.domain.tools import ToolSpec
from orlandodorival.lm_chat.providers.base import ChatProvider, ChatRequest, ModelInfo

from .cassette import NOT_CONNECTED
from .pricing import CostBudget

COST_CAP_MESSAGE = "evaluation cost cap reached; the request was not sent"
EMPTY_ANSWER_MESSAGE = "the stream ended with no text, tool call or usage"
# Low on purpose (real text is nearer 4), so that the estimate behind the cap is high.
_CHARS_PER_TOKEN = 3
_SESSION_ARGUMENT = re.compile(r":SDF_FORMAT_ARGS:lmchat_session=[0-9a-f]+")


@dataclass(frozen=True, slots=True)
class RequestMetrics:
    """One completed request. Token counts are None when the server reported none."""

    ttft_ms: float | None
    total_ms: float
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float


def path_scrubber(stage: Path) -> Callable[[str], str]:
    """A function that removes the stage's folder from a text, however the path is spelled."""
    folder = str(stage.parent)
    forms = {folder, stage.parent.as_posix(), folder.replace("\\", "\\\\")}
    pattern = re.compile("|".join(re.escape(f) + r"[\\/]*" for f in sorted(forms)), re.IGNORECASE)
    return lambda text: pattern.sub("", _SESSION_ARGUMENT.sub("", text))


def estimate_tokens(request: ChatRequest) -> int:
    """A deliberately high estimate of the prompt tokens of ``request``."""
    chars = sum(len(t.name) + len(t.description) + len(t.parameters_json) for t in request.tools)
    for message in request.messages:
        result = message.tool_result.content if message.tool_result else ""
        calls = json.dumps([[c.name, c.arguments_json, c.signature] for c in message.tool_calls])
        reasoning = sum(len(b.text) + len(b.signature or "") for b in message.reasoning)
        chars += len(message.content) + len(result) + len(calls) + reasoning
    return chars // _CHARS_PER_TOKEN + 1


def _never_generated(error: StreamError) -> bool:
    """Whether the request surely produced no output tokens: refused, or never delivered.

    408 is left out: the server may have started before it gave up.
    """
    if error.status is None:
        return False
    if error.status == HTTPStatus.BAD_GATEWAY:
        return NOT_CONNECTED in error.message
    return error.status in range(400, 500) and error.status != HTTPStatus.REQUEST_TIMEOUT


def _is_empty(done: Done) -> bool:
    """Whether a "complete" stream held nothing at all, not even a usage report."""
    message = done.message
    return not (message.content or message.tool_calls or message.reasoning or done.usage)


class MeteredProvider(ChatProvider):
    """Wraps the real adapter; ``requests`` grows by one entry per completed request."""

    def __init__(
        self,
        inner: ChatProvider,
        budget: CostBudget,
        *,
        max_output_tokens: int,
        scrub: Callable[[str], str],
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._inner = inner
        self._budget = budget
        self._max_output = max_output_tokens
        self._scrub = scrub
        self._clock = clock
        self.requests: list[RequestMetrics] = []
        self.tools: dict[str, ToolSpec] = {}

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        """See ``ChatProvider.stream``."""
        return self._stream(request)

    async def _stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        self.tools.update({spec.name: spec for spec in request.tools})
        messages = tuple(self._clean(m) for m in request.messages)
        request = replace(request, messages=messages, max_output_tokens=self._max_output)
        estimate = estimate_tokens(request)
        if not self._budget.allows(estimate, self._max_output):
            yield StreamError(ProviderErrorKind.BAD_REQUEST, COST_CAP_MESSAGE)
            return
        start = self._clock()
        first: float | None = None
        settled = False
        worst_output = self._max_output
        events = self._inner.stream(request)
        try:
            async for event in events:
                now = self._clock()
                if isinstance(event, Done) and _is_empty(event):
                    event = StreamError(ProviderErrorKind.PROTOCOL, EMPTY_ANSWER_MESSAGE)  # noqa: PLW2901
                if isinstance(event, Done):
                    settled = True
                    ttft_ms = None if first is None else (first - start) * 1000
                    self._settle(event, estimate, ttft_ms, (now - start) * 1000)
                elif isinstance(event, StreamError):
                    if first is None and _never_generated(event):
                        worst_output = 0
                elif first is None:
                    first = now
                yield event
        finally:
            if not settled:  # failed or cancelled: the server may still bill what it did
                self._budget.add(estimate, worst_output)
            if isinstance(events, AsyncGenerator):
                await events.aclose()

    def _settle(self, done: Done, estimate: int, ttft_ms: float | None, total_ms: float) -> None:
        tokens_in = done.usage.input_tokens if done.usage else None
        tokens_out = done.usage.output_tokens if done.usage else None
        # Without a usage report, charge the worst case: the cap must not leak.
        cost = self._budget.add(
            estimate if tokens_in is None else tokens_in,
            self._max_output if tokens_out is None else tokens_out,
        )
        self.requests.append(RequestMetrics(ttft_ms, total_ms, tokens_in, tokens_out, cost))

    def _clean(self, message: Message) -> Message:
        if message.tool_result is not None:
            text = self._scrub(message.tool_result.content)
            return replace(message, tool_result=replace(message.tool_result, content=text))
        if message.role is Role.SYSTEM:
            return replace(message, content=self._scrub(message.content))
        return message  # what the user and the model said goes back unchanged

    async def list_models(self) -> tuple[ModelInfo, ...]:
        """See ``ChatProvider.list_models``."""
        return await self._inner.list_models()

    async def aclose(self) -> None:
        """See ``ChatProvider.aclose``."""
        await self._inner.aclose()
