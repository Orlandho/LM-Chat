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
from orlandodorival.lm_chat.domain.events import Done, StreamError, StreamEvent, Usage
from orlandodorival.lm_chat.domain.messages import Message, Role
from orlandodorival.lm_chat.domain.tools import ToolSpec
from orlandodorival.lm_chat.providers.base import ChatProvider, ChatRequest, ModelInfo

from .cassette import DROPPED, NOT_CONNECTED
from .pricing import CostBudget

COST_CAP_MESSAGE = "evaluation cost cap reached; the request was not sent"
EMPTY_ANSWER_MESSAGE = "the stream ended with no text, tool call or usage"
# Errors that are the model's own result: the scenario fails, and the run stays complete.
MODEL_FAILURES = frozenset({ProviderErrorKind.REFUSAL, ProviderErrorKind.OUTPUT_LIMIT})
# One token per UTF-8 byte is far above real text, also for JSON and digits. The
# current Claude tokenizer gives about 2.5 characters per token on average
# (https://platform.claude.com/docs/en/models/overview), so chars / 3 was too low.
# On top come the tokens around each message and tool, and the prompt that the server adds:
# 286 tokens for tools on Claude (https://platform.claude.com/docs/en/about-claude/pricing)
# and an unpublished number for thinking.
_TOKENS_PER_ITEM = 20
_TOKENS_PER_REQUEST = 1000
_SESSION_ARGUMENT = re.compile(r":SDF_FORMAT_ARGS:lmchat_session=[0-9a-f]+")


@dataclass(frozen=True, slots=True)
class RequestMetrics:
    """One completed request, a refused one included. Token counts are None when none were reported.

    The cache counts are parts of ``input_tokens``; 0 also when the adapter reports none.
    """

    ttft_ms: float | None
    total_ms: float
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


def path_scrubber(stage: Path) -> Callable[[str], str]:
    """A function that removes the stage's folder from a text, however the path is spelled."""
    folder = str(stage.parent)
    forms = {folder, stage.parent.as_posix(), folder.replace("\\", "\\\\")}
    pattern = re.compile("|".join(re.escape(f) + r"[\\/]*" for f in sorted(forms)), re.IGNORECASE)
    return lambda text: pattern.sub("", _SESSION_ARGUMENT.sub("", text))


def estimate_tokens(request: ChatRequest, earlier_output: int = 0) -> int:
    """A deliberately high estimate of the prompt tokens of ``request``.

    Thinking that goes back is billed at its full length, also when its text is empty, and
    nothing in the block tells that length: the signature must not be used for it
    (https://platform.claude.com/docs/en/build-with-claude/thinking/reference/blocks).
    ``earlier_output`` stands for it: the output tokens of the answers in ``request``, which
    include their thinking.
    """
    tools = request.tools or request.closed_tools
    texts = [text for t in tools for text in (t.name, t.description, t.parameters_json)]
    texts.append(request.closing_note)
    items = len(tools) + bool(request.closing_note)
    for message in request.messages:
        items += 1 + len(message.tool_calls)
        texts.append(message.content)
        if message.tool_result:
            texts += (message.tool_result.call_id, message.tool_result.content)
        texts += [json.dumps([c.id, c.name, c.arguments_json, c.signature]) for c in message.tool_calls]
        texts += [b.text for b in message.reasoning]
    size = sum(len(text.encode("utf-8", "surrogatepass")) for text in texts)
    return size + earlier_output + items * _TOKENS_PER_ITEM + _TOKENS_PER_REQUEST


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
        # Output of every answer so far. Only the thinking of the current turn goes back, so
        # with several prompts this is more than needed, never less.
        self._earlier_output = 0

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        """See ``ChatProvider.stream``."""
        return self._stream(request)

    async def _stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        self.tools.update({spec.name: spec for spec in request.tools})
        messages = tuple(self._clean(m) for m in request.messages)
        request = replace(request, messages=messages, max_output_tokens=self._max_output)
        estimate = estimate_tokens(request, self._earlier_output)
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
                if isinstance(event, Done) or (
                    isinstance(event, StreamError) and event.kind in MODEL_FAILURES
                ):
                    settled = True
                    ttft_ms = None if first is None else (first - start) * 1000
                    self._settle(event.usage, estimate, ttft_ms, (now - start) * 1000)
                elif isinstance(event, StreamError):
                    if event.status == HTTPStatus.BAD_GATEWAY and any(
                        text in event.message for text in (NOT_CONNECTED, DROPPED)
                    ):
                        # The proxy's own answer to a lost connection, which stops the run at once.
                        event = replace(event, retryable=False)  # noqa: PLW2901
                    if first is None and _never_generated(event):
                        worst_output = 0
                elif first is None:
                    first = now
                yield event
        finally:
            if not settled:  # failed or cancelled: the server may still bill what it did
                self._budget.add_worst(estimate, worst_output)
            if isinstance(events, AsyncGenerator):
                await events.aclose()

    def _settle(self, usage: Usage | None, estimate: int, ttft_ms: float | None, total_ms: float) -> None:
        usage = usage or Usage()
        tokens_in, tokens_out = usage.input_tokens, usage.output_tokens
        # Without a usage report, charge the worst case: the cap must not leak.
        output = self._max_output if tokens_out is None else tokens_out
        self._earlier_output += output
        geo = usage.inference_geo
        read, written = usage.cache_read_tokens, usage.cache_write_tokens
        if tokens_in is None:
            cost = self._budget.add_worst(estimate, output, inference_geo=geo)
        else:
            cost = self._budget.add(tokens_in, output, read, written, inference_geo=geo)
        self.requests.append(RequestMetrics(ttft_ms, total_ms, tokens_in, tokens_out, cost, read, written))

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

    async def context_window(self, model: str) -> int | None:
        """None: the question would be a request that is in no recording. The scenarios are short."""
        return None

    async def aclose(self) -> None:
        """See ``ChatProvider.aclose``."""
        await self._inner.aclose()
