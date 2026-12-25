# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The agent sends a request again after a temporary server error, and only then."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest

from orlandodorival.lm_chat.agent import (
    AgentEvent,
    AgentSettings,
    RetryScheduled,
    ToolCallingAgentLoop,
    TurnEndReason,
    TurnFinished,
)
from orlandodorival.lm_chat.agent.events import TemperatureLeftOut, left_out_text, retry_text
from orlandodorival.lm_chat.domain import (
    Message,
    ProviderErrorKind,
    ReasoningDelta,
    StreamError,
    StreamEvent,
    TextDelta,
    ToolCallDelta,
)

from .fakes import FakeGate, FakeProvider, FakeTool, Script, text_round, tool_round

BUSY = StreamError(ProviderErrorKind.SERVER, "HTTP 529: Overloaded.", status=529, retryable=True)
LIMITED = StreamError(ProviderErrorKind.RATE_LIMIT, "slow down", 429, retryable=True, retry_after_s=37.0)


async def _run(
    *scripts: Script, temperature: float | None = None
) -> tuple[list[AgentEvent], FakeProvider, list[float]]:
    provider = FakeProvider(*scripts)
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        assert provider.closed_streams == len(provider.requests)  # the failed one is closed first
        waits.append(seconds)

    tools = [FakeTool("read")]
    settings = AgentSettings("m", "p", temperature=temperature)
    loop = ToolCallingAgentLoop(provider, tools, FakeGate(), None, settings, sleep=sleep)
    events = [event async for event in loop.run_turn((), Message.user("hi"))]
    return events, provider, waits


def _end(events: list[AgentEvent]) -> TurnFinished:
    end = events[-1]
    assert isinstance(end, TurnFinished)
    return end


async def test_a_temporary_error_is_retried_and_reported() -> None:
    events, provider, waits = await _run([BUSY], [LIMITED], text_round("ok"))
    assert [e for e in events if isinstance(e, RetryScheduled)] == [
        RetryScheduled(1, 2, 2.0, BUSY),
        RetryScheduled(2, 2, 37.0, LIMITED),
    ]
    assert waits == [2.0, 37.0]
    assert provider.requests[0] == provider.requests[1] == provider.requests[2]
    assert _end(events).new_messages == (Message.user("hi"), Message.assistant("ok"))
    assert _end(events).reason is TurnEndReason.COMPLETED


async def test_the_third_failure_ends_the_turn() -> None:
    events, provider, waits = await _run([BUSY], [BUSY], [LIMITED])
    assert waits == [2.0, 8.0]
    assert len(provider.requests) == 3
    assert _end(events).error == LIMITED


async def test_each_request_of_a_turn_has_its_own_retries() -> None:
    call = tool_round(("c1", "read", "{}"))
    events, _, waits = await _run([BUSY], [BUSY], call, [BUSY], [BUSY], text_round("ok"))
    assert waits == [2.0, 8.0, 2.0, 8.0]
    assert _end(events).reason is TurnEndReason.COMPLETED


@pytest.mark.parametrize(
    "output",
    [TextDelta("par"), ReasoningDelta(""), ToolCallDelta(0, "c1", "read", "{")],
    ids=["text", "reasoning", "tool call"],
)
async def test_nothing_is_retried_after_any_output(output: StreamEvent) -> None:
    events, provider, waits = await _run([output, BUSY])
    assert (len(provider.requests), waits) == (1, [])
    assert _end(events).error == BUSY


@pytest.mark.parametrize(
    "error",
    [
        StreamError(ProviderErrorKind.RATE_LIMIT, "spend limit", 429),  # not retryable
        StreamError(ProviderErrorKind.AUTH, "no", 401),
        StreamError(ProviderErrorKind.TIMEOUT, "request to x timed out", retryable=True),  # on this side
        StreamError(ProviderErrorKind.NETWORK, "cannot reach x", retryable=True),
        StreamError(ProviderErrorKind.RATE_LIMIT, "tomorrow", 429, retryable=True, retry_after_s=60.5),
    ],
    ids=["spend cap", "key", "timeout", "network", "long wait"],
)
async def test_other_errors_end_the_turn_at_once(error: StreamError) -> None:
    events, provider, waits = await _run([error])
    assert (len(provider.requests), waits) == (1, [])
    assert _end(events).error == error


async def test_a_server_timeout_and_an_error_inside_the_stream_are_retried() -> None:
    gateway = StreamError(ProviderErrorKind.TIMEOUT, "HTTP 504", 504, retryable=True)
    inside = StreamError(ProviderErrorKind.SERVER, "Overloaded", retryable=True)
    events, _, waits = await _run([gateway], [inside], text_round("ok"))
    assert waits == [2.0, 8.0]
    assert _end(events).error is None


async def test_cancelling_the_turn_ends_the_wait() -> None:
    async def never() -> AsyncIterator[StreamEvent]:
        raise AssertionError("sent again after the cancel")
        yield BUSY

    provider = FakeProvider([BUSY], never)
    loop = ToolCallingAgentLoop(provider, [], FakeGate(), None, AgentSettings("m", "p"))
    waiting = asyncio.Event()

    async def turn() -> None:
        async for event in loop.run_turn((), Message.user("hi")):
            if isinstance(event, RetryScheduled):
                waiting.set()

    task = asyncio.create_task(turn())
    await waiting.wait()
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)
    assert len(provider.requests) == 1


def test_the_text_for_the_user() -> None:
    expected = "Provider error (server): HTTP 529: Overloaded. Trying again in 2 s (1 of 2)."
    assert retry_text(RetryScheduled(1, 2, 2.0, BUSY)) == expected


NO_TEMPERATURE = StreamError(
    ProviderErrorKind.BAD_REQUEST,
    "HTTP 400: Unsupported value: 'temperature' does not support 0.3",
    status=400,
)


async def test_a_temperature_that_the_model_refuses_is_left_out() -> None:
    call = tool_round(("c1", "read", "{}"))
    events, provider, waits = await _run([NO_TEMPERATURE], [BUSY], call, text_round("ok"), temperature=0.3)
    assert _end(events).reason is TurnEndReason.COMPLETED
    assert [request.temperature for request in provider.requests] == [0.3, None, None, None]
    assert waits == [2.0]  # that of the server that was busy
    (told,) = [event for event in events if isinstance(event, TemperatureLeftOut)]
    assert told == TemperatureLeftOut("m", 0.3)
    assert left_out_text(told) == (
        'The model "m" does not take the temperature of the settings, 0.3, so it is not used.'
    )


@pytest.mark.parametrize(
    ("error", "temperature"),
    [(NO_TEMPERATURE, None), (StreamError(ProviderErrorKind.BAD_REQUEST, "bad", status=400), 0.3)],
    ids=["none was sent", "another reason"],
)
async def test_another_refusal_ends_the_turn(error: StreamError, temperature: float | None) -> None:
    events, provider, _waits = await _run([error], temperature=temperature)
    assert (_end(events).error, len(provider.requests)) == (error, 1)
