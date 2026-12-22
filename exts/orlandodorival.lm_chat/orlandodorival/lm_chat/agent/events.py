# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Events emitted by the agent loop to the UI."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TypeAlias

from ..domain.events import ReasoningDelta, StreamError, TextDelta
from ..domain.messages import Message, ToolCall, ToolResult
from ..domain.tools import ToolEffect


class TurnEndReason(StrEnum):
    """Why a turn ended."""

    COMPLETED = "completed"
    TOOL_BUDGET_EXHAUSTED = "tool_budget_exhausted"
    REPAIR_BUDGET_EXHAUSTED = "repair_budget_exhausted"
    PROVIDER_ERROR = "provider_error"


@dataclass(frozen=True, slots=True)
class RoundStarted:
    """A provider request is starting. ``final_synthesis`` marks the tool-free last round."""

    index: int
    final_synthesis: bool = False


@dataclass(frozen=True, slots=True)
class RetryScheduled:
    """The request of this round failed with ``error`` before any output.

    It is sent again after ``delay_s`` seconds; this is retry ``retry`` of ``max_retries``.
    """

    retry: int
    max_retries: int
    delay_s: float
    error: StreamError


def retry_text(event: RetryScheduled) -> str:
    """What the hosts show for ``event``."""
    return (
        f"Provider error ({event.error.kind.value}): {event.error.message.rstrip('.')}. "
        f"Trying again in {event.delay_s:g} s ({event.retry} of {event.max_retries})."
    )


@dataclass(frozen=True, slots=True)
class ToolCallStarted:
    """A tool call passed validation (and approval, if needed) and is running."""

    call: ToolCall
    effect: ToolEffect


@dataclass(frozen=True, slots=True)
class ToolCallFinished:
    """A tool call produced a result (including errors and denials)."""

    result: ToolResult


@dataclass(frozen=True, slots=True)
class TurnFinished:
    """Last event of a turn.

    ``new_messages`` starts with the user message and holds every message of the
    turn in order. The caller appends it to the history; nothing else does.
    ``error`` is set only when ``reason`` is PROVIDER_ERROR.
    ``no_answer`` is True when the turn ended without an error but its last message is no
    answer: only tool calls written as text, or nothing after a budget ran out. That
    message stays in ``new_messages`` as received; hosts show ``NO_ANSWER_TEXT`` with it.
    """

    reason: TurnEndReason
    new_messages: tuple[Message, ...]
    error: StreamError | None = None
    no_answer: bool = False


NO_ANSWER_TEXT = (
    "The model gave no answer: its last message was empty, or only a tool call written as text, "
    "which was not run."
)
SILENT_END_TEXT = "The model ended the turn without a final answer."


def answer_notice(event: TurnFinished) -> str | None:
    """What a host shows when the turn has no answer; None when it has one, or an error.

    A model may end a turn with an empty message, usually after a tool result. The turn is
    COMPLETED and ``no_answer`` stays False, but the user would see nothing.
    """
    if event.no_answer:
        return NO_ANSWER_TEXT
    silent = event.reason is TurnEndReason.COMPLETED and not event.new_messages[-1].content.strip()
    return SILENT_END_TEXT if silent else None


AgentEvent: TypeAlias = (
    TextDelta
    | ReasoningDelta
    | RoundStarted
    | RetryScheduled
    | ToolCallStarted
    | ToolCallFinished
    | TurnFinished
)
