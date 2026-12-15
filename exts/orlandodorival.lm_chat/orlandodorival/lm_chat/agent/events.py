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
    """

    reason: TurnEndReason
    new_messages: tuple[Message, ...]
    error: StreamError | None = None


AgentEvent: TypeAlias = (
    TextDelta | ReasoningDelta | RoundStarted | ToolCallStarted | ToolCallFinished | TurnFinished
)
