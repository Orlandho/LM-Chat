# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Agent loop port, budgets and settings."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from ..domain.messages import Message
from ..domain.scene import SnapshotLimits
from .events import AgentEvent


@dataclass(frozen=True, slots=True)
class AgentBudgets:
    """Separate limits for one turn.

    ``max_tool_rounds``: provider responses that request tools.
    ``max_repairs``: tool rounds with at least one invalid call (bad JSON, unknown
        tool, ToolArgumentError). Tool failures and denials are not repairs.
    ``max_calls_per_round``: calls beyond it get an error result without running.
    ``tool_timeout_s``: applies to awaiting tools (MCP); synchronous tools cannot be
        interrupted.
    """

    max_tool_rounds: int = 8
    max_repairs: int = 2
    max_calls_per_round: int = 8
    tool_timeout_s: float = 120.0

    def __post_init__(self) -> None:
        if self.max_tool_rounds < 1 or self.max_calls_per_round < 1:
            raise ValueError("max_tool_rounds and max_calls_per_round must be >= 1")
        if self.max_repairs < 0 or self.tool_timeout_s <= 0:
            raise ValueError("max_repairs must be >= 0 and tool_timeout_s > 0")


@dataclass(frozen=True, slots=True)
class AgentSettings:
    """Per-loop settings. ``system_prompt`` excludes the scene snapshot."""

    model: str
    system_prompt: str
    budgets: AgentBudgets = field(default_factory=AgentBudgets)
    temperature: float | None = None
    snapshot_limits: SnapshotLimits = field(default_factory=SnapshotLimits)


class AgentLoop(Protocol):
    """Runs one user turn: provider rounds, tool calls, approvals, final answer.

    ``run_turn`` contract:
        1. ``history`` is the prior conversation without a SYSTEM message. The loop
           builds the system message from the prompt and a fresh scene snapshot; the
           snapshot is not stored in the history.
        2. The last event is always TurnFinished, unless the task is cancelled; then
           CancelledError propagates and the history must not change. Scene changes
           already applied stay applied and undoable.
        3. Tool calls of one round run sequentially in model order.
        4. When ``max_tool_rounds`` or ``max_repairs`` is exhausted, the loop makes one
           final request, whose tools cannot be called and which tells the model so, and
           ends with the matching TurnEndReason. That notice is not part of ``new_messages``.
        5. A StreamError ends the turn with PROVIDER_ERROR and the messages so far, unless
           the request had no output and the error is a temporary one of the server: then
           the loop emits RetryScheduled, waits and sends the request again, twice at most.
        6. A call that acts on the stage never runs on another stage than the one that was
           open when the turn started, or that the turn's own approved code opened since. It
           gets an error result that says so.
    """

    def run_turn(self, history: Sequence[Message], user_message: Message) -> AsyncIterator[AgentEvent]:
        """Run one turn and stream its events."""
        ...
