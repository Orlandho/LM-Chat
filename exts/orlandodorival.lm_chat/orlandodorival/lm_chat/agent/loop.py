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
    ``approval_timeout_s``: how long a call that needs an approval waits for the answer. Then
        it is refused, and the turn goes on. None, the default: until somebody answers.
    """

    max_tool_rounds: int = 8
    max_repairs: int = 2
    max_calls_per_round: int = 8
    tool_timeout_s: float = 120.0
    approval_timeout_s: float | None = None

    def __post_init__(self) -> None:
        if self.max_tool_rounds < 1 or self.max_calls_per_round < 1:
            raise ValueError("max_tool_rounds and max_calls_per_round must be >= 1")
        if self.max_repairs < 0 or self.tool_timeout_s <= 0:
            raise ValueError("max_repairs must be >= 0 and tool_timeout_s > 0")
        if self.approval_timeout_s is not None and not self.approval_timeout_s > 0:
            raise ValueError("approval_timeout_s must be > 0, or None for no limit")


@dataclass(frozen=True, slots=True)
class AgentSettings:
    """Per-loop settings. ``system_prompt`` excludes the scene snapshot.

    ``context_window``: how many tokens a request and its answer can have together. None: the
    provider is asked. ``temperature`` and ``max_output_tokens`` None: the request does not have them.
    """

    model: str
    system_prompt: str
    budgets: AgentBudgets = field(default_factory=AgentBudgets)
    temperature: float | None = None
    snapshot_limits: SnapshotLimits = field(default_factory=SnapshotLimits)
    context_window: int | None = None
    max_output_tokens: int | None = None


class AgentLoop(Protocol):
    """Runs one user turn: provider rounds, tool calls, approvals, final answer.

    ``run_turn`` contract:
        1. ``history`` is the prior conversation without a SYSTEM message. The loop
           builds the system message from the prompt and a fresh scene snapshot; the
           snapshot is not stored in the history.
        2. The last event is always TurnFinished, unless the task is cancelled; then
           CancelledError propagates. Scene changes already applied stay applied and
           undoable. If a WRITE or EXTERNAL call had started, TurnFinished with STOPPED
           comes first: its messages go into the history, so that the model knows of the
           change. Otherwise there is no TurnFinished and the history must not change. A
           host has to iterate to the end, and not await between two events: a cancellation
           that arrives there does not reach the loop, which then cannot report the change.
        3. Tool calls of one round run sequentially in model order.
        4. When ``max_tool_rounds`` or ``max_repairs`` is exhausted, the loop makes one
           final request, whose tools cannot be called and which tells the model so, and
           ends with the matching TurnEndReason. That notice is not part of ``new_messages``.
        5. A StreamError ends the turn with PROVIDER_ERROR and the messages so far, unless
           the request had no output and the error is a temporary one of the server: then
           the loop emits RetryScheduled, waits and sends the request again, twice at most.
           If the model refused the turn, its messages have ``unsent`` set. So have those of a
           turn whose last answer a content filter stopped before any text.
        6. A call that acts on the stage never runs on another stage than the one that was
           open when the turn started, or that the turn's own approved code opened since. It
           gets an error result that says so.
        7. Messages of ``history`` with ``unsent`` set are not sent. The loop tells the model
           which tools had run in that turn, if any can change something.
        8. A request that does not fit the model's context window, and had no text or tool
           call yet, is sent again in a shorter form, three times at most, each time after
           HistoryShortened. If an answer fills the window instead, the next request of that
           conversation is the shorter one. ``history`` and ``new_messages`` stay complete.
        9. A request that would be over a limit goes without the text of old tool results, and with
           the oldest turns as an outline if that is not enough. HistoryShortened says so when
           more is left out than before. A call never goes without its result.
        10. A request that the model refuses because of its temperature is sent again without it, after
           TemperatureLeftOut, and so is every later one.
        11. An answer of another model than the one that was asked for, if the server says it, comes after
           AnotherModelAnswered, once for each such model.
    """

    def run_turn(self, history: Sequence[Message], user_message: Message) -> AsyncIterator[AgentEvent]:
        """Run one turn and stream its events."""
        ...
