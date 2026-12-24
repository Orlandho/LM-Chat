# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Agent layer: turn loop, tool executor, approval port and UI events."""

from .approval import ApprovalDecision, ApprovalGate, ApprovalRequest, SessionApproval
from .events import (
    AgentEvent,
    CutBy,
    HistoryShortened,
    RetryScheduled,
    RoundStarted,
    ToolCallFinished,
    ToolCallStarted,
    TurnEndReason,
    TurnFinished,
)
from .loop import AgentBudgets, AgentLoop, AgentSettings
from .tool_calling_loop import ToolCallingAgentLoop
from .tool_executor import CallScope, OutcomeKind, ReadyCall, ToolExecutor, ToolOutcome

__all__ = [
    "AgentBudgets",
    "AgentEvent",
    "AgentLoop",
    "AgentSettings",
    "ApprovalDecision",
    "ApprovalGate",
    "ApprovalRequest",
    "CallScope",
    "CutBy",
    "HistoryShortened",
    "OutcomeKind",
    "ReadyCall",
    "RetryScheduled",
    "RoundStarted",
    "SessionApproval",
    "ToolCallFinished",
    "ToolCallStarted",
    "ToolCallingAgentLoop",
    "ToolExecutor",
    "ToolOutcome",
    "TurnEndReason",
    "TurnFinished",
]
