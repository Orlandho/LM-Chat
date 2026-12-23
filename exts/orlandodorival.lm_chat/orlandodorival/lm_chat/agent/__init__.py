# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Agent layer: turn loop, approval port and UI events."""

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

__all__ = [
    "AgentBudgets",
    "AgentEvent",
    "AgentLoop",
    "AgentSettings",
    "ApprovalDecision",
    "ApprovalGate",
    "ApprovalRequest",
    "CutBy",
    "HistoryShortened",
    "RetryScheduled",
    "RoundStarted",
    "SessionApproval",
    "ToolCallFinished",
    "ToolCallStarted",
    "ToolCallingAgentLoop",
    "TurnEndReason",
    "TurnFinished",
]
