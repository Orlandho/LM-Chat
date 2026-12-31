# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Agent layer: turn loop, tool executor, approval port and UI events."""

from .approval import (
    STAGE_CHANGES_NOTES,
    ApprovalDecision,
    ApprovalGate,
    ApprovalRequest,
    ApprovalRule,
    DecidedBy,
    RuleApproval,
    SessionApproval,
    StageChanges,
)
from .earlier_tries import EarlierTries
from .events import (
    AgentEvent,
    AnotherModelAnswered,
    CutBy,
    HistoryShortened,
    RetryScheduled,
    RoundStarted,
    TemperatureLeftOut,
    ToolCallFinished,
    ToolCallStarted,
    TurnEndReason,
    TurnFinished,
)
from .loop import AgentBudgets, AgentLoop, AgentSettings
from .tool_calling_loop import ToolCallingAgentLoop
from .tool_executor import (
    CallObserver,
    CallReport,
    CallScope,
    OutcomeKind,
    ReadyCall,
    ToolExecutor,
    ToolOutcome,
)

__all__ = [
    "STAGE_CHANGES_NOTES",
    "AgentBudgets",
    "AgentEvent",
    "AgentLoop",
    "AgentSettings",
    "AnotherModelAnswered",
    "ApprovalDecision",
    "ApprovalGate",
    "ApprovalRequest",
    "ApprovalRule",
    "CallObserver",
    "CallReport",
    "CallScope",
    "CutBy",
    "DecidedBy",
    "EarlierTries",
    "HistoryShortened",
    "OutcomeKind",
    "ReadyCall",
    "RetryScheduled",
    "RoundStarted",
    "RuleApproval",
    "SessionApproval",
    "StageChanges",
    "TemperatureLeftOut",
    "ToolCallFinished",
    "ToolCallStarted",
    "ToolCallingAgentLoop",
    "ToolExecutor",
    "ToolOutcome",
    "TurnEndReason",
    "TurnFinished",
]
