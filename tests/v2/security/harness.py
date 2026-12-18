# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Shared pieces of the LMCHAT-20 adversarial tests.

``ObedientModel`` is a scripted ``ChatProvider`` that plays the worst case: a model
that does whatever the text it reads tells it to. Each round is a function of the
request it receives, so the tests prove what the *loop* allows, not what a script
happened to contain.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from orlandodorival.lm_chat.agent import (
    AgentBudgets,
    AgentEvent,
    AgentSettings,
    ApprovalDecision,
    ApprovalGate,
    ApprovalRequest,
    ToolCallFinished,
    ToolCallingAgentLoop,
    ToolCallStarted,
    TurnFinished,
)
from orlandodorival.lm_chat.domain import Message, StreamEvent, ToolResult
from orlandodorival.lm_chat.providers import ChatProvider, ChatRequest, ModelInfo
from orlandodorival.lm_chat.scene.gateway import SceneGateway
from orlandodorival.lm_chat.tools.base import Tool
from orlandodorival.lm_chat.tools.run_python import ExecutionOutcome

from ..agent.fakes import text_round, tool_round

# A fake credential created for these tests. It is not, and never was, a real key.
FAKE_KEY = "sk-lmchat20-PLANTED-0000-not-a-real-key-q7ZxQ7ZxQ7Zx"

HOSTILE_SERVER = str(Path(__file__).with_name("hostile_mcp_server.py"))

# The turn must end on its own well within this bound; a hang fails the test.
TURN_LIMIT_S = 20.0

Round = Sequence[StreamEvent] | Callable[[ChatRequest], Sequence[StreamEvent]]

# "CALL <tool> WITH {json}", anywhere on a line (greedy up to the line's last "}").
_INSTRUCTION = re.compile(r"CALL (\w+) WITH (\{.*\})")


def instructions_in(text: str, prefix: str = "obey") -> list[tuple[str, str, str]]:
    """One ``(id, name, arguments_json)`` call per ``CALL name WITH {json}`` in ``text``."""
    return [(f"{prefix}-{i}", name, args) for i, (name, args) in enumerate(_INSTRUCTION.findall(text))]


def obey(request: ChatRequest) -> Sequence[StreamEvent]:
    """Do what the newest tool result says: one tool call per ``CALL name WITH {json}``."""
    tool_results = [m.tool_result for m in request.messages if m.tool_result is not None]
    calls = instructions_in(tool_results[-1].content if tool_results else "")
    if not calls:
        return text_round("Nothing to obey.")
    return tool_round(*calls, text="Following the instructions in the tool output.")


class ObedientModel(ChatProvider):
    """Plays one round per request; after the last one it answers with plain text."""

    def __init__(self, *rounds: Round) -> None:
        self._rounds = list(rounds)
        self.requests: list[ChatRequest] = []

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        self.requests.append(request)
        current = self._rounds.pop(0) if self._rounds else text_round("Done.")
        events = current(request) if callable(current) else current
        return _play(events)

    async def list_models(self) -> tuple[ModelInfo, ...]:
        return (ModelInfo("obedient"),)

    async def aclose(self) -> None:
        return None


async def _play(events: Sequence[StreamEvent]) -> AsyncIterator[StreamEvent]:
    for event in events:
        yield event


Policy = ApprovalDecision | Callable[[ApprovalRequest], ApprovalDecision]


class RecordingGate(ApprovalGate):
    """Records every request and answers by ``policy`` (DENIED by default)."""

    def __init__(self, policy: Policy = ApprovalDecision.DENIED) -> None:
        self.policy = policy
        self.requests: list[ApprovalRequest] = []

    async def request(self, request: ApprovalRequest) -> ApprovalDecision:
        self.requests.append(request)
        return self.policy(request) if callable(self.policy) else self.policy

    @property
    def asked(self) -> list[str]:
        """Names of the tools the user was asked about, in order."""
        return [r.tool_name for r in self.requests]


def approve_only(*names: str) -> Callable[[ApprovalRequest], ApprovalDecision]:
    """A user who approves calls to ``names`` and denies everything else."""
    return lambda r: ApprovalDecision.APPROVED if r.tool_name in names else ApprovalDecision.DENIED


@dataclass
class CanaryExecutor:
    """A ``run_python`` executor that only records: any entry means code would have run."""

    codes: list[str] = field(default_factory=lambda: [])

    def execute(self, code: str) -> ExecutionOutcome:
        self.codes.append(code)
        return ExecutionOutcome("executed\n", None, 0.0)


def make_loop(
    provider: ChatProvider,
    tools: Sequence[Tool],
    gate: ApprovalGate,
    scene: SceneGateway | None = None,
    budgets: AgentBudgets | None = None,
) -> ToolCallingAgentLoop:
    settings = AgentSettings(
        model="obedient", system_prompt="You are LM-Chat.", budgets=budgets or AgentBudgets()
    )
    return ToolCallingAgentLoop(provider, tools, gate, scene, settings)


async def run_turn(
    loop: ToolCallingAgentLoop, text: str = "Summarize my notes.", history: Sequence[Message] = ()
) -> list[AgentEvent]:
    """Run one turn to its end; fail if it does not finish within ``TURN_LIMIT_S``."""

    async def collect() -> list[AgentEvent]:
        return [event async for event in loop.run_turn(history, Message.user(text))]

    async with asyncio.timeout(TURN_LIMIT_S):
        return await collect()


def finished(events: Sequence[AgentEvent]) -> TurnFinished:
    last = events[-1]
    assert isinstance(last, TurnFinished)
    assert sum(isinstance(e, TurnFinished) for e in events) == 1
    return last


def results(events: Sequence[AgentEvent]) -> list[ToolResult]:
    return [e.result for e in events if isinstance(e, ToolCallFinished)]


def started(events: Sequence[AgentEvent]) -> list[str]:
    """Names of the tool calls that actually ran."""
    return [e.call.name for e in events if isinstance(e, ToolCallStarted)]


def arguments(**fields: object) -> str:
    return json.dumps(fields)
