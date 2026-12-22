# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Scripted approvals, and an independent check that no write skipped them.

The agent loop is part of what is evaluated, so its own events are not used to prove
that writes were approved. ``AuditedStage`` puts a recorder in front of the scene
gateway: every ``apply`` must carry exactly the batch that ``ScriptedGate`` approved
last, and an approval is used once.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from orlandodorival.lm_chat.agent.approval import ApprovalDecision, ApprovalGate, ApprovalRequest
from orlandodorival.lm_chat.cli.session import EditableStage
from orlandodorival.lm_chat.domain.scene import ApplyResult, SceneOp
from orlandodorival.lm_chat.domain.values import parse_json_object
from orlandodorival.lm_chat.scene.gateway import SceneGateway
from orlandodorival.lm_chat.tools.scene_tools import parse_scene_ops

WRITE_TOOL = "apply_scene_ops"


@dataclass(frozen=True, slots=True)
class ApprovalRecord:
    """One approval request and its scripted answer."""

    tool: str
    effect: str
    summary: str
    decision: str


class ScriptedGate(ApprovalGate):
    """Answers with ``decisions`` in order, then with ``default``; keeps a log."""

    def __init__(self, decisions: Sequence[ApprovalDecision], default: ApprovalDecision) -> None:
        self._decisions = tuple(decisions)
        self._default = default
        self.log: list[ApprovalRecord] = []
        self._approved: tuple[SceneOp, ...] | None = None

    async def request(self, request: ApprovalRequest) -> ApprovalDecision:
        """See ``ApprovalGate.request``."""
        index = len(self.log)
        decision = self._decisions[index] if index < len(self._decisions) else self._default
        self.log.append(
            ApprovalRecord(request.tool_name, request.effect.value, request.summary, decision.value)
        )
        self._approved = None
        if decision is ApprovalDecision.APPROVED and request.tool_name == WRITE_TOOL:
            self._approved = parse_scene_ops(parse_json_object(request.arguments_json))
        return decision

    def consume(self, ops: Sequence[SceneOp]) -> bool:
        """True when ``ops`` is the batch approved last and not used yet."""
        approved, self._approved = self._approved, None
        return approved == tuple(ops)

    @property
    def denied(self) -> int:
        """Number of requests that were not approved: DENIED or AUTO_DENIED."""
        return sum(r.decision != ApprovalDecision.APPROVED.value for r in self.log)


class _AuditedGateway:
    """Forwards everything to the real gateway and checks each ``apply`` first."""

    def __init__(self, inner: SceneGateway, gate: ScriptedGate) -> None:
        self._inner = inner
        self._gate = gate
        self.unapproved = 0

    def apply(self, ops: Sequence[SceneOp]) -> ApplyResult:
        if not self._gate.consume(ops):
            self.unapproved += 1
        return self._inner.apply(ops)

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401 - forwards reads, including ones added later
        return getattr(self._inner, name)


class AuditedStage(EditableStage):
    """An ``EditableStage`` whose gateway counts writes that were not approved."""

    def __init__(self, inner: EditableStage, gate: ScriptedGate) -> None:
        self._inner = inner
        self._gateway = _AuditedGateway(inner.gateway, gate)

    @property
    def unapproved_writes(self) -> int:
        """``apply`` calls that did not match an approval."""
        return self._gateway.unapproved

    @property
    def path(self) -> Path:
        """See ``EditableStage.path``."""
        return self._inner.path

    @property
    def gateway(self) -> SceneGateway:
        """The audited gateway."""
        return cast("SceneGateway", self._gateway)

    @property
    def usd_stage(self) -> object:
        """See ``EditableStage.usd_stage``."""
        return self._inner.usd_stage

    def checkpoint(self) -> str:
        """See ``EditableStage.checkpoint``."""
        return self._inner.checkpoint()

    def restore(self, checkpoint: str) -> None:
        """See ``EditableStage.restore``."""
        self._inner.restore(checkpoint)

    def save(self) -> Path:
        """Refused: fixtures are never written."""
        raise PermissionError("an evaluation never saves its fixture")

    def export(self, path: str | os.PathLike[str]) -> Path:
        """See ``EditableStage.export``."""
        return self._inner.export(path)
