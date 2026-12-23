# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Approval port: the user decides on WRITE and EXTERNAL tool calls.

``SessionApproval`` is the opt-in that lets a host stop asking for WRITE calls. It is here,
without Kit, so that pytest covers its rules.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from ..domain.tools import ToolEffect


class ApprovalDecision(StrEnum):
    """Answer to an approval request. Only ``APPROVED`` lets the call run."""

    APPROVED = "approved"
    DENIED = "denied"
    """The user said no, or dismissed the prompt."""
    AUTO_DENIED = "auto_denied"
    """The host refused without asking: a deny policy, or nobody to ask."""


@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    """One tool call waiting for the user.

    ``summary`` is ``Tool.preview`` output; ``arguments_json`` is the raw call
    arguments for a details view. ``must_ask`` is ``Tool.must_ask`` output: when it is not
    empty, the user is asked even after opting in to approve WRITE calls.
    """

    call_id: str
    tool_name: str
    effect: ToolEffect
    summary: str
    arguments_json: str
    must_ask: str = ""

    def __post_init__(self) -> None:
        if self.effect == ToolEffect.READ:
            raise ValueError("READ tools never need approval")


class ApprovalGate(Protocol):
    """Asks the user to approve one tool call.

    Rules:
        - The agent calls it for every WRITE and EXTERNAL call, before ``Tool.run``,
          except a repeat of a call it answered DENIED in the same turn: the agent
          rejects that one without asking, unless it is a WRITE call and approved code of
          the turn opened another stage since.
        - An implementation may auto-approve WRITE calls only if the user opted in for
          the session. It must ask the user for every EXTERNAL call.
        - Where the open stage or the chat can change, the opt-in ends with either of them,
          and a request with a ``must_ask`` reason asks in spite of it (``SessionApproval``).
          The command line has one stage and one chat, and its ``--approve-writes`` is for
          runs with nobody to ask, so there the opt-in covers every WRITE call.
        - Dismissing the prompt counts as DENIED.
    """

    async def request(self, request: ApprovalRequest) -> ApprovalDecision:
        """Wait for the user decision on ``request``."""
        ...


def _one_stage() -> object:
    return None


class SessionApproval:
    """The user's opt-in to approve WRITE calls without asking, on one stage and in one chat.

    ``stage_key`` reads ``SceneGateway.stage_key``. The keys are compared on every use, so the
    opt-in never reaches a stage opened later, whether or not the host noticed the change. The
    host calls ``forget`` when the user opens another chat, and sets ``on_change`` to hear
    when the opt-in is given or ends.
    """

    def __init__(self, stage_key: Callable[[], object] = _one_stage) -> None:
        self.stage_key = stage_key
        self.on_change: Callable[[], None] | None = None
        self._given = False
        self._stage: object = None

    @property
    def active(self) -> bool:
        """True while the opt-in holds for the stage that is open now."""
        return self._given and self._stage == self.stage_key()

    def covers(self, request: ApprovalRequest) -> bool:
        """Whether ``request`` may run without asking the user."""
        return request.effect is ToolEffect.WRITE and not request.must_ask and self.active

    def remember(self, stage: object) -> None:
        """Opt in for ``stage``, the key read when the request that the user answered arrived.

        Does nothing if another stage is open by now: the user answered about the one before.
        """
        if stage == self.stage_key():
            self._stage = stage
            self._set(True)

    def forget(self) -> None:
        """Ask again for every WRITE call from now on."""
        self._set(False)

    def check_stage(self) -> None:
        """Forget the opt-in for good if its stage is no longer the open one."""
        if not self.active:
            self.forget()

    def _set(self, given: bool) -> None:
        changed, self._given = self._given != given, given
        if changed and self.on_change is not None:
            self.on_change()
