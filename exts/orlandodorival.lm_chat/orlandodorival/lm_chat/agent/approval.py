# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Approval port: the user decides on WRITE and EXTERNAL tool calls.

``SessionApproval`` is the opt-in that lets a host stop asking for WRITE calls. ``RuleApproval``
answers where there is nobody to ask. They are here, without Kit, so that pytest covers their rules.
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
          the session. It must ask the user for every EXTERNAL call. Where there is nobody to
          ask, a rule that the user chose before may approve WRITE calls (``RuleApproval``).
        - Where the open stage or the chat can change, the opt-in ends with either of them,
          and a request with a ``must_ask`` reason asks in spite of it (``SessionApproval``).
          The command line has one stage and one chat, and its ``--approve-writes`` is for
          runs with nobody to ask, so there the opt-in covers every WRITE call.
        - Dismissing the prompt counts as DENIED.
        - The request can be cancelled: the user stops the turn, or the time to answer runs out
          (``ToolExecutor``). It then closes its prompt and lets ``CancelledError`` through at once.
    """

    async def request(self, request: ApprovalRequest) -> ApprovalDecision:
        """Wait for the user decision on ``request``."""
        ...


class ApprovalRule(StrEnum):
    """What the user chose, before the agent started, for a host with nobody to ask."""

    DENY_ALL = "deny-all"
    """Refuse every WRITE and EXTERNAL call: the agent only reads."""
    APPROVE_WRITES = "approve-writes"
    """Allow the WRITE calls that a session opt-in covers in the window, and refuse the rest."""


class RuleApproval(ApprovalGate):
    """The gate of a host with nobody to ask: a rule answers at once (LMCHAT-103).

    No rule approves an EXTERNAL call. Nor does one approve a WRITE call with a ``must_ask``
    reason: in Omniverse such an edit can run code or contact another machine, as an EXTERNAL
    call can. A refusal is AUTO_DENIED, so the model is not told that the user said no.
    """

    def __init__(self, rule: ApprovalRule = ApprovalRule.DENY_ALL) -> None:
        self._rule = rule

    @property
    def rule(self) -> ApprovalRule:
        """The rule given at start-up. It never changes."""
        return self._rule

    async def request(self, request: ApprovalRequest) -> ApprovalDecision:
        """See ``ApprovalGate.request``."""
        may_run = request.effect is ToolEffect.WRITE and not request.must_ask
        if self._rule is ApprovalRule.APPROVE_WRITES and may_run:
            return ApprovalDecision.APPROVED
        return ApprovalDecision.AUTO_DENIED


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
