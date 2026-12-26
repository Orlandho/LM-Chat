# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Approval port: the user decides on WRITE and EXTERNAL tool calls.

``SessionApproval`` says what a host with somebody to ask decides without asking: the opt-in of the
user for WRITE calls, and the setting ``stage_changes`` (``StageChanges``). ``RuleApproval`` answers where
there is nobody to ask. They are here, without Kit, so that pytest covers their rules.

A gate also says who or what decided (``DecidedBy``), with ``ApprovalRequest.tell``, for the record of
what the agent did (LMCHAT-106). The decision never depends on it: that is what ``request`` returns. Only
the words that the model gets for a refusal do (``tool_executor``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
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


class DecidedBy(StrEnum):
    """Who or what decided whether a call may run."""

    NOT_NEEDED = "not_needed"
    """A READ tool needs no approval."""
    NOT_ASKED = "not_asked"
    """The call was refused before anybody was asked: it was wrong, or the user had denied it before."""
    USER = "user"
    """The user, in the prompt about this call."""
    SESSION = "session"
    """The user, who had approved the changes of the stage for the session."""
    SETTING_DENY_ALL = "setting:deny-all"
    """``stage_changes`` of the settings file, where there is somebody to ask."""
    SETTING_APPROVE_WRITES = "setting:approve-writes"
    SETTING_PYTHON_OFF = "setting:python-off"
    """The user turned Python off in the settings of the window while the turn ran."""
    RULE_DENY_ALL = "rule:deny-all"
    RULE_APPROVE_WRITES = "rule:approve-writes"
    OPTION_DENY_ALL = "option:--deny-all"
    OPTION_APPROVE_WRITES = "option:--approve-writes"
    NO_TERMINAL = "no_terminal"
    """The command line had no terminal to ask in."""
    NOBODY = "nobody"
    """The question had no answer: its time ran out, the turn was stopped, another stage was opened, or the
    host was closing."""
    GATE_FAILED = "gate_failed"
    """The code that asks failed, which counts as a denial."""
    UNKNOWN = "unknown"
    """The gate did not say."""


def _tell_nobody(_by: DecidedBy) -> None:
    """The ``ApprovalRequest.tell`` of a request that nobody records."""


def _no_changes() -> tuple[str, ...]:
    """The ``ApprovalRequest.changes`` of a tool that has only its preview."""
    return ()


@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    """One tool call waiting for the user.

    ``summary`` is ``Tool.preview`` output; ``arguments_json`` is the raw call
    arguments for a details view. ``must_ask`` is ``Tool.must_ask`` output: when it is not
    empty, the user is asked even after opting in to approve WRITE calls. The gate calls ``tell``
    before it answers, with who or what decided. ``on_stage`` says that the call acts on the stage
    that was open when it was asked for, and on no other. ``changes`` is ``Tool.changes``: it reads the
    stage, so the gate calls it, or ``text``, once, right before it shows the call. ``last_answer`` is what
    the user said to the question before this one, if there was one in the same turn: this one can take its
    place on the screen.
    """

    call_id: str
    tool_name: str
    effect: ToolEffect
    summary: str
    arguments_json: str
    must_ask: str = ""
    tell: Callable[[DecidedBy], None] = field(default=_tell_nobody, repr=False, compare=False)
    on_stage: bool = field(default=False, compare=False)
    changes: Callable[[], tuple[str, ...]] = field(default=_no_changes, repr=False, compare=False)
    last_answer: ApprovalDecision | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if self.effect == ToolEffect.READ:
            raise ValueError("READ tools never need approval")

    def text(self) -> str:
        """What a gate that shows one text shows: ``summary``, or its first line and ``changes``, numbered."""
        changes = self.changes()
        if not changes:
            return self.summary
        title, _, _ = self.summary.partition("\n")
        return "\n".join([title, *(f"{number}. {change}" for number, change in enumerate(changes, start=1))])


class ApprovalGate(Protocol):
    """Asks the user to approve one tool call.

    Rules:
        - The agent calls it for every WRITE and EXTERNAL call, before ``Tool.run``,
          except a repeat of a call it answered DENIED in the same turn: the agent
          rejects that one without asking, unless it is a WRITE call and approved code of
          the turn opened another stage since.
        - An implementation may auto-approve WRITE calls only if the user opted in, for
          the session or in the settings. It must ask the user for every EXTERNAL call, or refuse
          it. Where there is nobody to ask, a rule that the user chose before may approve WRITE
          calls (``RuleApproval``).
        - Where the open stage or the chat can change, the opt-in for the session ends with either
          of them. A request with a ``must_ask`` reason asks in spite of it, and in spite of the
          settings (``SessionApproval``).
          The command line has one stage and one chat, and its ``--approve-writes`` is for
          runs with nobody to ask, so there the opt-in covers every WRITE call.
        - Dismissing the prompt counts as DENIED.
        - The request can be cancelled: the user stops the turn, or the time to answer runs out
          (``ToolExecutor``). It then closes its prompt and lets ``CancelledError`` through at once.
        - It may take back a question about an ``on_stage`` call once another stage is open, with
          AUTO_DENIED and ``DecidedBy.NOBODY``. ``ToolExecutor`` then tells the model what happened.
        - It says who or what decided with ``ApprovalRequest.tell``. One that does not is recorded as
          ``DecidedBy.UNKNOWN``.
    """

    async def request(self, request: ApprovalRequest) -> ApprovalDecision:
        """Wait for the user decision on ``request``."""
        ...


class StageChanges(StrEnum):
    """What happens with a change of the stage where there is somebody to ask: a setting."""

    ASK = "ask"
    """Each change waits for the user."""
    APPROVE_WRITES = "approve-writes"
    """What "for this session" covers in the window runs without a question. The rest still asks."""
    DENY_ALL = "deny-all"
    """Every WRITE and EXTERNAL call is refused: the agent only reads."""

    def allows_more_than(self, other: StageChanges) -> bool:
        """Whether a call can run with this value that would ask, or be refused, with ``other``."""
        return _STRICTEST_FIRST.index(self) > _STRICTEST_FIRST.index(other)


_STRICTEST_FIRST = (StageChanges.DENY_ALL, StageChanges.ASK, StageChanges.APPROVE_WRITES)
_RUNS_PYTHON = frozenset({"run_python", "add_scene_script", "run_scene_program"})
"""The tools that run code, and the question about a program that came with a scene."""

STAGE_CHANGES_NOTES: dict[StageChanges, str] = {
    StageChanges.APPROVE_WRITES: "Stage changes run without asking (stage_changes in the settings file).",
    StageChanges.DENY_ALL: (
        "Stage changes, Python code and MCP tools are refused (stage_changes in the settings file)."
    ),
}
"""What a host tells its user while the setting decides, and not the user."""


class ApprovalRule(StrEnum):
    """What the user chose, before the agent started, for a host with nobody to ask."""

    DENY_ALL = "deny-all"
    """Refuse every WRITE and EXTERNAL call: the agent only reads."""
    APPROVE_WRITES = "approve-writes"
    """Allow the WRITE calls that a session opt-in covers in the window, and refuse the rest."""


_RULES = {
    ApprovalRule.DENY_ALL: DecidedBy.RULE_DENY_ALL,
    ApprovalRule.APPROVE_WRITES: DecidedBy.RULE_APPROVE_WRITES,
}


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
        request.tell(_RULES[self._rule])
        may_run = request.effect is ToolEffect.WRITE and not request.must_ask
        if self._rule is ApprovalRule.APPROVE_WRITES and may_run:
            return ApprovalDecision.APPROVED
        return ApprovalDecision.AUTO_DENIED


def _one_stage() -> object:
    return None


class SessionApproval:
    """What the user approved in advance, or refuses, so that a gate does not ask about it.

    Two things say it:

    - the opt-in, in a prompt, to approve WRITE calls on one stage and in one chat. ``stage_key`` reads
      ``SceneGateway.stage_key``. The keys are compared on every use, so the opt-in never reaches a stage
      opened later, whether or not the host noticed the change. The host calls ``end_session`` when the
      user opens another chat;
    - the setting ``stage_changes`` (``follow``), for every stage and chat. APPROVE_WRITES approves what
      the opt-in covers, and nothing else. DENY_ALL refuses every WRITE and EXTERNAL call.

    ``forget`` is the user who wants to be asked again: it withdraws both, but it does not lift DENY_ALL.
    ``choose_again`` is the user who chose APPROVE_WRITES after that, with a click. ``allow_less`` is the one
    who chose less in the settings of the window: it counts at once, also in the turn that runs. A gate calls
    ``decide`` first, and asks the user if that is None. While it asks, ``refused_by`` can come to say that
    nobody has to answer any more. The host sets ``on_change`` to hear when one of the two is given or ends.
    """

    def __init__(self, stage_key: Callable[[], object] = _one_stage) -> None:
        self.stage_key = stage_key
        self.on_change: Callable[[], None] | None = None
        self._given = False
        self._stage: object = None
        self._rule = StageChanges.ASK
        self._withdrawn = False
        self._python_off = False  # the turn that runs has the tool still

    @property
    def rule(self) -> StageChanges:
        """What the settings say now. ASK if the user withdrew APPROVE_WRITES."""
        return self._rule

    @property
    def python_off(self) -> bool:
        """Whether the user turned Python off, and the turn that runs has its tools still."""
        return self._python_off

    @property
    def active(self) -> bool:
        """True while WRITE calls are approved without asking on the stage that is open now."""
        if self._rule is StageChanges.DENY_ALL:
            return False
        return self._rule is StageChanges.APPROVE_WRITES or self._holds

    @property
    def _holds(self) -> bool:
        """Whether the opt-in is for the stage that is open now."""
        return self._given and self._stage == self.stage_key()

    def covers(self, request: ApprovalRequest) -> bool:
        """Whether ``request`` may run without asking the user."""
        return request.effect is ToolEffect.WRITE and not request.must_ask and self.active

    def refused_by(self, request: ApprovalRequest) -> DecidedBy | None:
        """The setting that refuses ``request`` now, whatever the user would answer, or None."""
        if self._rule is StageChanges.DENY_ALL:
            return DecidedBy.SETTING_DENY_ALL
        python = request.tool_name in _RUNS_PYTHON
        return DecidedBy.SETTING_PYTHON_OFF if self._python_off and python else None

    def decide(self, request: ApprovalRequest) -> ApprovalDecision | None:
        """The answer to ``request`` that needs no question, or None: the gate has to ask the user."""
        if (refused_by := self.refused_by(request)) is not None:
            request.tell(refused_by)
            return ApprovalDecision.AUTO_DENIED
        if not self.covers(request):
            return None
        by_setting = self._rule is StageChanges.APPROVE_WRITES
        request.tell(DecidedBy.SETTING_APPROVE_WRITES if by_setting else DecidedBy.SESSION)
        return ApprovalDecision.APPROVED

    def why_ask(self, request: ApprovalRequest) -> str:
        """Why ``request`` still asks while WRITE calls are approved. Empty if that is not the case."""
        return request.must_ask if request.effect is ToolEffect.WRITE and self.active else ""

    def follow(self, rule: StageChanges) -> None:
        """Do what the settings say from now on.

        The host calls it when it connected, and before a message if the settings changed. Whether they may
        allow more by then is not decided here (``app.settings_in_use``). An APPROVE_WRITES that the user
        withdrew with ``forget`` stays withdrawn as long as this object lives, unless they ``choose_again``:
        only a new start brings it back.
        """
        if rule is StageChanges.APPROVE_WRITES and self._withdrawn:
            rule = StageChanges.ASK
        if rule is StageChanges.DENY_ALL or self._rule.allows_more_than(rule):
            self._given = False  # who allows less wants to be asked, and it does not come back by itself
        changed, self._rule = self._rule is not rule, rule
        self._python_off = False  # the tools are those of the settings now
        self._tell_host(changed)

    def allow_less(self, rule: StageChanges, *, chosen: bool, python_off: bool) -> None:
        """The user clicked in the settings of the window: what allows less than now counts at once.

        ``rule`` is what the settings say after it, and ``chosen`` whether the click changed that.
        ``python_off``: the settings do not have Python any more. A turn can be running, with the tools that
        it began with. What allows more waits for ``follow``, also if the user has changed their mind.
        """
        python_off = python_off or self._python_off
        # The same rule as here, but chosen now: they want to be asked, so the opt-in ends.
        if self._rule.allows_more_than(rule) or (chosen and rule is self._rule):
            self.end_session()
            self.follow(rule)
        self._python_off = python_off

    def remember(self, stage: object) -> None:
        """Opt in for ``stage``, the key read when the request that the user answered arrived.

        Does nothing if another stage is open by now: the user answered about the one before.
        """
        if stage == self.stage_key():
            self._stage = stage
            changed, self._given = not self._given, True
            self._tell_host(changed)

    def end_session(self) -> None:
        """The chat, or the stage, that the user opted in for is no longer the open one."""
        changed, self._given = self._given, False
        self._tell_host(changed)

    def forget(self) -> None:
        """Ask again for every WRITE call from now on."""
        changed, self._given = self._given, False
        if self._rule is StageChanges.APPROVE_WRITES:
            changed = self._withdrawn = True
            self._rule = StageChanges.ASK
        self._tell_host(changed)

    def choose_again(self) -> None:
        """The user chose APPROVE_WRITES after ``forget``: the next ``follow`` with it counts.

        By itself it approves nothing. Only for a click of the user in the settings of this window
        (``app.connection.Connection.apply_click``), never for a tool, an MCP message or a text of a model.
        """
        self._withdrawn = False

    def check_stage(self) -> None:
        """Forget the opt-in for good if its stage is no longer the open one."""
        if not self._holds:
            self.end_session()

    def _tell_host(self, changed: bool) -> None:
        if changed and self.on_change is not None:
            self.on_change()
