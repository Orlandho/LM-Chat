# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""One call of a tool, from its name to its outcome. No other code runs a ``Tool`` (LMCHAT-89).

Every host in which a model calls tools goes through ``ToolExecutor``: the agent loop
(``tool_calling_loop``) and the MCP server over a USD file (``mcp_server/server.py``). So the
effect rules are the same in all of them. They are enforced here, not in the tools:

- READ calls run directly.
- WRITE and EXTERNAL calls run only after ``ApprovalGate.request`` returns APPROVED. A denial,
  or a failing gate, which counts as a denial, is an outcome that says so. AUTO_DENIED is that
  of a host that refused without asking.
- With ``approval_timeout_s``, the gate has that long to answer. Then its request is cancelled, so
  that it can take the question back, and the call is refused with ``UNANSWERED_TEXT``, which does not
  say that the user said no. An answer that comes later changes nothing, whatever it is (LMCHAT-103).
  Nor does one that comes with or after the Stop of the turn, also if the gate swallows that.
- After the gate returns DENIED, an identical call (same tool, same arguments as parsed JSON) in
  the same ``CallScope`` is refused without asking again (LMCHAT-47). A different call still
  asks. Approvals, AUTO_DENIED, gate failures and questions without an answer are never remembered.
- A call that acts on the stage (every WRITE call, and an EXTERNAL one whose spec says
  ``on_stage``) runs only on the stage that was open when its scope was made
  (``SceneGateway.stage_key``). On another one it is refused with ``STAGE_CHANGED_TEXT``: before
  the user is asked, and again right before the tool runs, because the user can open a stage
  while the prompt waits (LMCHAT-83). A gate that takes its question back for that reason gets
  the same text (``ApprovalRequest.on_stage``).
- A stage that such an EXTERNAL call (``run_python``) opens becomes the one of the scope, so
  that "make a new stage and build a table" works. Only if the call never suspended: then
  nothing else ran, so the approved code opened it (``kit/python_executor.py`` tells of the
  one exception). There, a WRITE call that the user denied on the stage before asks again.

How a host uses it::

    scope = executor.new_scope()  # one for each turn of a chat, or for each client of a server
    prepared = await executor.prepare(call, scope)
    outcome = await prepared.run() if isinstance(prepared, ReadyCall) else prepared

The executor keeps the tools to itself. A host sees their ``specs`` and ``effects``, and gets a
``ReadyCall`` for each call that may run. That is only a ticket: what it stands for stays in the
executor, which gives it out in ``prepare`` alone and takes it back at the first ``run``.

A ``ToolOutcome`` says how the call ended. ``tool_result`` words it for the model of the chat;
another host can word it its own way. Any exception that is not a ``ToolError`` is logged here with
its traceback. ``asyncio.CancelledError`` always propagates.

Undo is not here: a host that keeps checkpoints takes them around ``ReadyCall.run``, also for
when it raises. Nor are budgets and events, which are those of a turn.

An observer (``CallObserver``) hears of each call once, when it has ended: with its outcome, who or what
decided about it, and how long the tool ran (LMCHAT-106). It hears of a cancelled one too, whose outcome
nobody else gets. It changes nothing: if it raises, that is logged and the call goes on.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from functools import partial
from types import MappingProxyType
from weakref import WeakKeyDictionary

from ..domain.errors import ToolArgumentError, ToolError
from ..domain.messages import ToolCall, ToolResult
from ..domain.tools import ToolEffect, ToolSpec
from ..domain.values import JsonObject
from ..tools.base import Tool
from ._bad_arguments import not_an_object_text
from ._conversation import INTERNAL_ERROR_TEXT, TIMEOUT_TEXT
from .approval import ApprovalDecision, ApprovalGate, ApprovalRequest, DecidedBy
from .untrusted import wrap_untrusted

_log = logging.getLogger(__name__)

MAX_RESULT_CHARS = 60_000
DENIED_TEXT = "Denied by the user: the tool call was not executed. Do not retry it unless the user asks."
AUTO_DENIED_TEXT = (
    "Denied automatically: this session does not allow the call, and the user was not asked. "
    "The tool call was not executed. Do not retry it."
)
# The setting is the user's own answer to every such call, so the model can say what refused it.
SETTING_DENIED_TEXT = (
    "Denied automatically: the user's settings refuse every call that needs an approval (stage_changes "
    "is deny-all), and the user was not asked. The tool call was not executed. Do not retry it. Tell the "
    "user that this setting refused it."
)
PYTHON_OFF_TEXT = (
    "Denied automatically: the user turned Python off in the settings during this turn, and was not asked. "
    "The code was not executed. Do not retry it. Tell the user that this setting refused it."
)
# The TypeScript agent (ts/agent/src/loop.ts) uses the same text.
REPEATED_DENIAL_TEXT = (
    "Denied automatically: the user already denied this same call in this turn, and was not asked "
    "again. The tool call was not executed. Do not retry it unless the user asks."
)
# The window shows this text and the next one to the user too.
UNANSWERED_TEXT = (
    "Not run: this call needs an approval, and nobody answered in time. The user did not deny it. The "
    "tool call was not executed. Do not retry it in this turn. Tell the user to send the request again "
    "when they can approve it."
)
STAGE_CHANGED_TEXT = (
    "Not run: another stage was opened, or the stage was closed, after this turn started. A turn can "
    "change another stage only if one of its own approved calls opened it, and it was open when that "
    "call ended. This call changed nothing in any stage. Do not retry it in this turn. Tell the user "
    "to send the request again if they want it on the stage that is open now."
)


class OutcomeKind(StrEnum):
    """How a call ended."""

    OK = "ok"
    UNKNOWN_TOOL = "unknown_tool"
    NOT_AN_OBJECT = "not_an_object"
    """Its arguments are not a JSON object."""
    INVALID_ARGUMENTS = "invalid_arguments"
    """The tool raised ``ToolArgumentError``, in ``preview`` or in ``run``."""
    TOOL_ERROR = "tool_error"
    """The tool raised another ``ToolError``, in ``preview`` or in ``run``."""
    NOT_PREPARED = "not_prepared"
    """The preview failed with an unexpected exception, so nobody was asked."""
    DENIED = "denied"
    """The user said no, or the gate failed: then ``ToolOutcome.error`` is set."""
    AUTO_DENIED = "auto_denied"
    UNANSWERED = "unanswered"
    """The time to approve it ran out."""
    REPEATED_DENIAL = "repeated_denial"
    STAGE_CHANGED = "stage_changed"
    TIMEOUT = "timeout"
    UNEXPECTED = "unexpected"
    """The tool raised an exception that is not a ``ToolError``."""
    CANCELLED = "cancelled"
    """The host cancelled the call, before or while the tool ran. Only a ``CallObserver`` gets it."""


_INVALID = frozenset({OutcomeKind.UNKNOWN_TOOL, OutcomeKind.NOT_AN_OBJECT, OutcomeKind.INVALID_ARGUMENTS})
_FROM_THE_TOOL = frozenset({OutcomeKind.OK, OutcomeKind.INVALID_ARGUMENTS, OutcomeKind.TOOL_ERROR})


@dataclass(frozen=True, slots=True)
class ToolOutcome:
    """How ``call`` ended, whether or not the tool ran.

    ``text`` is what the tool returned if ``kind`` is OK, and otherwise what the model of the chat
    is told. ``error`` is the exception behind it, if any, without its traceback (``_forget_frames``).
    ``effect`` is None for an unknown tool. ``ran`` is True once ``Tool.run`` was called, so the call
    may have changed something.
    """

    kind: OutcomeKind
    call: ToolCall
    text: str
    effect: ToolEffect | None = None
    error: Exception | None = None
    ran: bool = False

    def __post_init__(self) -> None:
        _forget_frames(self.error)

    @property
    def invalid(self) -> bool:
        """The call itself was wrong, so the model has to repair it."""
        return self.kind in _INVALID

    @property
    def untrusted(self) -> bool:
        """``text`` comes from running an EXTERNAL tool: its output, or the text of its error."""
        return self.ran and self.effect is ToolEffect.EXTERNAL and self.kind in _FROM_THE_TOOL


def _forget_frames(error: BaseException | None) -> None:
    """Let go of the frames behind ``error``. Whoever caught it has logged its traceback if need be.

    A frame keeps what the tool was working on, such as a stage, and it can keep its callers too, up to
    the coroutine that runs the turn. One of those has the outcome in a variable, so that circle would
    stay until Python's garbage collector runs: with Python 3.12, that of Kit 110, after each failure
    of ``run_python``.
    """
    pending = [error]
    while pending:
        link = pending.pop()
        if link is not None and link.__traceback__ is not None:
            link.__traceback__ = None
            pending += [link.__cause__, link.__context__]


def tool_result(outcome: ToolOutcome) -> ToolResult:
    """``outcome`` for the model of the chat.

    What running a tool gave is cut to ``MAX_RESULT_CHARS``. If it is untrusted, it goes in the
    envelope of ``untrusted`` with ``ToolResult.trusted=False``. The texts of the executor (denials,
    unknown tools, timeouts) and all READ and WRITE results are trusted and not wrapped.
    """
    call, content, untrusted = outcome.call, outcome.text, outcome.untrusted
    if outcome.ran:
        content = _truncate(content)
    if untrusted:
        content = wrap_untrusted(call.name, call.id, content)
    is_error = outcome.kind is not OutcomeKind.OK
    return ToolResult(call.id, call.name, content, is_error=is_error, trusted=not untrusted)


def _truncate(text: str) -> str:
    if len(text) <= MAX_RESULT_CHARS:
        return text
    return text[:MAX_RESULT_CHARS] + f"\n[... {len(text) - MAX_RESULT_CHARS} more characters truncated]"


@dataclass(frozen=True, slots=True)
class CallReport:
    """What a ``CallObserver`` hears about a call that ended. ``run_s`` is None if the tool did not run."""

    outcome: ToolOutcome
    decided_by: DecidedBy
    run_s: float | None


CallObserver = Callable[[CallReport], None]


class _UnansweredError(Exception):
    """The time to approve a call ran out."""


class _Decision:
    """Who or what decided about one call. ``by`` is None while the gate, which was asked, has not said it."""

    def __init__(self) -> None:
        self.by: DecidedBy | None = DecidedBy.NOT_ASKED
        self.asking = False

    def tell(self, by: DecidedBy) -> None:
        """``ApprovalRequest.tell``. What the gate says once it is not asked any more does not count."""
        if self.asking:
            self.by = by

    @property
    def is_of_the_user(self) -> bool:
        """Whether the user answered a question about the call."""
        return self.by is DecidedBy.USER


class CallScope:
    """What one turn of a chat, or one client of a server, remembers between its calls.

    ``stage`` is the ``SceneGateway.stage_key`` of the stage that they may act on: the one that was
    open at the start, or that approved code of the scope opened since. ``denied`` has the
    ``_call_key`` of each call that the user denied. ``last_answer`` is what they said to the last question,
    if they answered it. Only the executor makes and changes a scope.
    """

    def __init__(self, stage: object) -> None:
        self.stage = stage
        self.denied: set[tuple[str, str]] = set()
        self.last_answer: ApprovalDecision | None = None


@dataclass(frozen=True, slots=True, eq=False, weakref_slot=True)
class ReadyCall:
    """A call that passed every check of ``ToolExecutor.prepare``, which is the only one to give it out."""

    call: ToolCall
    effect: ToolEffect
    _run: Callable[[ReadyCall], Awaitable[ToolOutcome]] = field(repr=False)

    async def run(self) -> ToolOutcome:
        """Run the tool, once, and say how it ended.

        A call that acts on the stage does not run if another stage is open by now.

        Raises:
            RuntimeError: it ran before, or no executor gave it out.
        """
        return await self._run(self)


@dataclass(frozen=True, slots=True)
class _Prepared:
    """What a ``ReadyCall`` stands for.

    ``stage`` is the one of ``scope`` when the user was asked. Another call of the scope can open a
    stage before this one runs, where a host runs several at a time: the approval is not for that one.
    """

    tool: Tool
    spec: ToolSpec
    call: ToolCall
    arguments: JsonObject
    scope: CallScope
    stage: object
    decision: _Decision


class ToolExecutor:
    """Holds the tools of a host and runs their calls under the rules of the module docstring.

    The spec of each tool is read once, so the rules apply to what the model was offered.
    ``stage_key`` is ``SceneGateway.stage_key``. ``timeout_s`` stops a tool that awaits, not one
    that is synchronous. ``approval_timeout_s`` is how long the gate may take to answer about one
    call, with the time that the question waits for others. None means no limit. ``on_call`` is the
    observer.
    """

    def __init__(
        self,
        tools: Sequence[Tool],
        approval: ApprovalGate,
        stage_key: Callable[[], object],
        *,
        timeout_s: float | None,
        approval_timeout_s: float | None = None,
        on_call: CallObserver | None = None,
    ) -> None:
        """Take ``tools``.

        Raises:
            ValueError: two of them have the same name.
        """
        self._tools: dict[str, tuple[Tool, ToolSpec]] = {}
        for tool in tools:
            spec = tool.spec
            if spec.name in self._tools:
                raise ValueError(f"duplicate tool name: {spec.name}")
            self._tools[spec.name] = (tool, spec)
        self._approval = approval
        self._stage_key = stage_key
        self._timeout_s = timeout_s
        self._approval_timeout_s = approval_timeout_s
        self._on_call = on_call
        self._prepared: WeakKeyDictionary[ReadyCall, _Prepared] = WeakKeyDictionary()
        self.specs: tuple[ToolSpec, ...] = tuple(spec for _, spec in self._tools.values())
        """What to offer to the model, in the order of ``tools``."""
        self.effects: Mapping[str, ToolEffect] = MappingProxyType({s.name: s.effect for s in self.specs})
        """The effect of each tool. Its keys are the names that ``prepare`` knows."""

    def new_scope(self) -> CallScope:
        """The memory for a new turn, or client, whose calls act on the stage that is open now."""
        return CallScope(self._stage_key())

    # ------------------------------------------------------------------ before the tool

    async def prepare(self, call: ToolCall, scope: CallScope) -> ReadyCall | ToolOutcome:
        """Check ``call`` and, for WRITE and EXTERNAL tools, ask for approval.

        Returns the call, ready to run, or the outcome of one that will not run.
        """
        decision = _Decision()
        try:
            prepared = await self._prepare(call, scope, decision)
        except BaseException:  # the gate waited when the host cancelled the call
            self._report(self._cancelled(call), decision)
            raise
        if isinstance(prepared, ToolOutcome):
            self._report(prepared, decision)
        return prepared

    async def _prepare(
        self, call: ToolCall, scope: CallScope, decision: _Decision
    ) -> ReadyCall | ToolOutcome:
        unknown = self.unknown_tool(call)
        if unknown is not None:
            return unknown
        tool, spec = self._tools[call.name]
        try:
            prepared = _Prepared(tool, spec, call, call.parse_arguments(), scope, scope.stage, decision)
        except ToolArgumentError as exc:
            text = not_an_object_text(call, exc)
            return ToolOutcome(OutcomeKind.NOT_AN_OBJECT, call, text, spec.effect, exc)
        if spec.effect is not ToolEffect.READ:
            if self._is_on_another_stage(prepared):  # do not ask about what cannot run
                return ToolOutcome(OutcomeKind.STAGE_CHANGED, call, STAGE_CHANGED_TEXT, spec.effect)
            refusal = await self._approve(prepared)
            if refusal is not None:
                return refusal
        else:
            decision.by = DecidedBy.NOT_NEEDED
        ready = ReadyCall(call, spec.effect, self._run)
        self._prepared[ready] = prepared
        return ready

    def unknown_tool(self, call: ToolCall) -> ToolOutcome | None:
        """The outcome of ``call`` if it names no tool of this executor, else None."""
        if call.name in self._tools:
            return None
        available = ", ".join(sorted(self._tools)) or "none"
        text = f"Error: unknown tool {call.name!r}. Available tools: {available}."
        return ToolOutcome(OutcomeKind.UNKNOWN_TOOL, call, text)

    def _is_on_another_stage(self, prepared: _Prepared) -> bool:
        """Whether the call would change a stage other than the one it is for."""
        return _acts_on_stage(prepared.spec) and self._stage_key() != prepared.stage

    async def _approve(self, prepared: _Prepared) -> ToolOutcome | None:
        """Ask the gate, unless the user already denied this same call. Returns None if it may run."""
        shown = self._preview(prepared)
        if isinstance(shown, ToolOutcome):
            return shown
        key, summary, must_ask = shown
        call, effect, decided = prepared.call, prepared.spec.effect, prepared.decision
        scope = prepared.scope
        last_answer, scope.last_answer = scope.last_answer, None  # until this question has an answer
        request = ApprovalRequest(
            call.id,
            call.name,
            effect,
            summary,
            call.arguments_json,
            must_ask,
            tell=decided.tell,
            on_stage=_acts_on_stage(prepared.spec),
            changes=partial(prepared.tool.changes, prepared.arguments),
            last_answer=last_answer,
        )
        decided.by, decided.asking = None, True
        try:
            decision = await self._ask(request)
        except _UnansweredError:
            decided.by = DecidedBy.NOBODY  # whatever the gate said too late
            return ToolOutcome(OutcomeKind.UNANSWERED, call, UNANSWERED_TEXT, effect)
        except Exception as exc:
            # Not remembered: the user did not answer.
            _log.exception("approval gate failed for %s; treated as denied", call.name)
            decided.by = DecidedBy.GATE_FAILED
            return ToolOutcome(OutcomeKind.DENIED, call, DENIED_TEXT, effect, exc)
        finally:
            decided.asking = False
        decided.by = decided.by or DecidedBy.UNKNOWN
        if decided.is_of_the_user:
            scope.last_answer = decision
        elif decision is ApprovalDecision.APPROVED:  # in advance, so there was no question
            scope.last_answer = last_answer
        if decision is ApprovalDecision.APPROVED:
            return None
        if decision is ApprovalDecision.AUTO_DENIED:
            kind, text = OutcomeKind.AUTO_DENIED, _refusal_text(decided.by)
            if self._is_on_another_stage(prepared):  # the gate took the question back
                kind, text = OutcomeKind.STAGE_CHANGED, STAGE_CHANGED_TEXT
            return ToolOutcome(kind, call, text, effect)
        scope.denied.add(key)
        return ToolOutcome(OutcomeKind.DENIED, call, DENIED_TEXT, effect)

    async def _ask(self, request: ApprovalRequest) -> ApprovalDecision:
        """The answer of the gate, if it comes in time.

        ``asyncio.timeout`` alone would let a late answer through: it raises nothing if the gate swallows
        the cancellation, and it cancels nothing while the gate blocks the event loop. A Stop has the same
        problem: ``asyncio.wait_for`` of Python 3.11 swallows one that comes together with the answer.

        Raises:
            _UnansweredError: the time ran out, whatever the gate did then.
            CancelledError: the turn was stopped, whatever the gate did then.
            Exception: the gate failed.
        """
        stops = _stops()
        limit = asyncio.timeout(self._approval_timeout_s)
        try:
            async with limit:
                decision = await self._approval.request(request)
        except Exception as exc:
            if _stops() > stops:
                raise asyncio.CancelledError from None
            if not _is_over(limit):
                raise
            if not isinstance(exc, TimeoutError):  # that one is how ``limit`` ends
                _log.exception("approval gate failed for %s after its time ran out", request.tool_name)
            raise _UnansweredError from None
        if _stops() > stops:
            raise asyncio.CancelledError
        if _is_over(limit):
            raise _UnansweredError
        return decision

    def _preview(self, prepared: _Prepared) -> tuple[tuple[str, str], str, str] | ToolOutcome:
        """Key, summary and ``must_ask`` of a call to approve, or why the user is not asked about it."""
        call, tool, arguments = prepared.call, prepared.tool, prepared.arguments
        effect = prepared.spec.effect
        try:
            key = _call_key(call.name, arguments)
            if key in prepared.scope.denied:
                return ToolOutcome(OutcomeKind.REPEATED_DENIAL, call, REPEATED_DENIAL_TEXT, effect)
            return key, tool.preview(arguments), tool.must_ask(arguments)
        except ToolArgumentError as exc:
            text = f"Error: invalid arguments: {exc}"
            return ToolOutcome(OutcomeKind.INVALID_ARGUMENTS, call, text, effect, exc)
        except ToolError as exc:
            return ToolOutcome(OutcomeKind.TOOL_ERROR, call, f"Error: {exc}", effect, exc)
        except Exception as exc:
            _log.exception("preview of %s failed", call.name)
            text = f"Error: the call could not be prepared ({type(exc).__name__})."
            return ToolOutcome(OutcomeKind.NOT_PREPARED, call, text, effect, exc)

    # ------------------------------------------------------------------ the tool

    async def _run(self, ready: ReadyCall) -> ToolOutcome:
        """Run the call of ``ready``, and report it to the observer."""
        prepared = self._prepared.pop(ready, None)
        if prepared is None:
            raise RuntimeError("a call runs once, and only if ToolExecutor.prepare gave it out")
        clock = asyncio.get_running_loop().time
        start = clock()
        try:
            outcome = await self._run_prepared(prepared)
        except BaseException:
            self._report(self._cancelled(prepared.call, ran=True), prepared.decision, clock() - start)
            raise
        self._report(outcome, prepared.decision, clock() - start if outcome.ran else None)
        return outcome

    async def _run_prepared(self, prepared: _Prepared) -> ToolOutcome:
        """Run the tool, on the stage that the call is for if it acts on one.

        A stage that the code of an EXTERNAL call opened becomes the one of the scope.
        """
        spec, scope = prepared.spec, prepared.scope
        # Nothing suspends between this check and the tool: entering the timeout does not.
        if self._is_on_another_stage(prepared):
            return ToolOutcome(OutcomeKind.STAGE_CHANGED, prepared.call, STAGE_CHANGED_TEXT, spec.effect)
        if spec.effect is not ToolEffect.EXTERNAL or not spec.on_stage:
            return await self._run_tool(prepared)
        # Callbacks run in order, so if the call suspends, this one runs before the call goes on.
        # If it never ran, the user could not act meanwhile, so the code opened the stage.
        suspended = asyncio.Event()
        probe = asyncio.get_running_loop().call_soon(suspended.set)
        outcome = await self._run_tool(prepared)
        probe.cancel()
        if not suspended.is_set() and (stage := self._stage_key()) != prepared.stage:
            scope.stage = stage
            # An edit that the user denied for the first stage may be right in this one: it asks again.
            scope.denied = {key for key in scope.denied if not self._is_edit(key[0])}
        return outcome

    def _is_edit(self, name: str) -> bool:
        _, spec = self._tools[name]
        return spec.effect is ToolEffect.WRITE

    async def _run_tool(self, prepared: _Prepared) -> ToolOutcome:
        call, effect = prepared.call, prepared.spec.effect
        try:
            async with asyncio.timeout(self._timeout_s):
                text = await prepared.tool.run(prepared.arguments)
        except ToolArgumentError as exc:
            text = f"Error: invalid arguments: {exc}"
            return ToolOutcome(OutcomeKind.INVALID_ARGUMENTS, call, text, effect, exc, ran=True)
        except ToolError as exc:
            return ToolOutcome(OutcomeKind.TOOL_ERROR, call, f"Error: {exc}", effect, exc, ran=True)
        except Exception as exc:
            if isinstance(exc, TimeoutError) and self._timeout_s is not None:
                text = f"{TIMEOUT_TEXT} {self._timeout_s:g}s."
                return ToolOutcome(OutcomeKind.TIMEOUT, call, text, effect, exc, ran=True)
            _log.exception("tool %s raised an unexpected error", call.name)
            text = f"{INTERNAL_ERROR_TEXT} ({type(exc).__name__})."
            return ToolOutcome(OutcomeKind.UNEXPECTED, call, text, effect, exc, ran=True)
        return ToolOutcome(OutcomeKind.OK, call, text, effect, ran=True)

    # ------------------------------------------------------------------ the observer

    def _cancelled(self, call: ToolCall, *, ran: bool = False) -> ToolOutcome:
        return ToolOutcome(OutcomeKind.CANCELLED, call, "", self.effects.get(call.name), ran=ran)

    def _report(self, outcome: ToolOutcome, decision: _Decision, run_s: float | None = None) -> None:
        """Tell the observer how a call ended. What goes wrong there stays there."""
        if self._on_call is None:
            return
        by = decision.by or DecidedBy.NOBODY  # the call was cancelled while the gate was asked
        try:
            self._on_call(CallReport(outcome, by, run_s))
        except Exception as exc:
            # Not its text, which can quote the call. The host may have nothing that hides a key.
            with contextlib.suppress(Exception):  # what fails can be the log itself
                _log.warning("a tool call could not be recorded: %s", type(exc).__name__)


def _acts_on_stage(spec: ToolSpec) -> bool:
    """Whether a call of the tool changes the open stage, or can."""
    return spec.effect is ToolEffect.WRITE or (spec.effect is ToolEffect.EXTERNAL and spec.on_stage)


def _stops() -> int:
    """How many times the running task was told to stop. ``asyncio.timeout`` takes its own one back."""
    task = asyncio.current_task()
    return 0 if task is None else task.cancelling()


def _is_over(limit: asyncio.Timeout) -> bool:
    """Whether the time of ``limit`` ran out: it fired, or it would have if the event loop had been free."""
    end = limit.when()
    return limit.expired() or (end is not None and asyncio.get_running_loop().time() >= end)


def _refusal_text(by: DecidedBy) -> str:
    """What the model is told about a call that the host refused without asking."""
    texts = {
        DecidedBy.SETTING_DENY_ALL: SETTING_DENIED_TEXT,
        DecidedBy.SETTING_PYTHON_OFF: PYTHON_OFF_TEXT,
    }
    return texts.get(by, AUTO_DENIED_TEXT)


def _call_key(name: str, arguments: JsonObject) -> tuple[str, str]:
    """Equal only for the same tool and the same JSON arguments; key order does not count."""
    return name, json.dumps(arguments, sort_keys=True)
