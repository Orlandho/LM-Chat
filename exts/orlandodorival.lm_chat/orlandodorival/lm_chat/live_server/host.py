# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""LM Chat as the host of the server: the scene tools on the open stage, for another AI. Kit-free.

``SceneHost`` runs every call through a ``ToolExecutor`` of its own (``agent.tool_executor``), so the rules
are those of the chat, and there is no second copy of them. Its gate is ``Questions``.

The stage
    A change is for the stage that is open when it arrives. If another one is open when the user answers,
    the executor refuses it. A new stage does not stop the server: the next call is for that one.

What the user denied
    All other AIs share one ``CallScope`` for each stage. So a change that the user denied is not asked
    again while the server runs, whoever sends it: a client can use any name, and the newer version of the
    protocol has no sessions. ``ask_again``, a button in the window, forgets the denials.

The chat
    While a turn of the chat runs, changes of other AIs are refused, and reads go on. It is looked at
    when the user is about to be asked, while the question is open, and right before the change. The other
    way round nothing can mix: a change runs from its start to its end without giving the loop to anybody,
    so the chat cannot come in between. Each change is one undo step, as those of the chat
    (``SceneGateway.apply``).

What the other AI is told
    The texts here are its own: those of the executor speak of the turn of a chat. They quote nothing. A
    result, and the error of a tool, goes through ``calls``, which marks what comes from the stage as data.
"""

from __future__ import annotations

import asyncio
import json
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import partial

from ..agent.tool_executor import (
    CallObserver,
    CallScope,
    OutcomeKind,
    ReadyCall,
    ToolExecutor,
    ToolOutcome,
)
from ..domain.errors import ToolError
from ..domain.messages import ToolCall
from ..domain.tools import ToolEffect, ToolSpec
from ..scene.gateway import SceneGateway
from ..tools._text import reveal_hidden
from ..tools.recording import RecordingGateway
from ..tools.scene_tools import make_scene_tools
from .port import (
    CallDone,
    CallRefused,
    Clock,
    Ending,
    LiveCall,
    LiveClient,
    LiveStage,
    PreparedCall,
    SystemClock,
)
from .questions import MAX_IN_A_ROW, MAX_SHOWN_CHARS, PAUSE_SECONDS, NotAsked, Questions, name_of

MAX_CALLS_SHOWN = 5
MAX_CLIENTS_SHOWN = 3
_MAX_REASON = 1000  # characters of the error of an approved change, for the user

DENIED_TEXT = (
    "Not run: the user said no to this change in LM Chat. Nothing changed. Do not send it again, in this or "
    "another form, unless the user asks for it. Ask the user what they want instead."
)
REPEATED_TEXT = (
    "Not run: the user already said no to this same change in LM Chat, so they were not asked again. Nothing "
    'changed. If the user wants it now, they press "Ask me again" in LM Chat first.'
)
STAGE_CHANGED_TEXT = (
    "Not run: the user opened another stage, or closed the stage, after you sent this change. It changed "
    "nothing in any stage. Read the stage that is open now before you send another change."
)
CANNOT_ASK_TEXT = (
    "Not run: LM Chat could not ask the user about this change. Nothing changed. The log of Omniverse tells "
    "more. Do not send it again until the user says so."
)
FAILED_TEXT = (
    "The call failed with an unexpected error; the log of Omniverse tells more. Read the stage before you go "
    "on."
)
NOT_ASKED_TEXTS = {
    NotAsked.NOBODY: (
        "Not run: there is nobody to ask. LM Chat has no window here, and it makes no change of another AI "
        "that the user did not approve. Nothing changed. You can only read the stage."
    ),
    NotAsked.PAUSED: (
        f"Not run: the last {MAX_IN_A_ROW} questions to the user in LM Chat brought no approval, so they are "
        f"asked nothing for up to {PAUSE_SECONDS:g} seconds. Nothing changed. Stop sending changes, and ask "
        "the user here what they want."
    ),
    NotAsked.CHAT: (
        "Not run: LM Chat's own chat is working for the user, and nobody else changes the stage meanwhile. "
        "Nothing changed. You can read the stage. Send the change again when the chat has finished."
    ),
    NotAsked.TOO_LONG: (
        f"Not run: the change is too long for the user to read, over {MAX_SHOWN_CHARS} characters as shown. "
        "Nothing changed. Send it in smaller parts."
    ),
}
_REFUSED_TEXTS = {
    OutcomeKind.DENIED: DENIED_TEXT,
    OutcomeKind.REPEATED_DENIAL: REPEATED_TEXT,
    OutcomeKind.STAGE_CHANGED: STAGE_CHANGED_TEXT,
}

# The same for the user, in the list of the last calls.
_WAITING = "waits for you"
_TOO_LATE = "you approved it, but the other AI did not wait any more: not done"
_NOT_ASKED_NOTES = {
    NotAsked.NOBODY: "refused: nobody to ask",
    NotAsked.PAUSED: "refused without asking you, after several questions in a row without an approval",
    NotAsked.CHAT: "refused: the chat was working",
    NotAsked.TOO_LONG: "refused: too long to show you",
}
_REFUSED_NOTES = {
    OutcomeKind.DENIED: "you said no",
    OutcomeKind.REPEATED_DENIAL: "refused: you had said no to the same change",
    OutcomeKind.STAGE_CHANGED: "refused: another stage was open",
    OutcomeKind.INVALID_ARGUMENTS: "refused: it was not a valid request",
}
_ENDED_NOTES = {
    Ending.TIME: "nobody answered in time",
    Ending.CANCELLED: "the other AI took it back",
    Ending.HUNG_UP: "the other AI went away",
    Ending.STOPPED: "refused: the server was turned off",
}

_NOBODY_WAITED = (
    "You approved the change, but the other AI did not wait any more, so it was not made. Nothing changed."
)
_CHAT_CAME_FIRST = (
    "You approved the change, but the chat is working now, so it was not made. Nothing changed."
)


def _nothing() -> None:
    """Nobody wants to know."""


class CallNote:
    """One call, for the user: when it came, who sent it, which tool, and how it ended."""

    def __init__(self, call: LiveCall) -> None:
        self.result = "stopped"
        self._start = f"{_now()}  {name_of(call.client)}  {call.tool.name}"

    def __str__(self) -> str:
        """The note as one line."""
        return f"{self._start}: {self.result}"


class SceneHost(LiveStage):
    """The scene tools on the stage that ``scene`` has open (see the module docstring).

    ``chat_is_busy`` tells whether a turn of the chat runs. ``clock`` is that of the server.
    ``on_change`` is called when ``calls`` or ``clients`` changed. ``on_call`` is the observer of the
    executor: it hears how each call ended, but not of one that the user approved too late.
    """

    def __init__(
        self,
        scene: SceneGateway,
        chat_is_busy: Callable[[], bool],
        *,
        clock: Clock | None = None,
        on_change: Callable[[], None] = _nothing,
        on_call: CallObserver | None = None,
    ) -> None:
        self.questions = Questions(clock or SystemClock(), chat_is_busy)
        self._chat_is_busy = chat_is_busy
        self._on_change = on_change
        self._gateway = RecordingGateway(scene)
        self._executor = ToolExecutor(
            [tool for tool in make_scene_tools(self._gateway) if tool.spec.effect is not ToolEffect.EXTERNAL],
            self.questions,
            self._gateway.stage_key,
            timeout_s=None,
            on_call=on_call,
        )
        self._scope = self._executor.new_scope()
        self._calls: deque[CallNote] = deque(maxlen=MAX_CALLS_SHOWN)
        self._clients: OrderedDict[str, str] = OrderedDict()  # by name, when it was last heard

    # ------------------------------------------------------------------ for the user

    @property
    def calls(self) -> tuple[str, ...]:
        """The last calls, the newest first, one line each."""
        return tuple(str(note) for note in reversed(self._calls))

    @property
    def clients(self) -> tuple[str, ...]:
        """The AIs that sent something, the last one first, each with the time of it."""
        return tuple(f"{name}, last heard at {time}" for name, time in reversed(self._clients.items()))

    @property
    def refuses_without_asking(self) -> bool:
        """Whether ``ask_again`` would change something: a denial is remembered, or nothing is asked now."""
        return bool(self._scope.denied) or self.questions.paused_for > 0

    def ask_again(self) -> None:
        """Forget what the user denied, and ask about every change from now on."""
        self._scope = self._executor.new_scope()
        self.questions.ask_again()
        self._on_change()

    def forget(self) -> None:
        """Start as new, for a new run of the server."""
        self._calls.clear()
        self._clients.clear()
        self.ask_again()

    # ------------------------------------------------------------------ LiveStage

    def tools(self) -> Sequence[ToolSpec]:
        """See ``LiveStage.tools``."""
        return self._executor.specs

    def heard_from(self, client: LiveClient) -> None:
        """See ``LiveStage.heard_from``."""
        name = name_of(client)
        self._clients[name] = _now()
        self._clients.move_to_end(name)
        if len(self._clients) > MAX_CLIENTS_SHOWN:
            self._clients.popitem(last=False)
        self._on_change()

    async def prepare(self, call: LiveCall) -> PreparedCall | CallRefused:
        """See ``LiveStage.prepare``."""
        note = CallNote(call)
        self._calls.append(note)
        request = ToolCall(call.id, call.tool.name, json.dumps(call.arguments))
        scope = self._scope_now()  # before the line: a change is for the stage that is open when it comes
        not_asked: NotAsked | None = None
        if call.tool.effect is ToolEffect.READ:
            outcome = await self._executor.prepare(request, scope)
        else:
            self._end(note, _WAITING)
            try:
                async with self.questions.in_line(call) as turn:
                    outcome = await self._executor.prepare(request, scope)
            except asyncio.CancelledError:
                self._end(note, _ENDED_NOTES[call.ending] if call.ending else "stopped")
                raise
            not_asked = turn.not_asked
        if isinstance(outcome, ReadyCall):
            if call.tool.effect is not ToolEffect.READ:
                note.result = _TOO_LATE  # it runs now, and says how it ended, unless the call has ended
            return _Prepared(partial(self._run, outcome, note), partial(self._too_late, note))
        if not_asked is not None:
            self._end(note, _NOT_ASKED_NOTES[not_asked])
            return CallRefused(NOT_ASKED_TEXTS[not_asked])
        return self._refused(outcome, note)

    # ------------------------------------------------------------------

    async def _run(self, ready: ReadyCall, note: CallNote) -> CallDone | CallRefused:
        """Run a call that ``prepare`` gave out. Nothing is awaited before the tool."""
        is_change = ready.effect is not ToolEffect.READ
        if is_change and self._chat_is_busy():
            self._end(note, _NOT_ASKED_NOTES[NotAsked.CHAT])
            self.questions.tell(_CHAT_CAME_FIRST)
            return CallRefused(NOT_ASKED_TEXTS[NotAsked.CHAT])
        self._gateway.take()  # what the preview or another call read is not the result of this one
        outcome = await ready.run()
        data = self._gateway.take()
        if outcome.kind is OutcomeKind.OK:
            self._end(note, "you approved it: done" if is_change else "done")
            return CallDone(outcome.text, data)
        if is_change:
            self.questions.tell(_not_done(outcome))
        return self._refused(outcome, note)

    def _scope_now(self) -> CallScope:
        """The scope of the stage that is open now. What was denied on another one may be right here."""
        if self._scope.stage != self._gateway.stage_key():
            self._scope = self._executor.new_scope()
        return self._scope

    def _refused(self, outcome: ToolOutcome, note: CallNote) -> CallRefused:
        """Why the call did not do what it asked, for the other AI in its own words, and for the user.

        Raises:
            ToolError: the tool refused the arguments or failed.
        """
        self._end(note, _REFUSED_NOTES.get(outcome.kind, "failed"))
        if isinstance(outcome.error, ToolError):
            raise outcome.error
        if outcome.kind is OutcomeKind.DENIED and outcome.error is not None:  # the gate failed
            return CallRefused(CANNOT_ASK_TEXT)
        return CallRefused(_REFUSED_TEXTS.get(outcome.kind, FAILED_TEXT))

    def _too_late(self, note: CallNote) -> None:
        """The user clicked Approve, and would take the change for made."""
        self._end(note, _TOO_LATE)
        self.questions.tell(_NOBODY_WAITED)

    def _end(self, note: CallNote, result: str) -> None:
        note.result = result
        self._on_change()


@dataclass(frozen=True, slots=True)
class _Prepared(PreparedCall):
    """A call that the executor lets run: what running it does, and what to do if it came too late."""

    work: Callable[[], Awaitable[CallDone | CallRefused]]
    drop: Callable[[], None]

    async def run(self) -> CallDone | CallRefused:
        """See ``PreparedCall.run``."""
        return await self.work()

    def too_late(self) -> None:
        """See ``PreparedCall.too_late``."""
        self.drop()


def _now() -> str:
    return f"{datetime.now():%H:%M:%S}"


def _not_done(outcome: ToolOutcome) -> str:
    """Why a change that the user approved was not made, for the user."""
    if outcome.kind is OutcomeKind.STAGE_CHANGED:
        return "You approved the change, but another stage is open now, so it was not made. Nothing changed."
    reason = reveal_hidden(outcome.text[:_MAX_REASON])
    return f"You approved the change, but it could not be made. {reason}"
