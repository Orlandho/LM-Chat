# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The questions to the user about the changes of another AI: their line, their timing and their rules.

``Questions`` is the approval gate of ``host.SceneHost`` and of nothing else. The chat has its own gate, so
what the user approved in the chat approves nothing here, and nothing here approves anything there. Only a
click on Approve in the question itself approves: there is no "approve for the session", and no setting.

What there is to show goes to a ``QuestionView``. In Kit that is ``kit.live``, which only draws and passes
the clicks on.

The line
    One question at a time, in the order in which the changes came. A change is checked when its turn
    comes, and not before, so a second one that is the same as one just denied is not asked about.

When the user is not asked (``NotAsked``), and the change is refused at once
    - Nobody can be asked: there is no window.
    - ``MAX_IN_A_ROW`` questions in a row brought no approval, because the user said no or the other AI
      took the question back. Three, because the first no can be a misunderstanding, the second one an
      answer to a correction, and the third says that asking does not help. Then nothing is asked for
      ``PAUSE_SECONDS``: long enough for an AI in a loop to give up and end its turn, and short enough
      for a user who changed their mind and does not see the button that ends it (``ask_again``). After
      the pause one more question can come, and if it is not approved either, the pause starts again.
      A question that nobody answers does not count: it takes the whole time of its call, so it cannot
      come often.
    - The chat runs a turn. The model of the chat reads the stage and plans its changes on it, so nobody
      else changes it meanwhile, and there are never two prompts at once. A turn that starts while a
      question is open puts the question away: the user is at the chat now.
    - The change is too long to read (``MAX_SHOWN_CHARS``), so an approval would mean nothing.

Clicks
    A question can take the place of another, or come up under the mouse, right when the user clicks. So
    clicks count only after ``GUARD_TICKS`` ticks of ``TICK_SECONDS``, about half a second. It counts ticks
    and not the time since the question came up, because Omniverse can stand still for seconds: a click
    from that time was meant for something else. Such a click can still be on its way at the first tick after
    that, so one more tick has to pass then, once for each question. A click also names its question, by
    number, and one for an earlier question does nothing. Closing the question says no, at any time.

A question that goes away without an answer says why, in the same place, until the user closes that notice
or the next question comes, which then says it too.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import Enum, auto
from typing import Protocol

from ..agent.approval import ApprovalDecision, ApprovalGate, ApprovalRequest, DecidedBy
from ..tools._text import quote_line, reveal_hidden
from .port import Clock, Ending, LiveCall, LiveClient

_LOG = logging.getLogger(__name__)

TICK_SECONDS = 0.25
GUARD_TICKS = 2
_LATE_SECONDS = 1.5 * TICK_SECONDS
"""A tick that takes longer than this: Omniverse stood still."""
MAX_IN_A_ROW = 3
PAUSE_SECONDS = 120.0
MAX_SHOWN_CHARS = 20_000  # as the arguments of a call to an MCP tool in the chat (``tools.mcp``)
_MAX_NAME = 80

_CHAT_NOTICE = (
    "You sent a message in the chat, so the question of the other AI was put away. Nothing changed."
)
_GONE_NOTICES = {
    Ending.TIME: "Nobody answered another AI in time, so its change was refused. Nothing changed.",
    Ending.CANCELLED: "The other AI took its question back. Nothing changed.",
    Ending.HUNG_UP: "The other AI does not wait for the answer any more. Nothing changed.",
}


class NotAsked(Enum):
    """Why the user was not asked about a change, or the question was put away."""

    NOBODY = auto()
    PAUSED = auto()
    CHAT = auto()
    TOO_LONG = auto()


@dataclass(frozen=True, slots=True)
class Question:
    """What to show about one change. Every text is ready to show, with hidden characters as escapes.

    ``who`` says how the other AI calls itself, and that it is not verified. ``changes`` has the same lines as
    the card of the chat, one for each change, and then ``summary`` is what goes above them: how many there
    are, and which ones delete. If it is empty, ``summary`` is the whole preview. ``arguments`` is the call as
    it came. ``warning`` is ``Tool.must_ask``, and ``before`` why the last question went away. Both can be
    empty.
    """

    number: int
    who: str
    tool_name: str
    summary: str
    changes: tuple[str, ...]
    arguments: str
    warning: str
    before: str


class QuestionView(Protocol):
    """Where the user sees the questions. All calls happen on the thread of the server's loop."""

    def show_question(self, question: Question) -> None:
        """Show ``question``, in place of what was shown before."""
        ...

    def show_progress(self, seconds_left: int, waiting: int) -> None:
        """The time left to answer the question shown, and how many more changes wait behind it."""
        ...

    def show_notice(self, text: str) -> None:
        """Show ``text`` in place of the question, until the user closes it (``Questions.notice_read``)."""
        ...

    def hide_question(self) -> None:
        """Show neither a question nor a notice."""
        ...


class Turn:
    """The turn of one change in the line. ``not_asked`` is why the gate refused it by itself, if it did."""

    def __init__(self, call: LiveCall) -> None:
        self.call = call
        self.not_asked: NotAsked | None = None


class _Open:
    """The question that is shown."""

    def __init__(self, number: int, deadline: float) -> None:
        self.number = number
        self.deadline = deadline
        self.answer: asyncio.Future[ApprovalDecision] = asyncio.get_running_loop().create_future()
        self.ticks = 0
        self.passed_over = False  # one tick that came late was not counted


def name_of(client: LiveClient) -> str:
    """How ``client`` calls itself, in quotes, on one line. Nothing in it can end the quotes."""
    name = f"{client.name} {client.version}".strip()
    return quote_line(name, _MAX_NAME) if name else "an AI that gives no name"


class Questions(ApprovalGate):
    """Asks the user about the changes of other AIs, one at a time (see the module docstring).

    ``view`` None means that there is nobody to ask. ``chat_is_busy`` tells whether a turn of the chat runs.
    """

    def __init__(self, clock: Clock, chat_is_busy: Callable[[], bool]) -> None:
        self.view: QuestionView | None = None
        self._clock = clock
        self._chat_is_busy = chat_is_busy
        self._lock = asyncio.Lock()
        self._line: list[Turn] = []
        self._turn: Turn | None = None
        self._open: _Open | None = None
        self._asked = 0
        self._not_approved = 0
        self._paused_until = -math.inf
        self._notice = ""

    # ------------------------------------------------------------------ for the host

    @asynccontextmanager
    async def in_line(self, call: LiveCall) -> AsyncGenerator[Turn]:
        """Wait until it is the turn of ``call``. ``request`` can be asked inside, about that call only."""
        turn = Turn(call)
        self._line.append(turn)
        try:
            async with self._lock:
                self._turn = turn
                try:
                    yield turn
                finally:
                    self._turn = None
        finally:
            self._line.remove(turn)

    async def request(self, request: ApprovalRequest) -> ApprovalDecision:
        """See ``ApprovalGate.request``. AUTO_DENIED comes with ``Turn.not_asked``."""
        turn = self._turn
        if turn is None or turn.call.id != request.call_id:
            raise RuntimeError("a question outside its turn")
        turn.not_asked = self._reason_not_to_ask(request)
        view = self.view
        if view is None or turn.not_asked is not None:
            request.tell(DecidedBy.NOT_ASKED)
            return ApprovalDecision.AUTO_DENIED
        self._asked += 1
        shown = _Open(self._asked, turn.call.deadline)
        question = _question(shown.number, request, turn.call, self._notice)
        self._open, self._notice = shown, ""
        notice = ""
        try:
            view.show_question(question)
            decision = await self._answer_to(shown)
            if decision is None:
                request.tell(DecidedBy.NOBODY)
                turn.not_asked, notice = NotAsked.CHAT, _CHAT_NOTICE
                return ApprovalDecision.AUTO_DENIED
        except asyncio.CancelledError:
            ending = turn.call.ending
            notice = _GONE_NOTICES.get(ending, "") if ending is not None else ""
            if ending in (Ending.CANCELLED, Ending.HUNG_UP):
                self._count(approved=False)
            raise
        finally:
            self._open = None
            self._put_away(notice)
        self._count(approved=decision is ApprovalDecision.APPROVED)
        request.tell(DecidedBy.USER)
        return decision

    def tell(self, notice: str) -> None:
        """Say something about the change that the user just approved, where the question was."""
        self._put_away(notice)

    # ------------------------------------------------------------------ for the window

    def answer(self, number: int, *, approve: bool) -> bool:
        """The user clicked Approve or Deny in question ``number``. False if the click does not count."""
        shown = self._open
        if shown is None or shown.number != number or shown.ticks < GUARD_TICKS:
            return False
        if self._clock.time() >= shown.deadline:  # its time is over, and the server is about to say so
            return False
        return self._set(shown, ApprovalDecision.APPROVED if approve else ApprovalDecision.DENIED)

    def dismiss(self, number: int) -> bool:
        """The user closed question ``number`` without a button, which says no."""
        shown = self._open
        if shown is None or shown.number != number:
            return False
        return self._set(shown, ApprovalDecision.DENIED)

    def notice_read(self) -> None:
        """The user closed the notice, so the next question does not repeat it."""
        self._notice = ""

    @property
    def paused_for(self) -> float:
        """For how many seconds more nothing is asked, after too many questions without an approval."""
        return max(0.0, self._paused_until - self._clock.time())

    def ask_again(self) -> None:
        """End the pause, and count from the start."""
        self._not_approved = 0
        self._paused_until = -math.inf

    def put_away(self) -> None:
        """Take the open question away now, before the server ends its call. No click counts any more."""
        self._open = None
        self._put_away("")

    def close(self) -> None:
        """``put_away``, and ask nothing more: the window can be gone when the loop runs again."""
        self.put_away()
        self.view = None

    # ------------------------------------------------------------------

    def _reason_not_to_ask(self, request: ApprovalRequest) -> NotAsked | None:
        if self.view is None:
            return NotAsked.NOBODY
        if self.paused_for > 0:
            return NotAsked.PAUSED
        if self._chat_is_busy():
            return NotAsked.CHAT
        if len(request.summary) > MAX_SHOWN_CHARS:
            return NotAsked.TOO_LONG
        return None

    async def _answer_to(self, shown: _Open) -> ApprovalDecision | None:
        """Wait for the answer, and count the ticks. None if a turn of the chat started before it came."""
        said: tuple[int, int] | None = None
        while not shown.answer.done():
            if self._chat_is_busy():
                return None
            progress = (max(0, math.ceil(shown.deadline - self._clock.time())), len(self._line) - 1)
            if progress != said and self.view is not None:
                said = progress
                self.view.show_progress(*progress)
            start = self._clock.time()
            tick = asyncio.ensure_future(self._clock.sleep(TICK_SECONDS))
            try:
                await asyncio.wait({shown.answer, tick}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                tick.cancel()
            late = self._clock.time() - start > _LATE_SECONDS
            if late and shown.ticks == GUARD_TICKS - 1 and not shown.passed_over:
                shown.passed_over = True
            else:
                shown.ticks += 1
        return shown.answer.result()

    @staticmethod
    def _set(shown: _Open, decision: ApprovalDecision) -> bool:
        if shown.answer.done():
            return False
        shown.answer.set_result(decision)
        return True

    def _count(self, *, approved: bool) -> None:
        if approved:
            self.ask_again()
            return
        self._not_approved += 1
        if self._not_approved >= MAX_IN_A_ROW:
            self._paused_until = self._clock.time() + PAUSE_SECONDS

    def _put_away(self, notice: str) -> None:
        """Take the question from the window, and leave ``notice`` in its place if there is one."""
        self._notice = notice
        if self.view is None:
            return
        try:
            if notice:
                self.view.show_notice(notice)
            else:
                self.view.hide_question()
        except Exception:
            _LOG.exception("LM Chat could not put away a question of another AI")


def _question(number: int, request: ApprovalRequest, call: LiveCall, before: str) -> Question:
    changes = request.changes()
    return Question(
        number,
        f"It calls itself {name_of(call.client)}. LM Chat cannot check that: any program can use any name.",
        request.tool_name,
        request.summary.partition("\n")[0] if changes else request.summary,
        changes,
        reveal_hidden(json.dumps(call.arguments, indent=2, ensure_ascii=False)),
        f"Look closely: {request.must_ask}." if request.must_ask else "",
        f"The question before this one went away. {before}" if before else "",
    )
