# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The question to the user about a call of the chat's agent: what it says, and which clicks count. Kit-free.

``WindowApproval`` is the approval gate of a host with a chat window (LMCHAT-132). What there is to show goes
to a ``QuestionView``, in Kit ``kit.window.ChatWindow``, which draws it as a card at the end of the chat,
passes the clicks on, and says where the card is (``Sight``). The questions about other AIs have a gate and a
window of their own (``live_server.questions``, ``kit.live``).

What it says (``question_about``)
    One line for each change of a batch, in words, with all that the operation says, and with the value of now
    where it is known (``Tool.changes``, called once, right before the card comes up). For the rest, the whole
    ``Tool.preview``, such as the code of ``run_python``. Then why it always asks, if it does
    (``Tool.must_ask``), and the raw arguments. Only WRITE questions offer to approve the changes for the
    session, and none does once they are (``agent.approval.SessionApproval``, which is asked first).

    A question that follows another one in the same turn comes up in its place, and looks as if the click had
    done nothing. So its first line says that it is another one, and how the user answered the one before.

Which clicks count
    - The card comes up by itself, in a window in which the user may be about to click on something else. And
      it can move under the mouse: a line comes above it, one is folded, the window changes its size. So a
      click counts only once the card was seen in the same place for ``GUARD_TICKS`` looks, ``TICK_SECONDS``
      apart, and only if it is still there. That is about half a second. Looks are counted, and not the time,
      because Omniverse can stand still for seconds, and a click from then was meant for something else. That
      click can still be on its way at the first look after that, so that look does not count. Only one is
      passed over in each place, because where Omniverse draws few frames every look comes late.
    - That goes for Deny, and for the box that approves the changes for the session, as well.
    - A click names its question, by number, so one for an earlier question does nothing.
    - Closing the window says no.
    - No key answers a question.

Where the card is
    The window scrolls to the card when it comes up: to all of it, or to its start if it is higher than what
    can be seen, so that the user reads it before they get to the buttons. If the window or the card then gets
    another size, the card comes back in the same way, if the user had it in sight. Who scrolled away, or
    down to the buttons of a card that is too high, stays there, and "Show it" leads back.

When a question goes away without an answer
    The turn was stopped, the time to answer ran out (``ToolExecutor``), the extension is closing, or, for a
    call that acts on the stage, another stage is open. Or the user went to the settings of this window, and
    one of them refuses the call now (``SessionApproval.refused_by``). Then the call does not run.

One question at a time, in the order in which they came. A look costs a few numbers, and there are none while
no question is open.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Protocol

from ..agent.approval import ApprovalDecision, ApprovalGate, ApprovalRequest, DecidedBy, SessionApproval
from ..domain.errors import ToolArgumentError
from ..domain.scene import DeletePrims, PlayAction
from ..domain.tools import ToolEffect
from ..domain.values import parse_json_object
from ..live_server.port import Clock, SystemClock
from ..tools._text import reveal_hidden
from ..tools.play_scene import play_action
from ..tools.scene_ops import (
    OP_TOOLS,
    PLAY_TOOL,
    RUN_PROGRAM,
    SCRIPT_TOOL,
    describe_change,
    parse_scene_ops,
)
from .chat import THINKING

_LOG = logging.getLogger(__name__)

TICK_SECONDS = 0.25
GUARD_TICKS = 2
_LATE_SECONDS = 1.5 * TICK_SECONDS
"""Longer than this from one look to the next: Omniverse stood still."""

WAITING = "Waiting for your approval."
"""What the status says while a question is open."""

_EDGE = 16.0  # what comes after the buttons in the card: if more is out of sight, so is a part of them
_A_LINE = 20.0
_SAME_PLACE = 1.0

_AFTER_ANOTHER: dict[ApprovalDecision | None, str] = {
    ApprovalDecision.APPROVED: "Another question. You approved the one before.",
    ApprovalDecision.DENIED: "Another question. You denied the one before.",
}
_TITLES = {
    "run_python": "Run this Python code?",
    SCRIPT_TOOL: "Keep this program in the scene?",
    RUN_PROGRAM: "Run the program of this scene?",
    PLAY_TOOL: "Play the scene?",
}
_PLAY_TITLES = {
    PlayAction.PAUSE: "Pause the scene?",
    PlayAction.STEP: "Play one frame?",
    PlayAction.STOP: "Stop the scene?",
}
_NOTES = {PLAY_TOOL: "uses the buttons of the timeline. It changes nothing in the file of the scene."}
_EFFECT_NOTES: dict[ToolEffect, str] = {
    ToolEffect.WRITE: "changes the open stage. The whole batch is one undo step.",
    ToolEffect.EXTERNAL: (
        "may act beyond the stage, with every right of the Kit process (files, network, settings). Its "
        "output is untrusted data."
    ),
}


@dataclass(frozen=True, slots=True)
class Question:
    """What the card shows about one call. In every text, hidden characters are escapes already.

    ``before`` goes above the rest: that this is not the question that the user has just answered. It is empty
    if there was none in this turn.
    ``changes`` has a line for each change, in the order in which they are made: ``reason`` names them by
    their number, from 1. If it is empty, ``detail`` has the preview of the tool. ``reason`` is why this call
    always asks, or empty. ``offers_session`` tells whether to offer the box that approves the changes for
    the session.
    """

    number: int
    before: str
    title: str
    about: str
    changes: tuple[str, ...]
    detail: str
    reason: str
    arguments: str
    offers_session: bool


@dataclass(frozen=True, slots=True)
class Sight:
    """Where the card is now, in the units of the view.

    ``at`` is the place of the buttons on the screen. None: the window shows something else in place of the
    chat, so the card cannot be seen. ``closed``: the user closed the window. ``below`` is how far the chat
    can be scrolled down from here; the card is the last thing in it. ``height`` is that of the card, and
    ``room`` that of the part of the chat that can be seen. ``window`` has the width and the height of the
    window.
    """

    at: tuple[float, float] | None
    closed: bool = False
    below: float = 0.0
    height: float = 0.0
    room: float = 0.0
    window: tuple[float, float] = (0.0, 0.0)


class QuestionView(Protocol):
    """Where the user sees the question. All calls happen on the thread of the host's loop."""

    def show_question(self, question: Question) -> None:
        """Bring the window to the front, with the card in sight. Its buttons take no click yet."""
        ...

    def question_sight(self) -> Sight:
        """Where the card is now."""
        ...

    def update_question(self, *, ready: bool, out_of_sight: bool) -> None:
        """Whether clicks count now, and whether to offer the way back (``WindowApproval.lead_back``)."""
        ...

    def scroll_to_question(self, *, end: bool) -> None:
        """Bring the start of the card into sight, or its buttons."""
        ...

    def hide_question(self) -> None:
        """Take the card away."""
        ...


def status_while_asking(status: str) -> str:
    """The status line while a question is open. ``status`` is what it would say without one."""
    return WAITING if status in ("", THINKING) else f"{WAITING} {status}"


def question_about(number: int, request: ApprovalRequest, *, approved_in_advance: bool) -> Question:
    """What to show about ``request``. ``approved_in_advance``: changes that do not always ask run already."""
    write = request.effect is ToolEffect.WRITE
    changes, deletions = _changes_in(request)
    if changes:
        title = "Approve 1 change?" if len(changes) == 1 else f"Approve {len(changes)} changes?"
    else:
        title = _title_of(request) or ("Approve this change?" if write else "Approve this call?")
    about = f"{request.tool_name}: {_NOTES.get(request.tool_name) or _EFFECT_NOTES[request.effect]}"
    if 0 < len(deletions) < len(changes):  # they can be far down in a long list
        about = f"With deletions ({', '.join(map(str, deletions))}). {about}"
    reason = f"Look closely: {request.must_ask}." if request.must_ask else ""
    if reason and write and approved_in_advance:
        reason = f"Stage changes are approved in advance, but this one always asks: {request.must_ask}."
    return Question(
        number,
        _AFTER_ANOTHER.get(request.last_answer, ""),
        title,
        about,
        changes,
        "" if changes else request.summary,
        reason,
        reveal_hidden(_indented(request.arguments_json)),
        offers_session=write and not approved_in_advance,
    )


def _title_of(request: ApprovalRequest) -> str:
    """The title for a tool that has one of its own, or empty."""
    title = _TITLES.get(request.tool_name, "")
    if request.tool_name != PLAY_TOOL:
        return title
    try:
        return _PLAY_TITLES.get(play_action(parse_json_object(request.arguments_json)), title)
    except (ToolArgumentError, ValueError):
        return title


def _changes_in(request: ApprovalRequest) -> tuple[tuple[str, ...], list[int]]:
    """A line for each operation of ``request``, and the numbers of the deletions. Empty if it has none.

    They come from the text that the tool gets, through the function with which it reads it, and the
    tool adds what there is now.
    """
    if request.tool_name not in OP_TOOLS:
        return (), []
    try:
        ops = parse_scene_ops(parse_json_object(request.arguments_json), request.tool_name)
    except (ToolArgumentError, ValueError):  # the preview says what there is
        return (), []
    deletions = [number for number, op in enumerate(ops, start=1) if isinstance(op, DeletePrims)]
    return request.changes() or tuple(map(describe_change, ops)), deletions


def _indented(arguments_json: str) -> str:
    """The arguments, easier to read. Invalid or too deeply nested JSON is shown as received."""
    try:
        return json.dumps(json.loads(arguments_json), indent=2, ensure_ascii=False)
    except (ValueError, RecursionError):
        return arguments_json


class _Open:
    """The question that is open. ``stage`` is the key of the stage that was open when its call came.

    ``answer`` gets the decision, or None: the question was taken back.
    """

    def __init__(
        self,
        number: int,
        request: ApprovalRequest,
        stage: object,
        answer: asyncio.Future[ApprovalDecision | None],
        now: float,
    ) -> None:
        self.number = number
        self.request = request
        self.stage = stage
        self.answer = answer
        self.remember = False
        self.looks = 0
        self.looked = now  # when the last look was, or when the question came
        self.still = 0  # the looks in a row that found the card in ``at``
        self.at: tuple[float, float] | None = None
        self.passed_over = False  # one look that came late was not counted in ``still``
        self.seen = Sight(None)  # at the last look that found it in the chat
        self.shows_end: bool | None = False  # see ``_which_end``

    def set(self, decision: ApprovalDecision | None) -> bool:
        """Answer it. False if it has an answer already."""
        if self.answer.done():
            return False
        self.answer.set_result(decision)
        return True


def _which_end(sight: Sight) -> bool | None:
    """What can be seen of the card: its start (False), which is all of it if it fits, or its end (True).

    None: neither, because the user scrolled away.
    """
    is_too_high = sight.height > sight.room
    top = sight.room + sight.below - sight.height
    if is_too_high and abs(top) <= _A_LINE:
        return False
    return is_too_high if sight.below <= _EDGE else None


def _is_near(one: tuple[float, float] | None, other: tuple[float, float] | None) -> bool:
    if one is None or other is None:
        return False
    return all(abs(a - b) <= _SAME_PLACE for a, b in zip(one, other, strict=True))


class WindowApproval(ApprovalGate):
    """Asks the user in the chat window (see the module docstring).

    Without a view there is nobody to ask, and every call that needs it is refused.
    """

    def __init__(self, session: SessionApproval, clock: Clock | None = None) -> None:
        self._session = session
        self._clock = clock or SystemClock()
        self._lock = asyncio.Lock()
        self._view: QuestionView | None = None
        self._open: _Open | None = None
        self._asked = 0
        self._closed = False

    # ------------------------------------------------------------------ for the host

    @property
    def remembers_writes(self) -> bool:
        """True when WRITE calls run without a question on the open stage, as the user or the settings say."""
        return self._session.active

    @property
    def pending(self) -> ApprovalRequest | None:
        """The request that the open question is about, if any."""
        return self._open.request if self._open else None

    def forget_session_approvals(self) -> None:
        """Ask again for every WRITE call from now on."""
        self._session.forget()

    def bind_view(self, view: QuestionView | None) -> None:
        """Ask in ``view`` from now on. None: the window is gone, so an open question is taken back."""
        if self._open is not None:
            self._open.set(None)
        self._view = view

    def answer(self, decision: ApprovalDecision, *, remember: bool = False) -> None:
        """Answer the open question at once, for code of the host. No-op when there is none.

        ``remember`` counts for an approved WRITE request only. A click comes through ``click``.
        """
        if self._open is not None:
            self._set(self._open, decision, remember=remember)

    def close(self) -> None:
        """Deny the open request and every later one, and take the card away now.

        Used on shutdown: the waiting turn may never resume, so this does not wait until ``request`` returns.
        """
        self._closed = True
        if self._open is not None:
            self.answer(ApprovalDecision.DENIED)
            self._put_away()

    async def request(self, request: ApprovalRequest) -> ApprovalDecision:
        """See ``ApprovalGate.request``."""
        stage = self._session.stage_key()  # now: the user can open another one while this waits
        async with self._lock:
            if self._closed:
                request.tell(DecidedBy.NOBODY)
                return ApprovalDecision.DENIED
            if (decided := self._session.decide(request)) is not None:
                return decided
            if self._view is None:
                request.tell(DecidedBy.NOBODY)
                return ApprovalDecision.AUTO_DENIED
            self._asked += 1
            answer: asyncio.Future[ApprovalDecision | None] = asyncio.get_running_loop().create_future()
            shown = _Open(self._asked, request, stage, answer, self._clock.time())
            self._open = shown
            try:
                in_advance = self._session.active
                self._view.show_question(
                    question_about(shown.number, request, approved_in_advance=in_advance)
                )
                decision = await self._answer_to(shown)
            finally:
                self._put_away()
            refused_by = self._session.refused_by(request)
            if decision is None or refused_by is not None:
                request.tell(refused_by or DecidedBy.NOBODY)
                return ApprovalDecision.AUTO_DENIED
            # ``close`` denies what is open: the user did not.
            request.tell(DecidedBy.NOBODY if self._closed else DecidedBy.USER)
            if shown.remember:
                self._session.remember(stage)
            return decision

    # ------------------------------------------------------------------ for the window

    def click(self, number: int, *, approve: bool, remember: bool = False) -> bool:
        """The user clicked Approve or Deny in question ``number``. False if the click does not count.

        ``remember``: the box that approves the changes for the session was ticked.
        """
        shown = self._open
        if shown is None or not self.takes_clicks(number):
            return False
        decision = ApprovalDecision.APPROVED if approve else ApprovalDecision.DENIED
        return self._set(shown, decision, remember=remember)

    def takes_clicks(self, number: int) -> bool:
        """Whether a click on question ``number`` counts now: the card stood still, and did not move since."""
        shown, view = self._open, self._view
        if shown is None or view is None or shown.number != number or shown.still < GUARD_TICKS:
            return False
        return _is_near(shown.at, view.question_sight().at)

    def lead_back(self) -> None:
        """The user wants to see the question: its start, or its buttons if the start is there already."""
        if self._open is None or self._view is None:
            return
        sight = self._view.question_sight()
        self._view.scroll_to_question(end=sight.height - sight.below >= sight.room - _A_LINE)

    # ------------------------------------------------------------------

    async def _answer_to(self, shown: _Open) -> ApprovalDecision | None:
        """Wait for the answer, and look where the card is meanwhile."""
        while not shown.answer.done():
            tick = asyncio.ensure_future(self._clock.sleep(TICK_SECONDS))
            try:
                await asyncio.wait({shown.answer, tick}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                tick.cancel()
            if not shown.answer.done():
                self._look(shown)
        return shown.answer.result()

    def _look(self, shown: _Open) -> None:
        view, request = self._view, shown.request
        is_elsewhere = request.on_stage and shown.stage != self._session.stage_key()
        if view is None or is_elsewhere or self._session.refused_by(request) is not None:
            shown.set(None)
            return
        sight = view.question_sight()
        if sight.closed:
            shown.set(ApprovalDecision.DENIED)
            return
        now = self._clock.time()
        late, shown.looked = now - shown.looked > _LATE_SECONDS, now
        shown.looks += 1
        brought_back = False
        if shown.looks == 1:  # its texts had no height yet when it came up, so it may be out of sight
            view.scroll_to_question(end=False)
            shown.seen = sight
        elif sight.at is not None:
            brought_back = self._bring_back(view, shown, sight)
        if sight.at is None:
            shown.still, shown.at = 0, None
        elif not _is_near(shown.at, sight.at):
            shown.still, shown.at, shown.passed_over = 1, sight.at, False
        elif late and not shown.passed_over:
            shown.passed_over = True
        else:
            shown.still += 1
        out_of_sight = sight.below > _EDGE and not brought_back
        view.update_question(ready=shown.still >= GUARD_TICKS, out_of_sight=out_of_sight)

    @staticmethod
    def _bring_back(view: QuestionView, shown: _Open, sight: Sight) -> bool:
        """Scroll to the card again if it, or the window, has another size, unless the user scrolled away.

        A card that grows until it is too high stays where it is: its start is there already. ``room`` is not
        looked at, because it changes also when "Show it" comes and goes.
        """
        before, shown.seen = shown.seen, sight
        fits = sight.height <= sight.room
        grew = fits and abs(sight.height - before.height) > _SAME_PLACE
        if shown.shows_end is None or not (grew or not _is_near(sight.window, before.window)):
            shown.shows_end = _which_end(sight)
            return False
        view.scroll_to_question(end=shown.shows_end and not fits)
        return True

    @staticmethod
    def _set(shown: _Open, decision: ApprovalDecision, *, remember: bool) -> bool:
        if not shown.set(decision):
            return False
        write = shown.request.effect is ToolEffect.WRITE
        shown.remember = remember and write and decision is ApprovalDecision.APPROVED
        return True

    def _put_away(self) -> None:
        """Take the card from the window. No click counts any more, also if that fails."""
        self._open = None
        if self._view is None:
            return
        try:
            self._view.hide_question()
        except Exception:
            _LOG.exception("LM Chat could not take the question from its window")
