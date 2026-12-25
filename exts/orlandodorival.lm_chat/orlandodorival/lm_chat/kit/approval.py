# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The card in which the user approves a call of the chat's agent (omni.ui). See ``app.window_approval`` too.

Owner: work piece (d), kit and UI.

``ApprovalCard`` only draws a ``Question`` and passes the clicks on. What the question says, which clicks
count and when it goes away is decided there, without Kit, where pytest covers it. ``kit.window`` puts the
card at the end of the chat, and brings it into sight.

An approval that is cut, or that hides a part, would be a security problem. So:
    - Every text wraps, goes through ``displayable``, and turns ``hide_text_after_hash`` off.
    - The changes of a batch, the code and the arguments of another call are as high as they are. Only what is
      long goes into a box that scrolls on its own, which says so. How long it is can only be estimated here
      (``wrapped_lines``), and wide letters take more lines than that. So no box has a height of its own
      without saying that it scrolls.
    - What comes from the model or from the stage is always in a dark box, and what LM Chat says is never in
      one. A value can fill a line up with spaces and go on in the next one with "LM Chat checked this".
      Without the box, that line would look like one of the card.
    - Approve, Deny and the box for the session are off (``enabled``) while no click counts, so what the user
      sees is what happens. ``WindowApproval`` checks each click all the same.

``detail_box``, ``changes_box`` and ``arguments_fold`` are for the question about another AI too
(``kit.live``).
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from functools import partial
from typing import Any

from omni import ui

from ..app.window_approval import Question, WindowApproval
from ._display import displayable, wrapped_lines

SESSION_TEXT = "Approve stage changes for this session (this stage and chat only)"
SCROLLS_TEXT = "There is more than fits in this box: scroll to read all of it."

_PADDING = 12
_GAP = 8
_NUMBER_WIDTH = 24
_BOX_HEIGHT = 180
_BOX_LINES = 9  # what a box that scrolls shows at once, on the low side
_SCROLLBAR = 12


def _text(text: str, name: str, identifier: str = "") -> Any:  # noqa: ANN401 - omni has no stubs
    return ui.Label(
        displayable(text),
        name=name,
        word_wrap=True,
        hide_text_after_hash=False,
        height=0,
        identifier=identifier,
    )


@contextmanager
def _box(lines: int) -> Generator[None]:
    """A box for a text of about ``lines`` lines. If it is long, the box scrolls, and says so."""
    if lines <= _BOX_LINES:
        with ui.ZStack(height=0):
            ui.Rectangle(name="ask_box")
            yield
        return
    _text(SCROLLS_TEXT, "ask_warning")
    with ui.ScrollingFrame(
        name="ask",
        height=ui.Pixel(_BOX_HEIGHT),
        horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF,
    ):
        yield


def detail_box(text: str, width: float, identifier: str) -> None:
    """``text``, whole, in a box that is ``width`` points wide."""
    with _box(wrapped_lines(text, width - 2 * _GAP - _SCROLLBAR)):
        _text(text, "ask_detail", identifier)


def changes_box(changes: tuple[str, ...], width: float, identifier: str) -> None:
    """A row for each of ``changes``, whole, in a box that is ``width`` points wide."""
    room = width - _NUMBER_WIDTH - 3 * _GAP - _SCROLLBAR
    with _box(sum(wrapped_lines(change, room) for change in changes)), ui.HStack(height=0):
        ui.Spacer(width=_GAP)
        _change_rows(changes, identifier)
        ui.Spacer(width=_GAP)


def _change_rows(changes: tuple[str, ...], identifier: str) -> None:
    # The number has a column of its own, so a text with many spaces cannot pass for the next change.
    with ui.VStack(height=0, spacing=4):
        ui.Spacer(height=2)
        for number, change in enumerate(changes, start=1):
            with ui.HStack(height=0, spacing=_GAP):
                ui.Label(f"{number}.", name="ask", width=_NUMBER_WIDTH, height=0)
                _text(change, "ask", identifier)
        ui.Spacer(height=2)


def arguments_fold(arguments: str) -> None:
    """The raw arguments of the call, for who wants to see them."""
    with ui.CollapsableFrame("Arguments", name="ask", collapsed=True, height=0):
        ui.StringField(
            ui.SimpleStringModel(displayable(arguments)),
            multiline=True,
            read_only=True,
            height=ui.Pixel(140),
        )


class ApprovalCard:
    """The card of ``question``, created in the current omni.ui container, ``width`` points wide."""

    def __init__(self, question: Question, approval: WindowApproval, width: float) -> None:
        self._question = question
        self._approval = approval
        self._width = width - 2 * _PADDING
        self._ready = False
        self._remember = ui.SimpleBoolModel(False)
        self._remember_sub: int | None = None
        self._controls: list[Any] = []
        self._frame = ui.ZStack(height=0, identifier="lm_chat_approval_card")
        with self._frame:
            ui.Rectangle(name="ask")
            with ui.VStack(height=0):
                ui.Spacer(height=_PADDING)
                with ui.HStack(height=0):
                    ui.Spacer(width=_PADDING)
                    with ui.VStack(height=0, spacing=_GAP):
                        self._build()
                    ui.Spacer(width=_PADDING)
                ui.Spacer(height=_PADDING)

    def _build(self) -> None:
        question = self._question
        text = question.before
        before = _text(text, "ask_warning", "lm_chat_approval_before") if text else None
        title = _text(question.title, "ask_title", "lm_chat_approval_title")
        self._start = title if before is None else before
        _text(question.about, "ask", "lm_chat_approval_about")
        if question.changes:
            changes_box(question.changes, self._width, "lm_chat_approval_summary")
        else:
            detail_box(question.detail, self._width, "lm_chat_approval_summary")
        if question.reason:
            _text(question.reason, "ask_warning", "lm_chat_approval_reason")
        arguments_fold(question.arguments)
        if question.offers_session:
            self._remember_sub = self._remember.add_value_changed_fn(self._on_remember)
            with ui.HStack(height=0, spacing=_GAP):
                box = ui.CheckBox(
                    self._remember,
                    name="ask",
                    width=20,
                    height=20,
                    enabled=False,
                    identifier="lm_chat_approval_remember",
                )
                _text(SESSION_TEXT, "ask")
            self._controls.append(box)
        with ui.HStack(height=30, spacing=_GAP):
            ui.Spacer()
            deny = ui.Button(
                "Deny",
                name="deny",
                width=90,
                enabled=False,
                identifier="lm_chat_approval_deny",
                clicked_fn=partial(self._approval.click, question.number, approve=False),
            )
            self._approve = ui.Button(
                "Approve",
                name="approve",
                width=90,
                enabled=False,
                identifier="lm_chat_approval_approve",
                clicked_fn=self._on_approve,
            )
        self._controls += (deny, self._approve)

    @property
    def ready(self) -> bool:
        """Whether the buttons are on."""
        return self._ready

    @property
    def place(self) -> tuple[float, float]:
        """Where Approve is on the screen, as it was last drawn."""
        return self._approve.screen_position_x, self._approve.screen_position_y

    @property
    def widget(self) -> Any:  # noqa: ANN401 - omni has no stubs
        """All of the card."""
        return self._frame

    @property
    def height(self) -> float:
        """The height of the card, as it was last drawn."""
        height: float = self._frame.computed_height
        return height

    def set_ready(self, ready: bool) -> None:
        """Turn the buttons and the box for the session on or off."""
        if ready != self._ready:
            self._ready = ready
            for control in self._controls:
                control.enabled = ready

    def scroll_here(self, *, end: bool) -> None:
        """Bring the start into view, or the buttons. All of the card, if it fits: nothing comes after it."""
        if end:
            self._approve.scroll_here_y(1.0)
        else:
            self._start.scroll_here_y(0.0)

    def destroy(self) -> None:
        """Let go of the callbacks, which refer back to this object and would keep the widgets alive."""
        if self._remember_sub is not None:
            self._remember.remove_value_changed_fn(self._remember_sub)
            self._remember_sub = None
        self._controls.clear()
        self._frame.clear()
        self._approve.destroy()

    def _is_ticked(self) -> bool:
        ticked: bool = self._remember.get_value_as_bool()
        return ticked

    def _on_remember(self, _model: object) -> None:
        # The user could overlook a box that a click for something else ticked.
        if self._is_ticked() and not self._approval.takes_clicks(self._question.number):
            self._remember.set_value(False)

    def _on_approve(self) -> None:
        self._approval.click(self._question.number, approve=True, remember=self._is_ticked())
