# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The questions of the MCP server for the open stage (omni.ui). The rest is in ``app.live``, Kit-free.

``LivePanel`` draws a window for each question about a change, on top of the others, so that it is seen when
the chat window is closed or behind another tab. The chat asks about its own changes with a card inside it
(``kit.approval``), and this is a window of its own on purpose: who asks cannot be mixed up. It says that
another AI asks, and has the button that turns the server off, and no box to approve anything in advance. A
second window says why a question went away.

The switch, the state, the token and the lines to paste are on the settings page, in the tab MCP
(``app._panel_live``). While the server is on, the header of the chat says so (``ChatWindow.show_other_ais``).

No window is destroyed at the moment when it goes away, because that can be inside the click on one of its own
buttons. It is only hidden, and destroyed before the next one is made, or with the panel.

A click that comes too early, or too late, is ``live_server.questions`` to judge, not this module.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from omni import ui

from ..app.live import LiveController, LiveState, LiveView
from ..live_server.questions import Question
from ._display import displayable
from ._theme import ASK_WINDOW_STYLE, STYLE
from .approval import arguments_fold, changes_box, detail_box

QUESTION_TITLE = "LM Chat: another AI asks"
NOTICE_TITLE = "LM Chat: about another AI"

_WIDTH = 560
_CONTENT_WIDTH = 540
"""``auto_resize`` fits the window to its content, and ignores the width that the window asks for."""


class _Popup:
    """One window. ``on_closed`` is called when the user closes it, and not when ``hide`` takes it away."""

    def __init__(self, title: str, *, build: Callable[[], None], on_closed: Callable[[], object]) -> None:
        self._on_closed = on_closed
        self._hiding = False
        window = ui.Window(
            title,
            width=_WIDTH,
            height=0,
            auto_resize=True,
            flags=ui.WINDOW_FLAGS_NO_COLLAPSE | ui.WINDOW_FLAGS_NO_DOCKING,
            visibility_changed_fn=self._on_visibility_changed,
        )
        self._window = window
        try:
            window.frame.set_style(ASK_WINDOW_STYLE)
            with window.frame, ui.VStack(width=ui.Pixel(_CONTENT_WIDTH), height=0, spacing=8, style=STYLE):
                build()
        except BaseException:
            self.destroy()  # half a question must not stay on the screen, with nobody behind it
            raise

    def _on_visibility_changed(self, visible: bool) -> None:
        if not visible and not self._hiding:
            self._hiding = True
            self._on_closed()

    def close(self) -> None:
        """Close it as the user does with the button of the window."""
        if self._window is not None:
            self._window.visible = False

    def hide(self) -> None:
        """Take it from the screen."""
        self._hiding = True
        self.close()

    def destroy(self) -> None:
        """Release it, hidden or not. Never from a click in it."""
        self.hide()
        window, self._window = self._window, None
        if window is not None:
            window.destroy()


class LivePanel(LiveView):
    """The windows for ``controller``.

    ``show_on`` tells the chat window whether the server is on, and whether it does not run all the same.
    """

    def __init__(self, controller: LiveController, show_on: Callable[[bool, bool], None]) -> None:
        self._controller = controller
        self._show_on: Callable[[bool, bool], None] | None = show_on
        self._popup: _Popup | None = None
        self._question: Question | None = None
        self._progress: ui.Label | None = None

    def show_live(self, state: LiveState) -> None:
        """See ``LiveView.show_live``."""
        if self._show_on is not None:
            self._show_on(state.on, state.failed)

    # ------------------------------------------------------------------ the questions

    @property
    def question(self) -> Question | None:
        """The question that is on the screen."""
        return self._question

    def show_question(self, question: Question) -> None:
        """See ``QuestionView.show_question``."""
        self._clear()
        self._popup = _Popup(
            QUESTION_TITLE,
            build=partial(self._build_question, question),
            on_closed=partial(self._controller.questions.dismiss, question.number),
        )
        self._question = question

    def _build_question(self, question: Question) -> None:
        questions = self._controller.questions
        ui.Label("Another AI asks to change the open stage", name="ask_title", word_wrap=True, height=0)
        ui.Label(
            f"It is not the chat of LM Chat. {displayable(question.who)}",
            name="ask_warning",
            word_wrap=True,
            hide_text_after_hash=False,
            height=0,
            identifier="lm_chat_live_question_who",
        )
        if question.before:
            ui.Label(
                displayable(question.before),
                name="ask",
                word_wrap=True,
                hide_text_after_hash=False,
                height=0,
            )
        ui.Label(
            f"{question.tool_name}: changes the open stage. The whole batch is one undo step.",
            name="ask",
            word_wrap=True,
            height=0,
        )
        if question.warning:
            ui.Label(
                displayable(question.warning),
                name="ask_warning",
                word_wrap=True,
                hide_text_after_hash=False,
                height=0,
                identifier="lm_chat_live_question_warning",
            )
        if question.changes:
            ui.Label(
                displayable(question.summary),
                name="ask",
                word_wrap=True,
                hide_text_after_hash=False,
                height=0,
            )
            changes_box(question.changes, _CONTENT_WIDTH, "lm_chat_live_question_summary")
        else:
            detail_box(question.summary, _CONTENT_WIDTH, "lm_chat_live_question_summary")
        arguments_fold(question.arguments)
        self._progress = ui.Label(
            "", name="ask", hide_text_after_hash=False, height=0, identifier="lm_chat_live_question_progress"
        )
        with ui.HStack(height=30, spacing=8):
            ui.Button(
                "Turn off for other AIs",
                name="deny",
                width=170,
                identifier="lm_chat_live_question_stop",
                clicked_fn=partial(self._controller.switch, on=False),
            )
            ui.Spacer()
            ui.Button(
                "Deny",
                name="deny",
                width=90,
                identifier="lm_chat_live_question_deny",
                clicked_fn=partial(questions.answer, question.number, approve=False),
            )
            ui.Button(
                "Approve",
                name="approve",
                width=90,
                identifier="lm_chat_live_question_approve",
                clicked_fn=partial(questions.answer, question.number, approve=True),
            )

    def show_progress(self, seconds_left: int, waiting: int) -> None:
        """See ``QuestionView.show_progress``."""
        if self._progress is None:
            return
        more = f" {waiting} more waiting." if waiting else ""
        self._progress.text = f"{seconds_left} seconds left to answer.{more}"

    def show_notice(self, text: str) -> None:
        """See ``QuestionView.show_notice``."""
        self._clear()
        self._popup = _Popup(
            NOTICE_TITLE,
            build=partial(self._build_notice, text),
            on_closed=self._controller.questions.notice_read,
        )

    def _build_notice(self, text: str) -> None:
        ui.Label(
            displayable(text),
            name="ask",
            word_wrap=True,
            hide_text_after_hash=False,
            height=0,
            identifier="lm_chat_live_notice",
        )
        with ui.HStack(height=30):
            ui.Spacer()
            ui.Button(
                "Close",
                name="deny",
                width=90,
                identifier="lm_chat_live_notice_close",
                clicked_fn=self._on_close_notice,
            )

    def _on_close_notice(self) -> None:
        if self._popup is not None:
            self._popup.close()

    def hide_question(self) -> None:
        """See ``QuestionView.hide_question``. It can be called from a click in the question itself."""
        self._question = None
        self._progress = None
        if self._popup is not None:
            self._popup.hide()

    def _clear(self) -> None:
        """Destroy the window from before. Only from the server's tasks, never from a click."""
        self.hide_question()
        popup, self._popup = self._popup, None
        if popup is not None:
            popup.destroy()

    def destroy(self) -> None:
        """Release the windows, and let go of the one of the chat."""
        self._clear()
        self._show_on = None
