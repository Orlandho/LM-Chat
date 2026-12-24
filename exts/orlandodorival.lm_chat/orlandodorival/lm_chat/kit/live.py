# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What the user sees of the MCP server for the open stage (omni.ui). The rest is in ``app.live``, Kit-free.

``LivePanel`` draws two things, and passes the clicks on:

- the section "Other AIs (MCP)" of the chat window: the switch, the state, and the lines to paste;
- a window for each question about a change, on top of the others like the prompt of the chat, so that it
  is seen when the chat window is closed or behind another tab. It says that another AI asks, and has the
  button that turns the server off. A second, smaller window says why a question went away.

No window is destroyed at the moment when it goes away, because that can be inside the click on one of its own
buttons. It is only hidden, and destroyed before the next one is made, or with the panel.

A click that comes too early, or too late, is ``live_server.questions`` to judge, not this module.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

from omni import ui

from ..app.live import LiveController, LiveState, LiveView
from ..live_server.questions import Question
from ._display import displayable

SECTION_TITLE = "Other AIs (MCP)"
QUESTION_TITLE = "LM Chat: another AI asks"
NOTICE_TITLE = "LM Chat: about another AI"

_STYLE = {
    "Label::title": {"font_size": 18},
    "Label::other_ai": {"color": 0xFF40C0FF},
    "Label::effect": {"color": 0xFF3FB0FF},
    "Label::warning": {"color": 0xFF5050FF},
}


class _Popup:
    """One window. ``on_closed`` is called when the user closes it, and not when ``hide`` takes it away."""

    def __init__(self, title: str, *, build: Callable[[], None], on_closed: Callable[[], object]) -> None:
        self._on_closed = on_closed
        self._hiding = False
        window = ui.Window(
            title,
            width=560,
            height=0,
            auto_resize=True,
            flags=ui.WINDOW_FLAGS_NO_COLLAPSE | ui.WINDOW_FLAGS_NO_DOCKING,
            visibility_changed_fn=self._on_visibility_changed,
        )
        self._window = window
        try:
            with window.frame:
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
    """The section and the windows for ``controller``. Call ``build`` in the container for the section."""

    def __init__(self, controller: LiveController) -> None:
        self._controller = controller
        self._popup: _Popup | None = None
        self._question: Question | None = None
        self._progress: ui.Label | None = None
        self._switch = ui.SimpleBoolModel(False)
        self._built = False
        self._switch_sub: int | None = self._switch.add_value_changed_fn(self._on_switch)

    # ------------------------------------------------------------------ the section

    def build(self) -> None:
        """Draw the section in the current omni.ui container."""
        controller = self._controller
        frame = ui.CollapsableFrame(SECTION_TITLE, collapsed=True, height=0, identifier="lm_chat_live")
        with frame, ui.VStack(height=0, spacing=4):
            ui.Label(
                "Claude Code, Codex or another AI on this computer can work on the open stage. It reads "
                "without asking, and you approve each change. It cannot run Python.",
                word_wrap=True,
                height=0,
            )
            with ui.HStack(height=0, spacing=6):
                ui.CheckBox(self._switch, width=20, identifier="lm_chat_live_switch")
                ui.Label("Let other AIs work on the open stage")
            self._status = ui.Label(
                "",
                name="status",
                word_wrap=True,
                hide_text_after_hash=False,
                height=0,
                identifier="lm_chat_live_status",
            )
            # The text is cut by the controller to a few lines: the section must not push the chat away.
            self._activity = ui.Label(
                "", word_wrap=True, hide_text_after_hash=False, height=0, identifier="lm_chat_live_activity"
            )
            self._refusals_row = ui.HStack(height=0, spacing=8, visible=False)
            with self._refusals_row:
                self._refusals = ui.Label("", name="notice", word_wrap=True, hide_text_after_hash=False)
                ui.Button(
                    "Ask me again",
                    width=110,
                    identifier="lm_chat_live_ask_again",
                    clicked_fn=controller.ask_again,
                )
            with (
                ui.CollapsableFrame(
                    "Connect Claude Code or Codex",
                    collapsed=True,
                    height=0,
                    identifier="lm_chat_live_setup",
                ),
                # As high as in a small window there is room for, so that the prompt stays in sight.
                ui.ScrollingFrame(
                    height=ui.Pixel(200),
                    horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF,
                ),
                ui.VStack(height=0, spacing=4),
            ):
                self._build_setup()
        self._built = True

    def _build_setup(self) -> None:
        show_token = self._controller.show_token
        ui.Label(
            "The lines below need the token. It opens the stage to every program that has it, so do not show "
            "it to anybody.",
            word_wrap=True,
            height=0,
        )
        with ui.HStack(height=0, spacing=8):
            self._show_token = ui.Button(
                "Show the token",
                identifier="lm_chat_live_show_token",
                clicked_fn=partial(show_token, shown=True),
            )
            self._hide_token = ui.Button(
                "Hide the token",
                visible=False,
                identifier="lm_chat_live_hide_token",
                clicked_fn=partial(show_token, shown=False),
            )
            ui.Button(
                "New token",
                identifier="lm_chat_live_new_token",
                clicked_fn=partial(self._offer_new_token, True),
            )
        self._new_token_row = ui.VStack(height=0, spacing=4, visible=False)
        with self._new_token_row:
            ui.Label(
                "Every AI loses its connection, and you have to give it the new token.",
                name="notice",
                word_wrap=True,
                height=0,
            )
            with ui.HStack(height=0, spacing=8):
                ui.Button("Keep the old one", clicked_fn=partial(self._offer_new_token, False))
                ui.Button(
                    "Make a new token",
                    identifier="lm_chat_live_confirm_new_token",
                    clicked_fn=self._on_new_token,
                )
        ui.Label("To copy a line, click in it and press Ctrl+A and Ctrl+C.", word_wrap=True, height=0)
        ui.Label("Claude Code: in a terminal, in the folder where you use it.", word_wrap=True, height=0)
        self._claude_code = self._line("lm_chat_live_claude_code")
        ui.Label("Codex: in a terminal.", word_wrap=True, height=0)
        self._codex = self._line("lm_chat_live_codex")
        self._token_note = ui.Label("", word_wrap=True, hide_text_after_hash=False, height=0)
        self._codex_token = self._line("lm_chat_live_codex_token")

    @staticmethod
    def _line(identifier: str) -> Any:  # noqa: ANN401 - omni has no stubs
        """A line that can be selected and copied, but not changed. Gives its model."""
        model = ui.SimpleStringModel("")
        ui.StringField(model, multiline=True, read_only=True, height=ui.Pixel(40), identifier=identifier)
        return model

    def show_live(self, state: LiveState) -> None:
        """See ``LiveView.show_live``."""
        if not self._built:
            return
        if self._is_switched_on() != state.on:
            self._switch.set_value(state.on)
        self._status.text = displayable(state.status)
        lines = ["Who is there:", *state.clients] if state.clients else []
        lines += ["Last calls:", *state.calls] if state.calls else []
        self._activity.text = displayable("\n".join(lines))
        self._refusals.text = state.refusals
        self._refusals_row.visible = bool(state.refusals)
        self._claude_code.set_value(state.setup.claude_code)
        self._codex.set_value(state.setup.codex)
        self._codex_token.set_value(state.setup.codex_token)
        self._token_note.text = state.setup.token_note
        self._show_token.visible = not state.token_is_shown
        self._hide_token.visible = state.token_is_shown

    def lines(self) -> tuple[str, str, str]:
        """The lines to paste, as shown now: for Claude Code, for Codex, and for the token of Codex."""
        models = (self._claude_code, self._codex, self._codex_token)
        claude_code, codex, codex_token = (str(model.get_value_as_string()) for model in models)
        return claude_code, codex, codex_token

    def _is_switched_on(self) -> bool:
        on: bool = self._switch.get_value_as_bool()
        return on

    def _on_switch(self, _model: object) -> None:
        self._controller.switch(on=self._is_switched_on())

    def _offer_new_token(self, offered: bool) -> None:
        self._new_token_row.visible = offered

    def _on_new_token(self) -> None:
        self._offer_new_token(False)
        self._controller.new_token()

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
        with ui.VStack(spacing=6, height=0, style=_STYLE):
            ui.Label("Another AI asks to change the open stage", name="title", height=0)
            ui.Label(
                f"It is not the chat of LM Chat. {displayable(question.who)}",
                name="other_ai",
                word_wrap=True,
                hide_text_after_hash=False,
                height=0,
                identifier="lm_chat_live_question_who",
            )
            if question.before:
                ui.Label(displayable(question.before), word_wrap=True, hide_text_after_hash=False, height=0)
            ui.Label(
                f"{question.tool_name}: changes the open stage. The whole batch is one undo step.",
                name="effect",
                word_wrap=True,
                height=0,
            )
            if question.warning:
                ui.Label(
                    displayable(question.warning),
                    name="warning",
                    word_wrap=True,
                    hide_text_after_hash=False,
                    height=0,
                    identifier="lm_chat_live_question_warning",
                )
            with ui.ScrollingFrame(height=ui.Pixel(180)):
                ui.Label(
                    displayable(question.summary),
                    word_wrap=True,
                    hide_text_after_hash=False,
                    identifier="lm_chat_live_question_summary",
                )
            with ui.CollapsableFrame("Arguments", collapsed=True, height=0):
                ui.StringField(
                    ui.SimpleStringModel(displayable(question.arguments)),
                    multiline=True,
                    read_only=True,
                    height=ui.Pixel(140),
                )
            self._progress = ui.Label(
                "", hide_text_after_hash=False, height=0, identifier="lm_chat_live_question_progress"
            )
            with ui.HStack(height=0, spacing=8):
                ui.Button(
                    "Turn off for other AIs",
                    width=170,
                    identifier="lm_chat_live_question_stop",
                    clicked_fn=partial(self._controller.switch, on=False),
                )
                ui.Spacer()
                ui.Button(
                    "Deny",
                    width=100,
                    identifier="lm_chat_live_question_deny",
                    clicked_fn=partial(questions.answer, question.number, approve=False),
                )
                ui.Button(
                    "Approve",
                    width=100,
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
        with ui.VStack(spacing=8, height=0, style=_STYLE):
            ui.Label(
                displayable(text),
                word_wrap=True,
                hide_text_after_hash=False,
                height=0,
                identifier="lm_chat_live_notice",
            )
            with ui.HStack(height=0):
                ui.Spacer()
                ui.Button(
                    "Close",
                    width=100,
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
        """Release the windows, and the callback that keeps this object alive."""
        self._clear()
        self._built = False
        if self._switch_sub is not None:
            self._switch.remove_value_changed_fn(self._switch_sub)
            self._switch_sub = None
