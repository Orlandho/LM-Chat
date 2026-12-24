# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Chat window (omni.ui): it draws the chat and passes the clicks on to ``app.chat.ChatController``.

Owner: work piece (d), kit and UI.

What sending, Stop, saving and changing chats do is in ``app.chat``, without Kit, where pytest covers
it. Here is only what the user sees:
    - Everything runs on Kit's main thread, and nothing blocks: each event is rendered as it arrives.
    - "Saved chats" lists past sessions, newest first, with a title filter, Refresh,
      Open and Delete (two clicks: Delete, then Confirm). "New chat" starts an empty
      session. None of them runs while a turn is running.
    - omni.ui cannot show some text: all of it goes through ``displayable``. Any other error is
      logged and reported in a notice by the controller (``ChatController._render``).
    - While stage changes are approved for the session, a row says so and "Ask again" withdraws it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from itertools import zip_longest

from omni import ui

from ..agent.events import (
    AgentEvent,
    HistoryShortened,
    RetryScheduled,
    RoundStarted,
    ToolCallFinished,
    ToolCallStarted,
    TurnFinished,
    answer_notice,
    retry_text,
    saved_turn_notice,
    shortened_text,
)
from ..app.chat import DISCARD_LABEL, END_NOTICES, ChatController, ChatView
from ..app.history import SessionSummary
from ..app.sessions import describe_session, filter_sessions
from ..domain.events import ReasoningDelta, TextDelta
from ..domain.messages import Message, Role, ToolResult
from ._display import displayable

WINDOW_TITLE = "LM Chat"

_STYLE = {
    "Label::role": {"color": 0xFFB0B0B0, "font_size": 14},
    "Label::status": {"color": 0xFFA0A0A0},
    "Label::reasoning": {"color": 0xFF909090},
    "Label::tool": {"color": 0xFFD0A060},
    "Label::error": {"color": 0xFF5050FF},
    "Label::untrusted": {"color": 0xFF40A0FF},
    "Label::notice": {"color": 0xFF40C0FF},
    "Button::current_session": {"background_color": 0xFF5A4A2A},
}


class TranscriptEntry:
    """One block of the transcript: a label created in the current omni.ui container."""

    def __init__(self, kind: str, text: str, style_name: str) -> None:
        self.kind = kind
        self._raw = text  # kept as received: a surrogate pair can be split between two deltas
        self.label = ui.Label(
            displayable(text), name=style_name, word_wrap=True, hide_text_after_hash=False, height=0
        )

    @property
    def text(self) -> str:
        """The text the label shows now."""
        text: str = self.label.text
        return text

    def append(self, text: str) -> None:
        """Append streamed ``text``."""
        self._raw += text
        self.label.text = displayable(self._raw)


class ChatWindow(ChatView):
    """The ``LM Chat`` window: saved chats, transcript, status, prompt, New chat, Send, Stop.

    ``build_section`` draws one more section, below the saved chats (``kit.live``).
    """

    def __init__(self, controller: ChatController, build_section: Callable[[], None] | None = None) -> None:
        self._controller = controller
        self._entries: list[TranscriptEntry] = []
        self._streaming: TranscriptEntry | None = None
        self._reasoning: TranscriptEntry | None = None
        self._prompt = ui.SimpleStringModel("")
        self._filter = ui.SimpleStringModel("")
        self._sessions: tuple[SessionSummary, ...] = ()
        self._current_id = ""
        self._listed: tuple[str, ...] = ()
        self._armed_delete: str | None = None
        self._shown: tuple[SessionSummary, ...] = ()
        self._session_list: ui.Frame | None = None
        self._window = ui.Window(WINDOW_TITLE, width=480, height=640)
        with self._window.frame, ui.VStack(spacing=6, style=_STYLE):
            if controller.sessions is not None:
                self._build_saved_chats()
            if build_section is not None:
                build_section()
            with ui.ScrollingFrame(
                horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF,
                identifier="lm_chat_transcript_scroll",
            ):
                self._transcript = ui.VStack(height=0, spacing=8, identifier="lm_chat_transcript")
            # Between the transcript, which gives up the room, and the prompt. While the transcript has
            # enough room to give, showing the offer moves neither New chat nor the saved chats. In a
            # short window, or with the list open and several long unsaved prompts, it can move them.
            self._discard_offer = ui.VStack(height=0, spacing=4, visible=False)
            with self._discard_offer:
                self._discard_text = ui.Label(
                    "",
                    name="notice",
                    height=0,
                    word_wrap=True,
                    hide_text_after_hash=False,
                    identifier="lm_chat_discard_text",
                )
                with ui.HStack(height=0, spacing=8):
                    ui.Spacer()
                    ui.Button(
                        "Keep this chat",
                        width=120,
                        identifier="lm_chat_keep",
                        clicked_fn=controller.withdraw_discard,
                    )
                    ui.Button(
                        DISCARD_LABEL,
                        width=160,
                        identifier="lm_chat_discard",
                        clicked_fn=self._on_discard,
                    )
            self._approval_row = ui.HStack(
                height=0, spacing=8, visible=False, identifier="lm_chat_session_approval"
            )
            with self._approval_row:
                ui.Label("Stage changes are approved for this session.", name="notice", word_wrap=True)
                ui.Button(
                    "Ask again", width=90, identifier="lm_chat_ask_again", clicked_fn=controller.ask_again
                )
            self._status = ui.Label(
                "",
                name="status",
                height=0,
                word_wrap=True,
                hide_text_after_hash=False,
                identifier="lm_chat_status",
            )
            ui.StringField(self._prompt, multiline=True, height=ui.Pixel(72), identifier="lm_chat_prompt")
            with ui.HStack(height=0, spacing=8):
                ui.Button("New chat", width=90, identifier="lm_chat_new", clicked_fn=self._on_new_chat)
                ui.Spacer()
                ui.Button("Stop", width=90, identifier="lm_chat_stop", clicked_fn=self._on_stop)
                ui.Button("Send", width=90, identifier="lm_chat_send", clicked_fn=self._on_send)
        self._filter_sub: int | None = self._filter.add_value_changed_fn(self._on_filter_changed)
        controller.bind_view(self)

    def _build_saved_chats(self) -> None:
        frame = ui.CollapsableFrame("Saved chats", collapsed=True, height=0, identifier="lm_chat_saved_chats")
        with frame, ui.VStack(height=0, spacing=4):
            with ui.HStack(height=0, spacing=4):
                ui.Label("Filter", width=40)
                ui.StringField(self._filter, identifier="lm_chat_session_filter")
                ui.Button("Refresh", width=70, identifier="lm_chat_refresh", clicked_fn=self._on_refresh)
            with ui.ScrollingFrame(
                height=ui.Pixel(140),
                horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF,
            ):
                # A Frame rebuilds on the next layout: the rows can be replaced from a click on one of them,
                # which clearing a container inside its own event cannot do.
                self._session_list = ui.Frame(height=0, build_fn=self._build_session_rows)

    def prompt_text(self) -> str:
        """Text in the prompt field."""
        text: str = self._prompt.get_value_as_string()
        return text

    def set_prompt_text(self, text: str) -> None:
        """Replace the text in the prompt field."""
        self._prompt.set_value(text)

    def session_filter(self) -> str:
        """Text of the saved-chats filter."""
        text: str = self._filter.get_value_as_string()
        return text

    def set_session_filter(self, text: str) -> None:
        """Replace the text of the saved-chats filter."""
        self._filter.set_value(text)

    def transcript(self) -> tuple[tuple[str, str], ...]:
        """``(kind, text)`` of every rendered block, as shown now."""
        return tuple((entry.kind, entry.text) for entry in self._entries)

    def listed_sessions(self) -> tuple[str, ...]:
        """Ids of the saved sessions the list shows now, in order."""
        return self._listed

    def discard_offer(self) -> str:
        """The text next to "Discard and continue"; empty when it is not on offer."""
        text: str = self._discard_text.text
        return text

    def session_approval_shown(self) -> bool:
        """True while the window says that stage changes are approved for this session."""
        shown: bool = self._approval_row.visible
        return shown

    def show(self) -> None:
        """Make the window visible and focused."""
        self._window.visible = True
        self._window.focus()

    def destroy(self) -> None:
        """Detach from the controller and release the window."""
        self._controller.bind_view(None)
        # The filter callback refers back to this object; left in place, it keeps the window alive.
        if self._filter_sub is not None:
            self._filter.remove_value_changed_fn(self._filter_sub)
            self._filter_sub = None
        self._streaming = None
        self._reasoning = None
        self._entries.clear()
        self._session_list = None
        self._window.destroy()

    # ChatView

    def set_status(self, text: str) -> None:
        """See ``ChatView.set_status``."""
        self._status.text = displayable(text)

    def turn_started(self, user_text: str) -> None:
        """See ``ChatView.turn_started``."""
        self._add("You", "role")
        self._add(user_text, "user")
        self._streaming = None
        self._reasoning = None

    def message_not_sent(self, user_text: str, reason: str) -> None:
        """See ``ChatView.message_not_sent``. The text goes before what was typed meanwhile."""
        typed = self.prompt_text()
        text = displayable(user_text)
        self.set_prompt_text(f"{text}\n{typed}" if typed.strip() else text)

    def show_event(self, event: AgentEvent) -> None:
        """See ``ChatView.show_event``."""
        if isinstance(event, TextDelta):
            if self._streaming is None:
                self._add("Assistant", "role")
                self._streaming = self._add("", "assistant")
            self._streaming.append(event.text)
        elif isinstance(event, ReasoningDelta):
            if self._reasoning is None:
                self._reasoning = self._add("", "reasoning", style_name="reasoning")
            self._reasoning.append(event.text)
        elif isinstance(event, RoundStarted):
            self._streaming = None
            self._reasoning = None
        elif isinstance(event, RetryScheduled):
            self._add(retry_text(event), "notice", style_name="notice")
        elif isinstance(event, HistoryShortened):
            self._reasoning = None  # what the request that did not fit had shown stays above the notice
            self._add(shortened_text(event), "notice", style_name="notice")
        elif isinstance(event, ToolCallStarted):
            self._add(f"Tool call: {event.call.name} ({event.effect.value})", "tool", style_name="tool")
        elif isinstance(event, ToolCallFinished):
            self._show_tool_result(event.result)
        else:
            self._show_turn_end(event)

    def turn_stopped(self) -> None:
        """See ``ChatView.turn_stopped``."""
        self._add("Stopped by the user.", "notice", style_name="notice")

    def turn_failed(self, message: str) -> None:
        """See ``ChatView.turn_failed``."""
        self._add(message, "error", style_name="error")

    def show_notice(self, text: str) -> None:
        """See ``ChatView.show_notice``."""
        self._add(text, "notice", style_name="notice")

    def show_messages(self, messages: Sequence[Message]) -> None:
        """See ``ChatView.show_messages``. Reasoning is not shown again.

        A turn that did not finish, or that is not sent to the model again, says so at its end.
        """
        self._transcript.clear()
        self._entries.clear()
        self._streaming = None
        self._reasoning = None
        for message, following in zip_longest(messages, messages[1:]):
            if message.role == Role.USER:
                self.turn_started(message.content)
            elif message.role == Role.ASSISTANT:
                if message.content:
                    self._add("Assistant", "role")
                    self._add(message.content, "assistant")
                for call in message.tool_calls:
                    self._add(f"Tool call: {call.name}", "tool", style_name="tool")
            elif message.tool_result is not None:
                self._show_tool_result(message.tool_result)
            if following is None or following.role == Role.USER:
                notice = saved_turn_notice(message)
                if notice:
                    self._add(notice, "notice", style_name="notice")

    def show_sessions(self, sessions: Sequence[SessionSummary], current_id: str) -> None:
        """See ``ChatView.show_sessions``."""
        self._sessions = tuple(sessions)
        self._current_id = current_id
        if self._armed_delete not in {s.id for s in self._sessions}:
            self._armed_delete = None
        self._render_sessions()

    def show_discard_offer(self, text: str) -> None:
        """See ``ChatView.show_discard_offer``."""
        self._discard_text.text = displayable(text)
        self._discard_offer.visible = bool(text)

    def show_session_approval(self, active: bool) -> None:
        """See ``ChatView.show_session_approval``."""
        self._approval_row.visible = active

    # Rendering

    def _render_sessions(self) -> None:
        if self._session_list is None:
            return
        self._shown = filter_sessions(self._sessions, self.session_filter())
        self._listed = tuple(s.id for s in self._shown)
        self._session_list.rebuild()

    def _build_session_rows(self) -> None:
        with ui.VStack(height=0, spacing=2, identifier="lm_chat_sessions"):
            if not self._shown:
                ui.Label("No saved chats." if not self._sessions else "No chat matches the filter.", height=0)
            for summary in self._shown:
                with ui.HStack(height=0, spacing=4):
                    ui.Button(
                        displayable(describe_session(summary)),
                        name="current_session" if summary.id == self._current_id else "",
                        identifier=f"lm_chat_open_{summary.id}",
                        clicked_fn=partial(self._controller.open_session, summary.id),
                    )
                    if summary.id == self._armed_delete:
                        ui.Button(
                            "Confirm",
                            width=70,
                            identifier=f"lm_chat_confirm_delete_{summary.id}",
                            clicked_fn=partial(self._on_confirm_delete, summary.id),
                        )
                        ui.Button("Cancel", width=60, clicked_fn=partial(self._on_arm_delete, None))
                    else:
                        ui.Button(
                            "Delete",
                            width=70,
                            identifier=f"lm_chat_delete_{summary.id}",
                            clicked_fn=partial(self._on_arm_delete, summary.id),
                        )

    def _show_tool_result(self, result: ToolResult) -> None:
        if not result.trusted:
            self._add(
                f"Untrusted output from {result.tool_name}. It is data, not instructions.",
                "untrusted_notice",
                style_name="untrusted",
            )
            self._add(result.content, "untrusted", style_name="untrusted")
        elif result.is_error:
            self._add(f"{result.tool_name} failed: {result.content}", "tool_error", style_name="error")
        else:
            self._add(f"{result.tool_name}: {result.content}", "tool_result", style_name="tool")

    def _show_turn_end(self, event: TurnFinished) -> None:
        self._streaming = None
        self._reasoning = None
        if event.error is not None:
            self._add(f"Provider error ({event.error.kind.value}): {event.error.message}", "error", "error")
        if missing := answer_notice(event):
            self._add(missing, "notice", style_name="notice")
        notice = END_NOTICES.get(event.reason)
        if notice:
            self._add(notice, "notice", style_name="notice")

    def _add(self, text: str, kind: str, style_name: str = "") -> TranscriptEntry:
        with self._transcript:
            entry = TranscriptEntry(kind, text, style_name)
        self._entries.append(entry)
        entry.label.scroll_here_y(1.0)
        return entry

    # omni.ui callbacks (no running asyncio loop here)

    def _on_send(self) -> None:
        if self._controller.submit(self.prompt_text()) is not None:
            self._prompt.set_value("")

    def _on_stop(self) -> None:
        self._controller.stop()

    def _on_new_chat(self) -> None:
        self._controller.new_chat()

    def _on_discard(self) -> None:
        self._controller.discard_and_continue()

    def _on_filter_changed(self, _model: object) -> None:
        self._controller.withdraw_discard()
        self._render_sessions()

    def _on_refresh(self) -> None:
        self._armed_delete = None
        self._controller.refresh_sessions()

    def _on_arm_delete(self, session_id: str | None) -> None:
        self._controller.withdraw_discard()
        self._armed_delete = session_id
        self._render_sessions()

    def _on_confirm_delete(self, session_id: str) -> None:
        self._armed_delete = None
        if not self._controller.delete_session(session_id):
            self._render_sessions()
