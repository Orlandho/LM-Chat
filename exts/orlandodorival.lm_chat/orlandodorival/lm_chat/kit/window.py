# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Chat window (omni.ui) and the controller that runs one turn at a time.

Owner: work piece (d), kit and UI.

Threading and async (ADR-006, concurrency model):
    - Everything here runs on Kit's main thread and Kit's asyncio loop.
    - omni.ui callbacks have no running loop, so ``ChatController.submit`` starts the
      turn with ``asyncio.ensure_future`` and keeps the task; Stop cancels it.
    - Nothing here blocks: the loop streams events and the window renders each one.

Saved chats (``app.sessions.SessionManager``, when chat history is on):
    - The controller saves the session after every turn that ends without a provider
      error. A stopped turn is kept and saved if a call that can change something had
      started, so that the model knows of the change (ADR-006); otherwise it leaves nothing.
      A turn that a provider error ends stays in the open chat but is not saved by
      itself: the next turn that ends well, leaving the chat (Open, New chat), or
      closing the extension saves it too. Those last two saves never replace a file that
      another Kit app changed: the chat is saved as a separate one. If its file is
      gone, leaving saves a new chat, and closing saves nothing unless a damaged version
      of it is in quarantine. A notice says what leaving saved. The save after a
      turn replaces the file in any case.
    - Closing stops the running turn, which ends only when the loop runs again: what it
      leaves is saved at that point, with the same care as the other saves at closing. When
      the chat is opened again, a notice says that the turn did not finish.
    - If the save before Open or New chat fails, the chat stays open and the window
      offers "Discard and continue", a separate button, for that one action. Clicking
      the original control again only tries to save again, and any other action
      withdraws the offer. Nothing unsaved is dropped without that button.
    - "Saved chats" lists past sessions, newest first, with a title filter, Refresh,
      Open and Delete (two clicks: Delete, then Confirm). "New chat" starts an empty
      session. None of them runs while a turn is running.
    - Storage problems (a corrupt file moved to quarantine, a failed save) become
      notices in the transcript; they never raise into omni.ui. Neither does a chat that
      omni.ui cannot show: text goes through ``displayable``, and any other error is
      logged and reported in a notice (``ChatController._render``). The same holds for
      an event of the running turn, which goes on: it may have changed the stage.

Session approval (``agent.approval.SessionApproval``): while stage changes are approved for the
session, a row says so and "Ask again" withdraws it. Showing another chat withdraws it too.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Sequence
from functools import partial
from itertools import zip_longest
from typing import Protocol

from omni import ui

from ..agent.approval import SessionApproval
from ..agent.events import (
    AgentEvent,
    HistoryShortened,
    RetryScheduled,
    RoundStarted,
    ToolCallFinished,
    ToolCallStarted,
    TurnEndReason,
    TurnFinished,
    answer_notice,
    retry_text,
    saved_turn_notice,
    shortened_text,
)
from ..agent.loop import AgentLoop
from ..app.history import SessionSummary
from ..app.sessions import SessionManager, describe_session, filter_sessions
from ..domain.errors import ConfigError
from ..domain.events import ReasoningDelta, TextDelta
from ..domain.messages import Message, Role, ToolResult
from ._display import displayable

_LOG = logging.getLogger(__name__)

WINDOW_TITLE = "LM Chat"

_CANNOT_SEND = "Cannot send yet."
_DISCARD = "Discard and continue"
_MAX_NAMED_TURNS = 5
_MAX_NAME_CHARS = 60

_END_NOTICES: dict[TurnEndReason, str] = {
    TurnEndReason.TOOL_BUDGET_EXHAUSTED: "Stopped calling tools: the tool round limit was reached.",
    TurnEndReason.REPAIR_BUDGET_EXHAUSTED: "Stopped calling tools: too many invalid tool calls.",
}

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


class ChatView(Protocol):
    """What the controller tells the window. All calls happen on the main thread."""

    def set_status(self, text: str) -> None:
        """Show ``text`` as the connection or turn status."""
        ...

    def turn_started(self, user_text: str) -> None:
        """A turn started with the user message ``user_text``."""
        ...

    def show_event(self, event: AgentEvent) -> None:
        """Render one agent event."""
        ...

    def turn_stopped(self) -> None:
        """The user cancelled the running turn."""
        ...

    def turn_failed(self, message: str) -> None:
        """The turn failed outside the agent contract (a bug); ``message`` has no secrets."""
        ...

    def show_notice(self, text: str) -> None:
        """Show a note about the app itself (for example, about the chat history)."""
        ...

    def show_messages(self, messages: Sequence[Message]) -> None:
        """Clear the transcript and render ``messages`` (an opened or new session)."""
        ...

    def show_sessions(self, sessions: Sequence[SessionSummary], current_id: str) -> None:
        """List the saved sessions, newest first; ``current_id`` is the one shown."""
        ...

    def show_discard_offer(self, text: str) -> None:
        """Offer ``ChatController.discard_and_continue``, explained by ``text``; "" hides it."""
        ...

    def show_session_approval(self, active: bool) -> None:
        """Say whether stage changes are approved for this session, and offer ``ask_again``."""
        ...


def _name_turns(messages: Sequence[Message]) -> str:
    """The turns in ``messages`` by their prompts: '2 turns ("Make a cube", "Now a sphere")'."""
    prompts = [" ".join(m.content.split()) for m in messages if m.role == Role.USER]
    named = [
        f'"{p if len(p) <= _MAX_NAME_CHARS else p[:_MAX_NAME_CHARS] + "..."}"'
        for p in prompts[:_MAX_NAMED_TURNS]
    ]
    if len(prompts) > len(named):
        named.append(f"and {len(prompts) - len(named)} more")
    return f"{len(prompts)} turn{'' if len(prompts) == 1 else 's'} ({', '.join(named)})"


class ChatController:
    """Owns the conversation history and the running turn. Has no omni.ui code.

    ``sessions`` None turns chat history off: nothing is read or saved, and only
    "New chat" is available. ``approval`` is the opt-in to approve stage changes for the
    session: the controller shows it, and forgets it when another chat is shown.
    """

    def __init__(
        self, sessions: SessionManager | None = None, approval: SessionApproval | None = None
    ) -> None:
        self._loop: AgentLoop | None = None
        self._history: list[Message] = []
        self._task: asyncio.Task[None] | None = None
        self._view: ChatView | None = None
        self._status = "Not connected."
        self._ready_status = "Ready."
        self._sessions = sessions
        self._saved = 0  # how many messages of the history are in the session file
        self._refused: Callable[[], bool] | None = None  # what ``discard_and_continue`` would do
        self._approval = SessionApproval() if approval is None else approval
        self._approval.on_change = self._show_approval
        self._closed = False

    @property
    def history(self) -> tuple[Message, ...]:
        """Messages of the current session, in order: every finished turn, and what stopped ones left."""
        return tuple(self._history)

    @property
    def sessions(self) -> SessionManager | None:
        """The saved chats; None when chat history is off."""
        return self._sessions

    @property
    def busy(self) -> bool:
        """True while a turn is running."""
        return self._task is not None and not self._task.done()

    @property
    def connected(self) -> bool:
        """True when an agent loop is attached."""
        return self._loop is not None

    @property
    def task(self) -> asyncio.Task[None] | None:
        """The task of the current or last turn."""
        return self._task

    @property
    def status(self) -> str:
        """Current status line."""
        return self._status

    def bind_view(self, view: ChatView | None) -> None:
        """Send updates to ``view`` (None stops them)."""
        self._view = view
        if view is not None:
            view.set_status(self._status)
            self._show_approval()

    def set_status(self, text: str) -> None:
        """Update the status line."""
        self._status = text
        if self._view is not None:
            self._view.set_status(text)

    def notify(self, text: str) -> None:
        """Show ``text`` as a notice in the transcript."""
        _LOG.info("LM-Chat: %s", text)
        self._render(lambda view: view.show_notice(text))

    def attach(self, loop: AgentLoop, description: str) -> None:
        """Use ``loop`` for the next turns."""
        self.withdraw_discard()
        self._loop = loop
        self._ready_status = f"Ready. {description}".strip()
        self.set_status(self._ready_status)

    def detach(self, reason: str) -> None:
        """Stop the running turn and drop the loop; ``reason`` becomes the status."""
        self.stop()
        self._loop = None
        self.set_status(reason)

    def submit(self, text: str) -> asyncio.Task[None] | None:
        """Start a turn for ``text``. Returns None when it cannot start now."""
        self.withdraw_discard()
        text = text.strip()
        if not text or self.busy:
            return None
        if self._loop is None:
            if not self._status.endswith(_CANNOT_SEND):
                self.set_status(f"{self._status} {_CANNOT_SEND}")
            return None
        self._task = asyncio.ensure_future(self._run_turn(self._loop, Message.user(text)))
        return self._task

    def stop(self) -> None:
        """Cancel the running turn, if any."""
        self.withdraw_discard()
        if self._task is not None and not self._task.done():
            self._task.cancel()

    def ask_again(self) -> None:
        """Withdraw the approval of stage changes for the session: the next one asks."""
        self.withdraw_discard()
        self._approval.forget()

    def _show_approval(self) -> None:
        self._render(lambda view: view.show_session_approval(self._approval.active))

    def close(self) -> asyncio.Task[None] | None:
        """Stop updating the view, cancel the running turn and save what is not saved yet.

        Returns the task of that turn, which has not ended yet: if it leaves something, it
        saves that itself, in the same way.
        """
        self._view = None
        self._closed = True
        self.stop()
        self._save_at_exit()
        return self._task

    def _save_at_exit(self) -> None:
        """Save what is not saved yet, once the window is closing.

        It writes one small file and never replaces what another Kit app did to this chat
        (``SessionManager.record_at_exit``). A failure is only logged.
        """
        if self._sessions is None or not self._has_unsaved():
            return
        try:
            self._sessions.record_at_exit(self._history)
            self._saved = len(self._history)
        except ConfigError as exc:
            _LOG.warning("LM-Chat: chat history not saved: %s", exc)
        except Exception:
            # Boundary: a bug in the history code must not stop the shutdown.
            _LOG.exception("LM-Chat could not save the chat at shutdown")

    # Saved chats

    def restore_latest(self) -> None:
        """At startup: show the newest saved session (none: an empty one) and the list."""
        if self._sessions is None or self.busy or self._history:
            return
        try:
            notice = self._sessions.restore_latest()
        except Exception:
            # Boundary of the UI: a bug in the history code must not stop the window.
            _LOG.exception("LM-Chat could not restore the chat history")
            self._sessions.start_new()
            notice = "Chat history could not be read. See the log for details. Starting a new chat."
        self._replace_history(self._sessions.current.messages)
        if notice:
            self.notify(notice)

    def refresh_sessions(self) -> None:
        """Re-read the saved sessions from disk and list them again."""
        self.withdraw_discard()
        if self._sessions is None:
            return
        try:
            notice = self._sessions.refresh()
        except ConfigError as exc:
            notice = f"Chat history could not be read: {exc}"
        self._show_sessions()
        if notice:
            self.notify(notice)

    def open_session(self, session_id: str) -> bool:
        """Show the saved session ``session_id``. False when refused or it cannot be read.

        The session on screen stays as it is, with any turn that is not saved yet. See
        ``_leave`` for what happens when it cannot be saved.
        """
        self.withdraw_discard()
        if self._sessions is None or self._refused_while_busy("open another chat"):
            return False
        if session_id == self._sessions.current.id:
            return True
        titles = {s.id: s.title for s in self._sessions.summaries()}
        return self._leave(
            partial(self._open, session_id),
            then=f'opens "{titles.get(session_id, session_id)}"',
            again="Clicking that chat again",
        )

    def _open(self, session_id: str) -> bool:
        if self._sessions is None:
            return False
        try:
            session = self._sessions.open(session_id)
        except ConfigError as exc:
            self._show_sessions()
            self.notify(str(exc))
            return False
        self._replace_history(session.messages)
        return True

    def new_chat(self) -> bool:
        """Start an empty session. False when a turn runs or the open chat cannot be saved."""
        self.withdraw_discard()
        if self._refused_while_busy("start a new chat"):
            return False
        return self._leave(self._start_new, then="starts a new chat", again="Clicking New chat again")

    def _start_new(self) -> bool:
        if self._sessions is not None:
            self._sessions.start_new()
        self._replace_history(())
        if self._loop is not None:
            self.set_status(self._ready_status)
        return True

    def discard_and_continue(self) -> bool:
        """Do the last refused Open or New chat without saving; False when none is on offer.

        If the other chat cannot be opened, the open one stays, with its unsaved turns.
        """
        go = self._refused
        self.withdraw_discard()
        return go is not None and go()

    def withdraw_discard(self) -> None:
        """Take back the offer of ``discard_and_continue``: the user did something else."""
        if self._refused is not None:
            self._refused = None
            self._render(lambda view: view.show_discard_offer(""))

    def delete_session(self, session_id: str) -> bool:
        """Delete the saved session ``session_id``. False when refused or it failed.

        Deleting the session on screen starts a new, empty one.
        """
        self.withdraw_discard()
        if self._sessions is None or self._refused_while_busy("delete a chat"):
            return False
        try:
            was_current = self._sessions.delete(session_id)
        except ConfigError as exc:
            self.notify(f"The chat could not be deleted: {exc}")
            return False
        if was_current:
            self._replace_history(())
        else:
            self._show_sessions()
        return True

    def _refused_while_busy(self, action: str) -> bool:
        if not self.busy:
            return False
        self.set_status(f"Stop the running turn to {action}.")
        return True

    def _replace_history(self, messages: Sequence[Message]) -> None:
        """Show ``messages``, those of the session that is now current."""
        self._approval.forget()  # the user approved the changes of the chat they were in
        self._history = list(messages)
        self._saved = len(self._history)
        self._show_current()

    def _show_current(self) -> None:
        if not self._render(lambda view: view.show_messages(tuple(self._history))):
            self.notify("Part of this chat could not be shown. See the log for details.")
        self._show_sessions()

    def _show_sessions(self) -> None:
        sessions = self._sessions
        if sessions is not None:
            self._render(lambda view: view.show_sessions(sessions.summaries(), sessions.current.id))

    def _render(self, show: Callable[[ChatView], None]) -> bool:
        """Call ``show`` with the view, if there is one. False when it failed.

        Boundary of the UI: content that omni.ui refuses must not stop the extension
        from starting, or a click from finishing.
        """
        if self._view is None:
            return True
        try:
            show(self._view)
        except Exception:
            _LOG.exception("LM-Chat could not update the window")
            return False
        return True

    def _render_event(self, event: AgentEvent) -> bool:
        """``_render`` for one event of the running turn, which goes on if it cannot be shown."""
        return self._render(lambda view: view.show_event(event))

    def _has_unsaved(self) -> bool:
        return self._sessions is not None and self._saved < len(self._history)

    def _save(self) -> str | None:
        """Save the current session. Returns why it failed, or None."""
        if self._sessions is None:
            return None
        error: str | None = None
        try:
            self._sessions.record(self._history)
        except ConfigError as exc:
            _LOG.warning("LM-Chat: chat history not saved: %s", exc)
            error = str(exc)
        else:
            self._saved = len(self._history)
        self._show_sessions()
        return error

    def _leave(self, go: Callable[[], bool], *, then: str, again: str) -> bool:
        """Save what the open chat has unsaved, then ``go``; returns what ``go`` returns.

        If another Kit app changed the chat, or its file is gone, it is saved as a separate one and
        a notice says so. If the save fails, the chat stays open (False) and the window
        offers ``discard_and_continue`` for ``go``. ``then`` says what ``go`` does and
        ``again`` how to retry it.
        """
        error: str | None = None
        notice: str | None = None
        if self._sessions is not None and self._has_unsaved():
            try:
                notice = self._sessions.record_before_leaving(self._history)
            except ConfigError as exc:
                _LOG.warning("LM-Chat: chat history not saved: %s", exc)
                error = str(exc)
            else:
                self._saved = len(self._history)
            self._show_sessions()
        if error is None:
            done = go()
            if notice:  # after ``go``, which clears the transcript
                self.notify(notice)
            return done
        self._refused = go
        turns = _name_turns(self._history[self._saved :])
        text = (
            f"This chat stays open because it could not be saved: {error}\n"
            f'Not saved: {turns}. "{_DISCARD}" deletes what is not saved for good and {then}. '
            f"{again} tries to save first."
        )
        self._render(lambda view: view.show_discard_offer(text))
        return False

    async def _run_turn(self, loop: AgentLoop, user_message: Message) -> None:
        if self._view is not None:
            self._view.turn_started(user_message.content)
        self.set_status("Thinking...")
        all_shown = True
        try:
            async for event in loop.run_turn(tuple(self._history), user_message):
                finished = isinstance(event, TurnFinished)
                if finished:
                    self._history.extend(event.new_messages)
                    # Before rendering: an error there must not leave the turn unsaved.
                    if self._closed:
                        self._save_at_exit()
                    elif event.reason != TurnEndReason.PROVIDER_ERROR and (error := self._save()):
                        self.notify(f"Chat history not saved: {error}")
                if not self._render_event(event) and all_shown:
                    all_shown = False  # one notice is enough for the turn
                    self.notify("Part of this turn could not be shown. See the log for details.")
        except asyncio.CancelledError:
            if self._view is not None:
                self._view.turn_stopped()
                self.set_status("Stopped.")
            raise
        except Exception:
            # Boundary of the UI: a bug in the loop must not take the window down.
            _LOG.exception("agent turn failed")
            if self._view is not None:
                self._view.turn_failed("The turn failed unexpectedly. See the log for details.")
            self.set_status("Error.")
            return
        self.set_status(self._ready_status)


class TranscriptEntry:
    """One block of the transcript: a label created in the current omni.ui container."""

    def __init__(self, kind: str, text: str, style_name: str) -> None:
        self.kind = kind
        self._raw = text  # kept as received: a surrogate pair can be split between two deltas
        self.label = ui.Label(displayable(text), name=style_name, word_wrap=True, height=0)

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
    """The ``LM Chat`` window: saved chats, transcript, status, prompt, New chat, Send, Stop."""

    def __init__(self, controller: ChatController) -> None:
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
                    "", name="notice", height=0, word_wrap=True, identifier="lm_chat_discard_text"
                )
                with ui.HStack(height=0, spacing=8):
                    ui.Spacer()
                    ui.Button(
                        "Keep this chat",
                        width=120,
                        identifier="lm_chat_keep",
                        clicked_fn=controller.withdraw_discard,
                    )
                    ui.Button(_DISCARD, width=160, identifier="lm_chat_discard", clicked_fn=self._on_discard)
            self._approval_row = ui.HStack(
                height=0, spacing=8, visible=False, identifier="lm_chat_session_approval"
            )
            with self._approval_row:
                ui.Label("Stage changes are approved for this session.", name="notice", word_wrap=True)
                ui.Button(
                    "Ask again", width=90, identifier="lm_chat_ask_again", clicked_fn=controller.ask_again
                )
            self._status = ui.Label("", name="status", height=0, word_wrap=True, identifier="lm_chat_status")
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
        notice = _END_NOTICES.get(event.reason)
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
