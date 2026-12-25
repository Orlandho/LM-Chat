# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What the chat window does: send, Stop, save and change chats, one turn at a time. Kit-free.

``ChatController`` holds the open chat and runs its turns. What there is to show goes to a
``ChatView``. In Kit that is ``kit.window.ChatWindow``, which only draws and passes the clicks on, so
the window can change without this module, and pytest covers everything here. Without a window it is
``app.log_view.LogView``. It works with no view too.

Threading and async (ADR-006, concurrency model):
    - Everything here runs on the host's main thread and its asyncio loop, in Kit those of Kit.
    - omni.ui callbacks have no running loop, so ``ChatController.submit`` starts the
      turn with ``asyncio.ensure_future`` and keeps the task; Stop cancels it.
    - A turn blocks nothing: the loop streams events, the view renders each one, and a thread writes
      the chat to the disk (``SessionManager.record_after_turn_async``). ``busy`` ends with the turn, so
      the user can send again while the chat is saved; the task of the turn ends with its save.
    - Open, New chat, Delete, Refresh and closing first wait for a save that is under way: it adds one
      line to a file. Closing gives up on it after ``CLOSE_WAIT_S``.

No model yet (LMCHAT-105):
    - ``app.connection`` attaches the agent loop, and says with ``not_connected`` when there is none. If
      it goes on trying to connect, a message can be sent all the same: ``submit`` has it try at once,
      and the turn starts when it is connected. Until then the controller is busy, as in a turn.
    - A message whose try fails, or that Stop or another connection takes back, was never sent. The
      view gets its text, to put it back where the user wrote it.

Settings that change while the window is open (LMCHAT-126):
    - ``submit`` calls ``before_message`` first, which ``app.connection`` sets. It looks whether the settings
      changed, and may attach another loop, or connect again. Then the message waits for that connection as
      above. No setting changes during a turn.

Saved chats (``app.sessions.SessionManager``, when chat history is on):
    - The controller saves the session after every turn that ends without a provider
      error. A stopped turn is kept and saved if a call that can change something had
      started, so that the model knows of the change (ADR-006); otherwise it leaves nothing.
      A turn that a provider error ends stays in the open chat but is not saved by
      itself: the next turn that ends well, leaving the chat (Open, New chat), or
      closing the extension saves it too.
    - No save replaces what another Kit app added to the chat: this one goes on as a separate chat,
      and a notice says so, once. If its file is gone, the save after a turn writes it again, leaving
      saves a new chat, with a notice, and closing saves nothing unless a damaged version of it is in
      quarantine.
    - Closing stops the running turn, which ends only when the loop runs again: what it
      leaves is saved at that point, with the same care as the other saves at closing. When
      the chat is opened again, a notice says that the turn did not finish.
    - If the save before Open or New chat fails, the chat stays open and the view
      offers "Discard and continue", a separate button, for that one action. Clicking
      the original control again only tries to save again, and any other action
      withdraws the offer. Nothing unsaved is dropped without that button.
    - Opening, deleting and starting a chat are refused while a turn is running.
    - Storage problems (a corrupt file moved to quarantine, a failed save) become
      notices in the transcript; they never raise into the view's callbacks. Neither does a chat
      that the view cannot show: the error is logged and reported in a notice
      (``ChatController._render``). The same holds for an event of the running turn, which goes
      on: it may have changed the stage.

Session approval (``agent.approval.SessionApproval``): the controller tells the view while stage changes
are approved for the session, and ``ask_again`` withdraws it. Showing another chat withdraws it too.
The setting ``stage_changes`` comes with the connection (``attach``) and holds for every chat. While it
approves or refuses without asking, the status says so whenever the user can send. ``ask_again`` withdraws
that approval too, until the host starts again or the user chooses it again in the settings of this window
(``approve_again``).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from functools import partial
from typing import Protocol

from ..agent.approval import STAGE_CHANGES_NOTES, SessionApproval, StageChanges
from ..agent.events import AgentEvent, TurnEndReason, TurnFinished
from ..agent.loop import AgentLoop
from ..domain.errors import ConfigError
from ..domain.messages import Message, Role
from .history import SessionSummary
from .sessions import SessionManager

__all__ = [
    "CLOSE_WAIT_S",
    "CONNECTING",
    "DISCARD_LABEL",
    "END_NOTICES",
    "THINKING",
    "ChatController",
    "ChatView",
]

_LOG = logging.getLogger(__name__)

DISCARD_LABEL = "Discard and continue"
"""The button that ``ChatView.show_discard_offer`` offers; the text of the offer names it."""

CLOSE_WAIT_S = 2.0
"""How long closing waits for a save under way. One takes milliseconds: only a disk that does not answer,
such as a network folder that is gone, takes longer, and Omniverse must not hang on it."""

END_NOTICES: dict[TurnEndReason, str] = {
    TurnEndReason.TOOL_BUDGET_EXHAUSTED: "Stopped calling tools: the tool round limit was reached.",
    TurnEndReason.REPAIR_BUDGET_EXHAUSTED: "Stopped calling tools: too many invalid tool calls.",
}
"""What a view shows when a budget ended the turn."""

CONNECTING = "Connecting..."
"""The status while the agent is built."""

THINKING = "Thinking..."
"""The status while a turn runs."""

_CANNOT_SEND = "Cannot send yet."
_NOT_SENT = "The message was not sent."
_NOT_ALL_SHOWN = "Part of this turn could not be shown. See the log for details."
_MAX_NAMED_TURNS = 5
_MAX_NAME_CHARS = 60


class ChatView(Protocol):
    """What the controller tells the window. All calls happen on the main thread."""

    def set_status(self, text: str) -> None:
        """Show ``text`` as the connection or turn status."""
        ...

    def turn_started(self, user_text: str) -> None:
        """A turn started with the user message ``user_text``."""
        ...

    def message_not_sent(self, user_text: str, reason: str) -> None:
        """No turn started for ``user_text``: give it back to the user. The status has ``reason`` too."""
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

    def show_model(self, description: str) -> None:
        """Name the model in use, as ``ChatController.attach`` got it; "" while there is none."""
        ...

    def show_busy(self, busy: bool) -> None:
        """Offer ``ChatController.stop`` while ``ChatController.busy``."""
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
        self._status = self._offline_status = "Not connected."
        self._description = ""  # of the model in use
        self._shown_ready = ""  # the last status that said that the user can send
        self._saving = False  # the last turn is over, and its task only waits for its save
        self._connect_now: Callable[[], Awaitable[None]] | None = None  # see ``not_connected``
        self._waiting = ""  # the message whose turn has not started: it can wait for the connection
        self._sessions = sessions
        self._refused: Callable[[], bool] | None = None  # what ``discard_and_continue`` would do
        self._approval = SessionApproval() if approval is None else approval
        self._approval.on_change = self._approval_changed
        self._closed = False
        self.before_message: Callable[[], None] | None = None
        """What ``submit`` calls before a message, while no turn runs. ``app.connection`` sets it."""
        self.on_ask_again: Callable[[], None] | None = None
        """Called when the user wants to be asked again. ``app.connection`` sets it."""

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
        """True while a turn runs or a message waits for the connection. The save after it does not count."""
        return self._task is not None and not self._task.done() and not self._saving

    @property
    def connected(self) -> bool:
        """True when an agent loop is attached."""
        return self._loop is not None

    @property
    def task(self) -> asyncio.Task[None] | None:
        """The task of the current or last turn. It ends once the turn is saved."""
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
            self._show_model()
            self._show_busy()

    def set_status(self, text: str) -> None:
        """Update the status line."""
        self._status = text
        self._render(lambda view: view.set_status(text))

    def notify(self, text: str) -> None:
        """Show ``text`` as a notice in the transcript."""
        _LOG.info("LM-Chat: %s", text)
        self._render(lambda view: view.show_notice(text))

    def attach(
        self, loop: AgentLoop, description: str, stage_changes: StageChanges = StageChanges.ASK
    ) -> None:
        """Use ``loop`` for the next turns, and for the message that waits, if there is one.

        ``stage_changes`` is what the settings say about them. It holds before the first call of ``loop``.
        """
        self.withdraw_discard()
        self._approval.follow(stage_changes)
        self._loop = loop
        self._connect_now = None
        self._description = description
        self._show_ready()
        self._show_model()

    def _show_ready(self) -> None:
        """The status when the user can send: the connection, and whether the settings decide for the user."""
        ready = f"Ready. {self._description}".strip()
        if note := STAGE_CHANGES_NOTES.get(self._approval.rule):
            ready = f"{ready.rstrip('.')}. {note}"
        self._shown_ready = ready
        self.set_status(ready)

    def detach(self, reason: str) -> None:
        """Stop the running turn and drop the loop; ``reason`` becomes the status."""
        self.stop()
        self.not_connected(reason)

    def not_connected(
        self, reason: str, connect_now: Callable[[], Awaitable[None]] | None = None, *, show: bool = True
    ) -> None:
        """There is no loop to use. ``reason`` becomes the status, unless ``show`` is False.

        ``connect_now`` says that connecting is tried again and again. It tries at once and returns when
        that try has ended, well or not. ``submit`` uses it.
        """
        self._loop = None
        self._connect_now = connect_now
        self._offline_status = reason
        self._description = ""
        if show:
            self.set_status(reason)
        self._show_model()

    def submit(self, text: str) -> asyncio.Task[None] | None:
        """Start a turn for ``text``. Returns None when it cannot start now.

        If there is no connection yet, but it is tried again and again, this tries at once, and the task
        returned waits for it. If that fails, the task ends without a turn: see ``ChatView.message_not_sent``.
        It is the same if the settings changed, and need another connection.
        """
        self.withdraw_discard()
        text = text.strip()
        if not text or self.busy:
            return None
        if self.before_message is not None:
            self.before_message()
        if self._loop is not None:
            work = self._run_turn(self._loop, Message.user(text))
        elif self._connect_now is not None:
            self.set_status(CONNECTING)
            work = self._send_when_connected(self._connect_now, text)
        else:
            if not self._status.endswith(_CANNOT_SEND):
                self.set_status(f"{self._status} {_CANNOT_SEND}")
            return None
        self._saving = False
        self._waiting = text
        self._task = asyncio.ensure_future(work)
        self._task.add_done_callback(self._ended)
        self._show_busy()
        return self._task

    async def _send_when_connected(self, connect_now: Callable[[], Awaitable[None]], text: str) -> None:
        """The turn for ``text``, once ``connect_now`` has connected."""
        await connect_now()
        if self._loop is None:
            self._give_back()
        else:
            await self._run_turn(self._loop, Message.user(text))

    def _ended(self, task: asyncio.Task[None]) -> None:
        """However ``task`` ended, also before it ran: the text of a message that was not sent is not lost."""
        if task is self._task:  # else a new message took its place, just after it ended
            self._give_back()
            self._show_busy()

    def _give_back(self) -> None:
        """If the turn of the last message has not started, it will not: the view gets its text."""
        text, self._waiting = self._waiting, ""
        if text:
            reason = "Stopped." if self._loop is not None else self._offline_status
            self._render(lambda view: view.message_not_sent(text, reason))
            self.set_status(f"{reason.rstrip('.')}. {_NOT_SENT}")

    def stop(self) -> None:
        """Cancel the running turn, or take back the message whose turn has not started, if any."""
        self.withdraw_discard()
        if self._task is not None and self.busy:
            self._task.cancel()
            self._give_back()

    def ask_again(self) -> None:
        """Withdraw the approval of stage changes for the session: the next one asks."""
        self.withdraw_discard()
        self._approval.forget()
        if self.on_ask_again is not None:
            self.on_ask_again()

    def approve_again(self) -> None:
        """The user chose ``approve-writes`` in the settings of this window, maybe after ``ask_again``.

        It counts from the next ``attach`` that says so, and approves nothing by itself. See
        ``SessionApproval.choose_again``, also for who may call it: only ``app.connection`` does.
        """
        self._approval.choose_again()

    def _show_approval(self) -> None:
        self._render(lambda view: view.show_session_approval(self._approval.active))

    def _approval_changed(self) -> None:
        self._show_approval()
        if self._loop is not None and self._status == self._shown_ready:
            self._show_ready()  # what it says about the settings may no longer be so

    def _show_model(self) -> None:
        self._render(lambda view: view.show_model(self._description))

    def _show_busy(self) -> None:
        self._render(lambda view: view.show_busy(self.busy))

    def close(self) -> asyncio.Task[None] | None:
        """Stop updating the view, cancel the running turn and save what is not saved yet.

        Returns the task of that turn, which has not ended yet: if it leaves something, it
        saves that itself, in the same way. None: no turn was running, and nothing is left to do.
        """
        running = self._task if self.busy else None
        self._view = None
        self._closed = True
        self._loop = self._connect_now = None  # nothing can be sent any more
        self.before_message = self.on_ask_again = None
        self.stop()
        self._save_at_exit()
        return running

    def _save_at_exit(self) -> None:
        """Save what is not saved yet, once the window is closing.

        That is little, and it is done here and now, because the loop may not run again. It never
        replaces what another Kit app did to this chat (``SessionManager.record_at_exit``). A
        failure is only logged.
        """
        if self._sessions is None:
            return
        try:
            self._sessions.finish_save(CLOSE_WAIT_S)
            if self._unsaved():
                self._sessions.record_at_exit(self._history)
        except TimeoutError:
            _LOG.warning("LM-Chat: the disk does not answer, so the last turn may not be saved")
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
        return self._leave(self._start_new, then="starts a new chat", again="Clicking New again")

    def _start_new(self) -> bool:
        if self._sessions is not None:
            self._sessions.start_new()
        self._replace_history(())
        if self._loop is not None:
            self._show_ready()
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
        self._approval.end_session()  # the user approved the changes of the chat they were in
        self._history = list(messages)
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

    def _show_notice(self, text: str) -> None:
        """``notify`` for a text that quotes a chat: what saves the chats logged it with the ids instead."""
        self._render(lambda view: view.show_notice(text))

    def _render_event(self, event: AgentEvent) -> bool:
        """``_render`` for one event of the running turn, which goes on if it cannot be shown."""
        return self._render(lambda view: view.show_event(event))

    def _unsaved(self) -> Sequence[Message]:
        """The messages of the open chat that are in no file."""
        return () if self._sessions is None else self._history[self._sessions.saved_count :]

    async def _save(self) -> None:
        """Save the chat once its turn is over, while the user goes on. It only raises if it is cancelled.

        Who left the chat meanwhile has waited for the save and seen to what it left (``_leave``).
        So nothing of it is unsaved then, and there is no notice to take.
        """
        if self._sessions is None:
            return
        self._saving = True
        self._show_busy()
        error = await self._sessions.record_after_turn_async(self._history)
        self._show_sessions()
        if error and self._unsaved():
            self.notify(f"Chat history not saved: {error}")
        if split := self._sessions.take_split_notice():
            self._show_notice(split)

    def _leave(self, go: Callable[[], bool], *, then: str, again: str) -> bool:
        """Save what the open chat has unsaved, then ``go``; returns what ``go`` returns.

        A save under way is finished first, and tried again if it fails, so ``go`` never meets one.
        If another Kit app changed the chat, or its file is gone, it is saved as a separate one and
        a notice says so. If the save fails, the chat stays open (False) and the window
        offers ``discard_and_continue`` for ``go``. ``then`` says what ``go`` does and
        ``again`` how to retry it.
        """
        error: str | None = None
        notice: str | None = None
        sessions = self._sessions
        if sessions is not None:
            sessions.finish_save()  # what it returns is not lost: ``_save`` gets it too
            if self._unsaved():
                try:
                    notice = sessions.record_before_leaving(self._history)
                except ConfigError as exc:
                    _LOG.warning("LM-Chat: chat history not saved: %s", exc)
                    error = str(exc)
                self._show_sessions()
        if error is None:
            done = go()
            split = sessions.take_split_notice() if sessions is not None else None
            for text in filter(None, (split, notice)):  # after ``go``, which clears the transcript
                self._show_notice(text)
            return done
        self._refused = go
        turns = _name_turns(self._unsaved())
        text = (
            f"This chat stays open because it could not be saved: {error}\n"
            f'Not saved: {turns}. "{DISCARD_LABEL}" deletes what is not saved for good and {then}. '
            f"{again} tries to save first."
        )
        self._render(lambda view: view.show_discard_offer(text))
        return False

    def _keep(self, end: TurnFinished) -> bool:
        """Add a turn that has ended to the chat. True if ``_save`` has to follow, once the end is shown."""
        self._history.extend(end.new_messages)
        if self._closed:
            self._save_at_exit()
            return False
        return end.reason != TurnEndReason.PROVIDER_ERROR

    async def _run_turn(self, loop: AgentLoop, user_message: Message) -> None:
        self._waiting = ""
        self.set_status(THINKING)
        all_shown = self._render(lambda view: view.turn_started(user_message.content))
        if not all_shown:
            self.notify(_NOT_ALL_SHOWN)
        to_save = False
        try:
            async for event in loop.run_turn(tuple(self._history), user_message):
                if isinstance(event, TurnFinished):
                    to_save = self._keep(event)
                if not self._render_event(event) and all_shown:
                    all_shown = False  # one notice is enough for the turn
                    self.notify(_NOT_ALL_SHOWN)
        except asyncio.CancelledError:
            if self._view is not None:
                self._render(lambda view: view.turn_stopped())
                self.set_status("Stopped.")
            if to_save:
                await self._save()
            raise
        except Exception:
            # Boundary of the UI: a bug in the loop must not take the window down.
            _LOG.exception("agent turn failed")
            text = "The turn failed unexpectedly. See the log for details."
            self._render(lambda view: view.turn_failed(text))
            self.set_status("Error.")
        else:
            self._show_ready()
        if to_save:
            await self._save()
