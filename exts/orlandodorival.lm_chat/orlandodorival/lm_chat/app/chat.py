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
    - With a loop, the status says "Ready" only while the server of the model answers and has the model, as
      far as is known. ``app.connection`` asks it, hears how each turn ended (``after_turn``), and says it
      with ``unreachable`` and ``reachable``. The user can send all the same: the message itself is the best
      question. After one that the server refused, the status says that instead of "Ready", until the next
      one or other settings.

What goes wrong (LMCHAT-133):
    - A turn that fails, a connection that cannot be made and an MCP server that does not start are a
      ``Problem`` (``app.problems``), and the view draws those that there are now (``problems``) at the end
      of the chat. There is none during a turn, and the next turn ends them. Only that nobody can reach the
      server of the model ends when somebody can.
    - "Try again" (``try_again``) sends the message of a failed turn once more. If that turn changed nothing,
      the new one takes its place in the chat, so the model and the file have the message once. If it did,
      it stays, and the request says what ran already, so that the model does not do it twice
      (``agent.earlier_tries``).
    - The text in the prompt is the user's: ``try_again`` gets it and says what stays there. It only takes
      out a message that could not be sent, that is still there as it was, and that it sends now.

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
    - Opening, deleting, starting, exporting and importing a chat are refused while a turn is running.
    - ``export_chat`` writes what is on the screen, whether it is saved or not, to a file for the user, and
      ``import_chat`` saves the chat of such a file as a new one and opens it (``app.chat_files``).
    - The start shows the newest chat at once. When there are many that it has to read, the older ones come
      into the list a moment later (``_list_the_rest``).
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
(``approve_again``). What they take away there counts at once, also in the turn that runs (``allow_less``).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Protocol

from ..agent.approval import STAGE_CHANGES_NOTES, SessionApproval, StageChanges
from ..agent.earlier_tries import EarlierTries
from ..agent.events import AgentEvent, ToolCallFinished, TurnEndReason, TurnFinished, halfway_text
from ..agent.loop import AgentLoop
from ..domain.errors import ConfigError
from ..domain.events import StreamError
from ..domain.messages import Message, Role
from ..providers.base import was_cut_off
from .chat_files import show_folder, too_large_to_import
from .history import SessionSummary
from .problems import END_NOTICES, ModelServer, Problem, Retry, bug_problem, turn_problem
from .sessions import SessionManager

__all__ = [
    "CLOSE_WAIT_S",
    "CONNECTING",
    "DISCARD_LABEL",
    "END_NOTICES",
    "EXPORT_NOTE",
    "IMPORT_NOTE",
    "SLOW",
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

CONNECTING = "Connecting..."
"""The status while the agent is built."""

THINKING = "Thinking..."
"""The status while a turn runs."""

SLOW = "Thinking... The model has sent nothing for a while: it can be busy, or still loading."
"""The same, once the model has said nothing for a while (``app.slow_answer``)."""

EXPORT_NOTE = "It has all that you and the scene said in this chat, and none of the keys of your settings."
"""What an exported file has: the user may be about to send it to somebody."""

IMPORT_NOTE = (
    "This chat was imported. The model gets all of it with your next message. What it says that was done or "
    "approved is only its history."
)

_CANNOT_SEND = "Cannot send yet."
_NO_ANSWER = "No answer to your last message: "
_NOT_SENT = "The message was not sent."
_NOT_ALL_SHOWN = "Part of this turn could not be shown. See the log for details."
_MAX_NAMED_TURNS = 5
_MAX_NAME_CHARS = 60


class ChatView(Protocol):
    """What the controller tells the window. All calls happen on the main thread."""

    def set_status(self, text: str) -> None:
        """Show ``text`` as the connection or turn status."""
        ...

    def turn_started(self, user_text: str, *, again: bool = False) -> None:
        """A turn started with the user message ``user_text``.

        ``again``: it is that of the last turn, which failed, once more. In the history, this turn takes the
        place of that one if that one changed nothing.
        """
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

    def show_problems(self, problems: Sequence[Problem]) -> None:
        """Show a card for each of ``problems``, in place of those that were there. None: nothing is wrong."""
        ...


class _Sent:
    """A message of the user, and what its turns did.

    ``start`` is where the next turn for it goes in the history, in place of what is there. So a turn that
    failed and changed nothing makes room for the next try, and one that changed something stays.
    """

    def __init__(self, text: str) -> None:
        self.text = text
        self.start: int | None = None  # None: there was no turn yet
        self.tries = EarlierTries()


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
        self._server = ModelServer()  # the one of the model in use
        self._not_ready = ""  # what the status says in place of "Ready", with a loop: see ``unreachable``
        self._no_answer = ""  # the same, after a turn that the server of the model did not answer
        self._doubt = ""  # what the status says after "Ready", until there is an answer: see ``reachable``
        self._mcp_starting = ""  # what the status says after "Ready": see ``show_mcp_starting``
        self._shown_idle = ""  # the last status between two turns, with a loop
        self._in_turn = False
        self._saving = False  # the last turn is over, and its task only waits for its save
        self._connect_now: Callable[[], Awaitable[None]] | None = None  # see ``not_connected``
        self._waiting: _Sent | None = None  # its turn has not started: it can wait for the connection
        self._unsent = ""  # the text of the last message that found no connection, which the view has
        self._failed: _Sent | None = None  # that of the last turn, if it failed
        self._turn_problem: Problem | None = None
        self._server_problem: Problem | None = None
        self._mcp_problem: Problem | None = None
        self._shown_problems: tuple[Problem, ...] = ()
        self._sessions = sessions
        self._listing: asyncio.Task[None] | None = None  # reads the older chats after the start
        self._refused: Callable[[], bool] | None = None  # what ``discard_and_continue`` would do
        self._approval = SessionApproval() if approval is None else approval
        self._approval.on_change = self._approval_changed
        self._closed = False
        self.before_message: Callable[[], object] | None = None
        """What ``submit`` calls before a message, while no turn runs. ``app.connection`` sets it."""
        self.on_ask_again: Callable[[], None] | None = None
        """Called when the user wants to be asked again. ``app.connection`` sets it."""
        self.after_turn: Callable[[StreamError | None], None] | None = None
        """Called when a turn ends that the user did not stop: with the error of the model's server that ended
        it, or None. ``app.connection`` sets it."""
        self.on_try_again: Callable[[Retry], None] | None = None
        """Called to look for the server again, or to connect again. ``app.connection`` sets it."""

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
            self._show_problems(again=True)

    def set_status(self, text: str) -> None:
        """Update the status line."""
        self._status = text
        self._render(lambda view: view.set_status(text))

    def notify(self, text: str) -> None:
        """Show ``text`` as a notice in the transcript."""
        _LOG.info("LM-Chat: %s", text)
        self._render(lambda view: view.show_notice(text))

    def attach(
        self,
        loop: AgentLoop,
        description: str,
        stage_changes: StageChanges = StageChanges.ASK,
        *,
        server: ModelServer | None = None,
        answers: bool = True,
    ) -> None:
        """Use ``loop`` for the next turns, and for the message that waits, if there is one.

        ``stage_changes`` is what the settings say about them. It holds before the first call of ``loop``.
        ``server`` is what a problem with the model names. ``answers`` False: nobody knows yet that it does,
        so the status goes on saying what it says, until ``reachable`` or ``unreachable``.
        """
        self.withdraw_discard()
        self._approval.follow(stage_changes)
        self._loop = loop
        self._connect_now = None
        self._description = description
        old, self._server = self._server, server or ModelServer()
        self._no_answer = ""  # with other settings, it can answer
        if self._server != old:
            self._doubt = ""
        if answers:
            self._not_ready = ""
            self._server_problem = None
        elif not self._not_ready:
            self._not_ready = CONNECTING
        self._show_idle()
        self._show_model()
        self._show_problems()

    def _show_idle(self) -> None:
        """The status when the user can send: if the model is there, and whether the settings decide alone.

        And which MCP servers are not there yet.
        """
        not_ready = self._not_ready or self._no_answer
        text = not_ready or f"Ready. {self._description}".strip()
        doubt = "" if not_ready else self._doubt
        if text != CONNECTING:
            for note in filter(
                None, (doubt, STAGE_CHANGES_NOTES.get(self._approval.rule), self._mcp_starting)
            ):
                text = f"{text.rstrip('.')}. {note}"
        if not (self._not_ready and text == self._status):
            self.set_status(text)
        self._shown_idle = text

    def unreachable(self, reason: str, problem: Problem, *, show: bool = True) -> None:
        """Nobody can reach the server of the model now. The loop stays, and the user can send all the same.

        ``reason`` is what the status says in place of "Ready". ``show`` False: only from the next turn on,
        because the user knows it.
        """
        self._not_ready = reason
        self._server_problem = problem
        if show and not self._in_turn:
            self._show_idle()
        self._show_problems()

    def reachable(self, doubt: str = "") -> None:
        """The server of the model answers, and has it. Or nobody knows: then ``doubt`` says why."""
        waited = self._status in (CONNECTING, self._shown_idle)
        self._not_ready, self._no_answer, self._server_problem = "", "", None
        self._doubt = doubt
        if waited and self._loop is not None and not self._in_turn:
            self._show_idle()
        self._show_problems()

    def detach(self, reason: str) -> None:
        """Stop the running turn and drop the loop; ``reason`` becomes the status."""
        self._cancel()
        self.not_connected(reason)

    def not_connected(
        self,
        reason: str,
        connect_now: Callable[[], Awaitable[None]] | None = None,
        *,
        show: bool = True,
        problem: Problem | None = None,
    ) -> None:
        """There is no loop to use. ``reason`` becomes the status, unless ``show`` is False.

        ``connect_now`` says that connecting is tried again and again. It tries at once and returns when
        that try has ended, well or not. ``submit`` uses it. ``problem`` is why, to show it in a card.
        """
        self._loop = None
        self._connect_now = connect_now
        self._offline_status = reason
        self._description = self._not_ready = self._no_answer = self._doubt = ""
        self._server_problem = problem
        self._mcp_problem = None
        self._mcp_starting = ""
        if show:
            self.set_status(reason)
        self._show_model()
        self._show_problems()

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
        return self._send(_Sent(text))

    def _send(self, message: _Sent) -> asyncio.Task[None] | None:
        if self.before_message is not None:
            self.before_message()
        if self._loop is not None:
            work = self._run_turn(self._loop, message)
        elif self._connect_now is not None:
            self.set_status(CONNECTING)
            work = self._send_when_connected(self._connect_now, message)
        else:
            if not self._status.endswith(_CANNOT_SEND):
                self.set_status(f"{self._status} {_CANNOT_SEND}")
            return None
        self._saving = False
        self._waiting = message
        self._task = asyncio.ensure_future(work)
        self._task.add_done_callback(self._ended)
        self._show_busy()
        return self._task

    async def _send_when_connected(self, connect_now: Callable[[], Awaitable[None]], message: _Sent) -> None:
        """The turn for ``message``, once ``connect_now`` has connected."""
        if self._loop is None:  # else it connected before this task began
            await connect_now()
        if self._loop is None:
            self._give_back()
        else:  # the turn begins at once, so the user has not seen yet which MCP servers did not start
            await self._run_turn(self._loop, message, unseen=self._mcp_problem)

    def _ended(self, task: asyncio.Task[None]) -> None:
        """However ``task`` ended, also before it ran: the text of a message that was not sent is not lost."""
        if task is self._task:  # else a new message took its place, just after it ended
            self._give_back()
            self._show_busy()

    def _give_back(self) -> None:
        """If the turn of the last message has not started, it will not: the view gets its text.

        Not that of a message that is sent again: the chat has it, and the card of its last turn is still
        there.
        """
        message, self._waiting = self._waiting, None
        if message is None:
            return
        connected = self._loop is not None
        reason = "Stopped." if connected else self._offline_status
        if message is not self._failed:
            self._unsent = "" if connected else message.text
            self._render(lambda view: view.message_not_sent(message.text, reason))
        self.set_status(f"{reason.rstrip('.')}. {_NOT_SENT}")

    # What goes wrong

    @property
    def problems(self) -> tuple[Problem, ...]:
        """What is wrong now, for the view.

        After a turn that failed, there is one card for that and for what is wrong with the server of the
        model, which knows better why: that the model is gone, for example. That of other settings can be
        another server.
        """
        if self._in_turn:
            return ()
        turn, server = self._turn_problem, self._server_problem
        if turn is None or server is None or self._loop is None or not turn.about:
            pass
        elif turn.about == server.about:
            turn, server = replace(turn, text=server.text, fix=server.fix), None
        return tuple(filter(None, (turn, server, self._mcp_problem)))

    def show_mcp_problem(self, problem: Problem | None, *, is_news: bool = True) -> None:
        """Say which MCP servers did not start, until the next turn. None: all of them run now.

        ``is_news`` False: some of those that did not start run now, so this is only for a user who still
        sees the card.
        """
        if is_news or self._mcp_problem is not None:
            self._mcp_problem = problem
            self._show_problems()

    def show_mcp_starting(self, text: str) -> None:
        """Have the status say ``text`` after "Ready": which MCP servers are still starting. "": none."""
        self._mcp_starting = text
        self._refresh_idle()

    def _show_problems(self, *, again: bool = False) -> None:
        problems = self.problems
        if problems == self._shown_problems and not again:
            return
        self._shown_problems = problems
        if not self._render(lambda view: view.show_problems(problems)):
            for problem in problems:
                self.notify(problem.text)

    def try_again(self, problem: Problem, typed: str = "") -> str:
        """Do what "Try again" says on the card of ``problem``. Returns what the prompt has to hold now.

        ``typed`` is what it holds. All of that stays there, but for the message that could not be sent, if it
        is still there and this sends it. Nothing happens if ``problem`` is gone, or while something runs.
        """
        self.withdraw_discard()
        if problem not in self.problems or self.busy:
            return typed
        failed = self._failed if problem.retry is Retry.MESSAGE else None
        nowhere_to_send = self._loop is None and self._connect_now is None
        if self.on_try_again is not None and (failed is None or nowhere_to_send):
            self.on_try_again(problem.retry if failed is None else Retry.SERVER)
        if failed is not None:
            self._send(failed)
            return typed
        text = self._unsent
        waits = problem.retry is Retry.SERVER and text and f"{typed}\n".startswith(f"{text}\n")
        return typed[len(text) + 1 :] if waits and self.submit(text) is not None else typed

    def stop(self) -> None:
        """Cancel the running turn, or take back the message whose turn has not started, if any."""
        self._cancel()
        self._unsent = ""  # the user took it back, so "Try again" does not send it

    def _cancel(self) -> None:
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

    def allow_less(self, rule: StageChanges, *, chosen: bool, python_off: bool) -> None:
        """The user clicked in the settings of this window. See ``SessionApproval.allow_less``."""
        self._approval.allow_less(rule, chosen=chosen, python_off=python_off)

    def _show_approval(self) -> None:
        self._render(lambda view: view.show_session_approval(self._approval.active))

    def _approval_changed(self) -> None:
        self._show_approval()
        self._refresh_idle()

    def _refresh_idle(self) -> None:
        """Show the status between two turns again, because what it says after "Ready" may no longer be so."""
        if self._loop is not None and self._status == self._shown_idle:
            self._show_idle()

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
        self.before_message = self.on_ask_again = self.after_turn = self.on_try_again = None
        self.stop()
        if self._listing is not None:
            self._listing.cancel()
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
        if self._sessions.incomplete:
            self._listing = asyncio.ensure_future(self._list_the_rest(self._sessions))

    async def _list_the_rest(self, sessions: SessionManager) -> None:
        """List the older chats that the start had no time to read, while the user goes on."""
        await sessions.read_rest_async()
        if not self._closed:
            self._refresh(sessions)

    def refresh_sessions(self) -> None:
        """Re-read the saved sessions from disk and list them again."""
        self.withdraw_discard()
        if self._listing is not None and not self._listing.done():
            return  # a thread reads them now, and then they are listed
        if self._sessions is not None:
            self._refresh(self._sessions)

    def _refresh(self, sessions: SessionManager) -> None:
        try:
            notice = sessions.refresh()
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
            self._show_idle()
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

    def export_chat(self) -> Path | None:
        """Write the chat on screen to a file for the user, and say where. None when refused or it failed."""
        self.withdraw_discard()
        if self._sessions is None or self._refused_while_busy("export this chat"):
            return None
        try:
            path = self._sessions.export_current(self._history)
        except ConfigError as exc:
            self.notify(f"The chat was not exported: {exc}.")
            return None
        large = " It is too large to import it again." if too_large_to_import(path) else ""
        self._show_notice(f"This chat is now also in {path}. {EXPORT_NOTE}{large}")
        return path

    def import_chat(self, typed: str) -> bool:
        """Save the chat of the exported file at the path ``typed`` as a new one, and open it.

        False when refused or it failed. If the chat on screen cannot be saved, the new one is just listed.
        """
        self.withdraw_discard()
        if self._sessions is None or self._refused_while_busy("import a chat"):
            return False
        try:
            session = self._sessions.import_file(typed)
        except ConfigError as exc:
            self.notify(f"No chat was imported. {exc}.")
            return False
        self._show_sessions()
        if self.open_session(session.id):
            self.notify(IMPORT_NOTE)
        return True

    def show_exports(self) -> None:
        """Open the folder of the exported chats in the file manager of the computer."""
        if self._sessions is None:
            return
        folder = self._sessions.store.exports_directory
        if not show_folder(folder):
            self.notify(f"The folder could not be opened from here: {folder}")

    def _refused_while_busy(self, action: str) -> bool:
        if not self.busy:
            return False
        self.set_status(f"Stop the running turn to {action}.")
        return True

    def _replace_history(self, messages: Sequence[Message]) -> None:
        """Show ``messages``, those of the session that is now current."""
        self._approval.end_session()  # the user approved the changes of the chat they were in
        self._history = list(messages)
        self._failed = self._turn_problem = None
        self._unsent = ""  # it was for the other chat, so only the user sends it here
        self._leave_last_message()
        self._show_current()
        self._show_problems()

    def _leave_last_message(self) -> None:
        """Another chat has no "last message": of what the status says about it, only the reason stays."""
        said, was_shown = self._no_answer, self._status == self._shown_idle
        self._no_answer = said.removeprefix(_NO_ANSWER) if said.startswith(_NO_ANSWER) else ""
        if self._no_answer != said and was_shown and self._loop is not None:
            self._show_idle()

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

    @property
    def _in_the_file(self) -> int:
        """How many messages of the open chat are in its file, which is only added to."""
        return 0 if self._sessions is None else self._sessions.saved_count

    def _keep(self, end: TurnFinished, message: _Sent, start: int) -> bool:
        """Put a turn that has ended into the chat, from ``start`` on.

        True if ``_save`` has to follow, once the end is shown.
        """
        turn = end.new_messages
        if turn and turn[0].role is Role.USER:  # without the note about the earlier turns
            turn = (replace(turn[0], content=message.text), *turn[1:])
        self._history[max(start, self._in_the_file) :] = turn
        if self._closed:
            self._save_at_exit()
            return False
        return end.reason != TurnEndReason.PROVIDER_ERROR

    def _turn_begins(self) -> None:
        self._waiting, self._unsent, self._no_answer = None, "", ""
        self._failed = self._turn_problem = self._mcp_problem = None
        self._in_turn = True
        self._show_problems()
        self.set_status(THINKING)

    def answer_is_slow(self, is_slow: bool) -> None:
        """The model has said nothing yet, for a while. False: now it did."""
        if self._in_turn:
            self.set_status(SLOW if is_slow else THINKING)

    def _turn_is_over(self, message: _Sent, problem: Problem | None) -> None:
        """How the last turn, which the user did not stop, left things."""
        self._in_turn = False
        self._turn_problem = problem
        self._failed = message if problem is not None and problem.retry is Retry.MESSAGE else None

    def _turn_ended(self, message: _Sent, end: TurnFinished | None) -> None:
        """A turn came to its end, with an answer or with an error of the server of the model."""
        if self.after_turn is not None:
            self.after_turn(None if end is None else end.error)
        problem = None if end is None else turn_problem(end, self._server, message.tries)
        if problem is not None and problem.about:  # it is about the server, and not about this message
            half = end is not None and end.error is not None and was_cut_off(end.error)
            self._no_answer = f"{'' if half else _NO_ANSWER}{problem.short}."
        else:
            self._doubt = ""
        self._turn_is_over(message, problem)

    async def _run_turn(self, loop: AgentLoop, message: _Sent, unseen: Problem | None = None) -> None:
        """The turn for ``message``. ``unseen`` is about the MCP servers, and is shown after it."""
        self._turn_begins()
        self._mcp_problem = unseen
        start = len(self._history) if message.start is None else max(message.start, self._in_the_file)
        again = message.start == start
        all_shown = self._render(lambda view: view.turn_started(message.text, again=again))
        if not all_shown:
            self.notify(_NOT_ALL_SHOWN)
        message.start = start
        message.tries.begin()
        changes, note = message.tries.changes, message.tries.note
        asked = Message.user(f"{message.text}\n\n{note}" if note else message.text)
        to_save = False
        end: TurnFinished | None = None
        try:
            async for event in loop.run_turn(tuple(self._history[:start]), asked):
                message.tries.see(event)
                if isinstance(event, TurnFinished):
                    end = event
                    to_save = self._keep(event, message, start)
                    if message.tries.changes > changes:
                        message.start = len(self._history)
                if not self._render_event(event) and all_shown:
                    all_shown = False  # one notice is enough for the turn
                    self.notify(_NOT_ALL_SHOWN)
                if isinstance(event, ToolCallFinished) and (text := halfway_text(event.result)):
                    self.notify(text)
        except asyncio.CancelledError:
            self._in_turn = False
            if self._view is not None:
                self._render(lambda view: view.turn_stopped())
                self.set_status("Stopped.")
                self._show_problems()
            if to_save:
                await self._save()
            raise
        except Exception:
            # Boundary of the UI: a bug in the loop must not take the window down.
            _LOG.exception("agent turn failed")
            text = "The turn failed unexpectedly. See the log for details."
            self._render(lambda view: view.turn_failed(text))
            self._turn_is_over(message, bug_problem(text, message.tries))
            self.set_status("Error.")
        else:
            self._turn_ended(message, end)
            self._show_idle()
        self._show_problems()
        if to_save:
            await self._save()
