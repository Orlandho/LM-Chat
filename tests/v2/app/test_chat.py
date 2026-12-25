# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``app.chat.ChatController``: sending, Stop, saving after each turn, and changing chats.

The controller, the agent loop, the session manager and the files are the real ones. Only the model and
the tools are scripted, and ``RecordingView`` is where Kit has its window. What the window draws, and that
its buttons reach the controller, is checked in Kit (``kit/tests/test_smoke.py``, ``test_history.py``).
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Generator, Sequence
from contextlib import contextmanager
from itertools import count
from pathlib import Path

import pytest

from orlandodorival.lm_chat.agent import (
    AgentEvent,
    AgentLoop,
    AgentSettings,
    ApprovalDecision,
    ApprovalGate,
    ApprovalRequest,
    SessionApproval,
    ToolCallFinished,
    ToolCallingAgentLoop,
    ToolCallStarted,
    TurnEndReason,
    TurnFinished,
)
from orlandodorival.lm_chat.app import _files, chat
from orlandodorival.lm_chat.app.chat import DISCARD_LABEL, ChatController, ChatView
from orlandodorival.lm_chat.app.history import (
    QUARANTINE_DIR,
    HistoryStore,
    SessionSummary,
    default_history_dir,
)
from orlandodorival.lm_chat.app.problems import Problem
from orlandodorival.lm_chat.app.sessions import SessionManager
from orlandodorival.lm_chat.domain import (
    ConfigError,
    Message,
    ProviderErrorKind,
    Role,
    StreamError,
    StreamEvent,
    TextDelta,
    ToolEffect,
)
from orlandodorival.lm_chat.tools.base import Tool

from ..agent.fakes import FakeProvider, FakeTool, Script, error_round, text_round, tool_round
from .held_store import HeldStore

TIMEOUT_S = 30.0  # only a broken test waits this long
EDIT = tool_round(("c1", "edit", "{}"))
SAVED = (Message.user("First"), Message.assistant("Saved."))
FAILED = (*SAVED, Message.user("Failed"))


class RecordingView(ChatView):
    """What a window would show. ``broken`` names the methods that raise, as omni.ui can."""

    def __init__(self, *broken: str) -> None:
        self.broken = broken
        self.unshown: tuple[type[AgentEvent], ...] = ()  # the kinds of event that ``show_event`` refuses
        self.statuses: list[str] = []
        self.ready = asyncio.Event()  # the status says that the user can send
        self.transcript: list[tuple[str, object]] = []
        self.again: list[bool] = []  # for each turn, whether it is that of the last message once more
        self.returned: list[tuple[str, str]] = []  # the messages that were not sent, and why
        self.listed: tuple[str, ...] = ()
        self.current = ""
        self.offer = ""
        self.approved: bool | None = None
        self.model: str | None = None
        self.busy: list[bool] = []  # each change
        self.problems: tuple[Problem, ...] = ()  # the cards that are there now

    def _check(self, name: str) -> None:
        if name in self.broken:
            raise TypeError(f"{name} refused")

    def notices(self) -> list[object]:
        return [what for kind, what in self.transcript if kind == "notice"]

    def events(self) -> list[object]:
        return [what for kind, what in self.transcript if kind == "event"]

    def set_status(self, text: str) -> None:
        self._check("set_status")
        self.statuses.append(text)
        if text.startswith("Ready."):
            self.ready.set()
        else:
            self.ready.clear()

    def turn_started(self, user_text: str, *, again: bool = False) -> None:
        self._check("turn_started")
        self.transcript.append(("user", user_text))
        self.again.append(again)

    def message_not_sent(self, user_text: str, reason: str) -> None:
        self._check("message_not_sent")
        self.returned.append((user_text, reason))

    def show_event(self, event: AgentEvent) -> None:
        if isinstance(event, self.unshown):
            raise TypeError("refused")
        self.transcript.append(("event", event))

    def turn_stopped(self) -> None:
        self._check("turn_stopped")
        self.transcript.append(("stopped", ""))

    def turn_failed(self, message: str) -> None:
        self._check("turn_failed")
        self.transcript.append(("failed", message))

    def show_notice(self, text: str) -> None:
        self._check("show_notice")
        self.transcript.append(("notice", text))

    def show_messages(self, messages: Sequence[Message]) -> None:
        self._check("show_messages")
        self.transcript = [("message", message) for message in messages]

    def show_sessions(self, sessions: Sequence[SessionSummary], current_id: str) -> None:
        self._check("show_sessions")
        self.listed = tuple(s.id for s in sessions)
        self.current = current_id

    def show_discard_offer(self, text: str) -> None:
        self._check("show_discard_offer")
        self.offer = text

    def show_session_approval(self, active: bool) -> None:
        self._check("show_session_approval")
        self.approved = active

    def show_model(self, description: str) -> None:
        self._check("show_model")
        self.model = description

    def show_busy(self, busy: bool) -> None:
        self._check("show_busy")
        if self.busy[-1:] != [busy]:
            self.busy.append(busy)

    def show_problems(self, problems: Sequence[Problem]) -> None:
        self._check("show_problems")
        self.problems = tuple(problems)


class Gate(ApprovalGate):
    """Approves what it is asked. ``remember`` also opts in for the session, as the box of the prompt does."""

    def __init__(self, session: SessionApproval) -> None:
        self._session = session
        self.remember = False
        self.asked = 0

    async def request(self, request: ApprovalRequest) -> ApprovalDecision:
        if not self._session.covers(request):
            self.asked += 1
            if self.remember:
                self._session.remember(self._session.stage_key())
        return ApprovalDecision.APPROVED


class Hang:
    """A round that waits until the turn is cancelled. ``reached`` tells that it waits."""

    def __init__(self) -> None:
        self.reached = asyncio.Event()

    async def __call__(self) -> AsyncIterator[StreamEvent]:
        self.reached.set()
        await asyncio.Event().wait()
        yield TextDelta("never")


class _WaitingManager(SessionManager):
    """Opens the gate of its store as soon as the app waits for a save: it has to wait, and the wait ends."""

    def finish_save(self, limit_s: float | None = None) -> str | None:
        if isinstance(self.store, HeldStore):
            self.store.gate.set()
        return super().finish_save(limit_s)


class App:
    """The chat as ``kit/extension.py`` builds it, over the files of ``folder``."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._clock = count(1_800_000_000.0).__next__  # one second later on every call
        self.start()

    def start(self, view: RecordingView | None = None, sessions: SessionManager | None = None) -> None:
        self.sessions = sessions or self.manager()
        approval = SessionApproval()
        self.gate = Gate(approval)
        self.controller = ChatController(self.sessions, approval)
        self.view = view or RecordingView()
        self.controller.bind_view(self.view)
        self.controller.restore_latest()

    def restart(self) -> None:
        """Close and start again, with no turn running."""
        self.controller.close()
        self.start()

    def manager(self) -> SessionManager:
        """The saved chats, as this app and any other one on the same folder has them."""
        return SessionManager(HistoryStore(self.folder), clock=self._clock)

    def start_held(self, *, waits: bool = True) -> HeldStore:
        """Start with a store whose saves after a turn wait for the test to open its gate.

        With ``waits``, the gate also opens when the app begins to wait for a save.
        """
        store = HeldStore(self.folder)
        kind = _WaitingManager if waits else SessionManager
        self.start(sessions=kind(store, clock=self._clock))
        store.gate.clear()
        return store

    async def hold_a_save(
        self, *scripts: Script, problem: Exception | None = None
    ) -> tuple[HeldStore, asyncio.Task[None]]:
        """Start with such a store, and one turn (``HELD``) in a new chat. Returns during its save.

        ``scripts`` are for the turns after it. With a ``problem``, saves after a turn fail with it.
        """
        store = self.start_held()
        assert self.controller.new_chat()
        store.gate.clear()
        store.problem = problem
        self.connect(text_round("Held."), *scripts)
        turn = self.send("Slow disk")
        await store.wait_for_a_save()
        assert not turn.done()
        return store, turn

    def another_chat(self, messages: Sequence[Message]) -> str:
        """Save a chat as another app does. Returns its id."""
        other = self.manager()
        other.record(messages)
        return other.current.id

    def act(self, action: str, other: str) -> bool:
        """What the user does: "new", "open", "delete it", "delete another" or "refresh"."""
        if action == "new":
            return self.controller.new_chat()
        if action == "open":
            return self.controller.open_session(other)
        if action.startswith("delete"):
            return self.controller.delete_session(
                self.sessions.current.id if action == "delete it" else other
            )
        self.controller.refresh_sessions()
        return True

    def connect(self, *scripts: Script, tools: Sequence[Tool] = ()) -> FakeProvider:
        provider = FakeProvider(*scripts)
        settings = AgentSettings("test-model", "You are a test assistant.")
        loop = ToolCallingAgentLoop(provider, tools, self.gate, None, settings)
        self.controller.attach(loop, "test-model")
        return provider

    def send(self, text: str) -> asyncio.Task[None]:
        turn = self.controller.submit(text)
        assert turn is not None
        return turn

    async def chat(self, text: str) -> None:
        await asyncio.wait_for(self.send(text), TIMEOUT_S)

    async def change_and_hang(self) -> asyncio.Task[None]:
        """Start a turn that makes a change and then waits for the model."""
        hang = Hang()
        self.connect(EDIT, hang, tools=[_edit_tool()])
        turn = self.send("Make a cube")
        await asyncio.wait_for(hang.reached.wait(), TIMEOUT_S)
        return turn

    async def fail_a_turn(self) -> Path:
        """One saved turn, then one that a provider error ends (``FAILED``). Returns the file."""
        self.connect(text_round("Saved."), error_round("Down."))
        await self.chat("First")
        await self.chat("Failed")
        assert self.controller.history == FAILED
        path = self.folder / f"{self.sessions.current.id}.jsonl"
        assert "Failed" not in path.read_text(encoding="utf-8")
        return path

    async def two_chats(self) -> tuple[str, str]:
        """A saved chat, and the open one with an unsaved turn (``FAILED``). Returns their ids."""
        self.connect(text_round("Other."))
        await self.chat("Other chat")
        other = self.sessions.current.id
        assert self.controller.new_chat()
        return other, (await self.fail_a_turn()).stem

    def files(self) -> list[Path]:
        return _json_files(self.folder)

    def saved(self, session_id: str) -> tuple[Message, ...]:
        return HistoryStore(self.folder).load(session_id).messages


@pytest.fixture
def app(tmp_path: Path) -> App:
    return App(tmp_path / "sessions")


def _json_files(folder: Path) -> list[Path]:
    return sorted(folder.glob("*.json*"))


def _edit_tool() -> FakeTool:
    return FakeTool("edit", ToolEffect.WRITE, output="applied")


async def _cancelled(turn: asyncio.Task[None]) -> None:
    """Wait for a stopped turn to end."""
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(turn, TIMEOUT_S)


@contextmanager
def _disk_full(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    """While active, nothing that is written reaches the disk."""

    def fail(_fd: int) -> None:
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patched:
        patched.setattr(_files.os, "fsync", fail)
        yield


def _change_elsewhere(app: App, path: Path) -> tuple[Message, ...]:
    """Another app adds a turn to the chat in ``path``. Returns its messages."""
    other = app.manager()
    theirs = (*other.open(path.stem).messages, Message.user("Elsewhere"), Message.assistant("Good."))
    other.record(theirs)
    return theirs


def _assert_change_kept(history: Sequence[Message]) -> None:
    """The turn of ``App.change_and_hang`` is the last one: the prompt, the call and its result."""
    assert [m.role for m in history[-3:]] == [Role.USER, Role.ASSISTANT, Role.TOOL]
    result = history[-1].tool_result
    assert result is not None
    assert result.content == "applied"


# Send


async def test_a_turn_reaches_the_view_the_history_and_the_next_request(app: App) -> None:
    provider = app.connect(text_round("Hello back."), text_round("Yes."))
    app.view.statuses.clear()
    turn = app.send("  Hello  ")
    assert app.controller.busy
    await asyncio.wait_for(turn, TIMEOUT_S)

    assert not app.controller.busy
    assert app.controller.task is turn
    first = (Message.user("Hello"), Message.assistant("Hello back."))
    assert app.controller.history == first
    assert app.view.transcript[0] == ("user", "Hello")
    events = app.view.events()
    assert "".join(e.text for e in events if isinstance(e, TextDelta)) == "Hello back."
    assert events[-1] == TurnFinished(TurnEndReason.COMPLETED, first)
    assert app.view.statuses == ["Thinking...", "Ready. test-model"]

    await app.chat("Are you there?")
    assert provider.requests[1].messages[1:] == (*first, Message.user("Are you there?"))
    assert len(app.controller.history) == 4


async def test_the_view_offers_stop_only_while_something_runs(app: App) -> None:
    """From the click on Send to the end of the turn, whatever ends it. The save after it does not count."""
    store, turn = await app.hold_a_save(text_round("Next."))
    view = app.view
    assert view.busy == [False, True, False]
    assert not turn.done()  # it is being saved
    store.gate.set()
    await asyncio.wait_for(turn, TIMEOUT_S)
    assert view.busy == [False, True, False]

    turn = await app.change_and_hang()
    assert view.busy[3:] == [True]
    app.controller.stop()
    assert app.controller.busy
    await _cancelled(turn)
    assert view.busy[3:] == [True, False]
    app.connect(error_round("Down."))
    await app.chat("Again")
    assert view.busy[5:] == [True, False]

    async def never() -> None:
        await asyncio.Event().wait()

    app.controller.not_connected("Off", never)
    turn = app.send("Are you there?")  # it waits for the connection
    assert view.busy[7:] == [True]
    app.controller.stop()
    await _cancelled(turn)
    assert view.busy[7:] == [True, False]


def test_the_view_names_the_model_in_use(app: App) -> None:
    assert app.view.model == ""
    app.connect()
    assert app.view.model == "test-model"
    late = RecordingView()
    app.controller.bind_view(late)
    assert late.model == "test-model"
    app.controller.detach("Not connected.")
    assert late.model == ""


async def test_what_cannot_be_sent_starts_no_turn(app: App) -> None:
    controller = app.controller
    assert not controller.connected
    assert controller.submit("Hello") is None
    assert controller.submit("Hello") is None
    assert controller.status == app.view.statuses[-1] == "Not connected. Cannot send yet."  # said once

    hang = Hang()
    app.connect(hang)
    assert controller.connected
    assert controller.submit(" \n ") is None
    turn = app.send("Hello")
    assert controller.submit("Me too") is None  # one turn at a time
    assert controller.task is turn
    controller.stop()
    await _cancelled(turn)
    assert controller.history == ()


async def test_a_chat_goes_on_with_another_connection(app: App) -> None:
    app.connect(text_round("One."))
    await app.chat("Count")
    app.controller.detach("Not connected: the server is gone.")
    assert app.controller.submit("Go on") is None
    assert app.controller.status == "Not connected: the server is gone. Cannot send yet."
    provider = app.connect(text_round("Two."))
    await app.chat("Go on")
    assert Message.assistant("One.") in provider.requests[0].messages


async def test_the_mcp_servers_that_are_starting_are_those_of_the_connection_in_use(app: App) -> None:
    app.connect()
    app.controller.show_mcp_starting("One is still starting.")
    assert app.controller.status == "Ready. test-model. One is still starting."
    app.controller.detach("Connecting...")
    app.connect()
    assert app.controller.status == "Ready. test-model"


async def test_a_message_waits_for_a_connection_that_is_tried_again(app: App) -> None:
    """``app.connection`` says how to try. ``test_connection.py`` has the rest."""

    async def works() -> None:
        app.connect(text_round("Hello."))

    async def fails() -> None:
        app.controller.not_connected("Off", fails, show=False)

    async def breaks() -> None:
        raise RuntimeError("a bug")

    app.controller.not_connected("Off", fails)
    await app.chat("Hi")
    assert app.view.returned == [("Hi", "Off")]
    assert app.view.statuses[-3:] == ["Off", "Connecting...", "Off. The message was not sent."]
    app.controller.not_connected("Off", breaks)
    with pytest.raises(RuntimeError, match="a bug"):
        await app.chat("Hi")
    assert app.view.returned == [("Hi", "Off")] * 2  # not lost
    app.controller.not_connected("Off", works)
    turn = app.send("Hi")
    assert not app.controller.new_chat()  # the chat does not change while a message waits
    await asyncio.wait_for(turn, TIMEOUT_S)
    assert app.controller.history == (Message.user("Hi"), Message.assistant("Hello."))
    assert app.files()  # saved, like any turn


async def test_a_view_that_cannot_take_the_message_back_does_not_break_the_chat(app: App) -> None:
    async def fails() -> None:
        app.controller.not_connected("Off", fails)

    app.view.broken = ("message_not_sent",)
    app.controller.not_connected("Off", fails)
    await app.chat("Hi")
    assert app.controller.status == "Off. The message was not sent."
    assert not app.controller.busy


async def test_nothing_is_sent_after_closing(app: App) -> None:
    provider = app.connect(text_round("Hello."))
    app.controller.close()
    assert app.controller.submit("Hi") is None
    assert provider.requests == []


class _BrokenLoop(AgentLoop):
    """A bug in the loop, before its first event."""

    async def run_turn(self, history: Sequence[Message], user_message: Message) -> AsyncIterator[AgentEvent]:
        raise RuntimeError("a bug")
        yield  # makes this an async generator


async def test_a_bug_in_the_loop_ends_only_that_turn(app: App, caplog: pytest.LogCaptureFixture) -> None:
    app.controller.attach(_BrokenLoop(), "broken")
    await app.chat("Hello")
    message = "The turn failed unexpectedly. See the log for details."
    assert app.view.transcript == [("user", "Hello"), ("failed", message)]
    assert app.controller.status == "Error."
    assert app.controller.history == ()
    assert "a bug" in caplog.text

    app.connect(text_round("Fine."))
    await app.chat("Again")
    assert app.controller.status == "Ready. test-model"
    assert app.controller.history == (Message.user("Again"), Message.assistant("Fine."))


# Stop


async def test_stop_before_any_change_leaves_no_trace(app: App) -> None:
    app.connect(text_round("Saved."))
    await app.chat("First")
    hang = Hang()
    app.connect(hang)
    turn = app.send("This will be stopped")
    await asyncio.wait_for(hang.reached.wait(), TIMEOUT_S)
    app.controller.stop()
    await _cancelled(turn)

    assert app.view.transcript[-1] == ("stopped", "")
    assert app.controller.status == "Stopped."
    assert app.controller.history == SAVED
    assert app.saved(app.sessions.current.id) == SAVED
    app.controller.stop()  # nothing runs: nothing happens
    assert app.controller.status == "Stopped."
    assert app.controller.new_chat()
    assert app.controller.status == "Ready. test-model"


@pytest.mark.parametrize("how", ["stop", "cancel", "connect"])
async def test_a_message_whose_turn_never_ran_is_given_back(app: App, how: str) -> None:
    """The turn ends right after Send: its task never runs, so nothing shows the message."""
    provider = app.connect(text_round("Hello."))
    turn = app.send("Hi")
    if how == "stop":
        app.controller.stop()
    elif how == "cancel":
        turn.cancel()
    else:
        app.controller.detach("Connecting...")
    await _cancelled(turn)
    assert app.view.returned == [("Hi", "Stopped.")]
    status = "Connecting..." if how == "connect" else "Stopped. The message was not sent."
    assert app.controller.status == status
    assert (provider.requests, app.view.transcript, app.controller.history) == ([], [], ())


async def test_a_message_sent_the_moment_a_turn_ends_is_sent_once(app: App) -> None:
    """The first task has ended, and the event loop has not told anybody yet."""
    provider = app.connect(text_round("One."), text_round("Two."))
    first = app.send("One?")
    while not first.done():  # noqa: ASYNC110 - an event would come too late
        await asyncio.sleep(0)
    await asyncio.wait_for(app.send("Two?"), TIMEOUT_S)
    assert app.view.returned == []
    assert len(provider.requests) == 2


async def test_a_turn_stopped_after_a_change_is_kept_and_saved(app: App) -> None:
    """Its change stays on the stage, so the model has to know about it, also after a restart."""
    turn = await app.change_and_hang()
    assert app.files() == []
    app.controller.stop()
    await _cancelled(turn)
    assert app.view.transcript[-1] == ("stopped", "")
    _assert_change_kept(app.controller.history)

    app.restart()
    _assert_change_kept(app.controller.history)
    provider = app.connect(text_round("A cube."))
    await app.chat("What did you change?")
    assert "applied" in repr(provider.requests[0].messages)


async def test_connecting_again_keeps_the_turn_that_it_stops(app: App) -> None:
    turn = await app.change_and_hang()
    app.controller.detach("Connecting...")
    await _cancelled(turn)
    app.connect()
    _assert_change_kept(app.controller.history)
    _assert_change_kept(app.saved(app.sessions.current.id))
    assert app.controller.status == "Ready. test-model"


# A turn that goes wrong


async def test_a_turn_that_a_provider_error_ends_is_saved_with_the_next_good_one(app: App) -> None:
    app.connect(error_round("Down."), text_round("Back."))
    await app.chat("First try")
    end = app.view.events()[-1]
    assert isinstance(end, TurnFinished)
    assert end.reason is TurnEndReason.PROVIDER_ERROR
    assert app.controller.history == (Message.user("First try"),)
    assert app.controller.status == "Ready. test-model"  # the user can try again
    assert app.files() == []

    await app.chat("Second try")
    expected = (Message.user("First try"), Message.user("Second try"), Message.assistant("Back."))
    assert app.controller.history == app.saved(app.sessions.current.id) == expected


async def test_a_declined_turn_stays_out_of_the_requests_after_a_restart(app: App) -> None:
    refusal = StreamError(ProviderErrorKind.REFUSAL, "the model declined this request")
    app.connect([refusal], text_round("Hello."))
    await app.chat("Declined words")
    await app.chat("Hi")
    app.restart()
    assert [m.unsent for m in app.controller.history] == [True, False, False]
    provider = app.connect(text_round("Yes."))
    await app.chat("Still there?")
    assert "Declined words" not in repr(provider.requests[0].messages)


# Saving after a turn


async def test_each_turn_is_saved_and_the_newest_chat_is_restored(app: App) -> None:
    app.connect(text_round("Hello back."))
    await app.chat("Hello")
    messages = (Message.user("Hello"), Message.assistant("Hello back."))
    (path,) = app.files()
    assert app.saved(path.stem) == messages
    assert app.view.listed == (path.stem,)
    assert app.view.current == path.stem

    app.restart()
    assert app.controller.history == messages
    assert app.view.transcript == [("message", message) for message in messages]
    assert app.view.listed == (path.stem,)

    app.connect(text_round("Still here."))
    await app.chat("Are you there?")
    assert app.files() == [path]  # the chat goes on in its file
    assert len(app.saved(path.stem)) == 4


async def test_a_failed_save_is_a_notice_and_the_next_one_saves_all(
    app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    app.connect(text_round("Here it is."), text_round("Again."))
    with _disk_full(monkeypatch):
        await app.chat("Hello")
    name = f"{app.sessions.current.id}.jsonl"
    notice = f"Chat history not saved: cannot write {name}: No space left on device"
    assert app.view.notices() == [notice]  # the file, not its folder
    assert app.controller.history[-1] == Message.assistant("Here it is.")
    assert app.controller.status == "Ready. test-model"  # the turn itself ended well
    assert app.files() == []

    await app.chat("And now?")
    assert app.saved(app.sessions.current.id) == app.controller.history
    assert len(app.controller.history) == 4


async def test_a_turn_whose_end_cannot_be_shown_is_saved(app: App) -> None:
    app.view.unshown = (TurnFinished,)
    app.connect(text_round("Kept."))
    await app.chat("Save me")
    assert app.saved(app.sessions.current.id)[-1] == Message.assistant("Kept.")
    assert app.view.notices() == ["Part of this turn could not be shown. See the log for details."]
    assert app.controller.status == "Ready. test-model"


class _BreaksAfterTheEnd(AgentLoop):
    """A bug in the loop, after its last event."""

    async def run_turn(self, history: Sequence[Message], user_message: Message) -> AsyncIterator[AgentEvent]:
        yield TurnFinished(TurnEndReason.COMPLETED, (user_message, Message.assistant("Kept.")))
        raise RuntimeError("a bug")


@pytest.mark.parametrize("end", ["it works", "the user stops it", "a bug"])
async def test_a_turn_is_saved_although_the_window_fails_when_it_ends(app: App, end: str) -> None:
    if end == "the user stops it":
        turn = await app.change_and_hang()
    else:
        app.connect(text_round("Kept."))
        if end == "a bug":
            app.controller.attach(_BreaksAfterTheEnd(), "broken")
        turn = app.send("Save me")
    app.view.broken = ("set_status", "turn_stopped", "turn_failed")
    if end == "the user stops it":
        app.controller.stop()
        await _cancelled(turn)
    else:
        await asyncio.wait_for(turn, TIMEOUT_S)
    assert len(app.controller.history) > 1
    assert app.saved(app.sessions.current.id) == app.controller.history
    assert not app.controller.busy


async def test_a_change_that_cannot_be_shown_does_not_end_the_turn(app: App) -> None:
    app.view.unshown = (ToolCallStarted, ToolCallFinished)
    app.connect(EDIT, text_round("A cube."), tools=[_edit_tool()])
    await app.chat("Make a cube")
    _assert_change_kept(app.controller.history[:-1])
    assert app.controller.history[-1] == Message.assistant("A cube.")
    notices = app.view.notices()
    assert notices == ["Part of this turn could not be shown. See the log for details."]  # once a turn


async def test_a_turn_whose_start_cannot_be_shown_runs(app: App) -> None:
    app.view.broken = ("turn_started",)
    app.view.unshown = (TextDelta,)
    app.connect(text_round("Hi."))
    await app.chat("Hello")
    assert app.controller.history[-1] == Message.assistant("Hi.")
    assert app.view.notices() == ["Part of this turn could not be shown. See the log for details."]  # once


async def test_with_chat_history_off_nothing_is_saved() -> None:
    controller, view = ChatController(), RecordingView()
    controller.bind_view(view)
    controller.restore_latest()
    controller.refresh_sessions()
    provider = FakeProvider(text_round("Hi."))
    gate = Gate(SessionApproval())
    controller.attach(ToolCallingAgentLoop(provider, (), gate, None, AgentSettings("m", "s")), "")
    turn = controller.submit("Hello")
    assert turn is not None
    await asyncio.wait_for(turn, TIMEOUT_S)

    assert controller.sessions is None
    assert controller.status == "Ready."
    assert len(controller.history) == 2
    assert not controller.open_session("x")
    assert not controller.delete_session("x")
    assert controller.new_chat()
    assert controller.history == ()
    assert view.transcript == []
    controller.close()
    assert _json_files(default_history_dir()) == []


# While a thread saves: the test holds the save back

HELD = (Message.user("Slow disk"), Message.assistant("Held."))
DISK_FULL = ConfigError("disk full")
NOT_SAVED = "Chat history not saved: disk full"
SPLIT = '"First" had changed in another window, so yours goes on as a separate chat.'


async def test_the_user_goes_on_while_a_turn_is_saved(app: App) -> None:
    store, first = await app.hold_a_save(text_round("Already."), text_round("Yes."))
    controller, view = app.controller, app.view
    assert not controller.busy
    assert controller.status == "Ready. test-model"
    assert isinstance(view.events()[-1], TurnFinished)
    assert view.listed == ()  # it is listed once it is saved
    controller.stop()  # no turn runs, so there is nothing to stop

    second = app.send("Next")
    assert controller.busy
    view.ready.clear()
    await asyncio.wait_for(view.ready.wait(), TIMEOUT_S)
    assert (first.done(), second.done(), app.files()) == (False, False, [])
    store.gate.set()
    await asyncio.wait_for(asyncio.gather(first, second), TIMEOUT_S)

    (path,) = app.files()
    assert app.saved(path.stem) == controller.history
    assert len(controller.history) == 4
    assert view.listed == (path.stem,)
    assert view.notices() == []
    assert ("stopped", "") not in view.transcript
    assert controller.status == "Ready. test-model"
    await app.chat("Still there?")
    assert len(app.saved(path.stem)) == 6


async def test_a_stopped_turn_is_saved_while_the_user_goes_on(app: App) -> None:
    store = app.start_held()
    turn = await app.change_and_hang()
    app.controller.stop()
    await store.wait_for_a_save()
    assert app.controller.status == "Stopped."
    assert app.view.transcript[-1] == ("stopped", "")
    app.connect(text_round("A cube."))
    after = app.send("What did you change?")
    store.gate.set()
    await _cancelled(turn)
    await asyncio.wait_for(after, TIMEOUT_S)
    assert app.controller.history[-1] == Message.assistant("A cube.")
    assert app.saved(app.sessions.current.id) == app.controller.history


@pytest.mark.parametrize("action", ["new", "open", "delete it", "delete another", "refresh"])
async def test_what_the_user_does_while_a_turn_is_saved(app: App, action: str) -> None:
    """It waits for the save, and then does the same as after it."""
    other = app.another_chat(SAVED)
    _, turn = await app.hold_a_save()
    held = app.sessions.current.id
    assert app.act(action, other)
    left = {path.stem for path in app.files()}  # already now: the turn has not heard of its save
    assert not turn.done()
    await asyncio.wait_for(turn, TIMEOUT_S)

    assert left == {held, other} - {"delete it": {held}, "delete another": {other}}.get(action, set())
    if held in left:
        assert app.saved(held) == HELD
        assert (app.folder / f"{held}.jsonl").read_bytes().count(b"\n") == 2  # the header, and one save
    assert app.controller.history == {"new": (), "open": SAVED, "delete it": ()}.get(action, HELD)
    assert set(app.view.listed) == left
    assert app.view.current == app.sessions.current.id
    assert (app.view.notices(), app.view.offer) == ([], "")


@pytest.mark.parametrize("action", ["new", "open"])
async def test_a_chat_whose_save_fails_while_the_user_leaves_it_stays_open(app: App, action: str) -> None:
    """As if the save had failed before the click. The disk is still full for a second try."""
    other = app.another_chat(SAVED)
    store, turn = await app.hold_a_save(problem=DISK_FULL)
    current = app.sessions.current.id
    store.refuse_all = True
    assert not app.act(action, other)
    assert app.view.offer.startswith(
        'This chat stays open because it could not be saved: disk full\nNot saved: 1 turn ("Slow disk"). '
    )
    await asyncio.wait_for(turn, TIMEOUT_S)
    assert app.view.offer  # the end of that save takes nothing back
    assert app.view.notices() == [NOT_SAVED]
    assert app.controller.history == HELD
    assert app.view.current == app.sessions.current.id == current

    assert app.controller.discard_and_continue()
    assert app.controller.history == (() if action == "new" else SAVED)
    assert app.view.offer == ""
    assert app.files() == [app.folder / f"{other}.jsonl"]


@pytest.mark.parametrize("action", ["new", "open"])
async def test_leaving_makes_up_for_a_save_that_fails_meanwhile(app: App, action: str) -> None:
    other = app.another_chat(SAVED)
    _, turn = await app.hold_a_save(problem=DISK_FULL)
    current = app.sessions.current.id
    assert app.act(action, other)  # this save works
    await asyncio.wait_for(turn, TIMEOUT_S)
    assert app.saved(current) == HELD
    assert (app.view.notices(), app.view.offer) == ([], "")  # the other chat hears nothing of it


async def test_a_chat_that_was_saved_by_trying_to_leave_does_not_say_that_it_is_not(app: App) -> None:
    other = app.another_chat(SAVED)
    _, turn = await app.hold_a_save(problem=DISK_FULL)
    (app.folder / f"{other}.jsonl").unlink()
    assert not app.controller.open_session(other)
    await asyncio.wait_for(turn, TIMEOUT_S)
    assert app.view.notices() == ["That chat no longer exists."]
    assert app.saved(app.sessions.current.id) == app.controller.history == HELD


@pytest.mark.parametrize("action", ["delete another", "refresh"])
async def test_a_save_that_fails_while_the_chat_stays_open_is_a_notice(app: App, action: str) -> None:
    other = app.another_chat(SAVED)
    _, turn = await app.hold_a_save(problem=DISK_FULL)
    assert app.act(action, other)
    await asyncio.wait_for(turn, TIMEOUT_S)
    assert app.view.notices() == [NOT_SAVED]
    assert app.controller.new_chat()  # and leaving saves it
    assert HELD in {app.saved(path.stem) for path in app.files()}


async def test_a_save_that_fails_during_the_next_turn_is_made_up_for_by_its_save(app: App) -> None:
    hang = Hang()
    store, first = await app.hold_a_save(problem=DISK_FULL)
    app.connect(hang)
    second = app.send("Next")
    await asyncio.wait_for(hang.reached.wait(), TIMEOUT_S)
    store.gate.set()
    await asyncio.wait_for(first, TIMEOUT_S)
    assert app.view.notices() == [NOT_SAVED]
    assert app.controller.busy  # the end of the first save is not the end of the second turn
    assert app.controller.status == "Thinking..."
    app.controller.stop()
    await _cancelled(second)

    store.problem = None
    app.connect(text_round("Saved with it."))
    await app.chat("Once more")
    assert app.saved(app.sessions.current.id) == app.controller.history
    assert app.controller.history[:2] == HELD


# Two apps with the same chat


async def test_a_turn_after_another_app_changed_the_chat_goes_on_apart_and_says_so_once(app: App) -> None:
    app.connect(text_round("Saved."), text_round("Mine."), text_round("Mine too."), text_round("New."))
    await app.chat("First")
    (path,) = app.files()
    theirs = _change_elsewhere(app, path)
    await app.chat("Go on")
    assert app.view.notices() == [SPLIT]
    assert app.view.transcript[-1] == ("notice", SPLIT)  # after the end of the turn
    mine = app.sessions.current.id
    assert mine != path.stem
    assert app.view.current == mine
    assert set(app.view.listed) == {mine, path.stem}

    await app.chat("Go on again")
    assert app.view.notices() == [SPLIT]
    assert app.saved(mine) == app.controller.history
    assert app.saved(path.stem) == theirs
    assert app.controller.new_chat()
    await app.chat("Something else")
    assert app.view.notices() == []

    assert app.controller.open_session(mine)
    app.connect(text_round("Once more."))
    _change_elsewhere(app, app.folder / f"{mine}.jsonl")
    await app.chat("Another time")
    assert app.view.notices() == [SPLIT]  # each time that it happens


@pytest.mark.parametrize("action", ["new", "open", "delete it"])
async def test_a_chat_that_goes_on_apart_while_the_user_leaves_it(app: App, action: str) -> None:
    """The notice is in the chat where the user is then. Who deletes the chat needs none."""
    path = app.folder / f"{app.another_chat(SAVED)}.jsonl"
    other = app.another_chat((Message.user("Other"),))
    store = app.start_held()
    store.gate.set()
    assert app.controller.open_session(path.stem)
    theirs = _change_elsewhere(app, path)
    store.gate.clear()
    app.connect(text_round("Mine."), text_round("Next."))
    turn = app.send("Go on")
    await store.wait_for_a_save()
    assert app.act(action, other)
    await asyncio.wait_for(turn, TIMEOUT_S)
    kept = action != "delete it"
    assert app.view.notices() == ([SPLIT] if kept else [])
    assert app.saved(path.stem) == theirs
    copies = {p.stem for p in app.files()} - {path.stem, other}
    assert [app.saved(copy)[-1] for copy in copies] == ([Message.assistant("Mine.")] if kept else [])
    await app.chat("Next")
    assert app.view.notices() == ([SPLIT] if kept else [])


# With no view


async def test_a_chat_works_with_no_view(app: App) -> None:
    """A host may have no window at all, and Kit closes its window before the last turn ends."""
    app.controller.bind_view(None)
    seen = list(app.view.statuses)
    app.connect(text_round("Saved."), error_round("Down."))
    await app.chat("First")
    await app.chat("Failed")
    app.controller.notify("Nobody reads this.")
    turn = await app.change_and_hang()
    app.controller.stop()
    await _cancelled(turn)
    _assert_change_kept(app.controller.history)
    assert app.saved(app.sessions.current.id) == app.controller.history
    assert app.controller.new_chat()
    assert app.view.statuses == seen


async def test_a_view_that_is_bound_later_gets_the_state(app: App) -> None:
    app.gate.remember = True
    app.connect(EDIT, text_round("Done."), tools=[_edit_tool()])
    await app.chat("Change it")
    late = RecordingView()
    app.controller.bind_view(late)
    assert late.statuses == ["Ready. test-model"]
    assert late.approved is True


# The approval for the session


async def _opt_in(app: App) -> None:
    app.gate.remember = True
    app.connect(EDIT, text_round("Done."), *[EDIT, text_round("Done.")] * 2, tools=[_edit_tool()])
    await app.chat("Change it")
    assert app.gate.asked == 1
    assert app.view.approved is True


async def test_the_session_approval_is_shown_until_the_user_withdraws_it(app: App) -> None:
    assert app.view.approved is False
    await _opt_in(app)
    await app.chat("Change it more")
    assert app.gate.asked == 1

    app.controller.ask_again()
    assert app.view.approved is False
    await app.chat("Change it again")
    assert app.gate.asked == 2


async def test_another_chat_ends_the_session_approval(app: App) -> None:
    """The user gave it in the chat that was open. Whatever leaves that chat open keeps it."""
    other, current = await app.two_chats()
    controller = app.controller

    await _opt_in(app)
    assert controller.open_session(current)  # it is the open one
    controller.refresh_sessions()
    assert app.view.approved is True
    assert controller.open_session(other)
    assert app.view.approved is False

    app.gate.asked = 0
    await _opt_in(app)
    assert controller.delete_session(current)
    assert app.view.approved is True
    assert controller.delete_session(other)  # the open one
    assert app.view.approved is False

    app.gate.asked = 0
    await _opt_in(app)
    assert controller.new_chat()
    assert app.view.approved is False


# Open, New chat, Delete and Refresh


async def test_open_new_and_delete(app: App) -> None:
    controller, view = app.controller, app.view
    app.connect(text_round("A1"), text_round("B1"), text_round("A2"))
    await app.chat("First topic")
    older = app.sessions.current.id
    assert controller.new_chat()
    assert (controller.history, view.transcript) == ((), [])
    assert len(app.files()) == 1  # an empty chat has no file
    await app.chat("Second topic")
    newer = app.sessions.current.id
    assert view.listed == (newer, older)

    assert controller.open_session(older)
    assert controller.history == (Message.user("First topic"), Message.assistant("A1"))
    assert view.transcript == [("message", message) for message in controller.history]
    assert view.current == older
    await app.chat("More")  # it goes on in the chat that was opened
    assert len(app.saved(older)) == 4
    assert len(app.saved(newer)) == 2

    assert controller.delete_session(newer)
    assert view.listed == (older,)
    assert controller.history[0] == Message.user("First topic")  # the open chat stays
    assert controller.delete_session(older)
    assert (controller.history, view.transcript, view.listed) == ((), [], ())
    assert app.files() == []


async def test_chats_cannot_change_while_a_turn_runs(app: App) -> None:
    controller = app.controller
    app.connect(text_round("Saved."))
    await app.chat("First")
    (path,) = app.files()
    app.connect(Hang())
    turn = app.send("This hangs")
    for change, wants in (
        (controller.new_chat, "start a new chat"),
        (lambda: controller.open_session("another"), "open another chat"),
        (lambda: controller.delete_session(path.stem), "delete a chat"),
    ):
        assert not change()
        assert controller.status == f"Stop the running turn to {wants}."
    controller.stop()
    await _cancelled(turn)
    assert controller.history == app.saved(path.stem) == SAVED


async def test_a_chat_that_cannot_be_opened_or_deleted_is_a_notice(
    app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    other, current = await app.two_chats()
    controller = app.controller

    def denied(_path: Path, missing_ok: bool = False) -> None:
        raise OSError(13, "Permission denied")

    with monkeypatch.context() as patched:
        patched.setattr(Path, "unlink", denied)
        assert not controller.delete_session(other)
    assert app.view.notices()[-1] == (
        f"The chat could not be deleted: cannot delete {other}.jsonl: Permission denied"
    )
    assert app.view.listed == (current, other)

    (app.folder / f"{other}.jsonl").write_text("[]", encoding="utf-8")
    assert not controller.open_session(other)
    assert "could not be read and was moved to" in str(app.view.notices()[-1])
    assert app.view.listed == (current,)
    assert app.view.current == current
    assert controller.history == FAILED
    with _disk_full(monkeypatch):
        assert controller.new_chat()  # trying to leave had saved the turn


async def test_the_open_chat_and_refresh_keep_an_unsaved_turn(app: App) -> None:
    path = await app.fail_a_turn()
    before = list(app.view.transcript)
    assert app.controller.open_session(path.stem)
    app.controller.refresh_sessions()
    app.controller.restore_latest()  # only for the start: it does nothing over a chat
    assert app.controller.history == FAILED
    assert app.view.transcript == before
    assert app.saved(path.stem) == SAVED


def test_refresh_lists_what_changed_in_the_folder(app: App, monkeypatch: pytest.MonkeyPatch) -> None:
    assert app.view.listed == ()
    other = app.manager()
    other.record(SAVED)
    (app.folder / f"{'d' * 32}.json").write_text("{ not json", encoding="utf-8")
    app.controller.refresh_sessions()
    assert app.view.listed == (other.current.id,)
    (notice,) = app.view.notices()
    assert "could not be read and was moved to" in str(notice)

    def denied(_self: Path, _pattern: str) -> list[Path]:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "glob", denied)
    app.controller.refresh_sessions()
    assert str(app.view.notices()[-1]).startswith("Chat history could not be read: cannot list ")
    assert app.view.listed == (other.current.id,)


# Start


def test_a_damaged_file_does_not_stop_the_start(app: App) -> None:
    app.sessions.record(SAVED)
    (app.folder / f"{'d' * 32}.json").write_text("{ not json", encoding="utf-8")
    app.restart()
    assert app.controller.history == SAVED
    (moved,) = (app.folder / QUARANTINE_DIR).glob("*.json")
    (notice,) = app.view.notices()  # after the restored chat, which clears the transcript
    assert moved.name in str(notice)


def test_a_bug_in_the_history_code_does_not_stop_the_start(
    app: App, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    app.sessions.record(SAVED)
    saved = app.sessions.current.id

    def broken(manager: SessionManager) -> str | None:
        manager.open(saved)
        raise RuntimeError("a bug")

    monkeypatch.setattr(SessionManager, "restore_latest", broken)
    app.restart()
    notice = "Chat history could not be read. See the log for details. Starting a new chat."
    assert app.view.transcript == [("notice", notice)]
    assert app.controller.history == ()
    assert app.view.current != saved
    assert "a bug" in caplog.text


def test_a_chat_that_cannot_be_shown_does_not_stop_the_start(
    app: App, caplog: pytest.LogCaptureFixture
) -> None:
    app.sessions.record(SAVED)
    app.controller.close()
    app.start(RecordingView("show_messages"))
    assert app.view.notices() == ["Part of this chat could not be shown. See the log for details."]
    assert app.view.listed == (app.sessions.current.id,)
    assert app.controller.history == SAVED
    assert "show_messages refused" in caplog.text


# Leaving a chat with an unsaved turn


async def test_leaving_a_chat_saves_its_unsaved_turn(app: App) -> None:
    controller = app.controller
    other, current = await app.two_chats()
    assert controller.new_chat()
    assert app.saved(current) == FAILED

    assert controller.open_session(current)
    app.connect(error_round())
    await app.chat("Failed again")
    messages = (*FAILED, Message.user("Failed again"))
    assert controller.open_session(other)
    assert app.saved(current) == messages

    assert controller.open_session(current)
    app.connect(error_round())
    await app.chat("And again")
    assert controller.delete_session(other)  # another chat: this one does not change
    assert controller.history == (*messages, Message.user("And again"))
    assert app.saved(current) == messages
    assert app.view.notices() == []


async def test_leaving_saves_what_the_save_after_the_turn_could_not(
    app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    app.connect(text_round("Saved."), text_round("Kept."))
    await app.chat("First")
    with _disk_full(monkeypatch):
        await app.chat("Second")
    (path,) = app.files()
    assert app.saved(path.stem) == SAVED
    assert app.controller.new_chat()
    assert app.saved(path.stem) == (*SAVED, Message.user("Second"), Message.assistant("Kept."))


async def test_a_turn_counts_as_unsaved_also_after_a_longer_chat(app: App) -> None:
    app.connect(text_round("Saved."), *[text_round("Long.")] * 3, error_round())
    await app.chat("First")
    short = app.sessions.current.id
    assert app.controller.new_chat()
    for prompt in ("1", "2", "3"):
        await app.chat(prompt)
    assert app.controller.open_session(short)
    await app.chat("Failed")
    assert app.controller.new_chat()
    assert app.saved(short) == FAILED


async def test_leaving_keeps_the_turns_another_app_saved(app: App) -> None:
    path = await app.fail_a_turn()
    theirs = _change_elsewhere(app, path)
    assert app.controller.new_chat()
    notice = '"First" had changed in another window, so a separate copy was saved.'
    assert app.view.transcript == [("notice", notice)]  # in the new chat, where the user is now
    assert app.saved(path.stem) == theirs
    (copy,) = (p for p in app.files() if p != path)
    assert app.saved(copy.stem) == FAILED
    assert set(app.view.listed) == {path.stem, copy.stem}


async def test_leaving_a_chat_another_app_deleted_saves_a_new_one(app: App) -> None:
    other, current = await app.two_chats()
    (app.folder / f"{current}.jsonl").unlink()
    assert app.controller.open_session(other)
    notice = '"First" is no longer in the history folder, so it was saved as a new chat.'
    assert app.view.transcript[-1] == ("notice", notice)
    (copy,) = (i for i in app.view.listed if i != other)
    assert copy != current
    assert app.saved(copy) == FAILED


async def test_an_unsaved_turn_is_never_discarded_by_trying_again(
    app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    """New chat and Open only try to save again. Only ``discard_and_continue`` drops the turn."""
    controller = app.controller
    other, current = await app.two_chats()
    with _disk_full(monkeypatch):
        for _ in range(3):
            assert not controller.open_session(other)
        assert app.view.offer == (
            f"This chat stays open because it could not be saved: cannot write {current}.jsonl: "
            'No space left on device\nNot saved: 1 turn ("Failed"). '
            f'"{DISCARD_LABEL}" deletes what is not saved for good and opens "Other chat". '
            "Clicking that chat again tries to save first."
        )
        for _ in range(3):
            assert not controller.new_chat()
        assert "and starts a new chat. Clicking New again tries" in app.view.offer
        assert controller.history == FAILED
        assert app.view.current == current

        assert controller.discard_and_continue()  # what was refused last: the new chat
    assert controller.history == ()
    assert app.view.offer == ""
    assert not controller.discard_and_continue()
    assert app.saved(current) == SAVED


async def test_a_copy_that_cannot_be_saved_keeps_the_chat_open(
    app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The offer names the file that could not be written, and not its folder."""
    path = await app.fail_a_turn()
    theirs = _change_elsewhere(app, path)
    with _disk_full(monkeypatch):
        assert not app.controller.new_chat()
    assert ".jsonl: No space left on device" in app.view.offer
    assert app.folder.name not in app.view.offer
    assert app.controller.history == FAILED
    assert app.files() == [path]
    assert app.saved(path.stem) == theirs
    assert app.controller.new_chat()
    assert app.view.offer == ""
    assert len(app.files()) == 2


async def test_discard_opens_the_refused_chat_and_a_retry_saves(
    app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller = app.controller
    other, current = await app.two_chats()
    with _disk_full(monkeypatch):
        assert not controller.open_session(other)
    assert controller.open_session(other)  # the disk works again
    assert app.view.offer == ""
    assert app.saved(current) == FAILED

    assert controller.open_session(current)
    app.connect(error_round())
    await app.chat("Dropped")
    with _disk_full(monkeypatch):
        assert not controller.open_session(other)
        assert controller.discard_and_continue()
    assert controller.history[0] == Message.user("Other chat")
    assert app.saved(current) == FAILED


async def test_discard_keeps_the_turn_if_the_other_chat_cannot_be_opened(
    app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    other, _current = await app.two_chats()
    with _disk_full(monkeypatch):
        assert not app.controller.open_session(other)
    (app.folder / f"{other}.jsonl").unlink()
    assert not app.controller.discard_and_continue()
    assert app.view.notices()[-1] == "That chat no longer exists."
    assert app.controller.history == FAILED


async def test_the_offer_names_the_unsaved_turns(app: App, monkeypatch: pytest.MonkeyPatch) -> None:
    app.connect(*[error_round()] * 7)
    for prompt in ("Make\n a  cube", "x" * 61, "3", "4", "5", "6", "7"):
        await app.chat(prompt)
    with _disk_full(monkeypatch):
        assert not app.controller.new_chat()
    named = f'7 turns ("Make a cube", "{"x" * 60}...", "3", "4", "5", and 2 more).'
    assert f"Not saved: {named}" in app.view.offer


async def test_any_other_action_withdraws_the_offer_to_discard(
    app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After it, nothing can be discarded until an action is refused again."""
    other, current = await app.two_chats()
    controller, view = app.controller, app.view
    actions: list[tuple[str, Callable[[], object]]] = [
        ("keep this chat", controller.withdraw_discard),
        ("open the open chat", lambda: controller.open_session(current)),
        ("refresh", controller.refresh_sessions),
        ("ask again", controller.ask_again),
        ("stop", controller.stop),
        ("disconnect", lambda: controller.detach("Off.")),
        ("connect", lambda: app.connect(Hang())),
        ("send nothing", lambda: controller.submit(" ")),
        ("delete another chat", lambda: controller.delete_session(other)),
        ("send", lambda: app.send("Hangs")),  # the last one: the chat cannot change while it runs
    ]
    with _disk_full(monkeypatch):
        for name, action in actions:
            assert not controller.new_chat(), name
            assert view.offer, name
            action()
            assert view.offer == "", name
            assert not controller.discard_and_continue(), name
            assert controller.history == FAILED, name
    assert other not in view.listed
    turn = controller.task
    assert turn is not None
    controller.stop()
    await _cancelled(turn)
    assert controller.history == FAILED


# Closing


async def test_closing_saves_an_unsaved_turn(app: App) -> None:
    path = await app.fail_a_turn()
    app.controller.close()
    assert app.saved(path.stem) == FAILED
    theirs = _change_elsewhere(app, path)
    app.controller.close()  # again: nothing is left to save
    app.start()
    assert app.controller.history == theirs
    assert app.files() == [path]


async def test_closing_saves_the_turn_that_it_stops(app: App) -> None:
    """That turn ends when the loop runs again, and the view hears nothing more."""
    turn = await app.change_and_hang()
    shown, statuses = list(app.view.transcript), list(app.view.statuses)
    assert app.controller.close() is turn
    assert app.files() == []
    await _cancelled(turn)
    (path,) = app.files()
    _assert_change_kept(app.saved(path.stem))
    assert (app.view.transcript, app.view.statuses) == (shown, statuses)

    app.controller.close()  # again: nothing is left to save
    assert app.files() == [path]


async def test_closing_keeps_the_turns_another_app_saved(app: App) -> None:
    path = await app.fail_a_turn()
    theirs = _change_elsewhere(app, path)
    app.controller.close()
    app.controller.close()
    assert app.saved(path.stem) == theirs
    (copy,) = (p for p in app.files() if p != path)  # one copy, though it closed twice
    assert app.saved(copy.stem) == FAILED


async def test_closing_during_a_turn_keeps_the_turns_another_app_saved(app: App) -> None:
    app.connect(text_round("Saved."))
    await app.chat("First")
    (path,) = app.files()
    turn = await app.change_and_hang()
    theirs = _change_elsewhere(app, path)
    app.controller.close()
    await _cancelled(turn)
    assert app.saved(path.stem) == theirs
    (copy,) = (p for p in app.files() if p != path)
    assert app.saved(copy.stem)[:2] == SAVED
    _assert_change_kept(app.saved(copy.stem))


@pytest.mark.parametrize("damaged", [False, True])
async def test_closing_a_chat_whose_file_is_gone(app: App, damaged: bool) -> None:
    """A deleted chat stays deleted. One that was damaged is saved: this may be its only good version."""
    path = await app.fail_a_turn()
    if damaged:
        path.write_bytes(b"{damaged")
        HistoryStore(app.folder).quarantine(path.name)
    else:
        path.unlink()
    app.controller.close()
    assert [app.saved(p.stem) for p in app.files()] == ([FAILED] if damaged else [])


@pytest.mark.parametrize("error", [OSError(28, "No space left on device"), RuntimeError("a bug")])
async def test_a_save_that_fails_does_not_stop_the_shutdown(
    app: App, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, error: Exception
) -> None:
    path = await app.fail_a_turn()

    def fail(_path: object, _flags: int, _mode: int = 0) -> int:
        raise error

    with monkeypatch.context() as patched:
        patched.setattr(_files.os, "open", fail)
        app.controller.close()
    assert "LM-Chat" in caplog.text
    assert app.saved(path.stem) == SAVED


@pytest.mark.parametrize("problem", [None, DISK_FULL], ids=["it works", "it fails"])
async def test_closing_waits_for_a_save(app: App, problem: Exception | None) -> None:
    """If that save fails, the one at closing has everything."""
    _, turn = await app.hold_a_save(problem=problem)
    assert app.controller.close() is None  # no turn runs
    (path,) = app.files()
    assert app.saved(path.stem) == HELD
    assert path.read_bytes().count(b"\n") == 2  # the header, and one save
    shown = list(app.view.transcript)
    await asyncio.wait_for(turn, TIMEOUT_S)
    assert app.view.transcript == shown
    app.controller.close()
    assert app.files() == [path]


async def test_closing_during_a_turn_waits_for_the_save_of_the_one_before(app: App) -> None:
    _, first = await app.hold_a_save()
    second = await app.change_and_hang()
    assert app.controller.close() is second
    (path,) = app.files()
    assert app.saved(path.stem) == HELD
    await _cancelled(second)
    await asyncio.wait_for(first, TIMEOUT_S)
    assert app.files() == [path]
    assert app.saved(path.stem)[:2] == HELD
    _assert_change_kept(app.saved(path.stem))


async def test_closing_does_not_need_the_task_that_saves(app: App) -> None:
    """At its exit, Kit cancels every task."""
    store, turn = await app.hold_a_save()
    turn.cancel()
    await _cancelled(turn)
    assert not store.gate.is_set()
    app.controller.close()
    assert app.saved(app.sessions.current.id) == HELD


def test_closing_does_not_need_the_loop_to_run_again(app: App) -> None:
    loop = asyncio.new_event_loop()
    try:
        _, turn = loop.run_until_complete(app.hold_a_save())
        app.controller.close()
        assert app.saved(app.sessions.current.id) == HELD
        loop.run_until_complete(turn)  # only for a clean end of this test
    finally:
        loop.close()


async def test_closing_does_not_hang_on_a_disk_that_does_not_answer(
    app: App, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(chat, "CLOSE_WAIT_S", 0.01)
    store = app.start_held(waits=False)
    app.connect(text_round("Held."))
    first = app.send("Slow disk")
    await store.wait_for_a_save()
    second = await app.change_and_hang()
    assert app.controller.close() is second  # the gate is closed, so this cannot have waited for the save
    await _cancelled(second)  # neither does the end of the turn
    assert app.files() == []
    assert "the disk does not answer" in caplog.text
    store.gate.set()
    await asyncio.wait_for(first, TIMEOUT_S)
    assert app.saved(app.sessions.current.id) == HELD  # what was under way is not lost


# A view that raises


async def test_a_view_that_raises_does_not_stop_an_action(
    app: App, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """omni.ui can refuse any of these calls. What the user asked for is done all the same."""
    other, current = await app.two_chats()
    app.view.broken = (
        "show_notice",
        "show_messages",
        "show_sessions",
        "show_discard_offer",
        "show_session_approval",
    )
    controller = app.controller
    with _disk_full(monkeypatch):
        assert not controller.open_session(other)
        assert controller.discard_and_continue()
    assert controller.history[0] == Message.user("Other chat")
    app.gate.remember = True
    app.connect(EDIT, text_round("Done."), tools=[_edit_tool()])
    await app.chat("Change it")
    _assert_change_kept(controller.history[:-1])
    controller.refresh_sessions()
    assert controller.delete_session(current)
    assert controller.new_chat()
    assert [p.stem for p in app.files()] == [other]
    for name in app.view.broken:
        assert f"{name} refused" in caplog.text
