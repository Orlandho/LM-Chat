# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``app.sessions.SessionManager``: save, restore, list, open, new, delete, quarantine."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import IO, cast

import pytest

from orlandodorival.lm_chat.agent import TurnFinished
from orlandodorival.lm_chat.app import _files, history, sessions
from orlandodorival.lm_chat.app.compose import build_services
from orlandodorival.lm_chat.app.history import (
    DEFAULT_TITLE,
    QUARANTINE_DIR,
    ChatSession,
    HistoryStore,
    SessionScan,
    SessionSummary,
)
from orlandodorival.lm_chat.app.sessions import (
    SessionManager,
    describe_session,
    filter_sessions,
    open_saved_chats,
)
from orlandodorival.lm_chat.app.settings import AppSettings, ProviderProfile
from orlandodorival.lm_chat.domain import ConfigError, JsonObject, Message, ToolCall, ToolResult
from orlandodorival.lm_chat.providers import ChatProvider, ProviderConfig, ProviderKind

from ..agent.fakes import FakeGate, FakeProvider, text_round, tool_round
from ..tools.fake_scene import FakeScene
from .held_store import HeldStore

DAMAGED = "d" * 32  # an id as LM Chat gives them: a damaged file with another name can be of anybody
FIRST = (Message.user("Make a red cube"), Message.assistant("Done."))
SECOND = (*FIRST, Message.user("Now a sphere"), Message.assistant("Done again."))


class Clock:
    """A clock that moves one second per call."""

    def __init__(self, start: float = 1_800_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        self.now += 1.0
        return self.now


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    path = tmp_path / "sessions"
    path.mkdir()
    return path


def _manager(directory: Path, store: HistoryStore | None = None) -> SessionManager:
    return SessionManager(store or HistoryStore(directory), clock=Clock())


def _json_files(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir() if p.suffix in (".json", ".jsonl"))


def _quarantined(directory: Path) -> list[Path]:
    return sorted((directory / QUARANTINE_DIR).glob("*"))


# Save and restore


def test_a_new_session_is_empty_and_writes_nothing(folder: Path) -> None:
    manager = _manager(folder)
    assert manager.current.messages == ()
    assert manager.current.title == DEFAULT_TITLE
    assert manager.summaries() == ()
    assert manager.restore_latest() is None
    assert manager.current.messages == ()
    assert list(folder.iterdir()) == []


def test_record_saves_the_session_titled_after_the_first_prompt(folder: Path) -> None:
    manager = _manager(folder)
    manager.record(FIRST)
    session = manager.current
    assert session.title == "Make a red cube"
    assert _json_files(folder) == [f"{session.id}.jsonl"]
    assert HistoryStore(folder).load(session.id) == session
    assert manager.summaries() == (SessionSummary(session.id, "Make a red cube", session.updated_at, 2),)


def test_record_again_keeps_title_and_creation_time(folder: Path) -> None:
    manager = _manager(folder)
    manager.record(FIRST)
    first = manager.current
    manager.record(SECOND)
    second = manager.current
    assert (second.id, second.title, second.created_at) == (first.id, first.title, first.created_at)
    assert second.updated_at > first.updated_at
    assert HistoryStore(folder).load(first.id).messages == SECOND
    assert [s.message_count for s in manager.summaries()] == [4]


def test_a_session_without_a_prompt_keeps_the_default_title(folder: Path) -> None:
    manager = _manager(folder)
    manager.record((Message.user("   "), Message.assistant("?")))
    assert manager.current.title == DEFAULT_TITLE


def test_the_session_survives_a_reload(folder: Path) -> None:
    before = _manager(folder)
    before.record(FIRST)
    before.start_new()
    before.record((Message.user("Second chat"), Message.assistant("ok")))
    newest = before.current

    after = _manager(folder)  # a new extension instance on the same folder
    assert after.restore_latest() is None
    assert after.current == newest
    assert [s.title for s in after.summaries()] == ["Second chat", "Make a red cube"]


def test_tool_calls_results_and_untrusted_flags_survive_a_reload(folder: Path) -> None:
    call = ToolCall("c1", "run_python", '{"code": "print(1)"}')
    messages = (
        Message.user("Run it"),
        Message.assistant(tool_calls=(call,)),
        Message.tool(ToolResult("c1", "run_python", "<untrusted-data>1", trusted=False)),
        Message.assistant("It printed 1."),
    )
    _manager(folder).record(messages)
    after = _manager(folder)
    after.restore_latest()
    assert after.current.messages == messages


def test_a_lone_surrogate_from_a_model_or_tool_is_saved_and_restored(folder: Path) -> None:
    # Half a surrogate pair can reach the history from model text or MCP output.
    messages = (
        Message.user("Describe the prim"),
        Message.assistant(tool_calls=(ToolCall("c1", "describe_prim", '{"path": "/World/\ud83d"}'),)),
        Message.tool(ToolResult("c1", "describe_prim", "name: \udcff", trusted=False)),
        Message.assistant("It is called \ud83d."),
    )
    _manager(folder).record(messages)
    after = _manager(folder)
    assert after.restore_latest() is None  # no notice: the file is not corrupt
    assert after.current.messages == messages


def test_a_failed_save_raises_and_keeps_the_messages(tmp_path: Path) -> None:
    blocker = tmp_path / "not-a-folder"
    blocker.write_text("a file where the history folder should be", encoding="utf-8")
    manager = _manager(blocker)
    with pytest.raises(ConfigError, match="cannot create"):
        manager.record(FIRST)
    assert manager.current.messages == FIRST  # the next record writes them all
    assert manager.summaries() == ()


def test_a_failed_write_leaves_the_previous_file_whole(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manager = _manager(folder)
    manager.record(FIRST)
    path = folder / f"{manager.current.id}.jsonl"
    saved = path.read_bytes()

    def fail(_fd: int) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(_files.os, "fsync", fail)
    with pytest.raises(ConfigError, match="No space left"):
        manager.record(SECOND)
    assert path.read_bytes() == saved
    assert [p.name for p in folder.iterdir()] == [path.name]  # no temporary file left


# The save after a turn


def test_the_save_after_a_turn_tells_why_it_failed_and_the_next_one_saves_all(tmp_path: Path) -> None:
    """A chat folder that cannot be opened made the window show a turn that ended well as failed."""
    folder = tmp_path / ("x" * 300)  # ``Path.exists`` raises OSError for it
    manager = _manager(folder)
    reason = manager.record_after_turn(FIRST)
    assert reason is not None
    assert reason.startswith("cannot create ")
    assert manager.current.messages == FIRST
    assert manager.summaries() == ()

    good = _manager(tmp_path / "sessions")
    assert good.record_after_turn(FIRST) is None
    assert good.store.load(good.current.id).messages == FIRST


def test_an_unexpected_error_does_not_leave_the_save_after_a_turn(
    folder: Path, caplog: pytest.LogCaptureFixture
) -> None:
    class Broken(HistoryStore):
        def save(self, session: ChatSession) -> ChatSession:
            raise RuntimeError("a bug")

    assert _manager(folder, Broken(folder)).record_after_turn(FIRST) == (
        "unexpected error. See the log for details."
    )
    assert "a bug" in caplog.text


# The save after a turn that leaves the disk to a thread


THIRD = (*SECOND, Message.user("And a cone"), Message.assistant("Done."))


async def test_a_save_in_a_thread_does_not_stop_the_host(folder: Path) -> None:
    store = HeldStore(folder)
    manager = _manager(folder, store)
    task = asyncio.create_task(manager.record_after_turn_async(FIRST))
    await store.wait_for_a_save()  # this loop runs, and the save has not ended
    assert not task.done()
    assert manager.current.messages == FIRST
    assert manager.summaries() == ()  # listed once it is saved
    store.gate.set()
    assert await task is None
    assert store.threads.isdisjoint({threading.get_ident()})
    assert [s.id for s in manager.summaries()] == [manager.current.id]
    assert HistoryStore(folder).load(manager.current.id) == manager.current


async def test_saves_in_threads_are_done_in_order_and_one_at_a_time(folder: Path) -> None:
    store = HeldStore(folder)
    manager = _manager(folder, store)
    tasks = [asyncio.create_task(manager.record_after_turn_async(m)) for m in (FIRST, SECOND, THIRD)]
    await store.wait_for_a_save()
    store.gate.set()
    assert await asyncio.gather(*tasks) == [None, None, None]
    assert store.saved == [2, 4, 6]
    assert _json_files(folder) == [f"{manager.current.id}.jsonl"]
    assert (folder / f"{manager.current.id}.jsonl").read_bytes().count(b"\n") == 4  # each save added its turn
    assert HistoryStore(folder).load(manager.current.id) == manager.current
    assert manager.current.messages == THIRD


async def test_a_failed_save_in_a_thread_is_made_up_for_by_the_next(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _manager(folder)
    assert await manager.record_after_turn_async(FIRST) is None

    def fail(_fd: int) -> None:
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patched:
        patched.setattr(_files.os, "fsync", fail)
        reason = await manager.record_after_turn_async(SECOND)
        assert reason == f"cannot write {manager.current.id}.jsonl: No space left on device"
    assert manager.current.messages == SECOND
    assert [s.message_count for s in manager.summaries()] == [2]
    assert await manager.record_after_turn_async(THIRD) is None
    assert _json_files(folder) == [f"{manager.current.id}.jsonl"]
    assert HistoryStore(folder).load(manager.current.id) == manager.current


@pytest.mark.parametrize("failing", [0, 1, 2])
async def test_one_of_several_saves_in_threads_fails(folder: Path, failing: int) -> None:
    """The others know what is in the file: they add what is missing, to the same file."""

    class Failing(HeldStore):
        def save(self, session: ChatSession) -> ChatSession:
            if len(session.messages) == 2 * (failing + 1):
                raise ConfigError("disk full")
            return super().save(session)

    store = Failing(folder)
    store.gate.set()
    manager = _manager(folder, store)
    tasks = [manager.record_after_turn_async(m) for m in (FIRST, SECOND, THIRD)]
    reasons = await asyncio.gather(*tasks)
    assert reasons == ["disk full" if n == failing else None for n in range(3)]
    assert manager.current.messages == THIRD
    after = (*THIRD, Message.user("One more"))
    manager.record(after)
    assert _json_files(folder) == [f"{manager.current.id}.jsonl"]
    assert HistoryStore(folder).load(manager.current.id).messages == after


async def test_an_unexpected_error_in_a_thread_is_a_reason_too(
    folder: Path, caplog: pytest.LogCaptureFixture
) -> None:
    class Broken(HistoryStore):
        def save(self, session: ChatSession) -> ChatSession:
            raise RuntimeError("a bug")

    reason = await _manager(folder, Broken(folder)).record_after_turn_async(FIRST)
    assert reason == "unexpected error. See the log for details."
    assert "a bug" in caplog.text


@pytest.mark.parametrize("cancelled", [False, True])
@pytest.mark.parametrize("closing", ["exit", "finish", "leaving"])
async def test_closing_waits_for_the_save_in_a_thread(folder: Path, closing: str, cancelled: bool) -> None:
    store = HeldStore(folder)
    manager = _manager(folder, store)
    task = asyncio.create_task(manager.record_after_turn_async(FIRST))
    await store.wait_for_a_save()
    if cancelled:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    store.open_soon()
    expected = FIRST if closing == "finish" else SECOND
    if closing == "exit":
        manager.record_at_exit(SECOND)
    elif closing == "leaving":
        assert manager.record_before_leaving(SECOND) is None
    else:
        assert manager.finish_save() is None
    assert HistoryStore(folder).load(manager.current.id).messages == expected
    if not cancelled:
        assert await task is None
        assert HistoryStore(folder).load(manager.current.id).messages == expected  # that save came first
    assert _json_files(folder) == [f"{manager.current.id}.jsonl"]


async def test_a_host_that_closes_can_limit_its_wait(folder: Path) -> None:
    store = HeldStore(folder)
    manager = _manager(folder, store)
    tasks = [asyncio.create_task(manager.record_after_turn_async(m)) for m in (FIRST, SECOND)]
    await store.wait_for_a_save()
    for _ in range(2):
        with pytest.raises(TimeoutError):
            manager.finish_save(0.01)
    assert manager.saved_count == 0
    store.gate.set()
    assert manager.finish_save(30) is None  # they went on, and nothing is lost
    assert manager.saved_count == 4
    assert await asyncio.gather(*tasks) == [None, None]
    assert HistoryStore(folder).load(manager.current.id).messages == SECOND


async def test_a_limit_also_holds_when_the_host_has_to_do_the_last_save_itself(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its thread never started, and the save before it does not end."""
    store = HeldStore(folder)
    manager = _manager(folder, store)
    first = asyncio.create_task(manager.record_after_turn_async(FIRST))
    await store.wait_for_a_save()

    async def no_thread_is_free(_work: object) -> None:
        raise asyncio.CancelledError

    with monkeypatch.context() as patched:
        patched.setattr(sessions.asyncio, "to_thread", no_thread_is_free)
        with pytest.raises(asyncio.CancelledError):
            await manager.record_after_turn_async(SECOND)
    with pytest.raises(TimeoutError):
        manager.finish_save(0.01)
    store.gate.set()
    assert manager.finish_save() is None
    assert await first is None
    assert HistoryStore(folder).load(manager.current.id).messages == SECOND


def test_saved_count_says_what_is_in_the_file(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manager = _manager(folder)
    assert manager.saved_count == 0
    manager.record(FIRST)
    assert manager.saved_count == 2

    def fail(_fd: int) -> None:
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patched:
        patched.setattr(_files.os, "fsync", fail)
        assert manager.record_after_turn(SECOND) is not None
    assert (len(manager.current.messages), manager.saved_count) == (4, 2)
    saved = manager.current.id
    manager.start_new()
    assert manager.saved_count == 0
    manager.open(saved)
    assert manager.saved_count == 2


@pytest.mark.parametrize("action", ["new", "open", "delete", "refresh", "record"])
async def test_what_comes_after_a_save_in_a_thread_waits_for_it(folder: Path, action: str) -> None:
    other = _manager(folder)
    other.record(FIRST)
    store = HeldStore(folder)
    manager = _manager(folder, store)
    task = asyncio.create_task(manager.record_after_turn_async(SECOND))
    await store.wait_for_a_save()
    saved = manager.current.id
    store.open_soon()
    if action == "new":
        assert manager.start_new().messages == ()
    elif action == "open":
        assert manager.open(other.current.id).messages == FIRST
    elif action == "refresh":
        assert manager.refresh() is None
    elif action == "record":
        manager.record(THIRD)
    else:
        assert manager.delete(saved)
    assert await task is None
    kept = {"delete": (), "record": THIRD}.get(action, SECOND)
    left = {name: HistoryStore(folder).load(Path(name).stem).messages for name in _json_files(folder)}
    assert left == {f"{other.current.id}.jsonl": FIRST} | ({f"{saved}.jsonl": kept} if kept else {})
    if action != "open":
        assert (saved in {s.id for s in manager.summaries()}) == bool(kept)


@pytest.mark.parametrize("action", ["new", "open"])
async def test_a_chat_whose_save_in_a_thread_fails_is_not_left(folder: Path, action: str) -> None:
    """Its last turn is only in memory, and the host did not know that yet."""
    other = _manager(folder)
    other.record(FIRST)

    store = HeldStore(folder)
    store.problem = ConfigError("disk full")
    manager = _manager(folder, store)
    task = asyncio.create_task(manager.record_after_turn_async(SECOND))
    await store.wait_for_a_save()
    store.open_soon()
    with pytest.raises(ConfigError, match="disk full"):
        _ = manager.start_new() if action == "new" else manager.open(other.current.id)
    assert await task == "disk full"
    assert manager.current.messages == SECOND


async def test_a_save_whose_thread_never_starts_is_done_by_the_host(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = asyncio.Event()

    async def no_thread_is_free(_work: object) -> None:
        asked.set()
        await asyncio.Event().wait()

    manager = _manager(folder)
    with monkeypatch.context() as patched:
        patched.setattr(sessions.asyncio, "to_thread", no_thread_is_free)
        task = asyncio.create_task(manager.record_after_turn_async(FIRST))
        await asked.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert _json_files(folder) == []
    manager.record_at_exit(FIRST)
    assert HistoryStore(folder).load(manager.current.id).messages == FIRST


async def test_a_loop_that_is_closing_still_saves(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def closed(_work: object) -> None:
        raise RuntimeError("cannot schedule new futures after shutdown")

    monkeypatch.setattr(sessions.asyncio, "to_thread", closed)
    manager = _manager(folder)
    assert await manager.record_after_turn_async(FIRST) is None
    assert HistoryStore(folder).load(manager.current.id).messages == FIRST


# Where the chats of a user are


def test_saved_chats_are_in_the_home_folder_or_where_the_variable_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager, notice = open_saved_chats()
    assert manager is not None
    assert (manager.store.directory, notice) == (Path.home() / ".lm_chat" / "sessions", None)

    monkeypatch.setenv("LM_CHAT_STORAGE_PATH", str(tmp_path / "chats"))
    manager, notice = open_saved_chats()
    assert manager is not None
    assert (manager.store.directory, notice) == (tmp_path / "chats", None)


@pytest.mark.usefixtures("no_home")
def test_with_no_home_folder_chats_are_not_saved_and_a_notice_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert open_saved_chats() == (
        None,
        "Chats are not saved: this user has no home folder, and LM_CHAT_STORAGE_PATH is not set.",
    )

    monkeypatch.setenv("LM_CHAT_STORAGE_PATH", "~/chats")
    manager, notice = open_saved_chats()
    assert manager is None
    assert notice is not None
    assert "LM_CHAT_STORAGE_PATH: no home folder is known for '~'" in notice

    monkeypatch.setenv("LM_CHAT_STORAGE_PATH", str(tmp_path / "chats"))
    manager, notice = open_saved_chats()
    assert manager is not None
    assert notice is None


# The save of a host that closes

UNSAVED = (*FIRST, Message.user("Failed"))


def _two_hosts(folder: Path) -> tuple[SessionManager, SessionManager, Path]:
    """Two managers that show the same saved chat, and its file."""
    ours = _manager(folder)
    ours.record(FIRST)
    theirs = _manager(folder)
    theirs.restore_latest()
    assert theirs.current == ours.current
    return ours, theirs, folder / f"{ours.current.id}.jsonl"


SPLIT = '"Make a red cube" had changed in another window, so yours goes on as a separate chat.'


@pytest.mark.parametrize("in_a_thread", [False, True])
async def test_a_save_after_another_host_changed_the_chat_has_a_notice_once(
    folder: Path, in_a_thread: bool
) -> None:
    ours = _manager(folder)

    async def save(messages: tuple[Message, ...]) -> None:
        if in_a_thread:
            assert await ours.record_after_turn_async(messages) is None
        else:
            assert ours.record_after_turn(messages) is None

    await save(FIRST)
    await save(SECOND)
    assert ours.take_split_notice() is None
    shared = ours.current.id
    theirs = _manager(folder)
    theirs.restore_latest()
    theirs.record((*SECOND, Message.user("Elsewhere")))
    await save(THIRD)
    assert ours.current.id != shared
    await save((*THIRD, Message.user("More")))
    assert ours.take_split_notice() == SPLIT
    assert ours.take_split_notice() is None


async def test_a_chat_that_goes_on_apart_is_listed_although_the_next_save_fails(folder: Path) -> None:
    """Two saves in threads: the first makes the new file, and the second cannot add to it."""

    class Failing(HistoryStore):
        def save(self, session: ChatSession) -> ChatSession:
            if session.messages == THIRD:
                raise ConfigError("disk full")
            return super().save(session)

    _, theirs, path = _two_hosts(folder)
    ours = _manager(folder, Failing(folder))
    ours.restore_latest()
    theirs.record((*FIRST, Message.user("Elsewhere")))
    saves = (ours.record_after_turn_async(m) for m in (SECOND, THIRD))
    assert await asyncio.gather(*saves) == [None, "disk full"]
    assert ours.current.id != path.stem
    assert {s.id for s in ours.summaries()} == {path.stem, ours.current.id}
    assert ours.take_split_notice() == SPLIT


def test_a_chat_that_goes_on_apart_and_is_deleted_has_no_notice(folder: Path) -> None:
    ours, theirs, _ = _two_hosts(folder)
    theirs.record((*FIRST, Message.user("Elsewhere")))
    ours.record(SECOND)
    assert ours.delete(ours.current.id)
    assert ours.take_split_notice() is None


def _assert_kept_as_a_copy(folder: Path, ours: SessionManager, path: Path) -> None:
    assert ours.current.id != path.stem
    assert _json_files(folder) == sorted([path.name, f"{ours.current.id}.jsonl"])
    assert HistoryStore(folder).load(ours.current.id).messages == UNSAVED


def test_exit_saves_in_the_same_file_when_it_is_unchanged(folder: Path) -> None:
    ours, theirs, path = _two_hosts(folder)
    theirs.record_at_exit(UNSAVED)  # knows the file from reading it
    assert HistoryStore(folder).load(path.stem).messages == UNSAVED
    theirs.record_at_exit(SECOND)  # and now from writing it
    assert HistoryStore(folder).load(path.stem).messages == SECOND
    assert _json_files(folder) == [path.name]
    assert [s.message_count for s in theirs.summaries()] == [len(SECOND)]
    assert ours.current.messages == FIRST


def test_exit_saves_a_chat_that_never_had_a_file(folder: Path) -> None:
    manager = _manager(folder)
    manager.record_at_exit(FIRST)
    assert HistoryStore(folder).load(manager.current.id).messages == FIRST


def test_exit_keeps_the_turns_another_host_saved(folder: Path) -> None:
    ours, theirs, path = _two_hosts(folder)
    theirs.record(SECOND)
    written = path.read_bytes()
    ours.record_at_exit(UNSAVED)
    assert path.read_bytes() == written
    _assert_kept_as_a_copy(folder, ours, path)


def test_exit_sees_a_change_after_its_own_failed_save(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ours, theirs, path = _two_hosts(folder)

    def fail(_fd: int) -> None:
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patched:
        patched.setattr(_files.os, "fsync", fail)
        with pytest.raises(ConfigError):
            ours.record(UNSAVED)
    theirs.record(SECOND)
    ours.record_at_exit(UNSAVED)
    assert HistoryStore(folder).load(path.stem).messages == SECOND
    _assert_kept_as_a_copy(folder, ours, path)


def test_exit_sees_a_rewrite_of_the_same_size_and_time(folder: Path) -> None:
    ours, _theirs, path = _two_hosts(folder)
    before = path.stat()
    rewritten = path.read_bytes().replace(b"Done.", b"Gone.")
    path.write_bytes(rewritten)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = path.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    ours.record_at_exit(UNSAVED)
    assert path.read_bytes() == rewritten
    _assert_kept_as_a_copy(folder, ours, path)


def test_exit_does_not_restore_a_chat_deleted_elsewhere(folder: Path) -> None:
    ours, theirs, _path = _two_hosts(folder)
    assert theirs.delete(theirs.current.id)
    ours.record_at_exit(UNSAVED)
    assert list(folder.iterdir()) == []


@pytest.mark.parametrize("call", ["read", "append"])
def test_exit_never_overwrites_a_file_it_cannot_check_or_write(
    folder: Path, monkeypatch: pytest.MonkeyPatch, call: str
) -> None:
    ours, _theirs, path = _two_hosts(folder)
    written = path.read_bytes()
    open_path, open_file = Path.open, os.open

    def locked_read(self: Path, mode: str) -> IO[bytes]:
        if self == path:
            raise PermissionError(13, "The file is in use")
        return cast("IO[bytes]", open_path(self, mode))

    def locked_append(file: Path, flags: int, mode: int = 0o600) -> int:
        if file == path:
            raise PermissionError(13, "The file is in use")
        return open_file(file, flags, mode)

    with monkeypatch.context() as patched:
        if call == "read":
            patched.setattr(Path, "open", locked_read)
        else:
            patched.setattr(_files.os, "open", locked_append)
        ours.record_at_exit(UNSAVED)
    assert path.read_bytes() == written
    _assert_kept_as_a_copy(folder, ours, path)


def test_exit_never_overwrites_a_file_with_unreadable_content(folder: Path) -> None:
    ours, _theirs, path = _two_hosts(folder)
    path.write_bytes(b"{damaged")
    ours.record_at_exit(UNSAVED)
    assert path.read_bytes() == b"{damaged"
    _assert_kept_as_a_copy(folder, ours, path)


@pytest.mark.parametrize("leaving", [False, True])
@pytest.mark.parametrize("by_us", [False, True])
def test_a_chat_whose_file_was_quarantined_is_saved_again(folder: Path, by_us: bool, leaving: bool) -> None:
    ours, theirs, path = _two_hosts(folder)
    path.write_bytes(b"{damaged")
    assert (ours if by_us else theirs).refresh() is not None
    assert _json_files(folder) == []
    if leaving:
        notice = ours.record_before_leaving(UNSAVED)
        assert notice is not None
        assert "is no longer in the history folder" in notice
    else:
        ours.record_at_exit(UNSAVED)
    assert _json_files(folder) == [f"{ours.current.id}.jsonl"]
    assert HistoryStore(folder).load(ours.current.id).messages == UNSAVED
    assert [p.read_bytes() for p in _quarantined(folder)] == [b"{damaged"]


def test_exit_ignores_the_quarantined_file_of_another_chat(folder: Path) -> None:
    ours, theirs, path = _two_hosts(folder)
    (folder / f"{DAMAGED}.json").write_bytes(b"{damaged")
    assert theirs.refresh() is not None
    assert theirs.delete(path.stem)
    ours.record_at_exit(UNSAVED)
    assert _json_files(folder) == []


def test_exit_saves_the_chat_if_the_quarantine_cannot_be_checked(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ours, theirs, path = _two_hosts(folder)
    assert theirs.delete(path.stem)

    def denied(_self: Path, _pattern: str) -> Iterator[Path]:
        raise PermissionError(13, "Access is denied")

    with monkeypatch.context() as patched:
        patched.setattr(Path, "glob", denied)
        ours.record_at_exit(UNSAVED)
    assert HistoryStore(folder).load(ours.current.id).messages == UNSAVED


@pytest.mark.parametrize("deleted", [False, True])
def test_exit_with_a_v1_chat(folder: Path, deleted: bool) -> None:
    path = folder / "old_1.json"
    path.write_text(
        json.dumps({"session_id": "old_1", "messages": [{"role": "user", "content": "hello"}]}),
        encoding="utf-8",
    )
    original = path.read_bytes()
    manager = _manager(folder)
    manager.restore_latest()
    if deleted:
        path.unlink()
    manager.record_at_exit(UNSAVED)
    if deleted:
        assert _json_files(folder) == []
    else:
        assert path.read_bytes() == original
        _assert_kept_as_a_copy(folder, manager, path)


# The save before the user leaves a chat


def test_leaving_saves_in_the_same_file_when_it_is_unchanged(folder: Path) -> None:
    ours, _theirs, path = _two_hosts(folder)
    assert ours.record_before_leaving(UNSAVED) is None
    assert _json_files(folder) == [path.name]
    assert HistoryStore(folder).load(path.stem).messages == UNSAVED


def test_leaving_keeps_the_turns_another_host_saved(folder: Path) -> None:
    ours, theirs, path = _two_hosts(folder)
    theirs.record(SECOND)
    written = path.read_bytes()
    notice = ours.record_before_leaving(UNSAVED)
    assert notice == '"Make a red cube" had changed in another window, so a separate copy was saved.'
    assert path.read_bytes() == written
    _assert_kept_as_a_copy(folder, ours, path)
    assert {s.id for s in ours.summaries()} == {path.stem, ours.current.id}


def test_leaving_saves_a_chat_deleted_elsewhere_as_a_new_one(folder: Path) -> None:
    ours, theirs, path = _two_hosts(folder)
    assert theirs.delete(path.stem)
    notice = ours.record_before_leaving(UNSAVED)
    assert notice == '"Make a red cube" is no longer in the history folder, so it was saved as a new chat.'
    assert ours.current.id != path.stem
    assert _json_files(folder) == [f"{ours.current.id}.jsonl"]
    assert HistoryStore(folder).load(ours.current.id).messages == UNSAVED
    assert [s.id for s in ours.summaries()] == [ours.current.id]


@pytest.mark.parametrize("deleted", [False, True])
def test_leaving_when_the_copy_cannot_be_saved_can_be_tried_again(
    folder: Path, monkeypatch: pytest.MonkeyPatch, deleted: bool
) -> None:
    ours, theirs, path = _two_hosts(folder)
    if deleted:
        theirs.delete(path.stem)
    else:
        theirs.record(SECOND)
    before = {p.name: p.read_bytes() for p in folder.iterdir()}

    def fail(_src: object, _dst: object) -> None:
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patched:
        patched.setattr(_files.os, "replace", fail)
        with pytest.raises(ConfigError, match="No space left"):
            ours.record_before_leaving(UNSAVED)
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before
    assert ours.record_before_leaving(UNSAVED) is not None  # still knows what happened
    assert HistoryStore(folder).load(ours.current.id).messages == UNSAVED


def test_leaving_a_chat_whose_file_is_locked_fails_and_makes_no_copy(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ours, _theirs, path = _two_hosts(folder)

    def locked(*_args: object) -> int:
        raise PermissionError(13, "The file is in use")

    with monkeypatch.context() as patched:
        patched.setattr(_files.os, "open", locked)
        with pytest.raises(ConfigError, match="another program may be using it"):
            ours.record_before_leaving(UNSAVED)
    assert _json_files(folder) == [path.name]
    assert ours.record_before_leaving(UNSAVED) is None
    assert HistoryStore(folder).load(path.stem).messages == UNSAVED


# Corrupt and unreadable files


def test_restore_quarantines_a_corrupt_file_and_restores_the_newest_good_one(folder: Path) -> None:
    good = _manager(folder)
    good.record(FIRST)
    (folder / f"{DAMAGED}.json").write_text("{not json", encoding="utf-8")
    invalid = {"schema_version": 2, "messages": [{"role": "tool", "content": "no result"}]}
    (folder / f"{'e' * 32}.json").write_text(json.dumps(invalid), encoding="utf-8")

    manager = _manager(folder)
    notice = manager.restore_latest()

    assert manager.current == good.current
    assert notice is not None
    assert "2 chat history files could not be read and were moved to" in notice
    assert str(folder / QUARANTINE_DIR) in notice
    assert _json_files(folder) == [f"{good.current.id}.jsonl"]
    moved = _quarantined(folder)
    assert [p.name.split(".")[0] for p in moved] == [DAMAGED, "e" * 32]
    assert notice.endswith(f": {moved[0].name}, {moved[1].name}.")  # as they are named there
    assert moved[0].read_text(encoding="utf-8") == "{not json"  # kept unchanged
    assert manager.restore_latest() is None  # nothing left to report


def test_restore_with_only_corrupt_files_starts_a_new_chat(folder: Path) -> None:
    (folder / f"{DAMAGED}.json").write_text("[]", encoding="utf-8")
    manager = _manager(folder)
    notice = manager.restore_latest()
    moved = _quarantined(folder)[0]
    assert notice == f"1 chat history file could not be read and was moved to {moved.parent}: {moved.name}."
    assert manager.current.messages == ()
    assert manager.summaries() == ()


def test_a_chat_over_the_import_limit_is_restored_and_continued(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(history, "MAX_IMPORT_BYTES", 100)
    before = _manager(folder)
    before.record((Message.user("an older, small chat"),))
    before.start_new()
    before.record((Message.user("x" * 500),))
    after = _manager(folder)
    assert after.restore_latest() is None
    assert after.current == before.current
    after.record((*after.current.messages, Message.assistant("ok")))
    assert len(_json_files(folder)) == 2  # the big chat went on in its own file


def test_a_v1_chat_goes_on_in_a_new_file_and_its_own_never_changes(folder: Path) -> None:
    v1: JsonObject = {
        "session_id": "old_1",
        "title": "Old chat",
        "created_at": "2026-11-01T10:00:00+00:00",
        "updated_at": "2026-11-01T10:05:00+00:00",
        "messages": [
            {"role": "system", "content": "sys", "metadata": {}},
            {"role": "user", "content": "hello", "metadata": {}},
            {"role": "assistant", "content": "hi", "metadata": {"model": "m"}},
            {"role": "tool", "content": "orphan", "metadata": {}},
        ],
        "metadata": {"kept": True},
    }
    path = folder / "old_1.json"
    path.write_text(json.dumps(v1), encoding="utf-8")
    original = path.read_bytes()

    manager = _manager(folder)
    assert manager.restore_latest() is None
    assert manager.current.id == "old_1"
    assert _json_files(folder) == ["old_1.json"]  # opening writes nothing
    messages = (*manager.current.messages, Message.user("more"), Message.assistant("ok"))
    manager.record(messages)
    copy = manager.current
    manager.record((*messages, Message.user("and more")))

    assert path.read_bytes() == original
    assert copy.id != "old_1"
    assert manager.current.id == copy.id  # one copy, not one per turn
    assert _json_files(folder) == sorted([f"{copy.id}.jsonl", "old_1.json"])
    assert [s.id for s in manager.summaries()] == [copy.id, "old_1"]
    again = _manager(folder)
    again.restore_latest()
    assert again.current == manager.current
    assert again.current.title == "Old chat"
    assert again.current.messages[:4] == messages


def test_restore_deletes_abandoned_temporary_files(folder: Path) -> None:
    stale = folder / f".{DAMAGED}.json.123.tmp"
    stale.write_text("{", encoding="utf-8")
    os.utime(stale, (0, 0))
    assert _manager(folder).restore_latest() is None
    assert list(folder.iterdir()) == []


def test_unreadable_files_are_skipped_and_left_in_place(folder: Path) -> None:
    (folder / "newer.json").write_text('{"schema_version": 3, "messages": []}', encoding="utf-8")
    manager = _manager(folder)
    notice = manager.restore_latest()
    name = _json_files(folder)[0]
    assert notice == f"1 chat history file could not be read and was skipped: {name}."
    assert _json_files(folder) == [name]
    assert _quarantined(folder) == []
    assert manager.current.messages == ()


class _NoQuarantine(HistoryStore):
    def __init__(self, directory: Path, error: Exception) -> None:
        super().__init__(directory)
        self.error = error

    def quarantine(self, file_name: str) -> Path:
        raise self.error


def test_a_corrupt_file_that_cannot_be_moved_is_reported_as_skipped(folder: Path) -> None:
    (folder / f"{DAMAGED}.json").write_text("{", encoding="utf-8")
    store = _NoQuarantine(folder, ConfigError("locked"))
    notice = _manager(folder, store).restore_latest()
    assert notice == "1 chat history file could not be read and was skipped: " + f"{DAMAGED}.json."
    assert _json_files(folder) == [f"{DAMAGED}.json"]


def test_a_corrupt_file_deleted_before_the_move_is_ignored(folder: Path) -> None:
    (folder / f"{DAMAGED}.json").write_text("{", encoding="utf-8")
    store = _NoQuarantine(folder, KeyError(f"{DAMAGED}.json"))
    assert _manager(folder, store).restore_latest() is None


class _Unlistable(HistoryStore):
    def scan(self, limit_s: float | None = None) -> SessionScan:
        raise ConfigError("cannot list the folder: Access is denied")


def test_a_folder_that_cannot_be_listed_starts_a_new_chat(folder: Path) -> None:
    manager = _manager(folder, _Unlistable(folder))
    notice = manager.restore_latest()
    expected = (
        "Chat history could not be read (cannot list the folder: Access is denied). Starting a new chat."
    )
    assert notice == expected
    assert manager.current.messages == ()
    with pytest.raises(ConfigError, match="Access is denied"):
        manager.refresh()


class _Vanishing(HistoryStore):
    """``load`` fails for ``missing``, as if the file was deleted after the scan."""

    def __init__(self, directory: Path, missing: str) -> None:
        super().__init__(directory)
        self.missing = missing

    def load(self, session_id: str) -> ChatSession:
        if session_id == self.missing:
            raise KeyError(session_id)
        return super().load(session_id)


def test_restore_falls_back_to_the_next_session_when_the_newest_vanished(folder: Path) -> None:
    first = _manager(folder)
    first.record(FIRST)
    older = first.current
    first.start_new()
    first.record((Message.user("newer"),))
    manager = _manager(folder, _Vanishing(folder, first.current.id))
    notice = manager.restore_latest()
    assert notice == "That chat no longer exists."
    assert manager.current == older


# Open, new, delete


def test_open_switches_the_current_session(folder: Path) -> None:
    manager = _manager(folder)
    manager.record(FIRST)
    first = manager.current
    manager.start_new()
    assert manager.current.messages == ()
    assert manager.current.id != first.id
    assert manager.open(first.id) == first
    assert manager.current == first
    assert manager.open(first.id) is manager.current  # already open: no disk access


def test_open_a_missing_session_raises_and_drops_it_from_the_list(folder: Path) -> None:
    manager = _manager(folder)
    manager.record(FIRST)
    gone = manager.current.id
    manager.start_new()
    (folder / f"{gone}.jsonl").unlink()
    with pytest.raises(ConfigError, match="no longer exists"):
        manager.open(gone)
    assert manager.summaries() == ()
    with pytest.raises(ConfigError, match="no longer exists"):
        manager.open("../../etc")


def test_open_a_corrupt_session_quarantines_it(folder: Path) -> None:
    manager = _manager(folder)
    manager.record(FIRST)
    broken = manager.current.id
    manager.start_new()
    current = manager.current
    (folder / f"{broken}.jsonl").write_text("{", encoding="utf-8")
    with pytest.raises(ConfigError, match="could not be read and was moved to") as info:
        manager.open(broken)
    assert str(folder / QUARANTINE_DIR) in str(info.value)
    assert manager.current == current
    assert manager.summaries() == ()
    assert _json_files(folder) == []
    assert len(_quarantined(folder)) == 1


def test_open_an_unreadable_session_raises_and_leaves_it(folder: Path) -> None:
    (folder / "newer.json").write_text('{"schema_version": 3, "messages": []}', encoding="utf-8")
    with pytest.raises(ConfigError, match=r"could not be opened: .*newer version of LM-Chat"):
        _manager(folder).open("newer")
    assert _json_files(folder) == ["newer.json"]


def test_a_corrupt_session_that_cannot_be_moved_is_still_reported(folder: Path) -> None:
    (folder / f"{DAMAGED}.json").write_text("{", encoding="utf-8")
    manager = _manager(folder, _NoQuarantine(folder, ConfigError("locked")))
    with pytest.raises(ConfigError, match="could not be read: locked"):
        manager.open(DAMAGED)
    manager = _manager(folder, _NoQuarantine(folder, KeyError(f"{DAMAGED}.json")))
    with pytest.raises(ConfigError, match="no longer exists"):
        manager.open(DAMAGED)


def test_delete_another_session(folder: Path) -> None:
    manager = _manager(folder)
    manager.record(FIRST)
    other = manager.current.id
    manager.start_new()
    manager.record((Message.user("keep me"),))
    kept = manager.current
    assert manager.delete(other) is False
    assert manager.current == kept
    assert [s.id for s in manager.summaries()] == [kept.id]
    assert _json_files(folder) == [f"{kept.id}.jsonl"]


def test_delete_the_current_session_starts_a_new_one(folder: Path) -> None:
    manager = _manager(folder)
    manager.record(FIRST)
    deleted = manager.current.id
    assert manager.delete(deleted) is True
    assert manager.current.id != deleted
    assert manager.current.messages == ()
    assert manager.summaries() == ()
    assert _json_files(folder) == []
    manager.record((Message.user("fresh"),))
    assert _json_files(folder) == [f"{manager.current.id}.jsonl"]


class _Undeletable(HistoryStore):
    def delete(self, session_id: str) -> None:
        raise ConfigError(f"cannot delete {session_id}: in use")


def test_a_failed_delete_raises_and_changes_nothing(folder: Path) -> None:
    manager = _manager(folder, _Undeletable(folder))
    manager.record(FIRST)
    current = manager.current
    with pytest.raises(ConfigError, match="in use"):
        manager.delete(current.id)
    assert manager.current == current
    assert len(manager.summaries()) == 1


def test_summaries_are_newest_first_and_filtered_by_title(folder: Path) -> None:
    manager = _manager(folder)
    for prompt in ("Red cube", "Blue sphere", "red light"):
        manager.start_new()
        manager.record((Message.user(prompt),))
    assert [s.title for s in manager.summaries()] == ["red light", "Blue sphere", "Red cube"]
    assert [s.title for s in manager.summaries(" RED ")] == ["red light", "Red cube"]
    assert manager.summaries("green") == ()


def test_refresh_sees_files_written_by_another_instance(folder: Path) -> None:
    manager = _manager(folder)
    other = _manager(folder)
    other.record(FIRST)
    assert manager.summaries() == ()
    assert manager.refresh() is None
    assert [s.id for s in manager.summaries()] == [other.current.id]


# Helpers


def _summary(title: str, updated_at: float = 0.0, count: int = 1) -> SessionSummary:
    return SessionSummary("id", title, updated_at, count)


def test_filter_sessions() -> None:
    summaries = (_summary("Cube"), _summary("Sphere"))
    assert filter_sessions(summaries, "") == summaries
    assert filter_sessions(summaries, "  ") == summaries
    assert filter_sessions(summaries, "SPH") == (summaries[1],)


def test_describe_session() -> None:
    text = describe_session(_summary("Cube", 1_800_000_000.0, 1))
    assert text.startswith("Cube (")
    assert text.endswith(", 1 message)")
    assert describe_session(_summary("Cube", 1_800_000_000.0, 3)).endswith(", 3 messages)")
    assert describe_session(_summary("Odd", 1e300)) == "Odd (unknown date, 1 message)"


# No secrets


FAKE_API_KEY = "sk-lmchat-test-placeholder-not-a-real-key"


class _Factory:
    def __init__(self, provider: ChatProvider) -> None:
        self.provider = provider

    def __call__(self, config: ProviderConfig) -> ChatProvider:
        assert config.api_key == FAKE_API_KEY
        return self.provider


def _all_text(directory: Path) -> Iterator[str]:
    for root, _dirs, files in os.walk(directory):
        for name in files:
            yield Path(root, name).read_text(encoding="utf-8", errors="replace")


async def test_api_keys_and_headers_never_reach_the_history(folder: Path) -> None:
    config = ProviderConfig(
        ProviderKind.OPENAI_COMPAT,
        "http://127.0.0.1:9/v1",
        api_key=FAKE_API_KEY,
        extra_headers=(("X-Test-Header", FAKE_API_KEY),),
    )
    settings = AppSettings((ProviderProfile("P", config, default_model="m"),), "P")
    provider = FakeProvider(
        tool_round(("c1", "describe_prim", '{"path": "/World/Cube"}')), text_round("Done.")
    )
    services = await build_services(
        settings, approval=FakeGate(), scene=FakeScene(), provider_factory=_Factory(provider)
    )
    messages: list[Message] = []
    async for event in services.loop.run_turn((), Message.user("Describe the cube")):
        if isinstance(event, TurnFinished):
            messages.extend(event.new_messages)
    _manager(folder).record(messages)

    texts = list(_all_text(folder))
    assert len(texts) == 1
    assert FAKE_API_KEY not in texts[0]
    assert "X-Test-Header" not in texts[0]
    header, saved = (json.loads(line) for line in texts[0].splitlines())
    assert set(header) == {"schema_version", "id", "title", "created_at"}
    assert set(saved) == {"messages", "updated_at"}
    assert len(saved["messages"]) == len(messages) == 4
