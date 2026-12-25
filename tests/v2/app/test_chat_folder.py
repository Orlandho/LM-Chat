# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""A folder of chats that others use too, that has many chats, or whose files somebody edited (LMCHAT-48).

That two apps never write over each other is in ``test_chat_files.py``.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from pathlib import Path

import pytest

from orlandodorival.lm_chat.app import history, sessions
from orlandodorival.lm_chat.app._chat_index import INDEX_NAME
from orlandodorival.lm_chat.app.history import QUARANTINE_DIR, ChatSession, HistoryStore, is_own_file
from orlandodorival.lm_chat.app.provider_keys import ProviderKeys
from orlandodorival.lm_chat.app.sessions import SessionManager
from orlandodorival.lm_chat.app.settings import SettingsStore, default_settings
from orlandodorival.lm_chat.domain import (
    BlockKind,
    ConfigError,
    ContentBlock,
    JsonObject,
    JsonValue,
    Message,
    Role,
    ToolCall,
    ToolResult,
)

from ..agent.fakes import text_round
from .test_chat import TIMEOUT_S, App

TURN = (Message.user("Make a cube"), Message.assistant("Done."))
OF_OTHERS = {
    "package.json": '{"name": "web", "version": "1.0.0"}',
    "tsconfig.json": '{\n  // a comment\n  "strict": true,\n}',
    "list.json": "[1, 2]",
    "empty.json": "",
    "request.json": '{"model": "m", "messages": [{"role": "user", "content": "hi"}]}',
    "schema.json": '{"schema_version": 2, "fields": []}',
    "0123456789abcdef0123456789abcdef.json": '{"loss": 0.1}',
    "train.jsonl": '[1, 2]\n{"x": 1}\n',
    "events.jsonl": '{"time": 1}\n{"time": 2}\n',
    "fedcba9876543210fedcba9876543210.jsonl": '{"step": 1}\n',
    ".package.json.123.tmp": "{",
    ".settings.json.123.tmp": "{",
    ".download.tmp": "half",
}


def _old(path: Path, seconds: float = 3600) -> None:
    then = time.time() - seconds
    os.utime(path, (then, then))


# Files of other programs


def test_files_of_other_programs_are_not_listed_moved_or_deleted(tmp_path: Path) -> None:
    """Also the settings of LM Chat, for who has both in one folder, as in a container."""
    settings = SettingsStore(tmp_path / "settings.json")
    settings.change(lambda _now: default_settings())
    ProviderKeys(settings).save(default_settings().profile(), "sk-not-a-real-key")
    for name, text in OF_OTHERS.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    before = {path: path.read_bytes() for path in tmp_path.iterdir() if path.is_file()}
    for path in before:
        _old(path)

    manager = SessionManager(HistoryStore(tmp_path))
    assert manager.restore_latest() is None
    assert manager.summaries() == ()
    manager.record(TURN)
    assert manager.refresh() is None
    assert [s.id for s in manager.summaries()] == [manager.current.id]
    for path in before:
        with pytest.raises(ConfigError, match="no longer exists"):
            manager.open(path.stem)

    assert {path: path.read_bytes() for path in before} == before
    assert not (tmp_path / QUARANTINE_DIR).exists()


def test_a_long_file_of_another_program_is_not_read_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "events.jsonl").write_text('{"time": 1}\n' * 1000, encoding="utf-8")
    (tmp_path / "scene.json").write_text(json.dumps({"points": [0.5] * 5000}), encoding="utf-8")
    read: list[str] = []

    def note(path: Path) -> bytes:
        read.append(path.name)
        return b""

    monkeypatch.setattr(Path, "read_bytes", note)
    assert HistoryStore(tmp_path).scan() == history.SessionScan(())
    assert set(read) <= {INDEX_NAME}


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("my chat.json", ""),  # not a name that a chat can have: nobody looks at it
        ("copy.json", '{"schema_version": 2, "messages": [{"role": "nobody"}]}'),
        ("copy.json", '{"schema_version": 2, "messages": ['),
        ("copy.jsonl", '{"schema_version": 3, "id": "x\n'),
    ],
)
def test_a_damaged_file_with_a_name_that_is_not_ours_stays(tmp_path: Path, name: str, text: str) -> None:
    """It can be of anybody. If its start looks like a chat, a notice names it."""
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    manager = SessionManager(HistoryStore(tmp_path))
    notice = manager.restore_latest()
    skipped = f"1 chat history file could not be read and was skipped: {name}."
    assert notice == (None if " " in name else skipped)
    with pytest.raises(ConfigError, match=r"no longer exists" if " " in name else "could not be opened"):
        manager.open(path.stem)
    assert path.read_text(encoding="utf-8") == text


def test_a_copy_of_a_chat_with_another_name_is_a_chat(tmp_path: Path) -> None:
    manager = SessionManager(HistoryStore(tmp_path))
    manager.record(TURN)
    path = tmp_path / f"{manager.current.id}.jsonl"
    path.rename(tmp_path / "about-cubes.jsonl")
    again = SessionManager(HistoryStore(tmp_path))
    assert again.restore_latest() is None
    assert (again.current.id, again.current.messages) == ("about-cubes", TURN)


def test_the_names_that_lm_chat_gives(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path)
    old: JsonObject = {"schema_version": 2, "title": "Old", "messages": []}
    first = history.new_session_id()
    (tmp_path / f"{first}.json").write_text(json.dumps(old), encoding="utf-8")
    gone_on = store.save(store.load(first))
    assert gone_on.id != first
    assert is_own_file(f"{gone_on.id}.jsonl")
    assert is_own_file(f"{first}.json")
    assert not any(is_own_file(name) for name in (first, f"{first}.txt", f"{first}x.json", "chat.json"))


def test_only_temporary_files_of_lm_chat_are_deleted(tmp_path: Path) -> None:
    chat, unique = history.new_session_id(), history.new_session_id()
    ours = [f".{chat}.json.12.tmp", f".{chat}.jsonl.12.{unique}.tmp", f".{INDEX_NAME}.12.{unique}.tmp"]
    others = [".notes.json.12.tmp", ".x.json.tmp", f".{chat}.txt.12.tmp"]
    for name in (*ours, *others):
        (tmp_path / name).write_text("{", encoding="utf-8")
        _old(tmp_path / name)
    SessionManager(HistoryStore(tmp_path)).restore_latest()
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_file()) == sorted(others)


# Many chats


def _chats(folder: Path, count: int) -> list[str]:
    """``count`` chats that no index knows, the newest one last. Returns their ids."""
    store = HistoryStore(folder)
    ids: list[str] = []
    for number in range(count):
        at = 1_700_000_000.0 + number
        chat = store.save(ChatSession(history.new_session_id(), f"Chat {number}", at, at, TURN))
        os.utime(folder / f"{chat.id}.jsonl", (at, at))
        ids.append(chat.id)
    return ids


async def test_a_start_reads_the_newest_chat_and_a_thread_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = _chats(tmp_path, 8)
    monkeypatch.setattr(sessions, "START_SCAN_S", 0.0)
    here: list[str] = []
    there: list[str] = []
    read = Path.read_bytes

    def note(path: Path) -> bytes:
        (here if threading.current_thread() is threading.main_thread() else there).append(path.stem)
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", note)
    app = App(tmp_path)
    (listing,) = asyncio.all_tasks() - {asyncio.current_task()}
    app.controller.refresh_sessions()  # an impatient click does not read them here
    assert app.view.current == ids[-1]
    assert app.controller.history == TURN
    assert app.view.listed == (ids[-1],)
    assert app.sessions.incomplete
    assert set(here) == {"index", ids[-1]}

    here.clear()
    app.connect(text_round("Hello."))
    await app.chat("The user does not wait")
    await asyncio.wait_for(listing, TIMEOUT_S)
    assert app.view.listed == tuple(reversed(ids))
    assert not app.sessions.incomplete
    assert set(ids[:-1]) <= set(there)
    assert set(here) <= {"index", ids[-1]}
    assert app.view.notices() == []

    app.restart()  # the index knows them now
    assert app.view.listed == tuple(reversed(ids))
    assert not app.sessions.incomplete


async def test_closing_while_a_thread_reads_the_older_chats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _chats(tmp_path, 3)
    monkeypatch.setattr(sessions, "START_SCAN_S", 0.0)
    app = App(tmp_path)
    listed = app.view.listed
    app.controller.close()
    (listing,) = asyncio.all_tasks() - {asyncio.current_task()}
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(listing, TIMEOUT_S)
    assert app.view.listed == listed


def test_a_chat_of_2_0_whose_new_file_was_not_read_yet_is_not_listed_twice(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path)
    old: JsonObject = {"schema_version": 2, "title": "Old", "messages": []}
    first = history.new_session_id()
    (tmp_path / f"{first}.json").write_text(json.dumps(old), encoding="utf-8")
    gone_on = store.save(store.load(first))
    _old(tmp_path / f"{gone_on.id}.jsonl")  # read after the old one
    scan = store.scan(0.0)
    assert (scan.sessions, scan.unread) == ((), 1)
    assert [s.id for s in store.scan().sessions] == [gone_on.id]


# Files edited by hand


def _write(folder: Path, *messages: JsonObject) -> Path:
    data: dict[str, JsonValue] = {"schema_version": 2, "title": "Edited", "messages": [*messages]}
    path = folder / f"{history.new_session_id()}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


NOT_TEXT: list[tuple[JsonObject, str]] = [
    ({"role": "user", "content": [{"type": "text", "text": "hi"}]}, "content"),
    ({"role": "user", "content": 5}, "content"),
    ({"role": "assistant", "tool_calls": [{"id": 1, "name": "x"}]}, "id"),
    ({"role": "assistant", "tool_calls": [{"id": "1", "arguments_json": {}}]}, "arguments_json"),
    ({"role": "tool", "tool_result": {"call_id": "1", "content": {"a": 1}}}, "content"),
    ({"role": "assistant", "reasoning": [{"text": ["hm"]}]}, "text"),
]


@pytest.mark.parametrize(("message", "field"), NOT_TEXT)
def test_content_that_is_not_text_is_a_damaged_chat_and_nothing_is_dropped(
    tmp_path: Path, message: JsonObject, field: str
) -> None:
    """It was read as an empty text before, without a word, and the next save would have lost it."""
    _chats(tmp_path, 1)
    path = _write(tmp_path, message)
    written = path.read_bytes()
    with pytest.raises(ConfigError, match=f"message #1 is not valid: {field} is not text"):
        HistoryStore(tmp_path).load(path.stem)
    manager = SessionManager(HistoryStore(tmp_path))
    assert "was moved to" in (manager.restore_latest() or "")
    assert [s.title for s in manager.summaries()] == ["Chat 0"]
    (moved,) = (tmp_path / QUARANTINE_DIR).iterdir()
    assert moved.read_bytes() == written


async def test_a_chat_without_the_pairs_of_its_calls_opens_and_goes_on(tmp_path: Path) -> None:
    """The file stays as it is. Only the request has what every API asks for."""
    path = _write(
        tmp_path,
        {"role": "tool", "tool_result": {"call_id": "gone", "tool_name": "read", "content": "alone"}},
        {"role": "user", "content": ""},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "read"}]},
        {"role": "user", "content": "And?"},
    )
    app = App(tmp_path)
    assert app.view.listed == (path.stem,)
    assert app.view.notices() == []
    shown = app.controller.history
    provider = app.connect(text_round("Good."))
    await app.chat("Go on")

    assert app.controller.history == (*shown, Message.user("Go on"), Message.assistant("Good."))
    assert app.saved(app.sessions.current.id) == app.controller.history
    sent = provider.requests[0].messages[1:]
    assert [m.role for m in sent] == [Role.USER, Role.ASSISTANT, Role.TOOL, Role.USER, Role.USER]
    assert "no text" in sent[0].content
    result = sent[2].tool_result
    assert result is not None
    assert (result.call_id, result.is_error) == ("c1", True)
    assert "nobody knows whether it ran" in result.content


# Halves of a character


HALVES = Message.assistant(
    "a \ud83d\ude00 b",
    (ToolCall("c1", "read", "{}"),),
    blocks=(
        ContentBlock(BlockKind.TEXT, text="a \ud83d"),
        ContentBlock(BlockKind.TOOL_CALL, 0),
        ContentBlock(BlockKind.TEXT, text="\ude00 b"),
    ),
)
SPLIT = (
    Message.user("half \ud83d"),
    HALVES,
    Message.tool(ToolResult("c1", "read", "\ude00\ud83d")),
    Message.assistant("Done."),
)


def test_a_pair_split_between_two_blocks_is_saved_and_opened(tmp_path: Path) -> None:
    """In ``content`` the halves follow each other, so JSON makes one character of them."""
    manager = SessionManager(HistoryStore(tmp_path))
    manager.record(SPLIT)
    again = SessionManager(HistoryStore(tmp_path))
    assert again.restore_latest() is None
    assert again.current.messages == SPLIT
    again.record((*SPLIT, *TURN))
    assert SessionManager(HistoryStore(tmp_path)).open(again.current.id).messages == (*SPLIT, *TURN)
    assert not (tmp_path / QUARANTINE_DIR).exists()


def test_blocks_with_another_text_are_still_refused(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        {"role": "assistant", "content": "\U0001f600", "blocks": [{"kind": "text", "text": "\ud83d"}]},
    )
    with pytest.raises(ConfigError, match="must join to content"):
        HistoryStore(tmp_path).load(path.stem)
