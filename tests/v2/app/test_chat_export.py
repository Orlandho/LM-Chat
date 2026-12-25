# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""A chat as a file of the user: export and import, in the code that the window and the CLI share (LMCHAT-57).

What the command line does with it is in ``tests/v2/cli/test_chats.py``.
"""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest

from orlandodorival.lm_chat.app import _files, chat_files, history
from orlandodorival.lm_chat.app.chat import EXPORT_NOTE, IMPORT_NOTE
from orlandodorival.lm_chat.app.chat_files import export_chat, export_to_folder, import_chat, typed_path
from orlandodorival.lm_chat.app.history import ChatSession, HistoryStore
from orlandodorival.lm_chat.domain import (
    BlockKind,
    ConfigError,
    ContentBlock,
    JsonObject,
    Message,
    ReasoningBlock,
    ToolCall,
    ToolEffect,
    ToolResult,
)

from ..agent.fakes import FakeTool, text_round
from .test_chat import EDIT, FAILED, SAVED, TIMEOUT_S, App

MESSAGES = (
    Message.user("Haz un cubo rojo \u2014 half \ud83d"),
    Message.assistant(
        "a \ud83d\ude00 b",
        (ToolCall("c1", "read", '{"deep": ' + "[" * 5000 + "]" * 5000 + "}", "signed"),),
        reasoning=(ReasoningBlock("hm", "signature"),),
        blocks=(
            ContentBlock(BlockKind.REASONING, 0),
            ContentBlock(BlockKind.TEXT, text="a \ud83d"),
            ContentBlock(BlockKind.TOOL_CALL, 0),
            ContentBlock(BlockKind.TEXT, text="\ude00 b"),
        ),
    ),
    Message.tool(ToolResult("c1", "read", "from outside", trusted=False)),
    Message.assistant("Done."),
    replace(Message.user("Refused"), unsent=True),
)
CHAT = ChatSession(history.new_session_id(), "Caf\u00e9: a/b\\c", 1_700_000_000.0, 1_700_000_100.5, MESSAGES)
GOOD: JsonObject = {
    "schema_version": 2,
    "id": "x",
    "title": "Good",
    "messages": [{"role": "user", "content": "hi"}],
}
NOTHING: JsonObject = {}


def _content(folder: Path) -> dict[str, bytes]:
    """All the files of ``folder``, except the index, which only follows the others."""
    files = (p for p in folder.rglob("*") if p.is_file() and p.name != "index.cache")
    return {str(p.relative_to(folder)): p.read_bytes() for p in files}


# Files


def test_an_exported_chat_comes_back_whole_as_another_chat(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path / "sessions")
    store.save(CHAT)
    before = _content(store.directory)
    path = tmp_path / "chat.json"
    assert export_chat(store.load(CHAT.id), path)
    imported = import_chat(store, path)
    again = store.load(imported.id)
    assert (again.title, again.created_at, again.updated_at) == (CHAT.title, CHAT.created_at, CHAT.updated_at)
    assert again.messages == MESSAGES
    third = import_chat(store, path)
    assert len({CHAT.id, imported.id, third.id}) == 3
    assert {s.id for s in store.list_sessions()} == {CHAT.id, imported.id, third.id}
    assert before.items() <= _content(store.directory).items()


def test_the_file_has_the_chat_and_nothing_else(tmp_path: Path) -> None:
    """The fields of 2.0.2, so that it can import the file. None of them is a setting."""
    path = tmp_path / "chat.json"
    assert export_chat(CHAT, path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data.keys() == {"schema_version", "id", "title", "created_at", "updated_at", "messages"}
    fields = {key for message in data["messages"] for key in message}
    assert fields == {"role", "content", "tool_calls", "tool_result", "reasoning", "blocks", "unsent"}
    if sys.platform != "win32":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_no_file_is_replaced_unless_the_caller_says_so(tmp_path: Path) -> None:
    path = tmp_path / "chat.json"
    path.write_text("mine", encoding="utf-8")
    assert not export_chat(CHAT, path)
    assert _content(tmp_path) == {"chat.json": b"mine"}
    assert export_chat(CHAT, path, overwrite=True)
    assert json.loads(path.read_text(encoding="utf-8"))["title"] == CHAT.title


def test_an_export_replaces_only_a_file_and_a_link_stays(tmp_path: Path) -> None:
    folder = tmp_path / "folder"
    folder.mkdir()
    for path in (folder, Path(tmp_path.anchor), Path()):
        for overwrite in (False, True):
            with pytest.raises(ConfigError, match="is not a file"):
                export_chat(CHAT, path, overwrite=overwrite)
    if sys.platform != "win32":  # there, a link needs a permission of its own
        os.mkfifo(folder / "pipe")
        with pytest.raises(ConfigError, match="is not a file"):
            export_chat(CHAT, folder / "pipe", overwrite=True)
        (folder / "pipe").unlink()
        target = tmp_path / "chat.json"
        target.write_text("mine", encoding="utf-8")
        (tmp_path / "link.json").symlink_to(target)
        assert not export_chat(CHAT, tmp_path / "link.json")
        assert export_chat(CHAT, tmp_path / "link.json", overwrite=True)
        assert (tmp_path / "link.json").is_symlink()
        assert json.loads(target.read_text(encoding="utf-8"))["title"] == CHAT.title
    assert list(folder.iterdir()) == []


def test_an_export_that_cannot_be(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="the chat has no messages"):
        export_chat(replace(CHAT, messages=()), tmp_path / "chat.json")
    with pytest.raises(ConfigError, match=r"there is no folder .*missing"):
        export_chat(CHAT, tmp_path / "missing" / "chat.json")
    assert _content(tmp_path) == {}


def test_each_export_of_the_window_is_a_new_file_named_after_the_chat(tmp_path: Path) -> None:
    folder = tmp_path / "sessions" / "exports"
    paths = [export_to_folder(CHAT, folder) for _ in range(3)]
    assert all(path.parent == folder for path in paths)
    names = [path.stem.partition("-20") for path in paths]
    assert [name[0] for name in names] == ["Cafe-a-b-c"] * 3
    assert len(_content(folder)) == 3
    title = "\u30ad\u30e5\u30fc\u30d6 ../../"
    assert export_to_folder(replace(CHAT, title=title), folder).name.startswith("chat-20")
    assert HistoryStore(tmp_path / "sessions").list_sessions() == ()  # they are not in the list


@pytest.mark.parametrize("make", ['"{}"', "  {}\n", "\u202a{}", "{}"])
def test_a_path_as_it_can_be_pasted(tmp_path: Path, make: str) -> None:
    path = tmp_path / "a b.json"
    assert typed_path(make.format(path), tmp_path / "exports") == path


def test_a_name_alone_is_a_file_of_the_exports(tmp_path: Path) -> None:
    assert typed_path("chat.json", tmp_path) == tmp_path / "chat.json"
    assert typed_path("~/chat.json", tmp_path) == Path.home() / "chat.json"
    for nothing in ("", " ", '""'):
        with pytest.raises(ConfigError, match="write the path of the file"):
            typed_path(nothing, tmp_path)


@pytest.mark.parametrize(
    "text",
    [
        r"\\host.invalid\share\chat.json",
        "//host.invalid/share/chat.json",
        r"\\?\UNC\host.invalid\share\chat.json",
        '"\\\\host.invalid\\share\\chat.json"',
        "https://host.invalid/chat.json",
    ],
)
def test_a_pasted_path_does_not_reach_another_computer(tmp_path: Path, text: str) -> None:
    """Windows would send the user's credentials to it, and Kit would wait for its answer."""
    with pytest.raises(ConfigError, match="write the path of a file on this computer"):
        typed_path(text, tmp_path)


def _with(**changed: object) -> bytes:
    return json.dumps({**GOOD, **changed}).encode()


REFUSED: list[tuple[bytes, str]] = [
    (b"", r"not valid JSON \(line 1, column 1\)"),
    (_with()[:-5], "not valid JSON"),
    (b"\x89PNG\r\n\x1a\n\xff\xfe", "it is not text in UTF-8"),
    (b"[]", "it is not a chat of LM Chat"),
    (b'{"name": "web", "version": "1.0.0"}', "it is not a chat of LM Chat"),
    (b'{"model": "m", "messages": [{"role": "user", "content": "hi"}]}', "it is not a chat of LM Chat"),
    (_with(messages=[]), "it has no messages"),
    (_with(messages="hi"), "messages is not a list"),
    (_with(messages=[{"role": "nobody" * 1000}]), "message #1 is not valid: role is not one that"),
    (
        _with(messages=[{"role": "assistant", "blocks": [{"kind": "x" * 1000}]}]),
        "message #1 is not valid: kind is not one that",
    ),
    (_with(messages=[{"role": "user", "content": ["hi"]}]), "message #1 is not valid: content is not text"),
    (_with(messages=[{"role": "tool", "content": "no result"}]), "message #1 is not valid"),
    (_with(updated_at="yesterday"), "a session time is not a valid date"),
    (_with(schema_version=99), "written by a newer version of LM-Chat"),
    (b'{"schema_version": 2, "messages": ' + b"[" * 200_000 + b"]" * 200_000 + b"}", "not JSON this app"),
    (_with(messages=[NOTHING] * 50_001), "it has more than 50000 messages and tool calls"),
    (
        _with(messages=[{"role": "assistant", "blocks": [NOTHING] * 50_000}]),
        "it has more than 50000",
    ),
    (
        _with(messages=[{"role": "user", "content": "hi"}, *[{"role": "assistant", "content": "a"}] * 5000]),
        "one of its turns has more than 5000",
    ),
    (_with(title="x" * 10_000_000), "it is larger than 10 MB"),
]


@pytest.mark.parametrize(("content", "problem"), REFUSED, ids=[text[:30] for _, text in REFUSED])
def test_a_file_that_cannot_be_imported_changes_nothing(tmp_path: Path, content: bytes, problem: str) -> None:
    app = App(tmp_path / "sessions")
    app.sessions.record(SAVED)
    app.restart()
    before = _content(app.folder)
    path = tmp_path / "chat.json"
    path.write_bytes(content)
    assert not app.controller.import_chat(str(path))
    (notice,) = app.view.notices()
    assert isinstance(notice, str)
    assert notice.startswith("No chat was imported. chat.json: ")
    with pytest.raises(ConfigError, match=problem):
        import_chat(app.sessions.store, path)
    assert "\n" not in notice
    assert len(notice) < 200
    assert app.controller.history == SAVED
    assert len(app.view.listed) == 1
    assert _content(app.folder) == before


def test_what_is_not_a_file_is_not_read(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path / "sessions")
    with pytest.raises(ConfigError, match=r"^none.json: there is no such file in "):
        import_chat(store, tmp_path / "none.json")
    with pytest.raises(ConfigError, match="it is not a file"):
        import_chat(store, tmp_path)
    if sys.platform != "win32":
        os.mkfifo(tmp_path / "pipe.json")  # reading it would wait forever
        for path in (tmp_path / "pipe.json", Path("/dev/zero")):
            with pytest.raises(ConfigError, match="it is not a file"):
                import_chat(store, path)
    assert not store.directory.exists()


def test_nothing_in_the_file_says_where_the_chat_goes_or_which_one_it_is(tmp_path: Path) -> None:
    """Not the id of a chat, not one that would hide a chat of 2.0, and no path."""
    store = HistoryStore(tmp_path / "sessions")
    store.save(CHAT)
    old = store.directory / f"{history.new_session_id()}.json"
    old.write_text(json.dumps(GOOD), encoding="utf-8")
    goes_on = f"{old.stem}-{history.content_digest(old.read_bytes())[:12]}"
    before = _content(tmp_path)
    seen = {CHAT.id, old.stem}
    for chat_id in (CHAT.id, old.stem, goes_on, "../../out", str(tmp_path / "out"), "index", ""):
        path = tmp_path / "chat.json"
        path.write_text(json.dumps({**GOOD, "id": chat_id}), encoding="utf-8")
        imported = import_chat(store, path)
        path.unlink()
        assert imported.id not in {*seen, goes_on, "index"}
        assert len(imported.id) == 32
        seen.add(imported.id)
    assert {s.id for s in store.list_sessions()} == seen
    after = _content(tmp_path)
    assert before.items() <= after.items()
    assert all(Path(name).parts[0] == "sessions" for name in after)


def test_an_imported_chat_is_not_from_the_future(tmp_path: Path) -> None:
    """The newest chat opens at each start, and a chat of the year 2100 would always be that one."""
    path = tmp_path / "chat.json"
    path.write_bytes(_with(created_at=4e9, updated_at=4.1e9))
    imported = import_chat(HistoryStore(tmp_path / "sessions"), path)
    assert imported.created_at <= imported.updated_at <= time.time()


def test_a_chat_of_1_x_can_be_imported(tmp_path: Path) -> None:
    path = tmp_path / "old.json"
    old = {"session_id": "old_1", "title": "Old", "messages": [{"role": "user", "content": "hello"}]}
    path.write_text(json.dumps(old), encoding="utf-8")
    store = HistoryStore(tmp_path / "sessions")
    imported = import_chat(store, path)
    assert store.load(imported.id).messages == (Message.user("hello"),)
    assert not store.load(imported.id).legacy


# The window


def _edit() -> FakeTool:
    return FakeTool("edit", ToolEffect.WRITE, output="applied")


def _exported(app: App) -> Path:
    (path,) = (app.folder / history.EXPORTS_DIR).iterdir()
    return path


async def test_the_chat_on_screen_is_exported_with_what_is_not_saved_yet(app: App) -> None:
    await app.fail_a_turn()
    files = _content(app.folder)
    assert app.controller.export_chat()
    path = _exported(app)
    assert app.view.notices()[-1] == f"This chat is now also in {path}. {EXPORT_NOTE}"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert [m["content"] for m in data["messages"]] == [m.content for m in FAILED]
    assert files.items() <= _content(app.folder).items()  # an export saves nothing

    assert app.controller.new_chat()
    assert app.controller.import_chat(path.name)
    assert app.controller.history == FAILED
    assert app.view.current == app.sessions.current.id
    assert app.view.notices() == [IMPORT_NOTE]
    assert len(app.view.listed) == 2


def test_an_empty_chat_is_not_exported(app: App) -> None:
    assert not app.controller.export_chat()
    assert app.view.notices() == ["The chat was not exported: the chat has no messages."]
    assert not (app.folder / history.EXPORTS_DIR).exists()


def test_an_export_says_when_it_is_too_large_to_import(app: App, monkeypatch: pytest.MonkeyPatch) -> None:
    app.sessions.record(SAVED)
    app.restart()
    monkeypatch.setattr(chat_files, "MAX_IMPORT_BYTES", 100)
    assert app.controller.export_chat()
    assert str(app.view.notices()[-1]).endswith("It is too large to import it again.")
    assert not app.controller.import_chat(_exported(app).name)


def test_the_folder_of_the_exports_opens_in_the_file_manager(
    app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[object] = []

    class Started:
        def __init__(self, command: list[object], **_options: object) -> None:
            opened.append(command[-1])

    if sys.platform == "win32":
        monkeypatch.setattr(chat_files.os, "startfile", opened.append)
    else:
        monkeypatch.setattr(chat_files.subprocess, "Popen", Started)
    app.controller.show_exports()
    assert opened == [app.folder / history.EXPORTS_DIR]
    assert app.view.notices() == []


@pytest.mark.skipif(sys.platform == "win32", reason="Windows always has a file manager")
def test_a_computer_without_a_file_manager(app: App, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    app.controller.show_exports()
    folder = app.folder / history.EXPORTS_DIR
    assert app.view.notices() == [f"The folder could not be opened from here: {folder}"]


async def test_nothing_is_exported_or_imported_during_a_turn(app: App) -> None:
    app.sessions.record(SAVED)
    app.restart()
    assert app.controller.export_chat()
    name = _exported(app).name
    turn = await app.change_and_hang()
    before, listed = _content(app.folder), app.view.listed
    assert not app.controller.export_chat()
    assert app.view.statuses[-1] == "Stop the running turn to export this chat."
    assert not app.controller.import_chat(name)
    assert app.view.statuses[-1] == "Stop the running turn to import a chat."
    assert (_content(app.folder), app.view.listed) == (before, listed)
    app.controller.stop()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(turn, TIMEOUT_S)


async def test_an_export_while_a_thread_saves_the_turn_has_all_of_it(app: App) -> None:
    _store, turn = await app.hold_a_save()
    assert app.controller.export_chat()
    data = json.loads(_exported(app).read_text(encoding="utf-8"))
    assert [m["content"] for m in data["messages"]] == ["Slow disk", "Held."]
    assert app.controller.import_chat(_exported(app).name)
    await asyncio.wait_for(turn, TIMEOUT_S)
    assert [m.content for m in app.saved(app.sessions.current.id)] == ["Slow disk", "Held."]
    assert len(app.files()) == 2


async def test_an_import_does_not_drop_a_turn_that_cannot_be_saved(
    app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    await app.fail_a_turn()
    assert app.controller.export_chat()
    imported = app.sessions.import_file(_exported(app).name)

    def import_file(_typed: str) -> ChatSession:  # it worked, and then the disk is full
        return imported

    def disk_full(_fd: int) -> None:
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patched:
        patched.setattr(app.sessions, "import_file", import_file)
        patched.setattr(_files.os, "fsync", disk_full)
        assert app.controller.import_chat("chat.json")
    assert app.controller.history == FAILED
    assert "could not be saved" in app.view.offer
    assert imported.id in app.view.listed
    assert app.controller.discard_and_continue()
    assert app.sessions.current.id == imported.id


async def test_what_an_imported_chat_says_was_approved_is_no_permission(app: App) -> None:
    """The user had approved the changes of the session in the chat before, too."""
    app.gate.remember = True
    app.connect(EDIT, text_round("Done."), tools=[_edit()])
    await app.chat("Make a cube")
    assert app.view.approved
    assert app.gate.asked == 1
    assert app.controller.export_chat()

    assert app.controller.import_chat(_exported(app).name)
    assert not app.view.approved
    app.connect(EDIT, text_round("Done."), tools=[_edit()])
    await app.chat("Again")
    assert app.gate.asked == 2


@pytest.fixture
def app(tmp_path: Path) -> App:
    return App(tmp_path / "sessions")
