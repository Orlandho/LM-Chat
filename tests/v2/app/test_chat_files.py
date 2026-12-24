# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The files of saved chats: one line for each save, cut saves, chats of 2.0, and the index of the list."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest

from orlandodorival.lm_chat.app import _files
from orlandodorival.lm_chat.app._chat_index import INDEX_NAME
from orlandodorival.lm_chat.app.history import (
    QUARANTINE_DIR,
    ChatSession,
    CorruptFileError,
    HistoryStore,
    NotReplaced,
    SessionScan,
)
from orlandodorival.lm_chat.app.sessions import SessionManager
from orlandodorival.lm_chat.domain import (
    BlockKind,
    ConfigError,
    ContentBlock,
    JsonObject,
    Message,
    ReasoningBlock,
    ToolCall,
    ToolResult,
)

from ..package_scan import EXT_ROOT

TURNS = tuple((Message.user(f"Question {n}"), Message.assistant(f"Answer {n}.")) for n in range(6))


def _chat(turns: int) -> tuple[Message, ...]:
    return tuple(message for turn in TURNS[:turns] for message in turn)


def _names(folder: Path) -> list[str]:
    """The chat files of ``folder``."""
    return sorted(p.name for p in folder.iterdir() if p.suffix in (".json", ".jsonl"))


def _saved_chat(folder: Path, turns: int) -> Path:
    """The file of a chat that was saved after each of ``turns`` turns."""
    manager = SessionManager(HistoryStore(folder))
    for turn in range(1, turns + 1):
        manager.record(_chat(turn))
    return folder / f"{manager.current.id}.jsonl"


def _settle(folder: Path) -> None:
    """Give every chat file an old time, so that the index can note it."""
    then = time.time() - 3600
    for path in folder.iterdir():
        if path.suffix in (".json", ".jsonl"):
            os.utime(path, (then, then))


class _Reads:
    """The names of the files that were read whole."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.names: list[str] = []
        read = Path.read_bytes

        def note(path: Path) -> bytes:
            self.names.append(path.name)
            return read(path)

        monkeypatch.setattr(Path, "read_bytes", note)

    def of_a_scan(self, folder: Path) -> tuple[SessionScan, list[str]]:
        self.names.clear()
        scan = HistoryStore(folder).scan()
        return scan, sorted(name for name in self.names if name != INDEX_NAME)


# One line for each save


def test_a_save_adds_one_line_with_what_the_turn_added(tmp_path: Path) -> None:
    manager = SessionManager(HistoryStore(tmp_path))
    manager.record(_chat(1))
    path = tmp_path / f"{manager.current.id}.jsonl"
    for turn in range(2, 5):
        before = path.read_bytes()
        manager.record(_chat(turn))
        after = path.read_bytes()
        assert after.startswith(before)
        added = after[len(before) :]
        assert added.count(b"\n") == 1
        assert added.endswith(b"\n")
        saved = json.loads(added)
        assert [m["content"] for m in saved["messages"]] == [m.content for m in TURNS[turn - 1]]
        assert saved["updated_at"] == manager.current.updated_at
        assert HistoryStore(tmp_path).load(path.stem) == manager.current
    assert json.loads(path.read_bytes().split(b"\n")[0]) == {
        "schema_version": 3,
        "id": path.stem,
        "title": "Question 0",
        "created_at": manager.current.created_at,
    }


def test_a_save_neither_reads_nor_writes_the_whole_chat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _saved_chat(tmp_path, 1)
    manager = SessionManager(HistoryStore(tmp_path))
    manager.restore_latest()
    reads = _Reads(monkeypatch)

    def replaced(_src: object, _dst: object) -> None:
        raise AssertionError("the whole chat was written again")

    monkeypatch.setattr(_files.os, "replace", replaced)
    manager.record(_chat(2))
    manager.record_at_exit(_chat(3))
    assert reads.names == []
    assert HistoryStore(tmp_path).load(path.stem).messages == _chat(3)


def test_a_later_save_can_set_the_title(tmp_path: Path) -> None:
    manager = SessionManager(HistoryStore(tmp_path))
    manager.record((Message.user(" "), Message.assistant("?")))
    before = (tmp_path / f"{manager.current.id}.jsonl").read_bytes()
    manager.record((Message.user(" "), Message.assistant("?"), Message.user("A cube")))
    assert (tmp_path / f"{manager.current.id}.jsonl").read_bytes().startswith(before)
    again = SessionManager(HistoryStore(tmp_path))
    again.restore_latest()
    assert again.current == manager.current
    assert again.current.title == "A cube"


def test_messages_that_are_not_an_addition_replace_the_file(tmp_path: Path) -> None:
    path = _saved_chat(tmp_path, 3)
    manager = SessionManager(HistoryStore(tmp_path))
    manager.open(path.stem)
    for messages in (_chat(1), (*_chat(1), Message.user("Other")), ()):
        manager.record(messages)
        assert _names(tmp_path) == [path.name]
        assert HistoryStore(tmp_path).load(path.stem).messages == messages


def test_line_separators_of_unicode_and_half_characters_do_not_split_a_line(tmp_path: Path) -> None:
    messages = (Message.user("a\u2028b\u2029c\x85d\r\ne\x1ef"), Message.assistant("half \ud83d"), *_chat(1))
    manager = SessionManager(HistoryStore(tmp_path))
    manager.record(messages[:1])
    manager.record(messages)
    assert HistoryStore(tmp_path).load(manager.current.id).messages == messages


# Saves that were cut


def test_a_file_cut_at_any_byte_of_its_last_save_has_the_saves_before_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = _saved_chat(tmp_path, 3)
    whole = path.read_bytes()
    last = whole.rindex(b"\n", 0, -1) + 1
    for size in range(last, len(whole)):
        path.write_bytes(whole[:size])
        caplog.clear()
        store = HistoryStore(tmp_path)
        session = store.load(path.stem)
        assert session.messages == _chat(2)
        assert ("was cut" in caplog.text) == (size > last)
        assert store.scan().corrupt == ()
        if size % 20 == 0 or size in (last, last + 1, len(whole) - 1):  # each save waits for the disk
            manager = SessionManager(HistoryStore(tmp_path))
            manager.open(path.stem)
            manager.record(_chat(4))
            assert _names(tmp_path) == [path.name]
            caplog.clear()
            assert HistoryStore(tmp_path).load(path.stem).messages == _chat(4)
            assert "was cut" not in caplog.text


@pytest.mark.parametrize("line", [b"\0" * 40, b'{"messages": [{"role": "us\0\0\0\0"}]}', b"[]", b""])
def test_a_last_line_that_is_not_an_object_is_a_cut_save(tmp_path: Path, line: bytes) -> None:
    """After a power cut a file can have its new size and not all of its content."""
    path = _saved_chat(tmp_path, 2)
    path.write_bytes(path.read_bytes() + line + b"\n")
    manager = SessionManager(HistoryStore(tmp_path))
    assert manager.restore_latest() is None
    assert manager.current.messages == _chat(2)
    manager.record_at_exit(_chat(3))
    assert _names(tmp_path) == [path.name]
    assert HistoryStore(tmp_path).load(path.stem).messages == _chat(3)


@pytest.mark.parametrize(
    ("line", "text", "problem"),
    [
        (1, b"{nope", "is not valid JSON (line 1)"),
        (2, b"{nope", "is not valid JSON (line 2)"),
        (2, b'{"messages": [{"role": "nobody"}]}', ": message #1 is not valid"),
        (3, b'{"messages": [{"role": "tool"}]}', ": message #3 is not valid"),
        (3, b'{"messages": "text"}', ": messages is not a list"),
        (3, b'{"messages": [], "updated_at": 1e400}', ": a session time is not a valid date"),
    ],
)
def test_any_other_bad_line_is_a_corrupt_file(tmp_path: Path, line: int, text: bytes, problem: str) -> None:
    path = _saved_chat(tmp_path, 3)
    lines = path.read_bytes().split(b"\n")
    lines[line - 1] = text
    path.write_bytes(b"\n".join(lines))
    with pytest.raises(CorruptFileError) as error:
        HistoryStore(tmp_path).load(path.stem)
    assert problem in str(error.value)
    assert error.value.file_name == path.name
    notice = SessionManager(HistoryStore(tmp_path)).restore_latest()
    assert notice is not None
    moved = list((tmp_path / QUARANTINE_DIR).iterdir())
    assert [p.suffix for p in moved] == [".jsonl"]
    assert moved[0].read_bytes() == b"\n".join(lines)
    assert _names(tmp_path) == []


def test_a_file_that_is_not_ours_or_is_newer_stays_where_it_is(tmp_path: Path) -> None:
    (tmp_path / "newer.jsonl").write_text('{"schema_version": 4}\n?\n', encoding="utf-8")
    (tmp_path / "notes.jsonl").write_text('{"note": 1}\n', encoding="utf-8")
    store = HistoryStore(tmp_path)
    assert store.scan() == SessionScan((), unreadable=("newer.jsonl", "notes.jsonl"))
    with pytest.raises(ConfigError, match="newer version of LM-Chat") as error:
        store.load("newer")
    assert not isinstance(error.value, CorruptFileError)


def _python(code: str, *arguments: object) -> subprocess.Popen[str]:
    """Another process that can import LM Chat."""
    return subprocess.Popen(
        [sys.executable, "-c", code, *map(str, arguments)],
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(EXT_ROOT), *filter(None, sys.path)])},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )


KILLED = """
import os, sys, time
from pathlib import Path
from orlandodorival.lm_chat.app import _files
from orlandodorival.lm_chat.app.history import HistoryStore
from orlandodorival.lm_chat.app.sessions import SessionManager
from orlandodorival.lm_chat.domain import Message

manager = SessionManager(HistoryStore(Path(sys.argv[1])))
manager.restore_latest()
write = _files.os.fsync

def in_the_middle(fd):
    size = os.fstat(fd).st_size
    os.ftruncate(fd, size - 20)  # as if the last bytes had not reached the disk yet
    write(fd)
    print("in the middle", flush=True)
    time.sleep(600)

_files.os.fsync = in_the_middle
manager.record((*manager.current.messages, Message.user("Lost"), Message.assistant("x" * 100_000)))
"""


@pytest.mark.parametrize("of_2_0", [False, True])
def test_a_process_killed_while_it_saves_leaves_the_chat_as_it_was(tmp_path: Path, of_2_0: bool) -> None:
    if of_2_0:  # the save that writes the whole chat to a new file
        path = _chat_of_2_0(tmp_path)
        before = CHAT_OF_2_0
    else:
        path = _saved_chat(tmp_path, 2)
        before = _chat(2)
    size = path.stat().st_size
    process = _python(KILLED, tmp_path)
    assert process.stdout is not None
    try:
        assert process.stdout.readline() == "in the middle\n"
    finally:
        process.kill()
        process.communicate()
    if of_2_0:
        assert path.stat().st_size == size
        assert len(list(tmp_path.glob("*.tmp"))) == 1
    else:
        assert path.stat().st_size > size + 90_000  # a good part of the save is there

    manager = SessionManager(HistoryStore(tmp_path))
    assert manager.restore_latest() is None
    assert manager.current.messages == before
    assert len(manager.summaries()) == 1
    after = (*before, *_chat(1))
    manager.record(after)
    again = SessionManager(HistoryStore(tmp_path))
    assert again.restore_latest() is None
    assert again.current.messages == after
    assert len(again.summaries()) == 1


# Another host on the same chat


def test_who_saves_second_goes_on_in_its_own_file(tmp_path: Path) -> None:
    path = _saved_chat(tmp_path, 1)
    first, second = SessionManager(HistoryStore(tmp_path)), SessionManager(HistoryStore(tmp_path))
    first.restore_latest()
    second.restore_latest()
    first.record(_chat(2))
    theirs = (*_chat(1), Message.user("Other"), Message.assistant("Yes."))
    assert second.record_after_turn(theirs) is None
    assert second.current.id != first.current.id == path.stem
    first.record(_chat(3))
    second.record((*theirs, *TURNS[4]))
    assert len(_names(tmp_path)) == 2  # one more file, not one for each save
    store = HistoryStore(tmp_path)
    assert store.load(first.current.id).messages == _chat(3)
    assert store.load(second.current.id).messages == (*theirs, *TURNS[4])
    assert {s.id for s in second.summaries()} == {first.current.id, second.current.id}


HOST = """
import sys
from pathlib import Path
from orlandodorival.lm_chat.app.history import HistoryStore
from orlandodorival.lm_chat.app.sessions import SessionManager
from orlandodorival.lm_chat.domain import Message

manager = SessionManager(HistoryStore(Path(sys.argv[1])))
for line in sys.stdin:
    opened = manager.open(line.strip()).messages
    print("ready", flush=True)
    sys.stdin.readline()
    for turn in range(3):
        opened = (*opened, Message.user(f"{sys.argv[2]} {turn}"))
        manager.record(opened)
    print("done", flush=True)
"""


def test_two_processes_that_save_the_same_chat_at_once_lose_nothing(tmp_path: Path) -> None:
    ids = [_saved_chat(tmp_path, 1).stem for _ in range(12)]
    hosts = [_python(HOST, tmp_path, name) for name in ("one", "two")]
    try:
        for session_id in ids:
            for text, answer in ((session_id, "ready\n"), ("go", "done\n")):
                for host in hosts:
                    assert host.stdin is not None
                    host.stdin.write(f"{text}\n")
                    host.stdin.flush()
                assert [host.stdout.readline() for host in hosts if host.stdout is not None] == [answer] * 2
    finally:
        for host in hosts:
            host.communicate()
    scan = HistoryStore(tmp_path).scan()
    assert (scan.corrupt, scan.unreadable) == ((), ())
    chats = [HistoryStore(tmp_path).load(s.id).messages for s in scan.sessions]
    for name in ("one", "two"):
        whole = (*_chat(1), *(Message.user(f"{name} {turn}") for turn in range(3)))
        assert chats.count(whole) == len(ids)


def test_a_turn_ends_after_another_host_deleted_the_chat(tmp_path: Path) -> None:
    path = _saved_chat(tmp_path, 1)
    manager = SessionManager(HistoryStore(tmp_path))
    manager.restore_latest()
    HistoryStore(tmp_path).delete(path.stem)
    manager.record(_chat(2))
    assert _names(tmp_path) == [path.name]
    assert HistoryStore(tmp_path).load(path.stem).messages == _chat(2)


def test_two_hosts_that_write_a_deleted_chat_again_do_not_replace_each_other(tmp_path: Path) -> None:
    path = _chat_of_2_0(tmp_path)
    hosts = [_opened(tmp_path) for _ in range(2)]
    path.unlink()
    for host, text in zip(hosts, ("one", "two"), strict=True):
        host.record((*CHAT_OF_2_0, Message.user(text)))
    texts = [HistoryStore(tmp_path).load(host.current.id).messages[-1].content for host in hosts]
    assert texts == ["one", "two"]


def test_a_copy_that_cannot_be_written_is_tried_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _saved_chat(tmp_path, 1)
    manager = SessionManager(HistoryStore(tmp_path))
    manager.restore_latest()
    path.write_bytes(b"{}")  # another host

    def full(_src: object, _dst: object) -> None:
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patched:
        patched.setattr(_files.os, "replace", full)
        reason = manager.record_after_turn(_chat(2)) or ""
        assert reason.startswith("cannot write ")
        assert reason.endswith(".jsonl: No space left on device")
    assert manager.record_after_turn(_chat(3)) is None
    assert path.read_bytes() == b"{}"
    assert HistoryStore(tmp_path).load(manager.current.id).messages == _chat(3)


def test_a_change_of_the_same_size_and_time_in_a_long_chat_is_seen(tmp_path: Path) -> None:
    manager = SessionManager(HistoryStore(tmp_path))
    manager.record((Message.user("x" * 50_000),))
    path = tmp_path / f"{manager.current.id}.jsonl"
    before = path.stat()
    content = path.read_bytes()
    changed = content.replace(b'"updated_at": 1', b'"updated_at": 2')  # the time is at the end of a save
    assert changed != content
    path.write_bytes(changed)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert path.stat().st_size == before.st_size
    manager.record((Message.user("x" * 50_000), Message.assistant("ok")))
    assert path.read_bytes() == changed
    assert manager.current.id != path.stem


# Chats of 2.0

SAMPLE = Path(__file__).parent / "data" / "saved_by_2_0_2.json"
"""Written by ``SessionManager.record`` of the tag v2.0.2 (16f77e5), in three saves."""

CHAT_OF_2_0 = (
    Message.user("¿Qué cubos hay?\nSube la cinta 0,5 m"),
    Message.assistant(
        "Voy a mirar.",
        (ToolCall("call_1", "find_prims", '{"type_name": "Cube"}', "Z2VtaW5pLXNpZw=="),),
        (ReasoningBlock("Look for cubes first.", "c2lnbmF0dXJl"),),
        (
            ContentBlock(BlockKind.REASONING, 0),
            ContentBlock(BlockKind.TEXT, text="Voy a mirar."),
            ContentBlock(BlockKind.TOOL_CALL, 0),
        ),
    ),
    Message.tool(ToolResult("call_1", "find_prims", "2 prims\n/World/Belt (Cube)\n/World/Frame (Cube)")),
    Message.assistant("La cinta está en /World/Belt."),
    Message.user("And the docs?"),
    Message.assistant(tool_calls=(ToolCall("call_2", "docs_search", '{"query": "belt'),)),
    Message.tool(ToolResult("call_2", "docs_search", "not a JSON object", is_error=True, trusted=False)),
    Message.assistant("I could not read them."),
    Message(Message.user("").role, "A refused question", unsent=True),
    Message(Message.assistant("").role, "No.", unsent=True),
)
MORE = (*CHAT_OF_2_0, Message.user("Go on"), Message.assistant("On it."))


def _chat_of_2_0(folder: Path) -> Path:
    folder.mkdir(exist_ok=True)
    path = folder / "29a71b7b139a4df2ac57cd7e91e85836.json"
    path.write_bytes(SAMPLE.read_bytes())
    return path


def _add_with_2_0(path: Path, *texts: str) -> None:
    """Add a message to the chat, as 2.0 does: the whole file is written again."""
    data = json.loads(path.read_text(encoding="utf-8"))
    data["messages"] += [{"role": "user", "content": text} for text in texts]
    data["updated_at"] += 1000
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _opened(folder: Path) -> SessionManager:
    manager = SessionManager(HistoryStore(folder))
    assert manager.restore_latest() is None
    return manager


def test_a_chat_of_2_0_opens_the_same_and_opening_writes_nothing(tmp_path: Path) -> None:
    path = _chat_of_2_0(tmp_path)
    content = path.read_bytes()
    manager = _opened(tmp_path)
    assert manager.current == ChatSession(
        path.stem, "¿Qué cubos hay? Sube la cinta 0,5 m", 1790000060.25, 1790000180.25, CHAT_OF_2_0
    )
    assert _names(tmp_path) == [path.name]
    assert path.read_bytes() == content


def test_a_chat_of_2_0_goes_on_in_a_new_file_and_is_listed_once(tmp_path: Path) -> None:
    path = _chat_of_2_0(tmp_path)
    content = path.read_bytes()
    manager = _opened(tmp_path)
    manager.record(MORE)
    first = manager.current
    assert [s.id for s in manager.summaries()] == [first.id]
    longer = (*MORE, Message.user("And again"))
    manager.record(longer)
    assert manager.current.id == first.id  # one new file, not one for each save
    assert _names(tmp_path) == sorted([path.name, f"{first.id}.jsonl"])
    assert path.read_bytes() == content  # what 2.0 finds if the user goes back to it

    again = _opened(tmp_path)
    assert again.current == manager.current
    assert again.current.messages == longer
    assert (again.current.title, again.current.created_at) == (first.title, 1790000060.25)
    assert [s.id for s in again.summaries()] == [first.id]
    # Another window still has the old list.
    assert HistoryStore(tmp_path).load(path.stem) == manager.current


async def test_a_chat_of_2_0_goes_on_with_saves_in_threads(tmp_path: Path) -> None:
    """The second one is asked for before the chat has its new id."""
    path = _chat_of_2_0(tmp_path)
    manager = _opened(tmp_path)
    longer = (*MORE, Message.user("And again"))
    saves = (manager.record_after_turn_async(messages) for messages in (MORE, longer))
    assert await asyncio.gather(*saves) == [None, None]
    assert _names(tmp_path) == sorted([path.name, f"{manager.current.id}.jsonl"])
    assert [s.id for s in manager.summaries()] == [manager.current.id]
    assert manager.take_split_notice() is None  # it has another id, and no other window changed it
    assert HistoryStore(tmp_path).load(manager.current.id).messages == longer


def test_deleting_a_chat_that_went_on_deletes_the_file_of_2_0_too(tmp_path: Path) -> None:
    _chat_of_2_0(tmp_path)
    manager = _opened(tmp_path)
    manager.record(MORE)
    assert manager.delete(manager.current.id)
    assert _names(tmp_path) == []


def test_deleting_from_an_old_list_deletes_what_the_chat_went_on_in_too(tmp_path: Path) -> None:
    """Another window went on with it. The chat would come back at the next start."""
    path = _chat_of_2_0(tmp_path)
    ours, theirs = _opened(tmp_path), _opened(tmp_path)
    theirs.record(MORE)
    assert [s.id for s in ours.summaries()] == [path.stem]
    assert ours.delete(path.stem)
    assert _names(tmp_path) == []


async def test_deleting_the_open_chat_of_2_0_while_a_thread_saves_it(tmp_path: Path) -> None:
    """The save gives it a new id, and the host still has the old one."""
    path = _chat_of_2_0(tmp_path)
    manager = _opened(tmp_path)
    task = asyncio.create_task(manager.record_after_turn_async(MORE))
    await asyncio.sleep(0)
    assert manager.current.id == path.stem
    assert manager.delete(path.stem)
    assert await task is None
    assert (manager.current.messages, manager.summaries(), _names(tmp_path)) == ((), (), [])


async def test_a_chat_of_2_0_is_listed_once_when_a_later_save_in_a_thread_fails(tmp_path: Path) -> None:
    class Failing(HistoryStore):
        def save(self, session: ChatSession) -> ChatSession:
            if len(session.messages) > len(MORE):
                raise ConfigError("disk full")
            return super().save(session)

    path = _chat_of_2_0(tmp_path)
    manager = SessionManager(Failing(tmp_path))
    manager.restore_latest()
    saves = (manager.record_after_turn_async(m) for m in (MORE, (*MORE, Message.user("And again"))))
    assert await asyncio.gather(*saves) == [None, "disk full"]
    assert manager.current.id != path.stem
    assert [s.id for s in manager.summaries()] == [manager.current.id]


def test_a_folder_that_goes_away_is_an_error_to_show(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Such as a network folder: the window catches a ConfigError and nothing else."""
    _chat_of_2_0(tmp_path)
    manager = _opened(tmp_path)
    manager.record(MORE)

    def gone(_self: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        raise OSError(107, "Transport endpoint is not connected")

    with monkeypatch.context() as patched:
        patched.setattr(Path, "stat", gone)
        with pytest.raises(ConfigError, match="Transport endpoint is not connected"):
            manager.delete(manager.current.id)
        with pytest.raises(ConfigError, match="That chat could not be opened"):
            manager.open("another")
    assert _opened(tmp_path).current.messages == MORE


def test_a_failed_delete_of_a_chat_that_went_on_leaves_it_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _chat_of_2_0(tmp_path)
    manager = _opened(tmp_path)
    manager.record(MORE)
    unlink = Path.unlink

    for locked in (path.name, f"{manager.current.id}.jsonl"):

        def fail(self: Path, missing_ok: bool = False, name: str = locked) -> None:
            if self.name == name:
                raise PermissionError(13, "The file is in use")
            unlink(self, missing_ok=missing_ok)

        with monkeypatch.context() as patched:
            patched.setattr(Path, "unlink", fail)
            with pytest.raises(ConfigError, match="cannot delete"):
                manager.delete(manager.current.id)
        assert _opened(tmp_path).current.messages == MORE


def test_a_failed_first_save_leaves_the_chat_of_2_0_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _chat_of_2_0(tmp_path)
    manager = _opened(tmp_path)

    def full(_fd: int) -> None:
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patched:
        patched.setattr(_files.os, "fsync", full)
        assert "No space left" in (manager.record_after_turn(MORE) or "")
    assert [s.id for s in _opened(tmp_path).summaries()] == [path.stem]
    assert manager.record_after_turn(MORE) is None
    assert _opened(tmp_path).current.messages == MORE


def test_turns_that_2_0_adds_later_are_listed_as_their_own_chat(tmp_path: Path) -> None:
    """The user went back to 2.0.2, or has it open in another window."""
    path = _chat_of_2_0(tmp_path)
    ours = _opened(tmp_path)
    ours.record(MORE)
    for number in (1, 2):
        _add_with_2_0(path, f"From 2.0, {number}")
        manager = _opened(tmp_path)
        assert {s.id for s in manager.summaries()} >= {ours.current.id, path.stem}
        assert HistoryStore(tmp_path).load(ours.current.id).messages == MORE
        theirs = HistoryStore(tmp_path).load(path.stem).messages
        assert theirs[-1] == Message.user(f"From 2.0, {number}")
        manager.start_new()
        manager.open(path.stem)
        manager.record((*theirs, Message.assistant("Yes.")))
        assert path.stem not in {s.id for s in _opened(tmp_path).summaries()}
    assert len(_opened(tmp_path).summaries()) == 3
    HistoryStore(tmp_path).delete(ours.current.id)
    assert path.exists()  # it is not the file from which that chat went on any more


def test_two_hosts_go_on_from_the_same_chat_of_2_0(tmp_path: Path) -> None:
    path = _chat_of_2_0(tmp_path)
    hosts = [_opened(tmp_path) for _ in range(3)]
    hosts[0].record(MORE)
    hosts[1].record((*CHAT_OF_2_0, Message.user("Second")))
    notice = hosts[2].record_before_leaving((*CHAT_OF_2_0, Message.user("Third")))
    assert notice is not None
    assert "had changed in another window" in notice
    texts = {HistoryStore(tmp_path).load(host.current.id).messages[-1].content for host in hosts}
    assert texts == {"On it.", "Second", "Third"}
    listed = {s.id for s in _opened(tmp_path).summaries()}
    assert listed == {host.current.id for host in hosts}
    assert path.exists()


def test_a_chat_of_2_0_that_changed_or_is_gone_when_its_window_closes(tmp_path: Path) -> None:
    path = _chat_of_2_0(tmp_path)
    leaving, closing, saving = (_opened(tmp_path) for _ in range(3))
    _add_with_2_0(path, "From 2.0")
    changed = path.read_bytes()
    assert "had changed in another window" in (leaving.record_before_leaving(MORE) or "")
    assert path.read_bytes() == changed
    assert {s.id for s in _opened(tmp_path).summaries()} == {path.stem, leaving.current.id}

    path.unlink()
    closing.record_at_exit(MORE)
    assert _names(tmp_path) == [f"{leaving.current.id}.jsonl"]  # a deleted chat stays deleted
    saving.record(MORE)
    assert HistoryStore(tmp_path).load(saving.current.id).messages == MORE


def test_a_chat_of_2_0_with_the_id_of_another_chat_is_listed_too(tmp_path: Path) -> None:
    """Such as one that was exported here and imported in 2.0."""
    path = _chat_of_2_0(tmp_path)
    store = HistoryStore(tmp_path)
    store.save(ChatSession(path.stem, "Namesake", 0.0, 0.0, _chat(1)))
    by_title = {s.title: s.id for s in store.list_sessions()}
    assert by_title.pop("Namesake") == path.stem
    (other,) = by_title.values()
    assert store.load(other).messages == CHAT_OF_2_0
    store.save(replace(store.load(other), messages=MORE))
    assert store.load(other).messages == MORE
    assert {s.id for s in store.list_sessions()} == {path.stem, other}
    store.delete(other)
    assert [s.title for s in store.list_sessions()] == ["Namesake"]


def test_a_chat_of_2_0_comes_back_when_what_it_went_on_in_is_corrupt(tmp_path: Path) -> None:
    path = _chat_of_2_0(tmp_path)
    manager = _opened(tmp_path)
    manager.record(MORE)
    (tmp_path / f"{manager.current.id}.jsonl").write_bytes(b"{damaged")
    again = SessionManager(HistoryStore(tmp_path))
    assert "moved to" in (again.restore_latest() or "")
    assert again.current.id == path.stem
    assert again.current.messages == CHAT_OF_2_0


def test_a_chat_that_went_on_is_not_listed_as_the_old_one_while_it_is_locked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _chat_of_2_0(tmp_path)
    manager = _opened(tmp_path)
    manager.record(MORE)
    name = f"{manager.current.id}.jsonl"
    read = Path.read_bytes

    def locked(path: Path) -> bytes:
        if path.name == name:
            raise PermissionError(13, "The file is in use")
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", locked)
    assert HistoryStore(tmp_path).scan() == SessionScan((), unreadable=(name,))


def test_opening_from_an_old_list_quarantines_the_file_that_is_corrupt(tmp_path: Path) -> None:
    """The list has the chat of 2.0, and what another window went on in is damaged."""
    path = _chat_of_2_0(tmp_path)
    ours, theirs = _opened(tmp_path), _opened(tmp_path)
    ours.start_new()
    theirs.record(MORE)
    (tmp_path / f"{theirs.current.id}.jsonl").write_bytes(b"{damaged")
    with pytest.raises(ConfigError, match="was moved to"):
        ours.open(path.stem)
    assert _names(tmp_path) == [path.name]
    assert [s.id for s in ours.summaries()] == [path.stem]
    assert ours.open(path.stem).messages == CHAT_OF_2_0


def test_an_import_does_not_take_the_place_of_a_chat_of_2_0(tmp_path: Path) -> None:
    """The id of a chat that went on and was deleted: with a file for it, the old chat would not be listed."""
    path = _chat_of_2_0(tmp_path)
    store = HistoryStore(tmp_path)
    gone_on = store.save(replace(store.load(path.stem), messages=MORE))
    exported = store.export_json(gone_on.id)
    (tmp_path / f"{gone_on.id}.jsonl").unlink()
    imported = store.import_json(exported)
    assert {s.id for s in store.list_sessions()} == {path.stem, imported.id}


def test_a_locked_file_of_2_0_is_not_a_reason_for_a_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _chat_of_2_0(tmp_path)
    manager = _opened(tmp_path)

    def locked(_self: Path) -> bytes:
        raise PermissionError(13, "The file is in use")

    with monkeypatch.context() as patched:
        patched.setattr(Path, "read_bytes", locked)
        assert manager.store.save_if_unchanged(manager.current) is NotReplaced.UNAVAILABLE
        assert manager.record_after_turn(MORE) == f"cannot read {path.name}: The file is in use"
    assert _names(tmp_path) == [path.name]


def test_an_exported_chat_is_the_object_that_2_0_reads(tmp_path: Path) -> None:
    _chat_of_2_0(tmp_path)
    store = HistoryStore(tmp_path)
    old: JsonObject = json.loads(SAMPLE.read_text(encoding="utf-8"))
    assert json.loads(store.export_json(str(old["id"]))) == old
    manager = _opened(tmp_path)
    manager.record(MORE)
    exported = store.export_json(manager.current.id)
    assert json.loads(exported)["schema_version"] == 2
    assert store.import_json(exported).messages == MORE


# The index of the list


def _three_chats(folder: Path) -> list[Path]:
    paths = [_saved_chat(folder, turns) for turns in (1, 2)]
    paths.append(_chat_of_2_0(folder))
    _settle(folder)
    return paths


def test_a_start_reads_only_the_chats_that_changed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first, second, old = _three_chats(tmp_path)
    reads = _Reads(monkeypatch)
    scan, read = reads.of_a_scan(tmp_path)
    assert read == sorted([first.name, second.name, old.name])
    assert sorted(s.message_count for s in scan.sessions) == [2, 4, len(CHAT_OF_2_0)]
    assert reads.of_a_scan(tmp_path) == (scan, [])

    manager = SessionManager(HistoryStore(tmp_path))
    manager.open(first.stem)
    manager.record(_chat(5))
    second.unlink()
    changed, read = reads.of_a_scan(tmp_path)
    assert read == [first.name]
    assert {s.id: s.message_count for s in changed.sessions} == {first.stem: 10, old.stem: len(CHAT_OF_2_0)}


@pytest.mark.parametrize("same", ["size", "time"])
def test_a_chat_is_read_again_if_its_size_or_its_time_is_another_one(tmp_path: Path, same: str) -> None:
    path = _chat_of_2_0(tmp_path)
    _settle(tmp_path)
    (before,) = HistoryStore(tmp_path).scan().sessions
    info = path.stat()
    content = path.read_bytes()
    title = "x" * len(before.title.encode()) if same == "size" else "Another title"
    path.write_bytes(content.replace(before.title.encode(), title.encode(), 1))
    assert (path.stat().st_size == info.st_size) == (same == "size")
    time_ns = info.st_mtime_ns + (0 if same == "time" else 10_000_000_000)
    os.utime(path, ns=(time_ns, time_ns))
    assert [s.title for s in HistoryStore(tmp_path).scan().sessions] == [title]


def test_opening_a_chat_reads_only_that_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    chats = {path.stem: path.name for path in _three_chats(tmp_path)}
    HistoryStore(tmp_path).scan()
    reads = _Reads(monkeypatch)
    manager = SessionManager(HistoryStore(tmp_path))
    manager.restore_latest()
    assert reads.names == [INDEX_NAME, chats.pop(manager.current.id)]
    reads.names.clear()
    other, name = chats.popitem()
    manager.open(other)
    assert reads.names == [name]


def test_a_chat_of_2_0_that_went_on_stays_hidden_with_the_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _chat_of_2_0(tmp_path)
    manager = _opened(tmp_path)
    manager.record(MORE)
    _settle(tmp_path)
    HistoryStore(tmp_path).scan()
    reads = _Reads(monkeypatch)
    scan, read = reads.of_a_scan(tmp_path)
    assert ([s.id for s in scan.sessions], read) == ([manager.current.id], [])
    _add_with_2_0(path, "From 2.0")
    scan, read = reads.of_a_scan(tmp_path)
    assert {s.id for s in scan.sessions} == {manager.current.id, path.stem}
    assert read == [path.name]


@pytest.mark.parametrize("damage", ["missing", "empty", "cut", "not ours", "version", "title", "entry"])
def test_a_missing_or_damaged_index_changes_nothing(tmp_path: Path, damage: str) -> None:
    _three_chats(tmp_path)
    expected = HistoryStore(tmp_path).scan()
    index = tmp_path / INDEX_NAME
    good = index.read_bytes()
    entry = {"x.jsonl": [1, 2]}
    check = _files.content_digest(json.dumps(entry).encode("ascii"))
    bad = {
        "empty": b"",
        "cut": good[: len(good) // 2],
        "not ours": b"[1, 2]",
        "version": good.replace(b'"version": 1', b'"version": 2'),
        "title": good.replace(b"Question 0", b"Question 9"),
        "entry": json.dumps({"version": 1, "check": check, "files": entry}).encode("ascii"),
    }
    if damage == "missing":
        index.unlink()
    else:
        assert bad[damage] != good
        index.write_bytes(bad[damage])
    assert HistoryStore(tmp_path).scan() == expected
    assert index.read_bytes() == good  # and it is corrected


def test_a_file_that_changed_a_moment_ago_is_not_noted(tmp_path: Path) -> None:
    """It could change again within the same step of the clock of the disk."""
    path = _saved_chat(tmp_path, 1)
    ahead = time.time() + 3600  # also when the clock of the folder is not the one of this machine
    for changed in (time.time(), ahead):
        os.utime(path, (changed, changed))
        assert len(HistoryStore(tmp_path).scan().sessions) == 1
        assert not (tmp_path / INDEX_NAME).exists()
    _settle(tmp_path)
    HistoryStore(tmp_path).scan()
    assert path.name in (tmp_path / INDEX_NAME).read_text(encoding="utf-8")


def test_the_index_is_private_and_holds_no_messages(tmp_path: Path) -> None:
    _three_chats(tmp_path)
    HistoryStore(tmp_path).scan()
    index = tmp_path / INDEX_NAME
    text = index.read_text(encoding="utf-8")
    assert "Question 0" in text  # a title
    assert "Answer" not in text
    assert index.suffix not in (".json", ".jsonl")  # 2.0.2 would take it for a chat
    if sys.platform != "win32":
        assert stat.S_IMODE(index.stat().st_mode) == 0o600


def test_a_folder_where_the_index_cannot_be_written_is_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _three_chats(tmp_path)

    def denied(_src: object, _dst: object) -> None:
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(_files.os, "replace", denied)
    assert len(HistoryStore(tmp_path).scan().sessions) == 3
    assert not (tmp_path / INDEX_NAME).exists()
