# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``app.history``: round trips with tool calls and reasoning, v1 files, private atomic writes."""

from __future__ import annotations

import json
import os
import stat
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest

from orlandodorival.lm_chat.app import history
from orlandodorival.lm_chat.app.history import (
    DEFAULT_TITLE,
    MAX_IMPORT_BYTES,
    MAX_TITLE_CHARS,
    QUARANTINE_DIR,
    ChatSession,
    CorruptFileError,
    HistoryStore,
    SessionScan,
    default_history_dir,
    generate_title,
    safe_session_id,
)
from orlandodorival.lm_chat.domain import (
    BlockKind,
    ConfigError,
    ContentBlock,
    CutBy,
    JsonObject,
    Message,
    ReasoningBlock,
    Role,
    ToolCall,
    ToolResult,
)

CALL = ToolCall("call_1", "apply_scene_ops", '{"ops": []}')
MESSAGES = (
    Message.user("Make a cube"),
    Message.assistant(
        "Sure.",
        (CALL,),
        (ReasoningBlock("", "c2lnbmF0dXJl"), ReasoningBlock("after", "c2ln")),
        (
            ContentBlock(BlockKind.REASONING, 0),
            ContentBlock(BlockKind.TEXT, text="Sure."),
            ContentBlock(BlockKind.TOOL_CALL, 0),
            ContentBlock(BlockKind.REASONING, 1),
        ),
    ),
    Message.tool(ToolResult("call_1", "apply_scene_ops", "<untrusted-data>x", trusted=False)),
    Message.tool(ToolResult("call_2", "run_python", "boom", is_error=True)),
    Message.assistant("Done."),
)
SESSION = ChatSession("abc-123", "Cube", 1_700_000_000.0, 1_700_000_100.5, MESSAGES)
DAMAGED = "d" * 32
"""An id as LM Chat gives them: only a file with such a name is ours when nothing in it says so."""


def _lines(path: Path) -> list[JsonObject]:
    """The objects of a chat file of this version."""
    return [json.loads(line) for line in path.read_bytes().split(b"\n")[:-1]]


def _saved_messages(path: Path) -> list[JsonObject]:
    """The messages of every save of a chat file."""
    return [message for save in _lines(path)[1:] for message in cast("list[JsonObject]", save["messages"])]


def test_round_trip_keeps_tool_calls_results_reasoning_and_blocks(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path / "sessions")
    store.save(SESSION)
    assert store.load("abc-123") == SESSION


def test_the_mark_of_a_refused_turn_is_stored_only_when_it_is_set(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path)
    refused = replace(SESSION, messages=tuple(replace(m, unsent=True) for m in MESSAGES))
    store.save(refused)
    assert store.load("abc-123") == refused
    assert [m["unsent"] for m in _saved_messages(tmp_path / "abc-123.jsonl")] == [True] * len(MESSAGES)

    store.save(SESSION)
    assert not any("unsent" in m for m in _saved_messages(tmp_path / "abc-123.jsonl"))


def test_why_an_answer_was_cut_stays_in_the_file(tmp_path: Path) -> None:
    path, store = tmp_path / "abc-123.jsonl", HistoryStore(tmp_path)
    asked, last = Message.user("How many?"), Message.assistant("The robot has")
    for cut_by in reversed(CutBy):
        cut = replace(SESSION, messages=(asked, replace(last, cut_by=cut_by)))
        store.save(cut)
        assert store.load("abc-123") == cut
        assert [m.get("cut_by") for m in _saved_messages(path)][-1] == cut_by.value

    text = path.read_text(encoding="utf-8")
    for later in ('"by_the_moon"', "7", "null", '["output_limit"]'):  # of another version, or of nobody
        path.write_text(text.replace(f'"{CutBy.OUTPUT_LIMIT.value}"', later), encoding="utf-8")
        assert HistoryStore(tmp_path).load("abc-123").messages == (asked, last)


def test_only_a_cut_answer_has_a_reason_in_the_file(tmp_path: Path) -> None:
    HistoryStore(tmp_path).save(SESSION)
    assert not any("cut_by" in m for m in _saved_messages(tmp_path / "abc-123.jsonl"))
    with pytest.raises(ValueError, match="only ASSISTANT messages are cut"):
        replace(Message.user("Hello"), cut_by=CutBy.OUTPUT_LIMIT)


def test_list_is_newest_first_and_skips_bad_files(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path)
    store.save(SESSION)
    store.save(ChatSession("newer", "New", 1.0, 1_800_000_000.0, (Message.user("hi"),)))
    (tmp_path / "broken.json").write_text("{nope", encoding="utf-8")
    (tmp_path / ".abc-123.jsonl.99.tmp").write_text("partial", encoding="utf-8")
    summaries = store.list_sessions()
    assert [s.id for s in summaries] == ["newer", "abc-123"]
    assert summaries[1].message_count == len(MESSAGES)


def test_missing_directory_lists_nothing(tmp_path: Path) -> None:
    assert HistoryStore(tmp_path / "absent").list_sessions() == ()


def test_load_missing_raises_key_error(tmp_path: Path) -> None:
    with pytest.raises(KeyError):
        HistoryStore(tmp_path).load("nothing")
    with pytest.raises(KeyError):
        HistoryStore(tmp_path).load("../..")


def test_delete_is_idempotent(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path)
    store.save(SESSION)
    store.delete("abc-123")
    store.delete("abc-123")
    assert store.list_sessions() == ()


def test_session_ids_cannot_escape_the_directory(tmp_path: Path) -> None:
    assert safe_session_id("../../etc/passwd") == "etcpasswd"
    with pytest.raises(ValueError, match="session id"):
        safe_session_id("../..")
    store = HistoryStore(tmp_path / "sessions")
    with pytest.raises(ValueError, match="session id"):
        store.save(ChatSession("../evil", "t", 0.0, 0.0, ()))
    assert not (tmp_path / "sessions").exists()


def test_ids_that_sanitise_alike_never_share_a_file(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path)
    store.save(ChatSession("ab", "first", 0.0, 0.0, ()))
    with pytest.raises(ValueError, match="session id"):
        store.save(ChatSession("a.b", "second", 0.0, 0.0, ()))
    assert store.load("ab").title == "first"
    with pytest.raises(KeyError):
        store.load("a.b")


def test_the_file_name_is_the_id(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path)
    store.save(ChatSession("real", "t", 0.0, 0.0, ()))
    text = (tmp_path / "real.jsonl").read_text(encoding="utf-8")
    (tmp_path / "real.jsonl").write_text(text.replace('"real"', '"other"'), encoding="utf-8")
    old = '{"schema_version": 2, "id": "other", "messages": []}'
    (tmp_path / "old.json").write_text(old, encoding="utf-8")
    assert store.load("real").id == "real"
    assert store.load("old").id == "old"
    assert {s.id for s in store.list_sessions()} == {"real", "old"}


def test_tool_call_signature_round_trips(tmp_path: Path) -> None:
    call = ToolCall("call_9", "describe_prim", '{"path": "/A"}', "Z2VtaW5pLXNpZw==")
    session = ChatSession("sig", "t", 0.0, 0.0, (Message.user("q"), Message.assistant(tool_calls=(call,))))
    store = HistoryStore(tmp_path)
    store.save(session)
    assert store.load("sig") == session
    stored = cast("list[JsonObject]", _saved_messages(tmp_path / "sig.jsonl")[1]["tool_calls"])
    assert stored[0]["signature"] == "Z2VtaW5pLXNpZw=="
    # A call without a signature stores no key, and reads back as None.
    store.save(SESSION)
    plain = cast("list[JsonObject]", _saved_messages(tmp_path / "abc-123.jsonl")[1]["tool_calls"])
    assert "signature" not in plain[0]
    assert store.load("abc-123").messages[1].tool_calls[0].signature is None


BAD_FILES = [
    '{"id": "x", "messages": [], "n": ' + "1" * 5000 + "}",  # over the int digit limit (ValueError)
    "[" * 100_000 + "]" * 100_000,  # deeper than the recursion limit (RecursionError)
    '{"schema_version": 2, "messages": [], "created_at": 1e400}',  # an infinite time
    '{"schema_version": 2, "messages": [], "created_at": "2026-13-45T99:00:00"}',  # not a date (ValueError)
]


@pytest.mark.parametrize("text", BAD_FILES)
def test_one_bad_file_is_a_config_error_and_is_skipped(tmp_path: Path, text: str) -> None:
    store = HistoryStore(tmp_path)
    store.save(SESSION)
    (tmp_path / f"{DAMAGED}.json").write_text(text, encoding="utf-8")
    with pytest.raises(CorruptFileError):
        store.load(DAMAGED)
    with pytest.raises(ConfigError):
        store.import_json(text)
    assert [s.id for s in store.list_sessions()] == ["abc-123"]
    assert store.scan().corrupt == (f"{DAMAGED}.json",)


def test_scan_tells_corrupt_files_from_unreadable_ones(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path)
    fine = '{"schema_version": 2, "title": "Fine", "messages": []}'
    (tmp_path / "ok.json").write_text(fine, encoding="utf-8")
    (tmp_path / f"{DAMAGED}.json").write_text("{nope", encoding="utf-8")
    bad_message = "b" * 32
    (tmp_path / f"{bad_message}.json").write_text(
        json.dumps({"schema_version": 2, "messages": [{"role": "nobody"}]}), encoding="utf-8"
    )
    (tmp_path / "newer.json").write_text('{"schema_version": 3, "messages": "?"}', encoding="utf-8")
    old: JsonObject = {"session_id": "damaged_v1", "created_at": "not a date", "messages": []}
    (tmp_path / "damaged_v1.json").write_text(json.dumps(old), encoding="utf-8")
    scan = store.scan()
    assert [s.title for s in scan.sessions] == ["Fine"]
    assert scan.corrupt == (f"{bad_message}.json", f"{DAMAGED}.json")
    assert scan.unreadable == ("damaged_v1.json", "newer.json")
    with pytest.raises(CorruptFileError, match="message #1"):
        store.load(bad_message)
    for name, message in (("newer", "newer version of LM-Chat"), ("damaged_v1", "not a valid date")):
        with pytest.raises(ConfigError, match=message) as info:
            store.load(name)
        assert not isinstance(info.value, CorruptFileError)


@pytest.mark.parametrize("version", [3, 0, "2", True, None, 2.5])
def test_an_unknown_schema_version_is_refused(tmp_path: Path, version: object) -> None:
    text = json.dumps({"schema_version": version, "messages": []})
    (tmp_path / "x.json").write_text(text, encoding="utf-8")
    store = HistoryStore(tmp_path)
    assert store.scan() == SessionScan((), unreadable=("x.json",))
    with pytest.raises(ConfigError, match="schema_version"):
        store.import_json(text)


def test_scan_tries_a_locked_file_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = HistoryStore(tmp_path)
    store.save(SESSION)
    read = history.read_content
    calls: list[Path] = []

    def locked_once(path: Path, *, wait_for_lock: bool = False) -> bytes | None:
        calls.append(path)
        if len(calls) == 1:
            raise ConfigError("cannot read it: in use")
        return read(path, wait_for_lock=wait_for_lock)

    monkeypatch.setattr(history, "read_content", locked_once)
    scan = store.scan()
    assert [s.id for s in scan.sessions] == ["abc-123"]
    assert scan.unreadable == ()


def test_a_failed_action_shows_the_name_and_logs_the_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    folder = tmp_path / "sessions"
    store = HistoryStore(folder)
    store.save(SESSION)
    cases: list[tuple[object, str, Callable[[], object], str]] = [
        (Path, "read_bytes", lambda: store.load("abc-123"), "read abc-123.jsonl"),
        (Path, "glob", store.scan, "list sessions"),
        (os, "replace", lambda: store.quarantine("abc-123.jsonl"), "move abc-123.jsonl"),
        (Path, "unlink", lambda: store.delete("abc-123"), "delete abc-123.jsonl"),
    ]

    def denied(*_args: object, **_options: object) -> None:
        raise PermissionError(13, "Access is denied", str(folder / "abc-123.jsonl"))

    for owner, method, action, text in cases:
        caplog.clear()
        with monkeypatch.context() as patch:
            patch.setattr(owner, method, denied)
            with pytest.raises(ConfigError) as error:
                action()
        assert str(error.value) == f"cannot {text}: Access is denied"
        assert str(folder) in caplog.text


def test_a_session_over_the_import_limit_can_be_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(history, "MAX_IMPORT_BYTES", 100)
    store = HistoryStore(tmp_path)
    store.save(SESSION)
    assert (tmp_path / "abc-123.jsonl").stat().st_size > 100
    assert store.load("abc-123") == SESSION
    with pytest.raises(ConfigError, match="larger than"):
        store.import_json(store.export_json("abc-123"))


@pytest.mark.parametrize(
    ("messages", "error"),
    [
        ("text", "messages is not a list"),
        ([{"role": "user", "content": "a"}, "stray"], "messages entry #2 is not an object"),
        ([{"role": "assistant", "content": "", "tool_calls": ["stray"]}], "tool_calls entry #1"),
        ([{"role": "assistant", "content": "", "reasoning": "stray"}], "reasoning is not a list"),
        ([{"role": "assistant", "content": "", "blocks": [1]}], "blocks entry #1"),
        ([{"role": "user", "content": "a", "tool_result": "stray"}], "tool_result is not an object"),
    ],
)
def test_entries_that_are_not_objects_refuse_the_session(
    tmp_path: Path, messages: object, error: str
) -> None:
    text = json.dumps({"schema_version": 2, "messages": messages})
    (tmp_path / "x.json").write_text(text, encoding="utf-8")
    with pytest.raises(CorruptFileError, match=error):
        HistoryStore(tmp_path).load("x")


def test_a_title_is_one_line_and_cut_when_read(tmp_path: Path) -> None:
    text = json.dumps({"schema_version": 2, "title": " two\nlines " + "x" * 5000, "messages": []})
    (tmp_path / "x.json").write_text(text, encoding="utf-8")
    title = HistoryStore(tmp_path).load("x").title
    assert title.startswith("two lines xxx")
    assert title.endswith("...")
    assert len(title) == MAX_TITLE_CHARS


def test_a_lone_surrogate_survives_export_and_import(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path)
    store.save(ChatSession("s", "t", 0.0, 0.0, (Message.user("half \ud83d"),)))
    assert store.import_json(store.export_json("s")).messages == (Message.user("half \ud83d"),)


def test_scan_ignores_files_that_are_not_sessions(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path)
    store.save(SESSION)
    (tmp_path / "not a session.json").write_text("{", encoding="utf-8")
    (tmp_path / "not a session.jsonl").write_text("{", encoding="utf-8")
    (tmp_path / ".abc-123.jsonl.42.tmp").write_text("{", encoding="utf-8")
    (tmp_path / "folder.json").mkdir()
    (tmp_path / "folder.jsonl").mkdir()
    (tmp_path / QUARANTINE_DIR).mkdir()
    (tmp_path / QUARANTINE_DIR / "old.json").write_text("{", encoding="utf-8")
    assert store.scan() == SessionScan(store.list_sessions())
    assert [s.id for s in store.list_sessions()] == ["abc-123"]


def test_quarantine_moves_the_file_and_never_overwrites(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path)
    targets: list[Path] = []
    for content in ("first", "second", "third"):
        (tmp_path / "bad.json").write_text(content, encoding="utf-8")
        targets.append(store.quarantine("bad.json"))
    assert not (tmp_path / "bad.json").exists()
    assert len(set(targets)) == 3
    assert all(t.parent == store.quarantine_directory == tmp_path / QUARANTINE_DIR for t in targets)
    assert [t.read_text(encoding="utf-8") for t in targets] == ["first", "second", "third"]
    assert all(t.name.startswith("bad.") and t.suffix == ".json" for t in targets)
    assert store.list_sessions() == ()


def test_quarantine_refuses_other_names_and_missing_files(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path)
    for name in ("../settings.json", "a b.json", "abc", "abc.txt", ".json"):
        with pytest.raises(ValueError, match="not a session file name"):
            store.quarantine(name)
    with pytest.raises(KeyError):
        store.quarantine("missing.json")
    (tmp_path / "dir.json").mkdir()
    with pytest.raises(KeyError):
        store.quarantine("dir.json")


def test_quarantine_reports_a_failed_move(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = HistoryStore(tmp_path)
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")

    def locked(_src: object, _dst: object) -> None:
        raise PermissionError(13, "The file is in use")

    monkeypatch.setattr(history.os, "replace", locked)
    with pytest.raises(ConfigError, match="in use"):
        store.quarantine("bad.json")
    assert (tmp_path / "bad.json").exists()

    def gone(_src: object, _dst: object) -> None:
        raise FileNotFoundError(2, "gone")

    monkeypatch.setattr(history.os, "replace", gone)
    with pytest.raises(KeyError):
        store.quarantine("bad.json")


def test_a_folder_that_cannot_be_listed_is_a_config_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def denied(_self: Path, _pattern: str) -> list[Path]:
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(Path, "glob", denied)
    with pytest.raises(ConfigError, match="Access is denied"):
        HistoryStore(tmp_path).scan()


def test_a_time_the_platform_cannot_convert_never_breaks_the_list(tmp_path: Path) -> None:
    # A naive year-1 time goes through local time: OverflowError or OSError on some
    # platforms, a plain number on others. Either way the list survives.
    store = HistoryStore(tmp_path)
    store.save(SESSION)
    v1 = '{"session_id": "old", "created_at": "0001-01-01T00:00:00", "messages": []}'
    (tmp_path / "old.json").write_text(v1, encoding="utf-8")
    assert "abc-123" in [s.id for s in store.list_sessions()]


def test_v1_session_file_is_read(tmp_path: Path) -> None:
    v1: JsonObject = {
        "session_id": "old_1",
        "title": "",
        "created_at": "2026-11-01T10:00:00+00:00",
        "updated_at": "2026-11-01T10:05:00+00:00",
        "messages": [
            {"role": "system", "content": "sys", "metadata": {}},
            {"role": "user", "content": "hello", "metadata": {}},
            {"role": "assistant", "content": "hi", "metadata": {"model": "m"}},
            {"role": "tool", "content": "orphan", "metadata": {}},
        ],
        "metadata": {},
    }
    (tmp_path / "old_1.json").write_text(json.dumps(v1), encoding="utf-8")
    session = HistoryStore(tmp_path).load("old_1")
    assert session.title == DEFAULT_TITLE
    assert session.messages == (Message.user("hello"), Message.assistant("hi"))
    assert session.updated_at - session.created_at == pytest.approx(300.0)
    assert session.legacy
    with pytest.raises(ValueError, match="new id"):  # it would overwrite the v1 file
        HistoryStore(tmp_path).save(session)
    imported = HistoryStore(tmp_path).import_json(json.dumps(v1))
    assert imported.id != "old_1"
    assert not imported.legacy
    assert json.loads((tmp_path / "old_1.json").read_text(encoding="utf-8")) == v1


def test_invalid_v2_message_refuses_the_session(tmp_path: Path) -> None:
    bad = {"schema_version": 2, "id": "x", "messages": [{"role": "tool", "content": "no result"}]}
    (tmp_path / "x.json").write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ConfigError, match="message #1"):
        HistoryStore(tmp_path).load("x")


def test_export_and_import(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path)
    store.save(SESSION)
    text = store.export_json("abc-123")
    imported = store.import_json(text)
    assert imported.id != "abc-123"  # the id was taken
    assert imported.messages == MESSAGES
    with pytest.raises(ConfigError, match="larger than"):
        store.import_json(" " * (MAX_IMPORT_BYTES + 1))
    with pytest.raises(ConfigError, match="not valid JSON"):
        store.import_json("{")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_files_are_private(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path / "sessions")
    store.save(SESSION)
    assert stat.S_IMODE((tmp_path / "sessions" / "abc-123.jsonl").stat().st_mode) == 0o600
    assert stat.S_IMODE((tmp_path / "sessions").stat().st_mode) == 0o700


def test_default_dir_honours_the_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert default_history_dir() == Path.home() / ".lm_chat" / "sessions"
    monkeypatch.setenv("LM_CHAT_STORAGE_PATH", str(tmp_path / "custom"))
    assert default_history_dir() == tmp_path / "custom"


@pytest.mark.parametrize(
    ("prompt", "title"),
    [
        ("", DEFAULT_TITLE),
        ("```python\n```", DEFAULT_TITLE),
        ("  Make   a\ncube  ", "Make a cube"),
        ("x" * 50, "x" * 42 + "..."),
    ],
)
def test_generate_title(prompt: str, title: str) -> None:
    assert generate_title(prompt) == title


def test_roles_survive() -> None:
    assert [m.role for m in MESSAGES] == [Role.USER, Role.ASSISTANT, Role.TOOL, Role.TOOL, Role.ASSISTANT]
