# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``app.history``: round trips with tool calls and reasoning, v1 files, private atomic writes."""

from __future__ import annotations

import json
import stat
import sys
from pathlib import Path

import pytest

from orlandodorival.lm_chat.app.history import (
    DEFAULT_TITLE,
    MAX_IMPORT_BYTES,
    ChatSession,
    HistoryStore,
    default_history_dir,
    generate_title,
    safe_session_id,
)
from orlandodorival.lm_chat.domain import (
    BlockKind,
    ConfigError,
    ContentBlock,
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


def test_round_trip_keeps_tool_calls_results_reasoning_and_blocks(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path / "sessions")
    store.save(SESSION)
    assert store.load("abc-123") == SESSION


def test_list_is_newest_first_and_skips_bad_files(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path)
    store.save(SESSION)
    store.save(ChatSession("newer", "New", 1.0, 1_800_000_000.0, (Message.user("hi"),)))
    (tmp_path / "broken.json").write_text("{nope", encoding="utf-8")
    (tmp_path / ".abc-123.json.99.tmp").write_text("partial", encoding="utf-8")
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
    store.save(ChatSession("../evil", "t", 0.0, 0.0, ()))
    assert (tmp_path / "sessions" / "evil.json").is_file()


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
    assert stat.S_IMODE((tmp_path / "sessions" / "abc-123.json").stat().st_mode) == 0o600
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
