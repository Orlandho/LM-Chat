# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The saved chats on the command line: ``--list-chats``, ``--export-chat`` and ``--import-chat`` (LMCHAT-57).

What a file has, and which ones are refused, is in ``tests/v2/app/test_chat_export.py``.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from orlandodorival.lm_chat.app import chat_files
from orlandodorival.lm_chat.app.history import ChatSession, HistoryStore, new_session_id
from orlandodorival.lm_chat.cli.main import main
from orlandodorival.lm_chat.domain import JsonObject, Message

from .helpers import REPO_ROOT, unreadable

MESSAGES = (Message.user("Make a cube"), Message.assistant("Done."))
KEY = "sk-not-a-real-key"


class Chats:
    """The command line over the chats of one folder."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.store = HistoryStore(folder)
        self.out = self.err = ""

    def save(self, title: str, at: float) -> str:
        return self.store.save(ChatSession(new_session_id(), title, at, at, MESSAGES)).id

    def __call__(self, *arguments: str | Path) -> int:
        out, err = io.StringIO(), io.StringIO()
        code = main([str(a) for a in arguments], stdout=out, stderr=err, environ={})
        self.out, self.err = out.getvalue(), err.getvalue()
        return code

    def objects(self) -> list[JsonObject]:
        return [json.loads(line) for line in self.out.splitlines()]


@pytest.fixture
def chats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Chats:
    monkeypatch.setenv("LM_CHAT_STORAGE_PATH", str(tmp_path / "sessions"))
    return Chats(tmp_path / "sessions")


def test_the_list_has_the_newest_chat_first(chats: Chats) -> None:
    old = chats.save("Old", 1_700_000_000.0)
    new = chats.save("New \u202e\x1b[2J", 1_700_000_100.0)  # a title can come from somebody's file
    assert chats("--list-chats") == 0
    first, second = chats.out.splitlines()
    assert first.startswith(f"{new}  New \\u202e\\u001b[2J (2023-11-")
    assert first.endswith(", 2 messages)")
    assert second.startswith(f"{old}  Old (")
    assert chats.err == ""

    assert chats("--list-chats", "--json") == 0
    assert chats.objects() == [
        {"type": "chat", "id": chat, "title": title, "updated_at": at, "messages": 2}
        for chat, title, at in ((new, "New \u202e\x1b[2J", 1_700_000_100.0), (old, "Old", 1_700_000_000.0))
    ]


def test_a_list_without_chats_says_where_it_looked(chats: Chats) -> None:
    assert chats("--list-chats") == 0
    assert (chats.out, chats.err) == ("", f"lmchat: no saved chats in {chats.folder}\n")
    assert not chats.folder.exists()


def test_a_folder_that_cannot_be_read_is_not_an_empty_one(
    chats: Chats, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Python's ``glob`` says nothing about it, so the command said that there are no saved chats."""
    chats.save("Mine", 1_700_000_000.0)

    def denied(_path: object) -> None:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(os, "scandir", denied)  # what ``glob`` uses
    monkeypatch.setattr(os, "listdir", denied)
    assert chats("--list-chats") == 1
    assert (chats.out, "error: cannot list sessions" in chats.err) == ("", True)


def test_the_list_names_a_file_that_cannot_be_read_and_leaves_it(chats: Chats) -> None:
    chats.save("Good", 1_700_000_000.0)
    damaged = chats.folder / f"{'d' * 32}.json"
    damaged.write_text("{ not json", encoding="utf-8")
    assert chats("--list-chats") == 0
    assert len(chats.out.splitlines()) == 1
    assert f"{damaged.name} is not a valid session" in chats.err
    assert damaged.read_text(encoding="utf-8") == "{ not json"


def test_a_chat_goes_to_another_computer(
    chats: Chats, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat = chats.save("Cubes", 1_700_000_000.0)
    file = tmp_path / "cubes.json"
    assert chats("--export-chat", chat, "--to", file) == 0
    assert (chats.out, chats.err) == (f'"Cubes", 2 messages, is now also in {file}\n', "")

    monkeypatch.setenv("LM_CHAT_STORAGE_PATH", str(tmp_path / "other"))
    assert chats("--import-chat", file) == 0
    (imported,) = HistoryStore(tmp_path / "other").list_sessions()
    assert chats.out == f'"Cubes", 2 messages, was imported as {imported.id}\n'
    assert imported.id != chat
    assert HistoryStore(tmp_path / "other").load(imported.id).messages == MESSAGES


def test_export_and_import_in_json(chats: Chats, tmp_path: Path) -> None:
    chat = chats.save("Cubes", 1_700_000_000.0)
    file = tmp_path / "cubes.json"
    assert chats("--export-chat", chat, "--to", file, "--json") == 0
    said: JsonObject = {"title": "Cubes", "updated_at": 1_700_000_000.0, "messages": 2}
    assert chats.objects() == [{"type": "chat_exported", "id": chat, "file": str(file), **said}]
    assert chats("--import-chat", file, "--json") == 0
    (answer,) = chats.objects()
    assert answer == {"type": "chat_imported", "id": answer["id"], **said}
    assert chats.store.load(str(answer["id"])).messages == MESSAGES


def test_a_file_is_replaced_only_with_overwrite(chats: Chats, tmp_path: Path) -> None:
    chat = chats.save("Cubes", 1_700_000_000.0)
    file = tmp_path / "cubes.json"
    file.write_text("mine", encoding="utf-8")
    assert chats("--export-chat", chat, "--to", file) == 1
    assert chats.err == f"lmchat: error: --to: {file} exists; use --overwrite to replace it\n"
    assert file.read_text(encoding="utf-8") == "mine"
    assert chats("--export-chat", chat, "--to", file, "--overwrite") == 0
    assert json.loads(file.read_text(encoding="utf-8"))["title"] == "Cubes"


def test_what_goes_wrong_is_one_line_and_changes_nothing(chats: Chats, tmp_path: Path) -> None:
    chat = chats.save("Cubes", 1_700_000_000.0)
    before = sorted(chats.folder.iterdir())
    foreign = tmp_path / "package.json"
    foreign.write_text('{"name": "web"}', encoding="utf-8")
    for arguments, problem in (
        (("--export-chat", "nobody", "--to", tmp_path / "x.json"), "no saved chat has the id nobody"),
        (("--export-chat", "../x", "--to", tmp_path / "x.json"), "no saved chat has the id ../x"),
        (("--export-chat", chat, "--to", tmp_path / "none" / "x.json"), "there is no folder"),
        (("--import-chat", foreign), "--import-chat: package.json: it is not a chat of LM Chat"),
        (("--import-chat", tmp_path / "none.json"), "--import-chat: none.json: there is no such file"),
    ):
        assert chats(*arguments) == 1
        assert chats.out == ""
        assert chats.err.startswith("lmchat: error: ")
        assert problem in chats.err
        assert chats.err.count("\n") == 1
    assert sorted(chats.folder.iterdir()) == before
    assert not (tmp_path / "x.json").exists()


def test_a_locked_chat_is_an_error(chats: Chats, tmp_path: Path) -> None:
    chat = chats.save("Cubes", 1_700_000_000.0)
    with unreadable(chats.folder / f"{chat}.jsonl"):
        assert chats("--export-chat", chat, "--to", tmp_path / "x.json") == 1
    assert f"lmchat: error: cannot read {chat}.jsonl: " in chats.err
    assert not (tmp_path / "x.json").exists()


def test_an_export_that_is_too_large_to_import_says_so(
    chats: Chats, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat = chats.save("Cubes", 1_700_000_000.0)
    monkeypatch.setattr(chat_files, "MAX_IMPORT_BYTES", 100)
    assert chats("--export-chat", chat, "--to", tmp_path / "x.json") == 0
    assert chats.err == "lmchat: the file is too large to import it again\n"


@pytest.mark.parametrize(
    ("arguments", "problem"),
    [
        ((), "the following arguments are required: --stage"),
        (("--export-chat", "x"), "--export-chat and --to go together"),
        (("--to", "x.json", "--list-chats"), "--export-chat and --to go together"),
        (("--to", "x.json", "--stage", "s.usda"), "--export-chat and --to go together"),
        (("--list-chats", "--stage", "s.usda"), "not allowed with argument"),
        (("--list-chats", "--import-chat", "x.json"), "not allowed with argument"),
        (("--import-chat", "x.json", "--prompt", "Go on"), "--prompt needs --stage"),
        (("--list-chats", "--save"), "--save needs --stage"),
        (("--list-chats", "--save-as", "o.usda"), "--save-as needs --stage"),
    ],
)
def test_a_command_line_that_makes_no_sense(chats: Chats, arguments: tuple[str, ...], problem: str) -> None:
    assert chats(*arguments) == 2
    assert problem in chats.err
    assert not chats.folder.exists()


def _process(*arguments: str) -> subprocess.Popen[bytes]:
    environment = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT / "exts" / "orlandodorival.lm_chat"),
        "OPENAI_API_KEY": KEY,
    }
    command = [sys.executable, "-m", "orlandodorival.lm_chat.cli", *arguments]
    return subprocess.Popen(command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def test_a_real_process_exports_what_another_one_saves(chats: Chats, tmp_path: Path) -> None:
    """While the other adds turns, each export has whole turns. The key of the user is in none."""
    chat = chats.store.load(chats.save("Cubes", 1_700_000_000.0))
    file = tmp_path / "cubes.json"
    with _process("--export-chat", chat.id, "--to", str(file)) as process:
        while process.poll() is None:
            chat = chats.store.save(replace(chat, messages=(*chat.messages, *MESSAGES)))
        assert process.stdout is not None
        assert process.stderr is not None
        assert process.returncode == 0, process.stderr.read()
        assert b"is now also in" in process.stdout.read()
    text = file.read_text(encoding="utf-8")
    contents = [message["content"] for message in json.loads(text)["messages"]]
    assert contents == ["Make a cube", "Done."] * (len(contents) // 2)
    assert KEY not in text


@pytest.mark.skipif(sys.platform == "win32", reason="a closed pipe is another error there")
def test_who_reads_the_list_can_stop_early(chats: Chats) -> None:
    """As in ``lmchat --list-chats | head``."""
    chats.save("Cubes", 1_700_000_000.0)
    with _process("--list-chats") as process:
        assert process.stdout is not None
        assert process.stderr is not None
        process.stdout.close()
        assert process.stderr.read() == b""
    assert process.returncode == 0
