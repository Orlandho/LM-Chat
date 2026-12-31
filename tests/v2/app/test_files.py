# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``app._files``: only new directories are made private; bad JSON is a ConfigError; safe appends."""

from __future__ import annotations

import os
import stat
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path

import pytest

from orlandodorival.lm_chat.app import _files
from orlandodorival.lm_chat.app._files import (
    STALE_TEMP_AGE_S,
    TAIL_BYTES,
    CorruptFileError,
    FileEnd,
    FileUnavailableError,
    NotReplaced,
    append_if_unchanged,
    ensure_private_dir,
    home_path,
    read_json_object,
    remove_stale_temp_files,
    replace_if_unchanged,
    write_json_atomic,
)
from orlandodorival.lm_chat.domain import ConfigError, JsonObject

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")


@posix_only
def test_new_directories_are_private_existing_ones_are_left_alone(tmp_path: Path) -> None:
    existing = tmp_path / "chosen"
    existing.mkdir()
    existing.chmod(0o755)
    ensure_private_dir(existing / "a" / "b")
    assert stat.S_IMODE(existing.stat().st_mode) == 0o755
    assert stat.S_IMODE((existing / "a").stat().st_mode) == 0o700
    assert stat.S_IMODE((existing / "a" / "b").stat().st_mode) == 0o700
    ensure_private_dir(existing)
    assert stat.S_IMODE(existing.stat().st_mode) == 0o755


def test_existing_directory_is_not_chmodded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Path] = []

    def record(self: Path, mode: int) -> None:
        del mode
        calls.append(self)

    monkeypatch.setattr(Path, "chmod", record)
    ensure_private_dir(tmp_path)
    assert calls == []
    ensure_private_dir(tmp_path / "new" / "deeper")
    assert sorted(calls) == [tmp_path / "new", tmp_path / "new" / "deeper"]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b'{"n": ' + b"9" * 5000 + b"}", "is not JSON this app can read"),
        (b"[" * 100_000 + b"]" * 100_000, "is not JSON this app can read"),
        (b"{nope", "is not valid JSON (line 1, column 2)"),
        (b"[]", "does not hold a JSON object"),
        (b"\xff\xfe{", "is not UTF-8 text"),
    ],
    ids=["huge integer", "deep nesting", "not JSON", "not an object", "not UTF-8"],
)
def test_unreadable_json_is_a_corrupt_file_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, content: bytes, message: str
) -> None:
    """The Kit window shows the error: it names the file, and only the log gets its folder."""
    path = tmp_path / "settings.json"
    path.write_bytes(content)
    with pytest.raises(CorruptFileError) as raised:
        read_json_object(path)
    assert str(raised.value) == f"settings.json {message}"
    assert f"{path} {message}" in caplog.text


class _Locked:
    """Raises ``PermissionError`` for the first ``failures`` calls, as a file in use does."""

    def __init__(self, action: Callable[..., object], failures: int) -> None:
        self.action = action
        self.failures = failures
        self.calls = 0

    def __call__(self, *args: object) -> object:
        self.calls += 1
        if self.calls <= self.failures:
            raise PermissionError(13, "The file is in use")
        return self.action(*args)


def test_a_write_waits_for_a_file_locked_for_a_moment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "f.json"
    write_json_atomic(path, {"n": 1})
    monkeypatch.setattr(_files.os, "replace", locked := _Locked(os.replace, 2))
    write_json_atomic(path, {"n": 2})
    assert locked.calls == 3
    assert read_json_object(path) == {"n": 2}


def test_a_write_gives_up_on_a_file_that_stays_locked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "f.json"
    write_json_atomic(path, {"n": 1})
    monkeypatch.setattr(_files.os, "replace", locked := _Locked(os.replace, 99))
    with pytest.raises(ConfigError, match="in use"):
        write_json_atomic(path, {"n": 2})
    assert locked.calls == 4
    assert read_json_object(path) == {"n": 1}
    assert [p.name for p in tmp_path.glob("*.tmp")] == []


def test_a_read_waits_for_the_lock_only_when_asked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "f.json"
    write_json_atomic(path, {"n": 1})
    raw = path.read_bytes()
    monkeypatch.setattr(Path, "read_bytes", _Locked(lambda: raw, 1))
    with pytest.raises(ConfigError, match="in use"):
        read_json_object(path)
    monkeypatch.setattr(Path, "read_bytes", _Locked(lambda: raw, 1))
    assert read_json_object(path, wait_for_lock=True) == {"n": 1}


@pytest.mark.parametrize("conditional", [False, True])
@pytest.mark.parametrize("no_folder", [False, True])
def test_a_failed_write_shows_the_name_and_logs_the_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    conditional: bool,
    no_folder: bool,
) -> None:
    folder = tmp_path / "sessions"
    if no_folder:
        folder.write_text("a file where the folder should be", encoding="utf-8")
    path = folder / "f.json"

    def full(_fd: int) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(_files.os, "fsync", full)
    with pytest.raises(ConfigError) as error:
        if conditional:
            replace_if_unchanged(path, b"{}", None)
        else:
            write_json_atomic(path, {"n": 1})
    text = str(error.value)
    assert text.startswith("cannot create sessions: " if no_folder else "cannot write f.json: No space left")
    assert tmp_path.name not in text
    assert str(folder if no_folder else path) in caplog.text


def test_the_content_is_checked_again_after_every_wait_for_a_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "f.json"
    write_json_atomic(path, {"n": 1})
    end = FileEnd.of(path.read_bytes())

    def locked_then_changed(_src: object, _dst: object) -> None:
        path.write_bytes(b'{"n": 9}')  # the process that held the file wrote it
        raise PermissionError(13, "The file is in use")

    monkeypatch.setattr(_files.os, "replace", locked_then_changed)
    assert replace_if_unchanged(path, b'{"n": 2}', end) is NotReplaced.CHANGED
    assert path.read_bytes() == b'{"n": 9}'
    assert list(tmp_path.glob("*.tmp")) == []


def test_a_new_file_never_replaces_one_that_appears_at_that_moment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two hosts go on with the same old chat at once, and both want the same new name."""
    path = tmp_path / "f.jsonl"

    def after_another(name: str) -> None:
        call = getattr(os, name)

        def change(src: Path, dst: Path) -> None:
            path.write_bytes(b"theirs")
            call(src, dst)

        monkeypatch.setattr(_files.os, name, change)

    for name in ("replace", "link", "rename"):
        after_another(name)
    assert replace_if_unchanged(path, b"ours", None) is NotReplaced.CHANGED
    assert path.read_bytes() == b"theirs"
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.skipif(sys.platform == "win32", reason="Windows names a new file without a hard link")
def test_a_new_file_on_a_disk_without_hard_links(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_links(_src: Path, _dst: Path) -> None:
        raise PermissionError(1, "Operation not permitted")  # what exFAT answers

    monkeypatch.setattr(_files.os, "link", no_links)
    path = tmp_path / "f.jsonl"
    assert replace_if_unchanged(path, b"one", None) == FileEnd.of(b"one")
    assert replace_if_unchanged(path, b"two", None) is NotReplaced.CHANGED
    assert list(tmp_path.glob("*.tmp")) == []
    assert path.read_bytes() == b"one"


# Appending


def _file(path: Path, content: bytes) -> tuple[Path, FileEnd]:
    path.write_bytes(content)
    return path, FileEnd.of(content)


@pytest.mark.parametrize("size", [0, 10, TAIL_BYTES, TAIL_BYTES + 1, 3 * TAIL_BYTES])
def test_an_append_adds_the_line_and_returns_the_new_end(tmp_path: Path, size: int) -> None:
    path, end = _file(tmp_path / "f.jsonl", b"x" * size)
    for line in (b"short\n", b"y" * (2 * TAIL_BYTES) + b"\n"):
        before = path.read_bytes()
        end = append_if_unchanged(path, line, end)
        assert isinstance(end, FileEnd)
        assert path.read_bytes() == before + line
        assert end == FileEnd.of(before + line)


def test_nothing_is_appended_to_a_file_that_changed_or_is_gone(tmp_path: Path) -> None:
    path, end = _file(tmp_path / "f.jsonl", b"x" * TAIL_BYTES * 2)
    for content in (b"x" * TAIL_BYTES * 2 + b"y", b"x" * TAIL_BYTES, b"x" * (TAIL_BYTES * 2 - 1) + b"y"):
        path.write_bytes(content)
        assert append_if_unchanged(path, b"more\n", end) is NotReplaced.CHANGED
        assert path.read_bytes() == content
    path.unlink()
    assert append_if_unchanged(path, b"more\n", end) is NotReplaced.MISSING
    assert not path.exists()  # it is not created


@pytest.mark.parametrize("written", [0, 3, 5])
def test_what_a_failed_append_wrote_is_taken_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, written: int
) -> None:
    path, end = _file(tmp_path / "f.jsonl", b"one\n")

    def full(_fd: int) -> None:
        os.truncate(path, 4 + written)
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patched:
        patched.setattr(_files.os, "fsync", full)
        with pytest.raises(ConfigError, match=r"cannot write f\.jsonl: No space left on device"):
            append_if_unchanged(path, b"two!\n", end)
    assert path.read_bytes() == b"one\n"
    assert isinstance(append_if_unchanged(path, b"two!\n", end), FileEnd)


def test_a_failed_append_leaves_what_another_process_wrote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, end = _file(tmp_path / "f.jsonl", b"one\n")

    def full(_fd: int) -> None:
        path.write_bytes(b"one\ntheirs\n")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(_files.os, "fsync", full)
    with pytest.raises(ConfigError, match="No space left"):
        append_if_unchanged(path, b"ours\n", end)
    assert path.read_bytes() == b"one\ntheirs\n"


@pytest.mark.parametrize("theirs", [b"one\ntheirs\n", b"one\ntheirs\nours\n", None])
def test_an_append_at_the_same_moment_as_another_process_is_noticed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, theirs: bytes | None
) -> None:
    """The other one writes, or deletes the file, between the check and the write."""
    path, end = _file(tmp_path / "f.jsonl", b"one\n")
    sync = os.fsync

    def interfere(fd: int) -> None:
        sync(fd)
        if theirs is not None:
            path.write_bytes(theirs)

    monkeypatch.setattr(_files.os, "fsync", interfere)
    if theirs is None:
        ends = iter([True, FileNotFoundError(2, "gone")])

        def ends_as(_path: Path, _end: FileEnd) -> bool:
            if isinstance(answer := next(ends), Exception):
                raise answer
            return answer

        monkeypatch.setattr(_files, "_ends_as", ends_as)
    expected = NotReplaced.MISSING if theirs is None else NotReplaced.CHANGED
    assert append_if_unchanged(path, b"ours\n", end) is expected


def test_an_append_waits_for_a_file_locked_for_a_moment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, end = _file(tmp_path / "f.jsonl", b"one\n")
    monkeypatch.setattr(_files.os, "open", locked := _Locked(os.open, 2))
    assert isinstance(append_if_unchanged(path, b"two\n", end), FileEnd)
    assert locked.calls == 3
    monkeypatch.setattr(_files.os, "open", _Locked(os.open, 99))
    with pytest.raises(FileUnavailableError, match=r"cannot write f\.jsonl: The file is in use"):
        append_if_unchanged(path, b"three\n", end.plus(b"two\n"))
    assert path.read_bytes() == b"one\ntwo\n"


def test_only_abandoned_temporary_files_are_deleted(tmp_path: Path) -> None:
    old = time.time() - STALE_TEMP_AGE_S - 60
    unique = uuid.uuid4().hex
    stale = tmp_path / ".abc.json.123.tmp"  # as up to 2.0.1
    stale_too = tmp_path / f".abc.json.123.{unique}.tmp"
    of_chats = [tmp_path / f".{name}.123.{unique}.tmp" for name in ("abc.jsonl", "index.cache")]
    others = [
        tmp_path / name
        for name in (".notes.tmp", "abc.json", "abc.json.123.tmp", ".x.json.tmp", f".x.json.{unique}.tmp")
    ]
    for path in (stale, stale_too, *of_chats, *others):
        path.write_text("{", encoding="utf-8")
        os.utime(path, (old, old))
    young = [tmp_path / ".abc.json.456.tmp", tmp_path / f".abc.json.456.{unique}.tmp"]
    for path in young:  # maybe writes of other processes
        path.write_text("{", encoding="utf-8")

    assert remove_stale_temp_files(tmp_path) == 4
    assert not any(path.exists() for path in (stale, stale_too, *of_chats))
    assert all(path.exists() for path in (*young, *others))
    assert remove_stale_temp_files(tmp_path / "missing") == 0


def test_two_containers_can_write_the_same_file_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both are process 1 of their container, so the number alone gave both the same temporary file."""
    path = tmp_path / "f.json"
    monkeypatch.setattr(_files.os, "getpid", lambda: 1)
    replace = os.replace
    names: list[str] = []

    def the_other_writes_first(source: Path, target: Path) -> None:
        names.append(source.name)
        if len(names) == 1:
            write_json_atomic(path, {"from": "the other"})
            assert read_json_object(path) == {"from": "the other"}
        replace(source, target)

    monkeypatch.setattr(_files.os, "replace", the_other_writes_first)
    write_json_atomic(path, {"from": "us"})
    assert read_json_object(path) == {"from": "us"}
    assert len(set(names)) == 2
    assert list(tmp_path.glob(".*.tmp")) == []


def test_a_temporary_file_that_is_already_there_is_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixed = uuid.uuid4()
    monkeypatch.setattr(_files.uuid, "uuid4", lambda: fixed)
    taken = tmp_path / f".f.json.{os.getpid()}.{fixed.hex}.tmp"
    taken.write_text("of another process", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"cannot write f\.json"):
        write_json_atomic(tmp_path / "f.json", {"n": 1})
    assert taken.read_text(encoding="utf-8") == "of another process"


def test_a_folder_that_cannot_be_looked_at_is_a_config_error(tmp_path: Path) -> None:
    """``Path.exists`` raises for some errors, such as this name; it did so out of every handler."""
    with pytest.raises(ConfigError, match="cannot create "):
        ensure_private_dir(tmp_path / ("x" * 300) / "sessions")


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="needs a user that a mode can stop")
def test_a_folder_that_this_user_may_not_enter_is_a_config_error(tmp_path: Path) -> None:
    locked = tmp_path / "locked"
    locked.mkdir(mode=0)
    try:
        with pytest.raises(ConfigError, match="cannot create sessions: Permission denied"):
            ensure_private_dir(locked / "sessions")
    finally:
        locked.chmod(0o700)


def test_bad_bytes_are_corrupt_but_io_errors_are_not(tmp_path: Path) -> None:
    path = tmp_path / "f.json"
    path.write_bytes(b"\xff\xfe{")
    with pytest.raises(CorruptFileError, match="not UTF-8"):
        read_json_object(path)
    with pytest.raises(ConfigError, match="cannot read") as io_error:
        read_json_object(tmp_path)  # a directory: reading it fails with an OSError
    assert not isinstance(io_error.value, CorruptFileError)
    assert read_json_object(tmp_path / "missing.json") is None


def test_lone_surrogates_are_written_as_escapes_and_read_back_exactly(tmp_path: Path) -> None:
    path = tmp_path / "f.json"
    data: JsonObject = {"text": "half a pair: \ud83d, and é"}
    write_json_atomic(path, data)
    raw = path.read_bytes()
    raw.decode("utf-8")  # still valid UTF-8, so the next read does not see a corrupt file
    assert b"\\ud83d" in raw
    assert read_json_object(path) == data


def test_text_without_surrogates_stays_readable(tmp_path: Path) -> None:
    path = tmp_path / "f.json"
    write_json_atomic(path, {"text": "café"})
    assert "café" in path.read_text(encoding="utf-8")


def test_a_text_for_the_user_names_the_home_folder_as_a_sign(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The name of that folder is often the name of a person."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "somebody")
    settings = tmp_path / "somebody" / ".omni_lm_chat" / "settings.json"
    assert home_path(settings) == "~/.omni_lm_chat/settings.json"
    assert home_path(tmp_path / "settings.json") == str(tmp_path / "settings.json")

    def no_home() -> Path:
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(Path, "home", no_home)
    assert home_path(settings) == str(settings)
