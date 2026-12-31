# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Chat session persistence, Kit-free (port of v1 ``logic/chat_history.py``).

One file per session in ``default_history_dir()``: ``$LM_CHAT_STORAGE_PATH`` when set, else
``~/.lm_chat/sessions`` (both as in v1). The directory is ``0o700`` and every file ``0o600``.
The file name is the session id.

What this version writes, ``<id>.jsonl``, has one JSON object per line: a header, and then
one line for each save, with the messages that it added::

    {"schema_version": 3, "id", "title", "created_at"}                  # Unix seconds
    {"title", "messages": [{"role", "content",
                            "tool_calls": [{"id", "name", "arguments_json", "signature"}],
                            "tool_result": {"call_id", "tool_name", "content", "is_error", "trusted"},
                            "reasoning": [{"text", "signature"}],
                            "blocks": [{"kind", "index", "text"}],
                            "unsent": true, "cut_by": "output_limit"}], "updated_at"}

``title`` is in a save only if it changed. Empty message fields are left out. Reasoning
signatures, the ``trusted`` flag of tool results and the block order are kept, so a restored
conversation can be sent back to the provider unchanged. ``unsent`` marks the messages of a
turn that was refused and that no request carries. ``cut_by`` says why an answer is incomplete; versions
before 2.2 do not read it, and a value that this one does not know counts as none.

- **A save appends one line**, so its cost does not depend on the length of the chat. The first
  save of a file writes the header and one line atomically. So does a save that is not an
  addition: ``save`` says when.
- **A cut save is nothing.** If the last line has no newline or is not a JSON object, the
  process or the system stopped in the middle of it. Reading ignores it, with a warning in the
  log, and the next save writes the whole chat to a new file that replaces this one, so no line
  is ever glued to it. Any other bad line means a corrupt file.
- **Two hosts can have the same chat open.** ``ChatSession.stored`` says what this one knows
  of the file: its size and its last bytes, which hold the time of the last save. If the file is
  not like that any more, another host saved something, and it stays as it is: ``save`` writes
  this host's chat to a file of its own, under a new id. If both append at the same moment, each
  one checks the end of the file after its write, and who does not find its line there does that too.
  Nothing is lost then, but the chat of the first one also ends with that turn of the second one.

Files of older versions, all of them ``.json``, are read and never changed:

- v2, up to 2.0.2: one object with ``schema_version`` 2, ``id``, ``title``, the two times and
  ``messages`` as above. When such a chat goes on, the whole of it is written once, atomically,
  to a file whose name has the old id and the digest of the old content: ``X.json`` goes on in
  ``X-<digest>.jsonl``. While that file is there, ``X.json`` is not listed. So the list has the old
  chat until the moment when it has the new one, and never both or neither. A user who goes back
  to 2.0.2 finds ``X.json`` as 2.0.2 left it. If 2.0.2 then adds turns to it, or does so in
  another window now, its digest is another one, and both chats are listed, each with its own turns.
  Deleting the new chat deletes the old file too, first. So does deleting the old one from a list
  that another host made old.
- v1 (``session_id``, ISO times, messages with ``role``/``content``/``metadata``): user and
  assistant text is kept, other roles are dropped (v1 kept no tool-call ids, so its tool messages
  cannot be paired again). Reading one loses data, so it stays listed: its session has ``legacy``
  set, ``save`` refuses it, and ``SessionManager`` saves the continued chat under a new id.

A file with a line or a message that is not valid raises ``CorruptFileError``. ``quarantine``
moves such a file into the ``quarantine`` subdirectory, where it is kept, untouched, for the user
to inspect; ``scan`` and ``list_sessions`` never look there. A file that cannot be used for another
reason (an I/O error, a newer ``schema_version``, a v1 file with a bad date) raises a plain
``ConfigError`` and stays where it is.

The folder can hold files of other programs (LMCHAT-48), and even the settings of LM Chat: who shares a
folder with ``LM_CHAT_STORAGE_PATH`` may have both there. They are not listed, moved or deleted. A file
is a chat if it says so: it has ``messages``, and the ``schema_version`` of LM Chat or the ``session_id``
of v1. A damaged one is only moved to ``quarantine`` if its name is one that LM Chat gives
(``is_own_file``). With any other name it can be of anybody, and stays where it is. The user hears of it
if its start looks like a chat.

``scan`` reads only the files that are new or changed since the last time: ``_chat_index`` has the
rest. The first scan of a folder has to read them all, so a host that cannot wait gives it a limit, and
a thread does the rest (``SessionManager.restore_latest``). Session files have no size limit: what was
saved can be read again.

``export_json`` gives the v2 object, which 2.0.2 can import too. What ``import_json`` gets is input from
outside: it has limits (``MAX_IMPORT_BYTES``, ``MAX_IMPORT_ENTRIES``, ``MAX_IMPORT_TURN``), the chat always
gets an id of ours, so no text can replace a chat or hide one, and its times are not in the future.
``app.chat_files`` has the files.

Only messages are stored: the provider settings, and with them API keys and request
headers, never reach a session file.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import stat
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import StrEnum
from functools import partial
from pathlib import Path
from typing import TypeVar, cast

from ..domain.errors import ConfigError
from ..domain.messages import (
    BlockKind,
    ContentBlock,
    CutBy,
    Message,
    ReasoningBlock,
    Role,
    ToolCall,
    ToolResult,
)
from ..domain.values import JsonObject, JsonValue
from ..scene.file_lock import retry_while_locked
from ._chat_index import IndexEntry, read_index, write_index
from ._files import (
    CorruptFileError,
    FileEnd,
    FileUnavailableError,
    NotReplaced,
    append_if_unchanged,
    content_digest,
    corrupt_file,
    encode_json,
    ensure_private_dir,
    file_error,
    read_content,
    read_json_with_digest,
    remove_stale_temp_files,
    replace_if_unchanged,
    user_path,
    write_atomic,
)

__all__ = [
    "DEFAULT_TITLE",
    "EXPORTS_DIR",
    "LINES_SCHEMA_VERSION",
    "MAX_IMPORT_BYTES",
    "MAX_IMPORT_ENTRIES",
    "MAX_IMPORT_TURN",
    "MAX_TITLE_CHARS",
    "QUARANTINE_DIR",
    "SCHEMA_VERSION",
    "STORAGE_PATH_VARIABLE",
    "ChatSession",
    "CorruptFileError",
    "HistoryStore",
    "NotReplaced",
    "SessionScan",
    "SessionSummary",
    "StoredFile",
    "default_history_dir",
    "generate_title",
    "goes_on_in",
    "is_own_file",
    "new_session_id",
    "safe_session_id",
    "session_from_json",
    "session_to_json",
]

_LOG = logging.getLogger(__name__)
_Names = TypeVar("_Names", bound=StrEnum)

SCHEMA_VERSION = 2  # of one JSON object: the files up to 2.0.2, and exported chats
LINES_SCHEMA_VERSION = 3  # of the files with one JSON object per line
DEFAULT_TITLE = "New chat"
_CUT_BY = {cut_by.value: cut_by for cut_by in CutBy}
MAX_TITLE_CHARS = 120  # longer titles in a file are cut when it is read
MAX_IMPORT_BYTES = 10_000_000  # as v1: a bound on memory for one imported text
MAX_IMPORT_ENTRIES = 50_000  # and on what is made of it: messages, tool calls and parts of an answer
MAX_IMPORT_TURN = 5_000  # messages and tool calls: the window always draws all of the last turn
EXPORTS_DIR = "exports"
STORAGE_PATH_VARIABLE = "LM_CHAT_STORAGE_PATH"
QUARANTINE_DIR = "quarantine"
_UNSAFE_ID_CHARS = re.compile(r"[^A-Za-z0-9_-]")
_LINES = ".jsonl"  # the suffix of the files that this version writes
_OLD = ".json"  # and of those that it only reads
_DIGEST_CHARS = 12  # of the digest of an old file, in the id of the chat that goes on from it
_MAX_OLD_ID_CHARS = 200  # so that the longest id still gives a file name
_GOES_ON = re.compile(rf"(.+)-([0-9a-f]{{{_DIGEST_CHARS}}})")
_OWN_ID = re.compile(rf"[0-9a-f]{{32}}(?:-[0-9a-f]{{{_DIGEST_CHARS}}})?")  # what ``new_session_id`` gives
_START_BYTES = 4096  # of a file with another name, to see whether it can be a chat
_CHAT_KEYS = re.compile(rb'"(?:schema_version|session_id)"\s*:')
# Up to 2.0.1 the name of a temporary file had no random part, so only the rest of it says that it is ours.
_OLD_TEMP_NAME = re.compile(rf"\.{_OWN_ID.pattern}\.json\.\d+\.tmp")


def default_history_dir() -> Path:
    """``$LM_CHAT_STORAGE_PATH`` when set, else ``~/.lm_chat/sessions``.

    Raises: as ``user_path``.
    """
    return user_path(STORAGE_PATH_VARIABLE, ".lm_chat", "sessions")


def safe_session_id(session_id: str) -> str:
    """``session_id`` without characters that are unsafe in a file name.

    Raises:
        ValueError: nothing is left.
    """
    safe = _UNSAFE_ID_CHARS.sub("", session_id)
    if not safe:
        raise ValueError("a session id needs at least one letter, digit, '_' or '-'")
    return safe


def new_session_id() -> str:
    """A random session id."""
    return uuid.uuid4().hex


def _next_id(old_id: str, digest: str) -> str:
    """The id under which the chat of a ``.json`` file with this content goes on."""
    return f"{old_id[:_MAX_OLD_ID_CHARS]}-{digest[:_DIGEST_CHARS]}"


def is_own_file(file_name: str) -> bool:
    """True if ``file_name`` is one that LM Chat gives to a chat. Then a damaged file is ours too."""
    stem, _, suffix = file_name.rpartition(".")
    return f".{suffix}" in (_OLD, _LINES) and _OWN_ID.fullmatch(stem) is not None


def goes_on_in(old_id: str, session_id: str) -> bool:
    """True if ``session_id`` is the id of a chat that went on from the ``.json`` file of ``old_id``."""
    match = _GOES_ON.fullmatch(session_id)
    return match is not None and match[1] == old_id[:_MAX_OLD_ID_CHARS]


def generate_title(prompt: str, max_chars: int = 42) -> str:
    """A title from the first prompt: code fences and extra whitespace removed, cut with '...'."""
    cleaned = re.sub(r"^```\w*\s*", "", prompt.strip())
    cleaned = re.sub(r"\s+", " ", cleaned.replace("```", "")).strip()
    if not cleaned:
        return DEFAULT_TITLE
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars].rstrip() + "..."


@dataclass(frozen=True, slots=True)
class SessionSummary:
    """List entry for one stored session. Times are Unix seconds."""

    id: str
    title: str
    updated_at: float
    message_count: int


@dataclass(frozen=True, slots=True)
class SessionScan:
    """Result of ``HistoryStore.scan``.

    ``sessions``: the readable sessions, newest first. ``corrupt``: names of files whose
    content is not a valid session (``CorruptFileError``) and that are surely ours
    (``is_own_file``): candidates for ``quarantine``. ``unreadable``: names of files that could not
    be read for another reason, or are damaged and have another name. ``unread``: how many
    files there was no time to read. Files of other programs are in none of them.
    """

    sessions: tuple[SessionSummary, ...]
    corrupt: tuple[str, ...] = ()
    unreadable: tuple[str, ...] = ()
    unread: int = 0


@dataclass(frozen=True, slots=True)
class StoredFile:
    """What this host knows of the file that holds a session: what it last read or wrote there.

    ``mark`` tells whether another host changed the file since: the ``FileEnd`` of a ``.jsonl`` file,
    or the digest of all of an older ``.json`` file, which is read whole only when the chat goes on.
    """

    session_id: str  # the id it belongs to: with another one, a session has no file yet
    name: str
    mark: FileEnd | str
    title: str
    created_at: float
    messages: tuple[Message, ...]
    cut: bool = False  # it ends in a save that was cut


@dataclass(frozen=True, slots=True)
class ChatSession:
    """A stored conversation, including tool calls, tool results and reasoning.

    ``legacy``: read from a v1 file. ``HistoryStore.save`` refuses it, so that file is never
    overwritten; save a copy with a new id instead.

    ``stored``: the file it was last read from or written to (None: no file yet). A changed
    session keeps it until it is saved, and ``save`` writes what the file lacks. Nothing here
    ever changes, so a thread can save a session while the host goes on.
    """

    id: str
    title: str
    created_at: float
    updated_at: float
    messages: tuple[Message, ...]
    legacy: bool = False
    stored: StoredFile | None = field(default=None, compare=False, repr=False)


class _NotAChatError(ConfigError):
    """Another program put this file there."""


class _NoTimeError(ConfigError):
    """The file has to be read, and there is no time left for it."""


@dataclass(frozen=True, slots=True)
class _Seen:
    """What a scan has found so far. ``stop_at``: when it stops reading, once it has ``read`` one session."""

    stop_at: float | None
    found: dict[str, IndexEntry] = field(default_factory=dict[str, IndexEntry])
    corrupt: list[str] = field(default_factory=list[str])
    unreadable: list[str] = field(default_factory=list[str])
    unread: list[str] = field(default_factory=list[str])
    read: list[str] = field(default_factory=list[str])

    @property
    def is_late(self) -> bool:
        return self.stop_at is not None and bool(self.read) and time.monotonic() >= self.stop_at


class HistoryStore:
    """One file per session in ``directory`` (see the module docstring)."""

    def __init__(self, directory: Path | None = None) -> None:
        self._directory = default_history_dir() if directory is None else directory

    @property
    def directory(self) -> Path:
        """Where session files are stored."""
        return self._directory

    def _path(self, session_id: str, suffix: str = _LINES) -> Path:
        """The file of ``session_id``.

        Raises:
            ValueError: the id has a character that is unsafe in a file name. Ids are
                not sanitised here, so "a.b" and "ab" can never share one file.
        """
        if safe_session_id(session_id) != session_id:
            raise ValueError("a session id may hold only letters, digits, '_' and '-'")
        return self._directory / f"{session_id}{suffix}"

    @property
    def quarantine_directory(self) -> Path:
        """Where ``quarantine`` moves corrupt session files."""
        return self._directory / QUARANTINE_DIR

    @property
    def exports_directory(self) -> Path:
        """Where the window puts the chats that the user exports. Nothing here lists or deletes them."""
        return self._directory / EXPORTS_DIR

    def list_sessions(self) -> tuple[SessionSummary, ...]:
        """Return stored sessions, newest first. Unreadable files are skipped with a warning."""
        return self.scan().sessions

    def scan(self, limit_s: float | None = None) -> SessionScan:
        """List the saved sessions; see ``SessionScan``. No session file is moved or changed.

        Only the files that the index does not know as they are now are read, and then the index
        is corrected. Files of other programs (see the module docstring) and temporary files of an
        interrupted write are not session files and are ignored. A file that cannot be read is
        tried once more after all the others, without waiting: another process may have held it for
        a moment.

        ``limit_s``: read no more files after so many seconds. The newest files come first, and at least
        one session is read. The next scan goes on from there, because the index has what was read.

        Raises:
            ConfigError: the directory exists but cannot be listed.
        """
        stop_at = None if limit_s is None else time.monotonic() + limit_s
        try:
            if not self._directory.is_dir():
                return SessionScan(())
            # Not ``glob``: that finds nothing in a folder that this user cannot read, and says nothing.
            paths = sorted(p for p in self._directory.iterdir() if p.name.endswith((_OLD, _LINES)))
        except OSError as exc:
            raise file_error("list", self._directory, exc) from exc
        known = read_index(self._directory)
        pending = [p for p in paths if p.stem and not _UNSAFE_ID_CHARS.search(p.stem)]
        if limit_s is not None:
            pending.sort(key=_time_of, reverse=True)
        seen = _Seen(stop_at)
        for last_try in (False, True):
            pending = [p for p in pending if not self._look_at(p, known.get(p.name), seen, last_try=last_try)]
        settled = {name: entry for name, entry in seen.found.items() if entry.settled}
        if settled != known:
            write_index(self._directory, settled)
        summaries = _summaries(seen.found, frozenset((*seen.unreadable, *seen.unread)))
        return SessionScan(
            summaries, tuple(sorted(seen.corrupt)), tuple(sorted(seen.unreadable)), len(seen.unread)
        )

    def _look_at(self, path: Path, noted: IndexEntry | None, seen: _Seen, *, last_try: bool) -> bool:
        """Put one file where it belongs in ``seen``. False: it has to be tried again."""
        try:
            entry = self._entry(path, noted, may_read=not seen.is_late)
        except _NoTimeError:
            seen.unread.append(path.name)
        except _NotAChatError:
            _LOG.info("history: %s is not a chat of LM Chat: it is left alone", path.name)
        except CorruptFileError as exc:
            _LOG.warning("history: %s is not a valid session: %s", path.name, exc)
            (seen.corrupt if is_own_file(path.name) else seen.unreadable).append(path.name)
        except ConfigError as exc:
            if not last_try:
                return False
            _LOG.warning("history: %s skipped: %s", path.name, exc)
            seen.unreadable.append(path.name)
        else:
            if entry is not None:
                seen.found[path.name] = entry
                if entry is not noted:
                    seen.read.append(path.name)
        return True

    def _entry(self, path: Path, known: IndexEntry | None, *, may_read: bool) -> IndexEntry | None:
        """What the list needs of one file: ``known`` if the file is as noted there. None: not a file.

        Raises: as ``_read``. _NoTimeError if the file has to be read, and ``may_read`` is False.
        """
        try:
            info = path.stat()  # before reading: what is added after this makes the entry an old one
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise file_error("read", path, exc) from exc
        if not stat.S_ISREG(info.st_mode):
            return None
        if known is not None and (known.size, known.time_ns) == (info.st_size, info.st_mtime_ns):
            return known
        if not may_read:
            raise _NoTimeError(path.name)
        session = self._read(path)
        return IndexEntry(
            info.st_size,
            info.st_mtime_ns,
            session.title,
            session.updated_at,
            len(session.messages),
            _old_digest(session),
        )

    def remove_stale_temp_files(self) -> int:
        """Delete temporary files that interrupted writes of LM Chat left here; return how many."""
        return remove_stale_temp_files(self._directory, _OLD_TEMP_NAME)

    def quarantine(self, file_name: str) -> Path:
        """Move the session file ``file_name`` into ``quarantine_directory``; return its new path.

        The file keeps its content and gets a unique name, ``<id>.<UTC time>[.<n>]`` and its suffix,
        so a later file with the same name never overwrites it.

        Raises:
            KeyError: there is no such file (already moved or deleted).
            ValueError: ``file_name`` is not the name of a session file.
            ConfigError: the file exists but could not be moved.
        """
        stem, dot, end = file_name.rpartition(".")
        suffix = dot + end
        if not stem or suffix not in (_OLD, _LINES) or _UNSAFE_ID_CHARS.search(stem):
            raise ValueError(f"not a session file name: {file_name!r}")
        source = self._directory / file_name
        if not source.is_file():
            raise KeyError(file_name)
        target_dir = self.quarantine_directory
        ensure_private_dir(target_dir)
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        target = target_dir / f"{stem}.{stamp}{suffix}"
        number = 1
        while target.exists():
            target = target_dir / f"{stem}.{stamp}.{number}{suffix}"
            number += 1
        try:
            os.replace(source, target)
        except FileNotFoundError:
            raise KeyError(file_name) from None
        except OSError as exc:
            raise file_error("move", source, exc) from exc
        return target

    def load(self, session_id: str) -> ChatSession:
        """Load one session.

        A list that another host made old can still ask for a chat of 2.0 that has gone on since:
        the chat is then the one that went on, with its new id.

        Raises:
            KeyError: no session with ``session_id``. A file of another program is none.
            CorruptFileError: the file's content is not a valid session.
            ConfigError: the file exists but cannot be read.
        """
        try:
            return self._load(session_id)
        except (ValueError, _NotAChatError):
            raise KeyError(session_id) from None

    def _load(self, session_id: str) -> ChatSession:
        """``load``, which also raises ValueError for an id that is not safe, and _NotAChatError."""
        path = self._path(session_id)
        if _is_file(path):
            return self._read(path, wait_for_lock=True)
        old = self._path(session_id, _OLD)
        if _is_file(old):
            session = self._read(old, wait_for_lock=True)
            path = self._path(_next_id(session_id, _old_digest(session)))
            return self._read(path, wait_for_lock=True) if _is_file(path) else session
        if (old_file := self._old_file(session_id)) is not None:
            return self._read(old_file, session_id, wait_for_lock=True)
        raise KeyError(session_id)

    def _old_file(self, session_id: str) -> Path | None:
        """The ``.json`` file from which the chat ``session_id`` goes on, if it still has that content.

        Raises:
            ConfigError: the file cannot be read.
        """
        match = _GOES_ON.fullmatch(session_id)
        if match is None:
            return None
        path = self._path(match[1], _OLD)
        content = read_content(path, wait_for_lock=True) if _is_file(path) else None
        if content is None or not content_digest(content).startswith(match[2]):
            return None
        return path

    def save(self, session: ChatSession) -> ChatSession:
        """Write what ``session`` has and its file lacks; return the session with its new file.

        - Its file is as ``session.stored`` says: one line is appended. If the change is not an
          addition (other messages before the new ones), or the file ends in a cut save, the
          whole chat replaces the file.
        - Another host changed the file: it stays, and the whole chat is saved under a new id.
        - The file is gone: the whole chat is written again.
        - No ``stored``: the whole chat is written, whatever a file with this id holds.
        - ``stored`` is a file of 2.0: the whole chat goes on in a new file (see the module docstring).

        A session is only ever saved by one thread at a time, and it can be any thread.

        Raises:
            ConfigError: the file could not be written; what it held is unchanged.
            ValueError: the session id is not a safe file name (see ``safe_session_id``),
                or the session is ``legacy`` (see ``ChatSession``).
        """
        result = self._save(session)
        if result is NotReplaced.MISSING:
            result = self._replace(session, None)
        if not isinstance(result, NotReplaced):
            return result
        copy = self._write(replace(session, id=new_session_id()))
        _LOG.warning("history: another host changed chat %s; this one goes on as %s", session.id, copy.id)
        return copy

    def save_if_unchanged(self, session: ChatSession) -> ChatSession | NotReplaced:
        """``save`` only if the file is still as ``session.stored`` says.

        With no ``stored``, only if there is no file. Returns the session with its new file, or
        why nothing was written.

        Raises: as ``save``.
        """
        try:
            return self._replace(session, None) if _stored(session) is None else self._save(session)
        except FileUnavailableError:
            return NotReplaced.UNAVAILABLE

    def _save(self, session: ChatSession) -> ChatSession | NotReplaced:
        """Save in the file of ``session``, if it is still as ``session.stored`` says.

        Raises: as ``save``, and FileUnavailableError.
        """
        path = self._writable_path(session)
        stored = _stored(session)
        if stored is None:
            return self._write(session)
        if isinstance(stored.mark, str):
            return self._go_on(session, stored.name, stored.mark)
        added = _added_line(session, stored)
        if added is None:
            return self._replace(session, stored.mark)
        end = append_if_unchanged(path, added, stored.mark)
        return end if isinstance(end, NotReplaced) else _with_file(session, path, end)

    def _go_on(self, session: ChatSession, old_name: str, digest: str) -> ChatSession | NotReplaced:
        """Save a chat read from a ``.json`` file in a file of its own. The old one stays."""
        old = self._directory / old_name
        try:
            content = retry_while_locked(old.read_bytes)
        except FileNotFoundError:
            return NotReplaced.MISSING
        except OSError as exc:
            raise FileUnavailableError(str(file_error("read", old, exc))) from exc
        if content_digest(content) != digest:
            return NotReplaced.CHANGED
        return self._replace(replace(session, id=_next_id(old.stem, digest)), None)

    def _write(self, session: ChatSession) -> ChatSession:
        """Write the whole chat, whatever its file holds."""
        path = self._writable_path(session)
        content = _whole_file(session)
        write_atomic(path, content)
        return _with_file(session, path, FileEnd.of(content))

    def _replace(self, session: ChatSession, expected: FileEnd | None) -> ChatSession | NotReplaced:
        """Write the whole chat if its file is as expected (None: if there is none)."""
        path = self._writable_path(session)
        end = replace_if_unchanged(path, _whole_file(session), expected)
        return end if isinstance(end, NotReplaced) else _with_file(session, path, end)

    def is_missing(self, session: ChatSession) -> bool:
        """True if the file ``session`` was read from is certainly gone (not: it cannot be checked)."""
        if session.stored is None:
            return False
        try:
            (self._directory / session.stored.name).stat()
        except FileNotFoundError:
            return True
        except OSError:
            return False
        return False

    def in_quarantine(self, session_id: str) -> bool:
        """True if a file of ``session_id`` was ever quarantined, or that cannot be checked."""
        try:
            return any(self.quarantine_directory.glob(f"{safe_session_id(session_id)}.*"))
        except OSError:
            return True

    def _writable_path(self, session: ChatSession) -> Path:
        if session.legacy:
            raise ValueError("a session read from an older file must be saved under a new id")
        return self._path(session.id)

    def delete(self, session_id: str) -> None:
        """Delete the session that ``load`` returns for ``session_id``. Missing sessions are ignored.

        The file of 2.0 from which it goes on is deleted first: otherwise it would be listed again,
        and if this stops half-way, the chat is still whole.

        Raises:
            ConfigError: a file exists but could not be deleted, or the folder cannot be read now.
        """
        try:
            path = self._path(session_id)
        except ValueError:
            return
        old = self._old_file(session_id)
        if old is None and not _is_file(path):
            old = self._path(session_id, _OLD)
            content = read_content(old, wait_for_lock=True)
            if content is None:
                return
            path = self._path(_next_id(session_id, content_digest(content)))  # another host went on with it
        for file in (old, path):
            if file is None:
                continue
            try:
                retry_while_locked(partial(file.unlink, missing_ok=True))
            except OSError as exc:
                raise file_error("delete", file, exc) from exc

    def export_json(self, session_id: str) -> str:
        """The session as v2 JSON text, for sharing or backup.

        Raises:
            KeyError: no session with ``session_id``.
            ConfigError: the stored file cannot be parsed.
        """
        return json.dumps(session_to_json(self.load(session_id)), ensure_ascii=False, indent=2)

    def import_json(self, text: str) -> ChatSession:
        """Store a session from exported JSON (v1 or v2) under a new id.

        Raises:
            ConfigError: the text is too large or is not a valid session, and nothing was written; or
                the file could not be written.
        """
        # "surrogatepass": exported text can hold a lone surrogate, which plain UTF-8 refuses.
        if len(text.encode("utf-8", "surrogatepass")) > MAX_IMPORT_BYTES:
            raise ConfigError(f"it is larger than {MAX_IMPORT_BYTES // 1_000_000} MB")
        try:
            decoded: object = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"not valid JSON (line {exc.lineno}, column {exc.colno})") from None
        except (ValueError, RecursionError):  # e.g. an integer over the digit limit, deep nesting
            raise ConfigError("not JSON this app can read") from None
        if not isinstance(decoded, dict) or not _is_a_chat(data := cast("JsonObject", decoded)):
            raise ConfigError("it is not a chat of LM Chat")
        if _entry_count(data["messages"]) > MAX_IMPORT_ENTRIES:
            raise ConfigError(f"it has more than {MAX_IMPORT_ENTRIES} messages and tool calls")
        now = time.time()
        session = session_from_json(data, "", now)
        if not session.messages:
            raise ConfigError("it has no messages")
        if _longest_turn(session.messages) > MAX_IMPORT_TURN:
            raise ConfigError(f"one of its turns has more than {MAX_IMPORT_TURN} messages and tool calls")
        updated = min(session.updated_at, now)  # one in the future would open first at every start
        return self.save(
            replace(
                session,
                id=new_session_id(),
                created_at=min(session.created_at, updated),
                updated_at=updated,
                legacy=False,
            )
        )

    def _read(self, path: Path, session_id: str | None = None, *, wait_for_lock: bool = False) -> ChatSession:
        """Read one session file. The file name is the id, if ``session_id`` is not another one.

        An id inside the file is ignored.

        Raises:
            CorruptFileError: the content is not JSON, or not a valid session of ours.
            _NotAChatError: it is of another program.
            ConfigError: the file cannot be read, is gone, or is of a newer version or a
                damaged v1 file: it is not ours to move.
        """
        if not is_own_file(path.name) and not _starts_as_a_chat(path, wait_for_lock=wait_for_lock):
            raise _NotAChatError(path.name)
        if path.suffix == _LINES:
            return self._read_lines(path, wait_for_lock=wait_for_lock)
        found = read_json_with_digest(path, wait_for_lock=wait_for_lock)
        if found is None:
            raise _disappeared(path)
        data, digest = found
        if not _is_a_chat(data):
            raise _NotAChatError(path.name)
        try:
            session = session_from_json(data, path.stem, _time_of(path))
        except ConfigError as exc:
            problem = f"{path.name}: {exc}"
            if data.get("schema_version") == SCHEMA_VERSION:
                raise CorruptFileError(problem, path.name) from None
            raise ConfigError(problem) from None
        return _with_file(replace(session, id=session_id or path.stem), path, digest)

    def _read_lines(self, path: Path, *, wait_for_lock: bool) -> ChatSession:
        """``_read`` for a ``.jsonl`` file."""
        content = read_content(path, wait_for_lock=wait_for_lock)
        if content is None:
            raise _disappeared(path)
        *lines, rest = content.split(b"\n")
        header = _json_line(lines[0]) if lines else None
        if header is None:
            raise corrupt_file(path, "is not valid JSON (line 1)")
        if "schema_version" not in header:
            raise _NotAChatError(path.name)
        try:
            _check_schema(header, LINES_SCHEMA_VERSION)
            if header["schema_version"] != LINES_SCHEMA_VERSION:
                raise ConfigError("it is not a chat file")
        except ConfigError as exc:
            raise ConfigError(f"{path.name}: {exc}") from None
        saves = [_json_line(line) for line in lines[1:]]
        cut = bool(rest)
        if not cut and saves and saves[-1] is None:
            saves.pop()
            cut = True
        if None in saves:
            raise corrupt_file(path, f"is not valid JSON (line {saves.index(None) + 2})")
        if cut:
            _LOG.warning("history: the last save of %s was cut: it is ignored", path.name)
        try:
            session = _session_from_lines(
                header, [save for save in saves if save is not None], _time_of(path)
            )
        except ConfigError as exc:
            raise CorruptFileError(f"{path.name}: {exc}", path.name) from None
        return _with_file(replace(session, id=path.stem), path, FileEnd.of(content), cut=cut)


def _stored(session: ChatSession) -> StoredFile | None:
    """The file of ``session``; None if it has none yet under this id."""
    stored = session.stored
    return stored if stored is not None and stored.session_id == session.id else None


def _with_file(session: ChatSession, path: Path, mark: FileEnd | str, *, cut: bool = False) -> ChatSession:
    """``session`` once it is what the file ``path`` holds."""
    stored = StoredFile(session.id, path.name, mark, session.title, session.created_at, session.messages, cut)
    return replace(session, stored=stored)


def _old_digest(session: ChatSession) -> str:
    """The digest of the ``.json`` file ``session`` was read from; "" for another file."""
    mark = "" if session.stored is None else session.stored.mark
    return mark if isinstance(mark, str) else ""


def _is_file(path: Path) -> bool:
    """True if there is such a file.

    Raises:
        ConfigError: it cannot be told now, for example because a network folder is gone.
    """
    try:
        return stat.S_ISREG(path.stat().st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as exc:
        raise file_error("read", path, exc) from exc


def _starts_as_a_chat(path: Path, *, wait_for_lock: bool) -> bool:
    """Whether a file whose name LM Chat does not give can be a chat all the same, by its first bytes.

    So a long file of another program is not read whole each time.

    Raises:
        ConfigError: the file cannot be read, or is gone.
    """

    def start() -> bytes:
        with path.open("rb") as handle:
            return handle.read(_START_BYTES)

    try:
        return _CHAT_KEYS.search(retry_while_locked(start) if wait_for_lock else start()) is not None
    except FileNotFoundError:
        raise _disappeared(path) from None
    except OSError as exc:
        raise file_error("read", path, exc) from exc


def _is_a_chat(data: JsonObject) -> bool:
    """Whether ``data`` says that it is a chat of LM Chat, v2 or v1, of any version."""
    return "messages" in data and ("schema_version" in data or "session_id" in data)


def _entry_count(messages: JsonValue) -> int:
    """How many messages there are, with their tool calls, blocks and reasoning."""
    if not isinstance(messages, list):
        return 0
    parts = [m.get(k) for m in messages if isinstance(m, dict) for k in ("tool_calls", "blocks", "reasoning")]
    return len(messages) + sum(len(part) for part in parts if isinstance(part, list))


def _longest_turn(messages: Iterable[Message]) -> int:
    """How many messages and tool calls the longest turn has."""
    longest = count = 0
    for message in messages:
        count = 1 if message.role == Role.USER else count + 1 + len(message.tool_calls)
        longest = max(longest, count)
    return longest


def _disappeared(path: Path) -> ConfigError:
    return ConfigError(f"{path.name} disappeared while it was read")


def _time_of(path: Path) -> float:
    """When the file changed, for a session without its own times."""
    try:
        return path.stat().st_mtime
    except OSError:
        return time.time()


def _summaries(found: Mapping[str, IndexEntry], unreadable: frozenset[str]) -> tuple[SessionSummary, ...]:
    """The list of the readable files, newest first, without the old files whose chat went on.

    A file whose chat went on in a corrupt one is listed: the caller moves the corrupt one away.
    """
    summaries: list[SessionSummary] = []
    for name, entry in found.items():
        session_id, _, _ = name.rpartition(".")
        if name.endswith(_OLD):
            next_id = _next_id(session_id, entry.digest)
            if any(f"{next_id}{_LINES}" in names for names in (found, unreadable)):
                continue
            if any(f"{session_id}{_LINES}" in names for names in (found, unreadable)):
                session_id = next_id  # another chat has its id: see ``HistoryStore.load``
        summaries.append(SessionSummary(session_id, entry.title, entry.updated_at, entry.message_count))
    return tuple(sorted(summaries, key=lambda s: s.updated_at, reverse=True))


# --- serialization ------------------------------------------------------------------


def _call_to_json(call: ToolCall) -> JsonObject:
    data: JsonObject = {"id": call.id, "name": call.name, "arguments_json": call.arguments_json}
    if call.signature is not None:
        data["signature"] = call.signature
    return data


def _message_to_json(message: Message) -> JsonObject:
    data: JsonObject = {"role": message.role.value, "content": message.content}
    if message.tool_calls:
        data["tool_calls"] = [_call_to_json(c) for c in message.tool_calls]
    if message.tool_result is not None:
        r = message.tool_result
        data["tool_result"] = {
            "call_id": r.call_id,
            "tool_name": r.tool_name,
            "content": r.content,
            "is_error": r.is_error,
            "trusted": r.trusted,
        }
    if message.reasoning:
        data["reasoning"] = [{"text": r.text, "signature": r.signature} for r in message.reasoning]
    if message.blocks:
        data["blocks"] = [{"kind": b.kind.value, "index": b.index, "text": b.text} for b in message.blocks]
    if message.unsent:
        data["unsent"] = True
    if message.cut_by is not None:
        data["cut_by"] = message.cut_by.value
    return data


def session_to_json(session: ChatSession) -> JsonObject:
    """The v2 JSON object of ``session``."""
    return {
        "schema_version": SCHEMA_VERSION,
        "id": session.id,
        "title": session.title,
        "created_at": session.created_at,
        "updated_at": session.updated_at,
        "messages": [_message_to_json(m) for m in session.messages],
    }


def _save_line(session: ChatSession, first: int = 0, **changed: JsonValue) -> bytes:
    """The line of one save: ``changed``, the messages from ``first`` on, and last the time.

    The end of the file (``FileEnd``) tells one save from another by that time.
    """
    messages: list[JsonValue] = [_message_to_json(m) for m in session.messages[first:]]
    return encode_json({**changed, "messages": messages, "updated_at": session.updated_at})


def _whole_file(session: ChatSession) -> bytes:
    """The content of a new ``.jsonl`` file: the header and one save."""
    header: JsonObject = {
        "schema_version": LINES_SCHEMA_VERSION,
        "id": session.id,
        "title": session.title,
        "created_at": session.created_at,
    }
    return encode_json(header) + _save_line(session)


def _added_line(session: ChatSession, stored: StoredFile) -> bytes | None:
    """The line that brings ``stored`` up to ``session``; None if no added line can."""
    count = len(stored.messages)
    if stored.cut or session.created_at != stored.created_at or session.messages[:count] != stored.messages:
        return None
    if session.title != stored.title:
        return _save_line(session, count, title=session.title)
    return _save_line(session, count)


def _json_line(line: bytes) -> JsonObject | None:
    """The object on one line; None if there is no JSON object."""
    try:
        data: object = json.loads(line.decode("utf-8-sig"))
    except (ValueError, RecursionError):
        return None
    return cast("JsonObject", data) if isinstance(data, dict) else None


def _session_from_lines(header: JsonObject, saves: Sequence[JsonObject], fallback_time: float) -> ChatSession:
    """The session of a ``.jsonl`` file.

    Raises:
        ConfigError: a time or a message is not valid.
    """
    title = header.get("title")
    created = _time(header.get("created_at"), fallback_time)
    updated = created
    messages: list[Message] = []
    for save in saves:
        title = save.get("title", title)
        updated = _time(save.get("updated_at"), updated)
        messages.extend(_messages(save.get("messages"), len(messages) + 1))
    return ChatSession(_text(header.get("id")), _title(title), created, updated, tuple(messages))


def _text(value: JsonValue) -> str:
    return value if isinstance(value, str) else ""


def _string(data: JsonObject, key: str) -> str:
    """The text of a field of a message; "" if it is absent.

    Raises:
        ValueError: it is something else, for example a list of parts. Nothing is dropped.
    """
    value = data.get(key)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{key} is not text")
    return value


def _one_of(names: type[_Names], data: JsonObject, key: str) -> _Names:
    """The field of a message that has one of ``names``.

    Raises:
        ValueError: it has another one. The error does not quote it, because it can be long or private.
    """
    try:
        return names(_text(data.get(key)))
    except ValueError:
        raise ValueError(f"{key} is not one that LM Chat knows") from None


def _joined(content: str, blocks: Sequence[ContentBlock]) -> str:
    """``content``, or the text of ``blocks`` if both are the same text in another form.

    The two halves of a surrogate pair can be in two blocks. In ``content`` they follow each other, and JSON
    makes them one character there. The message had them apart, and has to be as it was.
    """
    text = "".join(b.text for b in blocks if b.kind == BlockKind.TEXT)
    whole = text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "surrogatepass")
    return text if whole == content else content


def _time(value: JsonValue, fallback: float) -> float:
    """Unix seconds from a number or an ISO 8601 string (v1); ``fallback`` when absent.

    Raises:
        ConfigError: the value is out of range, not finite, or not a valid date.
    """
    try:
        if isinstance(value, int | float) and not isinstance(value, bool):
            seconds = float(value)
        elif isinstance(value, str) and value:
            seconds = datetime.fromisoformat(value).timestamp()
        else:
            return fallback
    except (ValueError, OverflowError, OSError):
        raise ConfigError("a session time is not a valid date") from None
    if not math.isfinite(seconds):
        raise ConfigError("a session time is not a valid date")
    return seconds


def _objects(value: JsonValue, what: str) -> list[JsonObject]:
    """``value`` as a list of objects; an absent list is empty.

    Raises:
        ValueError: it is not a list, or an entry is not an object. Nothing is dropped.
    """
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{what} is not a list")
    for number, item in enumerate(value, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"{what} entry #{number} is not an object")
    return cast("list[JsonObject]", value)


def _title(value: JsonValue) -> str:
    """A title on one line, at most ``MAX_TITLE_CHARS`` long."""
    title = " ".join(_text(value).split())
    if len(title) > MAX_TITLE_CHARS:
        title = title[: MAX_TITLE_CHARS - 3].rstrip() + "..."
    return title or DEFAULT_TITLE


def _check_schema(data: JsonObject, newest: int = SCHEMA_VERSION) -> None:
    """Refuse a ``schema_version`` this version does not know. v1 files have none.

    Raises:
        ConfigError: the version is newer, or not a version number.
    """
    if "schema_version" not in data:
        return
    version = data["schema_version"]
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise ConfigError("schema_version is not a version number")
    if version > newest:
        raise ConfigError(f"written by a newer version of LM-Chat (schema_version {version})")


def _message_from_json(raw: JsonObject) -> Message:
    role = _one_of(Role, raw, "role")
    calls = tuple(
        ToolCall(
            _string(c, "id"),
            _string(c, "name"),
            _string(c, "arguments_json") or "{}",
            sig if isinstance(sig := c.get("signature"), str) else None,
        )
        for c in _objects(raw.get("tool_calls"), "tool_calls")
    )
    result: ToolResult | None = None
    if (raw_result := raw.get("tool_result")) is not None:
        if not isinstance(raw_result, dict):
            raise ValueError("tool_result is not an object")
        r = cast("JsonObject", raw_result)
        result = ToolResult(
            _string(r, "call_id"),
            _string(r, "tool_name"),
            _string(r, "content"),
            is_error=r.get("is_error") is True,
            trusted=r.get("trusted") is not False,
        )
    reasoning = tuple(
        ReasoningBlock(_string(r, "text"), sig if isinstance(sig := r.get("signature"), str) else None)
        for r in _objects(raw.get("reasoning"), "reasoning")
    )
    blocks = tuple(
        ContentBlock(
            _one_of(BlockKind, b, "kind"),
            idx if isinstance(idx := b.get("index"), int) and not isinstance(idx, bool) else 0,
            _string(b, "text"),
        )
        for b in _objects(raw.get("blocks"), "blocks")
    )
    content = _string(raw, "content")
    unsent = raw.get("unsent") is True
    cut_by = _CUT_BY.get(_text(raw.get("cut_by"))) if role is Role.ASSISTANT else None
    return Message(role, _joined(content, blocks), calls, result, reasoning, blocks, unsent, cut_by)


def _messages(value: JsonValue, first: int = 1) -> list[Message]:
    """The messages of a list in one of our files; ``first`` is the number of the first one.

    Raises:
        ConfigError: it is not a list of valid messages.
    """
    try:
        entries = _objects(value, "messages")
    except ValueError as exc:
        raise ConfigError(str(exc)) from None
    messages: list[Message] = []
    for number, raw in enumerate(entries, start=first):
        try:
            message = _message_from_json(raw)
        except ValueError as exc:
            raise ConfigError(f"message #{number} is not valid: {exc}") from None
        if message.role != Role.SYSTEM:  # the loop builds its own system message
            messages.append(message)
    return messages


def _v1_messages(value: JsonValue) -> list[Message]:
    """The user and assistant text of a v1 file.

    Raises:
        ConfigError: it is not a list of objects.
    """
    try:
        entries = _objects(value, "messages")
    except ValueError as exc:
        raise ConfigError(str(exc)) from None
    kept = (Role.USER.value, Role.ASSISTANT.value)
    return [
        Message(Role(role), _text(raw.get("content")))
        for raw in entries
        if (role := _text(raw.get("role"))) in kept
    ]


def session_from_json(data: JsonObject, fallback_id: str, fallback_time: float | None = None) -> ChatSession:
    """Parse a v2 or v1 session object.

    Raises:
        ConfigError: the ``schema_version`` is not supported, a time is not valid, or
            ``messages`` is not a list of valid messages (the whole session is refused,
            so nothing is dropped). A tool call can lack its result, in a file that was edited by
            hand: a request puts something in its place (``agent._conversation``).
    """
    _check_schema(data)
    now = time.time() if fallback_time is None else fallback_time
    is_v1 = "schema_version" not in data and "session_id" in data
    raw_id = _text(data.get("session_id" if is_v1 else "id")) or fallback_id
    created = _time(data.get("created_at"), now)
    updated = _time(data.get("updated_at"), created)
    messages = (_v1_messages if is_v1 else _messages)(data.get("messages"))
    legacy = data.get("schema_version") != SCHEMA_VERSION
    return ChatSession(raw_id, _title(data.get("title")), created, updated, tuple(messages), legacy)
