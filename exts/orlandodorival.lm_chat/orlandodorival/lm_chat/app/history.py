# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Chat session persistence, Kit-free (port of v1 ``logic/chat_history.py``).

One JSON file per session, ``<id>.json``, in ``default_history_dir()``:
``$LM_CHAT_STORAGE_PATH`` when set, else ``~/.lm_chat/sessions`` (both as in v1). The
directory is ``0o700`` and every file is written atomically with mode ``0o600``.

v2 file::

    {"schema_version": 2, "id", "title", "created_at", "updated_at",   # Unix seconds
     "messages": [{"role", "content", "tool_calls": [{"id", "name", "arguments_json", "signature"}],
                   "tool_result": {"call_id", "tool_name", "content", "is_error", "trusted"},
                   "reasoning": [{"text", "signature"}],
                   "blocks": [{"kind", "index", "text"}],
                   "unsent": true}]}

Empty message fields are left out. Reasoning signatures, the ``trusted`` flag of tool
results and the block order are kept, so a restored conversation can be sent back to
the provider unchanged. ``unsent`` marks the messages of a turn that the model refused and
that no request carries; 2.0.0 does not know it, reads the file and sends them.

v1 files (``session_id``, ISO times, messages with ``role``/``content``/``metadata``)
are read too: user and assistant text is kept, other roles are dropped (v1 kept no
tool-call ids, so its tool messages cannot be paired again). Reading one loses data, so
a file this version did not write is never overwritten: its session has ``legacy`` set,
``save`` refuses it, and ``SessionManager`` saves the continued chat under a new id.

A file that is not JSON, or a v2 file whose content is not a valid session, raises
``CorruptFileError``. ``quarantine`` moves such a file into the ``quarantine``
subdirectory, where it is kept, untouched, for the user to inspect; ``scan`` and
``list_sessions`` never look there. A file that cannot be used for another reason (an
I/O error, a ``schema_version`` newer than ``SCHEMA_VERSION``, a v1 file with a bad
date) raises a plain ``ConfigError`` and stays where it is.

Session files have no size limit: what was saved can be read again.
``MAX_IMPORT_BYTES`` limits ``import_json`` only.

Only messages are stored: the provider settings, and with them API keys and request
headers, never reach a session file.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import cast

from ..domain.errors import ConfigError
from ..domain.messages import BlockKind, ContentBlock, Message, ReasoningBlock, Role, ToolCall, ToolResult
from ..domain.values import JsonObject, JsonValue
from ..scene.file_lock import retry_while_locked
from ._files import (
    CorruptFileError,
    NotReplaced,
    ensure_private_dir,
    file_error,
    read_json_with_digest,
    remove_stale_temp_files,
    replace_json_if_unchanged,
    write_json_atomic,
)

__all__ = [
    "DEFAULT_TITLE",
    "MAX_IMPORT_BYTES",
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
    "default_history_dir",
    "generate_title",
    "new_session_id",
    "safe_session_id",
    "session_from_json",
    "session_to_json",
]

_LOG = logging.getLogger(__name__)

SCHEMA_VERSION = 2
DEFAULT_TITLE = "New chat"
MAX_TITLE_CHARS = 120  # longer titles in a file are cut when it is read
MAX_IMPORT_BYTES = 10_000_000  # as v1: a bound on memory for one imported text
STORAGE_PATH_VARIABLE = "LM_CHAT_STORAGE_PATH"
QUARANTINE_DIR = "quarantine"
_UNSAFE_ID_CHARS = re.compile(r"[^A-Za-z0-9_-]")


def default_history_dir() -> Path:
    """``$LM_CHAT_STORAGE_PATH`` when set, else ``~/.lm_chat/sessions``."""
    override = os.environ.get(STORAGE_PATH_VARIABLE, "").strip()
    return Path(override).expanduser() if override else Path.home() / ".lm_chat" / "sessions"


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
    content is not a valid session (``CorruptFileError``; candidates for ``quarantine``).
    ``unreadable``: names of files that could not be read for another reason.
    """

    sessions: tuple[SessionSummary, ...]
    corrupt: tuple[str, ...] = ()
    unreadable: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ChatSession:
    """A stored conversation, including tool calls, tool results and reasoning.

    ``legacy``: read from a file in another format than v2 (v1). ``HistoryStore.save``
    refuses it, so that file is never overwritten; save a copy with a new id instead.

    ``digest``: identifies the content of the file this session was last read from or
    written to (None: no file yet). A changed session keeps it until it is saved.
    """

    id: str
    title: str
    created_at: float
    updated_at: float
    messages: tuple[Message, ...]
    legacy: bool = False
    digest: str | None = field(default=None, compare=False)


class HistoryStore:
    """One JSON file per session in ``directory``; reads v1 session files too."""

    def __init__(self, directory: Path | None = None) -> None:
        self._directory = default_history_dir() if directory is None else directory

    @property
    def directory(self) -> Path:
        """Where session files are stored."""
        return self._directory

    def _path(self, session_id: str) -> Path:
        """The file of ``session_id``.

        Raises:
            ValueError: the id has a character that is unsafe in a file name. Ids are
                not sanitised here, so "a.b" and "ab" can never share one file.
        """
        if safe_session_id(session_id) != session_id:
            raise ValueError("a session id may hold only letters, digits, '_' and '-'")
        return self._directory / f"{session_id}.json"

    @property
    def quarantine_directory(self) -> Path:
        """Where ``quarantine`` moves corrupt session files."""
        return self._directory / QUARANTINE_DIR

    def list_sessions(self) -> tuple[SessionSummary, ...]:
        """Return stored sessions, newest first. Unreadable files are skipped with a warning."""
        return self.scan().sessions

    def scan(self) -> SessionScan:
        """Read every session file; see ``SessionScan``. Nothing is moved or changed.

        Files whose name is not a session id (``safe_session_id``), and temporary files
        of an interrupted write, are not session files and are ignored. A file that
        cannot be read is tried once more after all the others, without waiting: another
        process may have held it for a moment.

        Raises:
            ConfigError: the directory exists but cannot be listed.
        """
        try:
            if not self._directory.is_dir():
                return SessionScan(())
            paths = sorted(p for p in self._directory.glob("*.json") if p.is_file())
        except OSError as exc:
            raise file_error("list", self._directory, exc) from exc
        summaries: list[SessionSummary] = []
        corrupt: list[str] = []
        unreadable: list[str] = []
        pending = [p for p in paths if p.stem and not _UNSAFE_ID_CHARS.search(p.stem)]
        for last_try in (False, True):
            failed: list[Path] = []
            for path in pending:
                try:
                    session = self._read(path)
                except CorruptFileError as exc:
                    _LOG.warning("history: %s is not a valid session: %s", path.name, exc)
                    corrupt.append(path.name)
                except ConfigError as exc:
                    if last_try:
                        _LOG.warning("history: %s skipped: %s", path.name, exc)
                        unreadable.append(path.name)
                    else:
                        failed.append(path)
                else:
                    summaries.append(
                        SessionSummary(session.id, session.title, session.updated_at, len(session.messages))
                    )
            pending = failed
        summaries.sort(key=lambda s: s.updated_at, reverse=True)
        return SessionScan(tuple(summaries), tuple(corrupt), tuple(unreadable))

    def remove_stale_temp_files(self) -> int:
        """Delete temporary files that interrupted writes left here; return how many."""
        return remove_stale_temp_files(self._directory)

    def quarantine(self, file_name: str) -> Path:
        """Move the session file ``file_name`` into ``quarantine_directory``; return its new path.

        The file keeps its content and gets a unique name, ``<id>.<UTC time>[.<n>].json``,
        so a later file with the same name never overwrites it.

        Raises:
            KeyError: there is no such file (already moved or deleted).
            ValueError: ``file_name`` is not the name of a session file.
            ConfigError: the file exists but could not be moved.
        """
        stem, dot, suffix = file_name.rpartition(".")
        if not (dot and stem and suffix == "json") or _UNSAFE_ID_CHARS.search(stem):
            raise ValueError(f"not a session file name: {file_name!r}")
        source = self._directory / file_name
        if not source.is_file():
            raise KeyError(file_name)
        target_dir = self.quarantine_directory
        ensure_private_dir(target_dir)
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        target = target_dir / f"{stem}.{stamp}.json"
        number = 1
        while target.exists():
            target = target_dir / f"{stem}.{stamp}.{number}.json"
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

        Raises:
            KeyError: no session with ``session_id``.
            CorruptFileError: the file's content is not a valid session.
            ConfigError: the file exists but cannot be read.
        """
        try:
            path = self._path(session_id)
        except ValueError:
            raise KeyError(session_id) from None
        if not path.is_file():
            raise KeyError(session_id)
        return self._read(path, wait_for_lock=True)

    def save(self, session: ChatSession) -> ChatSession:
        """Write one session atomically, whatever its file holds now; return it with its new digest.

        Raises:
            ConfigError: the file could not be written; the previous file is unchanged.
            ValueError: the session id is not a safe file name (see ``safe_session_id``),
                or the session is ``legacy`` (see ``ChatSession``).
        """
        digest = write_json_atomic(self._writable_path(session), session_to_json(session))
        return replace(session, digest=digest)

    def save_if_unchanged(self, session: ChatSession) -> ChatSession | NotReplaced:
        """``save`` only if the file still has the content of ``session.digest``.

        With no digest, only if there is no file. Returns the session with its new digest,
        or why its file was left as it is. See ``replace_json_if_unchanged``.

        Raises: as ``save``.
        """
        path = self._writable_path(session)
        result = replace_json_if_unchanged(path, session_to_json(session), session.digest)
        return result if isinstance(result, NotReplaced) else replace(session, digest=result)

    def is_missing(self, session_id: str) -> bool:
        """True if there is certainly no file for ``session_id`` (not: it cannot be checked)."""
        try:
            self._path(session_id).stat()
        except FileNotFoundError:
            return True
        except OSError:
            return False
        return False

    def in_quarantine(self, session_id: str) -> bool:
        """True if a file of ``session_id`` was ever quarantined, or that cannot be checked."""
        try:
            return any(self.quarantine_directory.glob(f"{safe_session_id(session_id)}.*.json"))
        except OSError:
            return True

    def _writable_path(self, session: ChatSession) -> Path:
        if session.legacy:
            raise ValueError("a session read from an older file must be saved under a new id")
        return self._path(session.id)

    def delete(self, session_id: str) -> None:
        """Delete one session. Missing sessions are ignored.

        Raises:
            ConfigError: the file exists but could not be deleted.
        """
        try:
            path = self._path(session_id)
        except ValueError:
            return
        try:
            retry_while_locked(lambda: path.unlink(missing_ok=True))
        except OSError as exc:
            raise file_error("delete", path, exc) from exc

    def export_json(self, session_id: str) -> str:
        """The session as v2 JSON text, for sharing or backup.

        Raises:
            KeyError: no session with ``session_id``.
            ConfigError: the stored file cannot be parsed.
        """
        return json.dumps(session_to_json(self.load(session_id)), ensure_ascii=False, indent=2)

    def import_json(self, text: str) -> ChatSession:
        """Store a session from exported JSON (v1 or v2). A taken id gets a new one.

        Raises:
            ConfigError: the text is too large or is not a valid session.
        """
        # "surrogatepass": exported text can hold a lone surrogate, which plain UTF-8 refuses.
        if len(text.encode("utf-8", "surrogatepass")) > MAX_IMPORT_BYTES:
            raise ConfigError(f"the session is larger than {MAX_IMPORT_BYTES} bytes")
        try:
            decoded: object = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"not valid JSON (line {exc.lineno}, column {exc.colno})") from None
        except (ValueError, RecursionError):  # e.g. an integer over the digit limit, deep nesting
            raise ConfigError("not JSON this app can read") from None
        if not isinstance(decoded, dict):
            raise ConfigError("a session must be a JSON object")
        session = session_from_json(cast("JsonObject", decoded), new_session_id())
        try:
            session_id = safe_session_id(session.id)
        except ValueError:
            session_id = new_session_id()
        if (self._directory / f"{session_id}.json").exists():
            session_id = new_session_id()
        session = replace(session, id=session_id, legacy=False)
        ensure_private_dir(self._directory)
        return self.save(session)

    def _read(self, path: Path, *, wait_for_lock: bool = False) -> ChatSession:
        """Read one session file. The file name is the id; an id inside the file is ignored.

        Raises:
            CorruptFileError: the content is not JSON, or not a valid v2 session.
            ConfigError: the file cannot be read, is gone, or is not a v2 file and
                cannot be used (newer, or damaged v1): it is not ours to move.
        """
        found = read_json_with_digest(path, wait_for_lock=wait_for_lock)
        if found is None:
            raise ConfigError(f"{path.name} disappeared while it was read")
        data, digest = found
        try:
            mtime = path.stat().st_mtime
        except OSError:
            mtime = time.time()
        try:
            session = session_from_json(data, path.stem, mtime)
        except ConfigError as exc:
            error = CorruptFileError if data.get("schema_version") == SCHEMA_VERSION else ConfigError
            raise error(f"{path.name}: {exc}") from None
        return replace(session, id=path.stem, digest=digest)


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


def _text(value: JsonValue) -> str:
    return value if isinstance(value, str) else ""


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


def _check_schema(data: JsonObject) -> None:
    """Refuse a ``schema_version`` this version does not know. v1 files have none.

    Raises:
        ConfigError: the version is newer, or not a version number.
    """
    if "schema_version" not in data:
        return
    version = data["schema_version"]
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise ConfigError("schema_version is not a version number")
    if version > SCHEMA_VERSION:
        raise ConfigError(f"written by a newer version of LM-Chat (schema_version {version})")


def _message_from_json(raw: JsonObject) -> Message:
    role = Role(_text(raw.get("role")))
    calls = tuple(
        ToolCall(
            _text(c.get("id")),
            _text(c.get("name")),
            _text(c.get("arguments_json")) or "{}",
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
            _text(r.get("call_id")),
            _text(r.get("tool_name")),
            _text(r.get("content")),
            is_error=r.get("is_error") is True,
            trusted=r.get("trusted") is not False,
        )
    reasoning = tuple(
        ReasoningBlock(_text(r.get("text")), sig if isinstance(sig := r.get("signature"), str) else None)
        for r in _objects(raw.get("reasoning"), "reasoning")
    )
    blocks = tuple(
        ContentBlock(
            BlockKind(_text(b.get("kind"))),
            idx if isinstance(idx := b.get("index"), int) and not isinstance(idx, bool) else 0,
            _text(b.get("text")),
        )
        for b in _objects(raw.get("blocks"), "blocks")
    )
    unsent = raw.get("unsent") is True
    return Message(role, _text(raw.get("content")), calls, result, reasoning, blocks, unsent)


def session_from_json(data: JsonObject, fallback_id: str, fallback_time: float | None = None) -> ChatSession:
    """Parse a v2 or v1 session object.

    Raises:
        ConfigError: the ``schema_version`` is not supported, a time is not valid, or
            ``messages`` is not a list of valid messages (the whole session is refused,
            so nothing is dropped and a tool call is never left without its result).
    """
    _check_schema(data)
    now = time.time() if fallback_time is None else fallback_time
    is_v1 = "schema_version" not in data and "session_id" in data
    raw_id = _text(data.get("session_id" if is_v1 else "id")) or fallback_id
    created = _time(data.get("created_at"), now)
    updated = _time(data.get("updated_at"), created)
    messages: list[Message] = []
    try:
        entries = _objects(data.get("messages"), "messages")
    except ValueError as exc:
        raise ConfigError(str(exc)) from None
    for number, raw in enumerate(entries, start=1):
        if is_v1:
            role = _text(raw.get("role"))
            if role in (Role.USER.value, Role.ASSISTANT.value):
                messages.append(Message(Role(role), _text(raw.get("content"))))
            continue
        try:
            message = _message_from_json(raw)
        except ValueError as exc:
            raise ConfigError(f"message #{number} is not valid: {exc}") from None
        if message.role == Role.SYSTEM:
            continue  # the loop builds its own system message
        messages.append(message)
    legacy = data.get("schema_version") != SCHEMA_VERSION
    return ChatSession(raw_id, _title(data.get("title")), created, updated, tuple(messages), legacy)
