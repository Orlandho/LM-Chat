# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Private JSON files: atomic writes, safe appends, owner-only permissions, tolerant reads.

Behaviour salvaged from v1 ``logic/settings_manager.py`` and ``logic/chat_history.py``:
the directory is created ``0o700``; a write goes to a temporary file in the same
directory, created ``0o600``, is flushed and fsynced, and then replaces the target with
``os.replace``, so a reader never sees a half-written file and a failed write leaves
the old file in place. On Windows the POSIX modes are best effort (only the read-only
bit exists); the files live in the user's profile, which other users cannot read.

A file that only grows is appended to instead (``append_if_unchanged``). ``FileEnd`` tells
whether another process touched a file since this one last read or wrote it, without
reading it all.

Two containers can share the folder and both run this program as process 1, so the name of
a temporary file also has a random part, and creating it fails if there is one already.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import sys
import time
import uuid
from collections.abc import Callable, Generator
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import cast

from ..domain.errors import ConfigError
from ..domain.values import JsonObject, JsonValue
from ..scene.file_lock import retry_while_locked
from ..scene.user_path import expand_user

_LOG = logging.getLogger(__name__)

ObjectPairsHook = Callable[[list[tuple[str, JsonValue]]], JsonObject]  # what json.loads calls for each object
JsonRepair = Callable[[str], str]  # from text that is not valid JSON to the text to try instead

DIR_MODE = 0o700
FILE_MODE = 0o600
STALE_TEMP_AGE_S = 60.0  # a write takes milliseconds: an older temporary file was abandoned
TAIL_BYTES = 4096  # how much of the end of a file ``FileEnd`` holds
# The names write_atomic uses. Up to 2.0.1 they had no random part, and up to 2.0.2 all were ``.json``.
_TEMP_NAME = re.compile(r"\..+\.(?:json|jsonl|cache)\.\d+\.[0-9a-f]{32}\.tmp")
_OLD_TEMP_NAME = re.compile(r"\..+\.json\.\d+\.tmp")


class CorruptFileError(ConfigError):
    """The file was read, but its content is not what this app can use.

    Unlike other ``ConfigError``s (the file cannot be read), reading it again will fail
    the same way, so the caller may move it aside: ``file_name`` says which one.
    """

    def __init__(self, message: str, file_name: str) -> None:
        super().__init__(message)
        self.file_name = file_name


class FileUnavailableError(ConfigError):
    """The file is there, and cannot be read or written now: another program may be using it."""


class NoHomeError(ConfigError):
    """This user has no home folder, so a file kept there by default has no place."""


def user_path(variable: str, *default: str) -> Path:
    """The path in the environment variable ``variable``, else ``default`` in the home folder.

    A blank variable counts as not set. It is read from this process's environment, as the
    home folder is.

    Raises:
        NoHomeError: the variable is not set, and this user has no home folder.
        ConfigError: the variable starts with ``~``, and that home folder is not known.
    """
    value = os.environ.get(variable, "").strip()
    if value:
        return expand_user(value, lambda problem: ConfigError(f"{variable}: {problem}"))
    try:
        home = Path.home()
    except RuntimeError:
        raise NoHomeError(f"this user has no home folder, and {variable} is not set") from None
    return home.joinpath(*default)


def ensure_private_dir(directory: Path) -> None:
    """Create ``directory`` (and missing parents) with mode ``0o700``.

    Only directories created here are chmod-ed: an existing directory, such as one the
    user chose with ``LM_CHAT_STORAGE_PATH``, keeps its permissions.

    Raises:
        ConfigError: the directory cannot be created.
    """
    missing: list[Path] = []
    current = directory
    try:
        # ``exists`` raises too, for example for a folder that this user may not enter.
        while not current.exists() and current.parent != current:
            missing.append(current)
            current = current.parent
        directory.mkdir(mode=DIR_MODE, parents=True, exist_ok=True)
    except OSError as exc:
        raise file_error("create", directory, exc) from exc
    for created in missing:  # mkdir's mode is reduced by the umask
        with contextlib.suppress(OSError):
            created.chmod(DIR_MODE)


def content_digest(content: bytes) -> str:
    """The SHA-256 of ``content``, in hexadecimal."""
    return hashlib.sha256(content).hexdigest()


UNREADABLE = "unreadable"
"""What ``file_digest`` gives for a file that is there and cannot be read now. No digest is like it."""


def file_digest(path: Path) -> str | None:
    """The digest of what ``path`` holds now, None if there is no file, or ``UNREADABLE``.

    For who asks often whether a file changed: it logs nothing. Who reads the file next says what is wrong.
    """
    try:
        return content_digest(retry_while_locked(path.read_bytes))
    except FileNotFoundError:
        return None
    except OSError:
        return UNREADABLE


def _reason(action: str, path: Path, exc: OSError) -> str:
    reason = exc.strerror or str(exc)
    _LOG.warning("cannot %s %s: %s", action, path, reason)
    return f"cannot {action} {path.name}: {reason}"


def home_path(path: Path) -> str:
    """``path`` for a text that hosts show: with ``~`` for the home folder, whose name can be the user's."""
    try:
        return f"~/{path.relative_to(Path.home()).as_posix()}"
    except (ValueError, RuntimeError):  # elsewhere, or this user has no home folder
        return str(path)


def file_error(action: str, path: Path, exc: OSError) -> ConfigError:
    """The error of a failed ``action`` on ``path``. Hosts show it, so only the log gets the full path."""
    return ConfigError(_reason(action, path, exc))


def corrupt_file(path: Path, problem: str) -> CorruptFileError:
    """The error of a file whose content cannot be used. As in ``file_error``, the path goes to the log."""
    _LOG.warning("%s %s", path, problem)
    return CorruptFileError(f"{path.name} {problem}", path.name)


def encode_json(data: JsonObject, *, indent: int | None = None) -> bytes:
    """``data`` as UTF-8 text that ends with a newline. Without ``indent`` it is one line."""
    try:
        return (json.dumps(data, ensure_ascii=False, indent=indent) + "\n").encode("utf-8")
    except UnicodeEncodeError:
        # A lone surrogate (it can come from a model or an MCP server) has no UTF-8 form.
        # ASCII escapes keep it exactly, and the file stays valid UTF-8.
        return (json.dumps(data, ensure_ascii=True, indent=indent) + "\n").encode("ascii")


@contextlib.contextmanager
def _temp_file(path: Path, payload: bytes) -> Generator[Path, None, None]:
    """A complete temporary file with ``payload``, ready to replace ``path``; deleted if left."""
    temp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    fd = os.open(temp, flags, FILE_MODE)  # not in the ``try``: a file that was there is not ours to delete
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        with contextlib.suppress(OSError):
            temp.chmod(FILE_MODE)
        yield temp
    finally:
        with contextlib.suppress(OSError):
            temp.unlink(missing_ok=True)


def write_json_atomic(path: Path, data: JsonObject) -> None:
    """``write_atomic`` with ``data`` as indented JSON."""
    write_atomic(path, encode_json(data, indent=2))


def write_atomic(path: Path, content: bytes) -> None:
    """Write ``content`` to ``path`` atomically, readable by the owner only.

    Raises:
        ConfigError: the file could not be written; the previous file is unchanged.
    """
    ensure_private_dir(path.parent)
    try:
        with _temp_file(path, content) as temp:
            retry_while_locked(lambda: os.replace(temp, path))
    except OSError as exc:
        raise file_error("write", path, exc) from exc
    with contextlib.suppress(OSError):
        path.chmod(FILE_MODE)


@dataclass(frozen=True, slots=True)
class FileEnd:
    """What this process knows of a file: its size, and its last ``TAIL_BYTES`` bytes.

    The time of change is left out on purpose. It moves in steps of up to two seconds (FAT, exFAT),
    and a copy of the file gets another one. Who changes a file must therefore change its size
    or its end: a saved chat ends with the time of its last save (``app.history``).
    """

    size: int
    tail: bytes

    @classmethod
    def of(cls, content: bytes) -> FileEnd:
        """The end of a file that holds ``content``."""
        return cls(len(content), content[-TAIL_BYTES:])

    def plus(self, added: bytes) -> FileEnd:
        """The end of the file once ``added`` is appended."""
        return FileEnd(self.size + len(added), (self.tail + added)[-TAIL_BYTES:])


def _ends_as(path: Path, end: FileEnd) -> bool:
    """True if the file still ends as ``end`` says. Raises OSError, FileNotFoundError if it is gone."""
    with path.open("rb") as handle:
        if os.fstat(handle.fileno()).st_size != end.size:
            return False
        handle.seek(end.size - len(end.tail))
        return handle.read() == end.tail


class NotReplaced(Enum):
    """Why a file that another process may have touched was left as it is."""

    CHANGED = "changed"  # its content is not the expected one
    MISSING = "missing"  # a file was expected, and there is none
    UNAVAILABLE = "unavailable"  # it could not be read or written (FileUnavailableError)


def _name_new_file(temp: Path, path: Path) -> bool:
    """Give the complete file ``temp`` the name ``path``. False: there is a file with that name, and it stays.

    Two hosts can go on with the same old chat at the same moment, and then both want this name. So the
    system checks and names in one step. Only a disk without hard links (exFAT, some network folders)
    needs two, and another process can slip in between them.
    """
    try:
        if sys.platform == "win32":
            os.rename(temp, path)  # there, it never replaces a file
        else:
            os.link(temp, path)  # the caller deletes ``temp``
        return True
    except FileExistsError:
        return False
    except OSError:
        if sys.platform == "win32":
            raise
    try:
        path.stat()
    except FileNotFoundError:
        os.replace(temp, path)
        return True
    return False


def replace_if_unchanged(path: Path, content: bytes, expected: FileEnd | None) -> FileEnd | NotReplaced:
    """Write ``content`` to ``path`` only if the file still ends as ``expected`` says.

    Returns the new end, or why the file was left as it is. ``expected`` None: write only if
    there is no file (``_name_new_file``). No portable call compares and replaces in one step. The new
    file is therefore complete before the check, and ``os.replace`` directly follows it, on every
    attempt: another process can only slip in between those two calls.

    Raises:
        FileUnavailableError: ``path`` could not be read or replaced.
        ConfigError: the new content could not be written; ``path`` is unchanged.
    """
    ensure_private_dir(path.parent)

    def check_and_replace(temp: Path) -> FileEnd | NotReplaced:
        if expected is None:
            return FileEnd.of(content) if _name_new_file(temp, path) else NotReplaced.CHANGED
        try:
            if not _ends_as(path, expected):
                return NotReplaced.CHANGED
        except FileNotFoundError:
            return NotReplaced.MISSING
        os.replace(temp, path)
        return FileEnd.of(content)

    try:
        with _temp_file(path, content) as temp:
            try:
                return retry_while_locked(lambda: check_and_replace(temp))
            except OSError as exc:
                raise FileUnavailableError(_reason("write", path, exc)) from exc
    except OSError as exc:
        raise file_error("write", path, exc) from exc


def append_if_unchanged(path: Path, line: bytes, expected: FileEnd) -> FileEnd | NotReplaced:
    """Append ``line`` to ``path`` only if the file still ends as ``expected`` says.

    Returns the new end once the line is on the disk, or why the file does not hold it. A process
    that dies here leaves the old content and at most a part of ``line``, which has no newline.
    When the write fails, that part is taken back. The end is checked again after the write: if
    another process wrote or replaced the file in between, the answer is CHANGED or MISSING, and
    what that process wrote is still there.

    Raises:
        FileUnavailableError: the file could not be opened.
        ConfigError: the line could not be written.
    """
    flags = os.O_WRONLY | os.O_APPEND | getattr(os, "O_BINARY", 0)  # no O_CREAT: a deleted file stays so
    try:
        if not retry_while_locked(lambda: _ends_as(path, expected)):
            return NotReplaced.CHANGED
        fd = retry_while_locked(lambda: os.open(path, flags))
    except FileNotFoundError:
        return NotReplaced.MISSING
    except OSError as exc:
        raise FileUnavailableError(_reason("write", path, exc)) from exc
    try:
        with os.fdopen(fd, "ab") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        _take_back(path, line, expected)
        raise file_error("write", path, exc) from exc
    end = expected.plus(line)
    try:
        return end if retry_while_locked(lambda: _ends_as(path, end)) else NotReplaced.CHANGED
    except FileNotFoundError:
        return NotReplaced.MISSING
    except OSError:  # on Windows, a virus scanner that opened it at once: the line is written
        return end


def _take_back(path: Path, line: bytes, end: FileEnd) -> None:
    """Remove what a failed append of ``line`` left after ``end``, if nothing else is there."""
    with contextlib.suppress(OSError), path.open("r+b") as handle:
        handle.seek(end.size)
        left = handle.read()
        if left and line.startswith(left):
            handle.truncate(end.size)


def was_open_to_others(path: Path) -> bool:
    """Whether the permissions let other users read or write the file, where they mean something.

    If the file is of this user, it is closed to the others again. In Windows the folder of the user's
    profile says who can. Some file systems keep no permissions, such as one of Windows in WSL: there every
    file looks open, and a new one would too.
    """
    if sys.platform == "win32":
        return False
    try:
        found = path.stat()
        if not found.st_mode & 0o077:
            return False
        if found.st_uid != os.geteuid():
            return True
        path.chmod(FILE_MODE)
        return not path.stat().st_mode & 0o077
    except OSError:
        return False


def remove_stale_temp_files(directory: Path, old_names: re.Pattern[str] = _OLD_TEMP_NAME) -> int:
    """Delete temporary files that interrupted writes left in ``directory``; return how many.

    Only files named as ``write_atomic`` names them, and older than
    ``STALE_TEMP_AGE_S``: a younger one can be a write of another process. A file that
    cannot be deleted is left for the next time. ``old_names``: which names of up to 2.0.1 count. Other
    programs can use names like those, so who shares a folder with them has to be more exact.
    """
    removed = 0
    limit = time.time() - STALE_TEMP_AGE_S
    with contextlib.suppress(OSError):
        for path in list(directory.glob(".*.tmp")):
            with contextlib.suppress(OSError):
                ours = _TEMP_NAME.fullmatch(path.name) or old_names.fullmatch(path.name)
                if ours and path.is_file() and path.stat().st_mtime < limit:
                    path.unlink()
                    removed += 1
    return removed


def read_content(path: Path, *, wait_for_lock: bool = False) -> bytes | None:
    """All bytes of ``path``; None when the file does not exist.

    ``wait_for_lock``: see ``retry_while_locked``.

    Raises:
        ConfigError: the file cannot be read.
    """
    try:
        return retry_while_locked(path.read_bytes) if wait_for_lock else path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise file_error("read", path, exc) from exc


def read_json_object(
    path: Path,
    *,
    wait_for_lock: bool = False,
    object_pairs_hook: ObjectPairsHook | None = None,
    repair: JsonRepair | None = None,
) -> JsonObject | None:
    """Read a JSON object from ``path``; None when the file does not exist.

    ``object_pairs_hook``, ``repair`` and raises: see ``read_json_with_digest``.
    """
    found = read_json_with_digest(
        path, wait_for_lock=wait_for_lock, object_pairs_hook=object_pairs_hook, repair=repair
    )
    return None if found is None else found[0]


def read_json_with_digest(
    path: Path,
    *,
    wait_for_lock: bool = False,
    object_pairs_hook: ObjectPairsHook | None = None,
    repair: JsonRepair | None = None,
) -> tuple[JsonObject, str] | None:
    """Read a JSON object and the digest of the bytes it came from; None when there is no file.

    ``wait_for_lock``: see ``retry_while_locked``. ``object_pairs_hook`` makes each object from its
    fields, repeated ones included; without it, the last one wins. ``repair`` gets the text of a file that
    is not valid JSON, and what it returns is read instead; when that is not valid either, the error is the
    one of the file. The file is not changed. Error messages name the file and the problem, never its
    content. The digest tells the bytes in the file from any others.

    Raises:
        CorruptFileError: the file is not UTF-8, not valid JSON, or does not hold a JSON
            object.
        ConfigError: the file cannot be read.
    """
    raw = read_content(path, wait_for_lock=wait_for_lock)
    if raw is None:
        return None
    return decode_json_object(path, raw, object_pairs_hook, repair), content_digest(raw)


def decode_json_object(
    path: Path, content: bytes, object_pairs_hook: ObjectPairsHook | None, repair: JsonRepair | None
) -> JsonObject:
    """The JSON object in ``content``, the bytes of ``path``. The rest: see ``read_json_with_digest``."""
    try:
        decoded = _decode(content.decode("utf-8-sig"), object_pairs_hook, repair)
    except UnicodeDecodeError as exc:
        raise corrupt_file(path, "is not UTF-8 text") from exc
    except json.JSONDecodeError as exc:
        raise corrupt_file(path, f"is not valid JSON (line {exc.lineno}, column {exc.colno})") from None
    except (ValueError, RecursionError):  # e.g. an integer over the digit limit, deep nesting
        raise corrupt_file(path, "is not JSON this app can read") from None
    if not isinstance(decoded, dict):
        raise corrupt_file(path, "does not hold a JSON object")
    return cast("JsonObject", decoded)


def _decode(text: str, object_pairs_hook: ObjectPairsHook | None, repair: JsonRepair | None) -> object:
    try:
        return json.loads(text, object_pairs_hook=object_pairs_hook)
    except json.JSONDecodeError as error:
        if repair is None:
            raise
        try:
            return json.loads(repair(text), object_pairs_hook=object_pairs_hook)
        except (ValueError, RecursionError):
            raise error from None
