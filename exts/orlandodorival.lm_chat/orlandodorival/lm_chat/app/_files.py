# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Private JSON files: atomic writes, owner-only permissions, tolerant reads.

Behaviour salvaged from v1 ``logic/settings_manager.py`` and ``logic/chat_history.py``:
the directory is created ``0o700``; a write goes to a temporary file in the same
directory, created ``0o600``, is flushed and fsynced, and then replaces the target with
``os.replace``, so a reader never sees a half-written file and a failed write leaves
the old file in place. On Windows the POSIX modes are best effort (only the read-only
bit exists); the files live in the user's profile, which other users cannot read.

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
import time
import uuid
from collections.abc import Callable, Generator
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
# The names write_json_atomic uses. Up to 2.0.1 they had no random part.
_TEMP_NAME = re.compile(r"\..+\.json\.\d+(?:\.[0-9a-f]{32})?\.tmp")


class CorruptFileError(ConfigError):
    """The file was read, but its content is not what this app can use.

    Unlike other ``ConfigError``s (the file cannot be read), reading it again will fail
    the same way, so the caller may move it aside.
    """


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


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def file_error(action: str, path: Path, exc: OSError) -> ConfigError:
    """The error of a failed ``action`` on ``path``. Hosts show it, so only the log gets the full path."""
    reason = exc.strerror or str(exc)
    _LOG.warning("cannot %s %s: %s", action, path, reason)
    return ConfigError(f"cannot {action} {path.name}: {reason}")


def _corrupt(path: Path, problem: str) -> CorruptFileError:
    """The error of a file whose content cannot be used. As in ``file_error``, the path goes to the log."""
    _LOG.warning("%s %s", path, problem)
    return CorruptFileError(f"{path.name} {problem}")


def _encode(data: JsonObject) -> bytes:
    try:
        return (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    except UnicodeEncodeError:
        # A lone surrogate (it can come from a model or an MCP server) has no UTF-8 form.
        # ASCII escapes keep it exactly, and the file stays valid UTF-8.
        return (json.dumps(data, ensure_ascii=True, indent=2) + "\n").encode("ascii")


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


def write_json_atomic(path: Path, data: JsonObject) -> str:
    """Write ``data`` to ``path`` atomically, readable by the owner only.

    Returns the digest of the new content, for ``replace_json_if_unchanged``.

    Raises:
        ConfigError: the file could not be written; the previous file is unchanged.
    """
    ensure_private_dir(path.parent)
    payload = _encode(data)
    try:
        with _temp_file(path, payload) as temp:
            retry_while_locked(lambda: os.replace(temp, path))
    except OSError as exc:
        raise file_error("write", path, exc) from exc
    with contextlib.suppress(OSError):
        path.chmod(FILE_MODE)
    return _digest(payload)


class NotReplaced(Enum):
    """Why ``replace_json_if_unchanged`` left the file as it is."""

    CHANGED = "changed"  # its content is not the expected one
    MISSING = "missing"  # a file was expected, and there is none
    UNAVAILABLE = "unavailable"  # it could not be read or replaced


def replace_json_if_unchanged(path: Path, data: JsonObject, expected: str | None) -> str | NotReplaced:
    """Write ``data`` to ``path`` only if its content still has the digest ``expected``.

    Returns the digest of the new content, or why the file was left as it is. ``expected``
    None: write only if there is no file. The digest covers every byte, so a rewrite
    of the same size within the clock's resolution counts as a change. No portable call
    compares and replaces in one step. The new file is therefore complete before the
    check, and ``os.replace`` directly follows it, on every attempt: another process can
    only slip in between those two calls.

    Raises:
        ConfigError: the new content could not be written; ``path`` is unchanged.
    """
    ensure_private_dir(path.parent)
    payload = _encode(data)
    digest = _digest(payload)

    def check_and_replace(temp: Path) -> str | NotReplaced:
        try:
            found = _digest(path.read_bytes())
        except FileNotFoundError:
            found = None
        if found != expected:
            return NotReplaced.MISSING if found is None else NotReplaced.CHANGED
        os.replace(temp, path)
        return digest

    try:
        with _temp_file(path, payload) as temp:
            try:
                return retry_while_locked(lambda: check_and_replace(temp))
            except OSError as exc:
                _LOG.warning("%s could not be checked or replaced: %s", path.name, exc.strerror or exc)
                return NotReplaced.UNAVAILABLE
    except OSError as exc:
        raise file_error("write", path, exc) from exc


def remove_stale_temp_files(directory: Path) -> int:
    """Delete temporary files that interrupted writes left in ``directory``; return how many.

    Only files named as ``write_json_atomic`` names them, and older than
    ``STALE_TEMP_AGE_S``: a younger one can be a write of another process. A file that
    cannot be deleted is left for the next time.
    """
    removed = 0
    limit = time.time() - STALE_TEMP_AGE_S
    with contextlib.suppress(OSError):
        for path in list(directory.glob(".*.tmp")):
            with contextlib.suppress(OSError):
                if _TEMP_NAME.fullmatch(path.name) and path.is_file() and path.stat().st_mtime < limit:
                    path.unlink()
                    removed += 1
    return removed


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
    content. The digest, of the bytes in the file, is for ``replace_json_if_unchanged``.

    Raises:
        CorruptFileError: the file is not UTF-8, not valid JSON, or does not hold a JSON
            object.
        ConfigError: the file cannot be read.
    """
    try:
        raw = retry_while_locked(path.read_bytes) if wait_for_lock else path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise file_error("read", path, exc) from exc
    try:
        decoded = _decode(raw.decode("utf-8-sig"), object_pairs_hook, repair)
    except UnicodeDecodeError as exc:
        raise _corrupt(path, "is not UTF-8 text") from exc
    except json.JSONDecodeError as exc:
        raise _corrupt(path, f"is not valid JSON (line {exc.lineno}, column {exc.colno})") from None
    except (ValueError, RecursionError):  # e.g. an integer over the digit limit, deep nesting
        raise _corrupt(path, "is not JSON this app can read") from None
    if not isinstance(decoded, dict):
        raise _corrupt(path, "does not hold a JSON object")
    return cast("JsonObject", decoded), _digest(raw)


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
