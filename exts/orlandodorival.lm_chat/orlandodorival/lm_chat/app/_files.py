# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Private JSON files: atomic writes, owner-only permissions, tolerant reads.

Behaviour salvaged from v1 ``logic/settings_manager.py`` and ``logic/chat_history.py``:
the directory is created ``0o700``; a write goes to a temporary file in the same
directory, created ``0o600``, is flushed and fsynced, and then replaces the target with
``os.replace``, so a reader never sees a half-written file and a failed write leaves
the old file in place. On Windows the POSIX modes are best effort (only the read-only
bit exists); the files live in the user's profile, which other users cannot read.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar, cast

from ..domain.errors import ConfigError
from ..domain.values import JsonObject

DIR_MODE = 0o700
FILE_MODE = 0o600
STALE_TEMP_AGE_S = 60.0  # a write takes milliseconds: an older temporary file was abandoned
_LOCK_RETRY_DELAYS_S = (0.005, 0.01, 0.02)
_TEMP_NAME = re.compile(r"\..+\.json\.\d+\.tmp")  # the names write_json_atomic uses

_T = TypeVar("_T")


class CorruptFileError(ConfigError):
    """The file was read, but its content is not what this app can use.

    Unlike other ``ConfigError``s (the file cannot be read), reading it again will fail
    the same way, so the caller may move it aside.
    """


def ensure_private_dir(directory: Path) -> None:
    """Create ``directory`` (and missing parents) with mode ``0o700``.

    Only directories created here are chmod-ed: an existing directory, such as one the
    user chose with ``LM_CHAT_STORAGE_PATH``, keeps its permissions.

    Raises:
        ConfigError: the directory cannot be created.
    """
    missing: list[Path] = []
    current = directory
    while not current.exists() and current.parent != current:
        missing.append(current)
        current = current.parent
    try:
        directory.mkdir(mode=DIR_MODE, parents=True, exist_ok=True)
    except OSError as exc:
        raise ConfigError(f"cannot create {directory}: {exc.strerror or exc}") from exc
    for created in missing:  # mkdir's mode is reduced by the umask
        with contextlib.suppress(OSError):
            created.chmod(DIR_MODE)


def retry_while_locked(action: Callable[[], _T]) -> _T:
    """Run ``action``; on ``PermissionError`` try again a few times, about 35 ms in all.

    On Windows a file that another process (a second Kit app, a virus scanner) has open
    for a moment cannot be replaced, read or deleted: WinError 5 or 32. The waits are
    this short because the callers run on Kit's main thread.

    Raises:
        PermissionError: the file was still locked at the last attempt.
    """
    for delay in _LOCK_RETRY_DELAYS_S:
        try:
            return action()
        except PermissionError:
            time.sleep(delay)
    return action()


def write_json_atomic(path: Path, data: JsonObject) -> None:
    """Write ``data`` to ``path`` atomically, readable by the owner only.

    Raises:
        ConfigError: the file could not be written; the previous file is unchanged.
    """
    ensure_private_dir(path.parent)
    try:
        payload = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    except UnicodeEncodeError:
        # A lone surrogate (it can come from a model or an MCP server) has no UTF-8 form.
        # ASCII escapes keep it exactly, and the file stays valid UTF-8.
        payload = (json.dumps(data, ensure_ascii=True, indent=2) + "\n").encode("ascii")
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(temp, flags, FILE_MODE)
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        with contextlib.suppress(OSError):
            temp.chmod(FILE_MODE)
        retry_while_locked(lambda: os.replace(temp, path))
    except OSError as exc:
        with contextlib.suppress(OSError):
            temp.unlink()
        raise ConfigError(f"cannot write {path}: {exc.strerror or exc}") from exc
    with contextlib.suppress(OSError):
        path.chmod(FILE_MODE)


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


def read_json_object(path: Path, *, wait_for_lock: bool = False) -> JsonObject | None:
    """Read a JSON object from ``path``; None when the file does not exist.

    ``wait_for_lock``: see ``retry_while_locked``. Error messages name the file and the
    problem, never its content.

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
        raise ConfigError(f"cannot read {path}: {exc.strerror or exc}") from exc
    try:
        decoded: object = json.loads(raw.decode("utf-8-sig"))
    except UnicodeDecodeError as exc:
        raise CorruptFileError(f"{path} is not UTF-8 text") from exc
    except json.JSONDecodeError as exc:
        raise CorruptFileError(f"{path} is not valid JSON (line {exc.lineno}, column {exc.colno})") from None
    except (ValueError, RecursionError):  # e.g. an integer over the digit limit, deep nesting
        raise CorruptFileError(f"{path} is not JSON this app can read") from None
    if not isinstance(decoded, dict):
        raise CorruptFileError(f"{path} does not hold a JSON object")
    return cast("JsonObject", decoded)
