# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""A lock for LM Chat's own programs while one of them changes a file. Standard library only.

``replace_if_unchanged`` (``_files``) compares and replaces in two calls, and another program can slip in
between them. The programs of LM Chat take this lock first, so among them nobody can. An editor, or an older
LM Chat, does not know the lock: against those, the comparison is what there is.

The system holds the lock, not the file: it lets go when the program ends, however it ends. A lock file that a
dead program left behind therefore blocks nobody. Outside Windows it is deleted after use, because some people
keep their settings in a repository. Whoever waited then holds the lock of a file without a name, so the name
is looked at again once the lock is there. Windows cannot delete a file that another program has open, and
there the empty file stays.

Some network drives have no locks. Then the change goes on without one, and the log says so.
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import time
from collections.abc import Generator
from pathlib import Path

from ..scene.file_lock import retry_while_locked
from ._files import FILE_MODE, FileUnavailableError

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

_LOG = logging.getLogger(__name__)

WAIT_S = 0.5
"""How long to wait for another program. Short: the callers run on Kit's main thread, and a change takes
milliseconds."""
_STEP_S = 0.005


@contextlib.contextmanager
def lock_file(path: Path) -> Generator[None, None, None]:
    """Hold the lock of ``path``, whose folder must exist. The lock file is ``.<name>.lock``, next to it.

    Raises:
        FileUnavailableError: another program held it for ``WAIT_S``. Nothing was done.
    """
    lock = path.with_name(f".{path.name}.lock")
    fd = None
    try:
        fd = _take(lock, path.name)
    except OSError as error:
        _LOG.warning("no lock for %s (%s); it is changed without one", path, error.strerror or error)
    try:
        yield
    finally:
        if fd is not None:
            _let_go(lock, fd)


def _take(lock: Path, name: str) -> int:
    """The open lock file, once this program holds its lock. Raises OSError where there can be none."""
    deadline = time.monotonic() + WAIT_S
    while True:
        fd = retry_while_locked(lambda: os.open(lock, os.O_RDWR | os.O_CREAT, FILE_MODE))
        try:
            if _is_ours(fd) and _has_the_name(lock, fd):
                return fd
        except BaseException:
            os.close(fd)
            raise
        os.close(fd)
        if time.monotonic() > deadline:
            raise FileUnavailableError(f"{name} is being changed by another LM Chat; try again")
        time.sleep(_STEP_S)


def _is_ours(fd: int) -> bool:
    """Take the lock if nobody has it. Raises OSError if this disk has no locks."""
    try:
        if sys.platform == "win32":
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, PermissionError):  # the second is what Windows and NFS can say
        return False
    return True


def _has_the_name(lock: Path, fd: int) -> bool:
    """Whether the next program that opens ``lock`` meets the file ``fd``, and not a new one."""
    if sys.platform == "win32":
        return True  # there it is never deleted
    try:
        return os.path.samestat(lock.stat(), os.fstat(fd))
    except FileNotFoundError:
        return False


def _let_go(lock: Path, fd: int) -> None:
    with contextlib.suppress(OSError):
        if sys.platform == "win32":
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            lock.unlink()  # while it is still ours: nobody else can hold the lock of this name
    os.close(fd)
