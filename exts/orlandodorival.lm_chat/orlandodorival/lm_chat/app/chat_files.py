# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""A saved chat as one file that the user can keep, move to another computer or send (LMCHAT-57).

The window and the command line use these functions, so a chat that one of them exports opens in the other.
The content is that of ``HistoryStore.export_json`` and ``import_json``.

- **Export** writes a new file. It replaces one only if the caller says that the user asked for that. The
  file has the messages, the results of the tools and the reasoning. It never has an API key of the settings,
  because no chat has one, but it has what the user wrote and what the scene said.
- **Import** is input from outside. It reads one regular file, never a device or a pipe, which could have no
  end, and no more of it than ``MAX_IMPORT_BYTES``. No path or id in the file is used, and the chat gets an
  id of ours. A file that is refused leaves the saved chats as they were. What the chat says about tools
  that ran, or about what somebody approved, is history: each change is asked as in any chat.

The window has no file dialog. Those of Kit (``omni.kit.window.file_importer`` and ``file_exporter``) are
extensions that an app may have or not, and LM Chat has to work without them. So it writes to a folder next
to the chats (``HistoryStore.exports_directory``), and the user types or pastes the path to import.
"""

from __future__ import annotations

import itertools
import os
import re
import stat
import subprocess
import sys
import time
import unicodedata
from collections.abc import Callable
from pathlib import Path

from ..domain.errors import ConfigError
from ..scene.host_names import names_host
from ..scene.user_path import expand_user
from ..tools._text import one_line
from ._files import (
    NotReplaced,
    encode_json,
    ensure_private_dir,
    file_error,
    replace_if_unchanged,
    write_atomic,
)
from .history import MAX_IMPORT_BYTES, ChatSession, HistoryStore, generate_title, session_to_json

__all__ = [
    "export_chat",
    "export_to_folder",
    "import_chat",
    "show_folder",
    "too_large_to_import",
    "typed_path",
]

_NOT_IN_A_NAME = re.compile(r"[^A-Za-z0-9]+")
# Windows puts quotes around a copied path, and its Properties window an invisible mark before it.
_AROUND_A_PATH = " \t\r\n\"'\u202a\u202c"


def export_chat(session: ChatSession, path: Path, *, overwrite: bool = False) -> bool:
    """Write ``session`` to ``path``, readable by its owner only.

    Returns False, and writes nothing, if there is a file and ``overwrite`` does not say to replace it. A
    link stays a link.

    Raises:
        ConfigError: the chat has no messages, its folder does not exist, there is something at ``path`` that
            is not a file, such as a folder or a device, or the file cannot be written.
    """
    content = _content_of(session)
    path = Path(os.path.realpath(path))
    if not _is(path.parent, stat.S_ISDIR):
        raise ConfigError(f"there is no folder {one_line(str(path.parent))}")
    if _is(path) and not _is(path, stat.S_ISREG):
        raise ConfigError(f"{one_line(str(path))} is not a file")
    if overwrite:
        write_atomic(path, content)
        return True
    return _write_new(path, content)


def export_to_folder(session: ChatSession, folder: Path) -> Path:
    """Write ``session`` to a new file in ``folder``, named after its title and the day. Returns its path.

    Raises:
        ConfigError: the chat has no messages, or the folder or the file cannot be written.
    """
    plain = unicodedata.normalize("NFKD", generate_title(session.title)).encode("ascii", "ignore").decode()
    words = _NOT_IN_A_NAME.sub("-", plain).strip("-") or "chat"
    name = f"{words}-{time.strftime('%Y-%m-%d')}"
    content = _content_of(session)
    ensure_private_dir(folder)
    names = itertools.chain((f"{name}.json",), (f"{name}-{number}.json" for number in itertools.count(2)))
    return next(p for p in map(folder.joinpath, names) if not _is(p) and _write_new(p, content))


def show_folder(folder: Path) -> bool:
    """Open ``folder`` in the file manager of this computer, and do not wait for it. False if it has none."""
    try:
        if sys.platform == "win32":
            os.startfile(folder)  # noqa: S606 - a folder of ours, not a program
        else:
            quiet = subprocess.DEVNULL
            subprocess.Popen(  # noqa: S603 - the same
                ["xdg-open", folder],  # noqa: S607 - where it is depends on the system
                stdin=quiet,
                stdout=quiet,
                stderr=quiet,
                start_new_session=True,
            )
    except OSError:
        return False
    return True


def typed_path(text: str, folder: Path) -> Path:
    """The path that a user typed or pasted in the window. A name without a folder is one in ``folder``.

    One that names another computer is not looked at. Somebody else can have written what the user pastes,
    and Windows may send the user's credentials (NTLM) to the computer of a UNC path. Kit would also stand
    still until that computer answers.

    Raises:
        ConfigError: there is no path in it, it names another computer, or its "~" has no home folder.
    """
    cleaned = text.strip(_AROUND_A_PATH)
    if not cleaned:
        raise ConfigError("write the path of the file")
    if names_host(cleaned):
        raise ConfigError("write the path of a file on this computer")
    return folder / expand_user(cleaned, ConfigError)


def too_large_to_import(path: Path) -> bool:
    """Whether ``import_chat`` would refuse the exported file ``path``, which can be right all the same."""
    try:
        return path.stat().st_size > MAX_IMPORT_BYTES
    except OSError:
        return False


def import_chat(store: HistoryStore, path: Path) -> ChatSession:
    """Save the chat of the exported file ``path`` as a new one, and return it.

    Raises:
        ConfigError: there is no such file, or it is not a chat that can be imported, and then nothing was
            written; or the chat could not be saved.
    """
    name = one_line(path.name or str(path))
    try:
        return store.import_json(_text_of(path))
    except ConfigError as exc:
        raise ConfigError(f"{name}: {exc}") from None


def _content_of(session: ChatSession) -> bytes:
    """What the exported file of ``session`` has.

    Raises:
        ConfigError: the chat has no messages.
    """
    if not session.messages:
        raise ConfigError("the chat has no messages")
    return encode_json(session_to_json(session), indent=2)


def _write_new(path: Path, content: bytes) -> bool:
    """Write a file that is not there yet. False: there is one, and it stays.

    Raises:
        ConfigError: the file cannot be written.
    """
    return not isinstance(replace_if_unchanged(path, content, None), NotReplaced)


def _is(path: Path, kind: Callable[[int], bool] | None = None) -> bool:
    """Whether there is something at ``path``, of this ``kind`` if one is given.

    Raises:
        ConfigError: it cannot be told now.
    """
    try:
        mode = path.stat().st_mode
    except (FileNotFoundError, NotADirectoryError, ValueError):  # ValueError: a NUL in the path
        return False
    except OSError as exc:
        raise file_error("read", path, exc) from exc
    return kind is None or kind(mode)


def _text_of(path: Path) -> str:
    """The text of a file that can be a chat.

    Raises:
        ConfigError: there is no such file, or it is too large, or no text.
    """
    if not _is(path):
        raise ConfigError(f"there is no such file in {one_line(str(path.parent))}")
    if not _is(path, stat.S_ISREG):
        raise ConfigError("it is not a file")
    try:
        with path.open("rb") as handle:
            content = handle.read(MAX_IMPORT_BYTES + 1)
    except OSError as exc:
        raise file_error("read", path, exc) from exc
    if len(content) > MAX_IMPORT_BYTES:
        raise ConfigError(f"it is larger than {MAX_IMPORT_BYTES // 1_000_000} MB")
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ConfigError("it is not text in UTF-8") from None
