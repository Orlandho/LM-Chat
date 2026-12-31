# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The saved chats on the command line: list, export and import (LMCHAT-57).

They are those that the chat window saves, in the same folder (``app.history``), and the files are those
that it exports and imports (``app.chat_files``). Omniverse can be open meanwhile: a chat is read as it was
after its last whole save, and an import is a new file, which the window lists after Refresh.

What was asked for goes to stdout, one line for each chat; with ``--json``, one object for each, with
``type`` ``chat``, ``chat_exported`` or ``chat_imported``. Titles can come from another person's file, so
hidden characters in them are escapes. Errors and files that cannot be read go to stderr.
"""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import TextIO

from ..app.chat_files import export_chat, import_chat, too_large_to_import
from ..app.history import ChatSession, HistoryStore, SessionSummary
from ..app.sessions import describe_session
from ..domain.errors import ConfigError
from ..domain.values import JsonObject
from ..scene.user_path import expand_user
from ..tools._text import one_line
from .console import EXIT_ERROR, EXIT_OK
from .options import PROG, ChatsOptions
from .output import JsonOutput

__all__ = ["run_chats"]


def run_chats(options: ChatsOptions, out: TextIO, err: TextIO) -> int:
    """Do what ``options`` ask for with the saved chats. Returns the exit code."""
    try:
        store = HistoryStore()
        if options.export_id is not None and options.to is not None:
            to = expand_user(options.to, ConfigError)
            chat = _export(store, options.export_id, to, overwrite=options.overwrite)
            if options.json:
                _emit(out, "chat_exported", chat, file=str(to))
            else:
                out.write(f"{_name(chat)} is now also in {to}\n")
            if too_large_to_import(to):
                err.write(f"{PROG}: the file is too large to import it again\n")
        elif options.import_file is not None:
            chat = _import(store, expand_user(options.import_file, ConfigError))
            if options.json:
                _emit(out, "chat_imported", chat)
            else:
                out.write(f"{_name(chat)} was imported as {chat.id}\n")
        else:
            _list(store, out, err, as_json=options.json)
        out.flush()
    except ConfigError as error:
        err.write(f"{PROG}: error: {error}\n")
        return EXIT_ERROR
    except BrokenPipeError:  # who reads the list has seen enough, as ``head`` does
        with contextlib.suppress(OSError):  # what is left has to go somewhere when Python ends
            os.dup2(os.open(os.devnull, os.O_WRONLY), out.fileno())
    return EXIT_OK


def _list(store: HistoryStore, out: TextIO, err: TextIO, *, as_json: bool) -> None:
    chats = store.list_sessions()
    for chat in chats:
        if as_json:
            _emit(out, "chat", chat)
        else:
            out.write(f"{chat.id}  {one_line(describe_session(chat))}\n")
    if not chats:
        err.write(f"{PROG}: no saved chats in {store.directory}\n")


def _export(store: HistoryStore, chat_id: str, to: Path, *, overwrite: bool) -> ChatSession:
    try:
        chat = store.load(chat_id)
    except KeyError:
        problem = f"--export-chat: no saved chat has the id {one_line(chat_id)}; --list-chats shows them"
        raise ConfigError(problem) from None
    if not export_chat(chat, to, overwrite=overwrite):
        raise ConfigError(f"--to: {to} exists; use --overwrite to replace it")
    return chat


def _import(store: HistoryStore, path: Path) -> ChatSession:
    try:
        return import_chat(store, path)
    except ConfigError as error:
        raise ConfigError(f"--import-chat: {error}") from None


def _name(chat: ChatSession) -> str:
    count = len(chat.messages)
    return f'"{one_line(chat.title)}", {count} message{"" if count == 1 else "s"},'


def _emit(out: TextIO, kind: str, chat: ChatSession | SessionSummary, **more: str) -> None:
    count = chat.message_count if isinstance(chat, SessionSummary) else len(chat.messages)
    data: JsonObject = {"type": kind, "id": chat.id, "title": chat.title, "updated_at": chat.updated_at}
    JsonOutput(out).emit({**data, "messages": count, **more})
