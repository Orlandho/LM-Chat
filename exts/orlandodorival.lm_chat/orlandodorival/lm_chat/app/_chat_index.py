# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What the list of saved chats shows of each file, kept in one small file next to them.

It is only a cache, so that a start does not read every chat: ``HistoryStore.scan`` opens a
file only if its size or its time of change is not the one noted here. Deleting it is safe.
It holds nothing that the chat files do not, and has the same permissions.

- It counts only if it is whole: ``check`` is the digest of the rest. A missing or damaged
  index is an empty one, and then every chat is read once.
- A file that changed within the last ``SETTLED_S`` seconds is not noted, because it can change
  again without a new time: FAT and exFAT count in steps of two seconds.
- Two processes can write it at the same time. Each writes a whole one, the last one stays, and
  what it lacks is read from the chat files.
- Its name ends neither in ``.json`` nor in ``.jsonl``: LM Chat up to 2.0.2 takes each ``.json``
  file of the folder for a chat.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import astuple, dataclass
from pathlib import Path

from ..domain.errors import ConfigError
from ..domain.values import JsonObject, JsonValue
from ._files import content_digest, encode_json, read_json_object, write_atomic

INDEX_NAME = "index.cache"
SETTLED_S = 3.0
_VERSION = 2  # 1 could have files of other programs too, as empty chats (LMCHAT-48)


@dataclass(frozen=True, slots=True)
class IndexEntry:
    """One chat file: its size and time of change, and what the list needs of its content.

    ``digest``: of the whole content, for a ``.json`` file; "" for the others.
    """

    size: int
    time_ns: int
    title: str
    updated_at: float
    message_count: int
    digest: str

    @property
    def settled(self) -> bool:
        """True if a later change of the file will surely give it another time."""
        return time.time_ns() - self.time_ns > SETTLED_S * 1e9


def read_index(directory: Path) -> dict[str, IndexEntry]:
    """The entries by file name; none if the index is missing, damaged or of another version."""
    try:
        data = read_json_object(directory / INDEX_NAME, wait_for_lock=True)
    except ConfigError:  # logged
        return {}
    files = None if data is None else data.get("files")
    if data is None or data.get("version") != _VERSION or not isinstance(files, dict):
        return {}
    if data.get("check") != _check(files):
        return {}
    return {name: entry for name, value in files.items() if (entry := _entry(value)) is not None}


def write_index(directory: Path, entries: Mapping[str, IndexEntry]) -> None:
    """Replace the index with ``entries``. A failure is only logged: the next start reads the chats."""
    files: JsonObject = {name: list(astuple(entry)) for name, entry in sorted(entries.items())}
    data: JsonObject = {"version": _VERSION, "check": _check(files), "files": files}
    try:
        write_atomic(directory / INDEX_NAME, encode_json(data))
    except ConfigError:  # logged
        return


def _check(files: JsonObject) -> str:
    return content_digest(json.dumps(files, sort_keys=True).encode("ascii"))


def _entry(value: JsonValue) -> IndexEntry | None:
    match value:
        case [int(size), int(time_ns), str(title), int() | float() as updated_at, int(count), str(digest)]:
            return IndexEntry(size, time_ns, title, float(updated_at), count, digest)
        case _:
            return None
