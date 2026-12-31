# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Where the settings file is, what a permission in it is, and the one group of it that is read alone.

``app.settings`` reads all of the file, and takes these rules from here. The MCP server for a USD file
(``mcp_server``) needs only the group ``file_server`` (``read_file_server``), and this is the only module of
``app`` that it may import (ADR-006, LMCHAT-125). So that server builds no profile, looks at no key and has no
code that changes the settings.

Nothing is guessed towards more permission. What is not exactly ``true`` is off, and so is a permission that
the file has more than once, unless every one of them allows it. And a server that runs never gets a
permission that somebody writes into the file meanwhile, but loses one at once (``FileServerInUse``).
"""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Generator
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path

from ..domain.errors import ConfigError
from ..domain.values import JsonObject, JsonValue
from ..scene.user_path import expand_user
from ._files import (
    UNREADABLE,
    CorruptFileError,
    NoHomeError,
    decode_json_object,
    file_digest,
    read_content,
    user_path,
)

_LOG = logging.getLogger(__name__)

SETTINGS_PATH_VARIABLE = "LM_CHAT_SETTINGS_PATH"


def default_settings_path() -> Path:
    """``$LM_CHAT_SETTINGS_PATH`` when set, else ``~/.omni_lm_chat/settings.json``, the file v1 used too.

    Raises: as ``user_path``.
    """
    return user_path(SETTINGS_PATH_VARIABLE, ".omni_lm_chat", "settings.json")


# --- what is wrong with the file -----------------------------------------------------

_FOUND: ContextVar[list[str] | None] = ContextVar("lm_chat_settings_problems", default=None)


def warn(message: str, *values: object) -> None:
    """Tell the log what is wrong with the settings, or who asked for it with ``problems``."""
    found = _FOUND.get()
    if found is None:
        _LOG.warning(message, *values)
    else:
        found.append(message % values)


@contextlib.contextmanager
def problems() -> Generator[list[str], None, None]:
    """Until the end of the block, the warnings go to this list and not to the log."""
    found: list[str] = []
    token = _FOUND.set(found)
    try:
        yield found
    finally:
        _FOUND.reset(token)


# --- fields ----------------------------------------------------------------------------


def is_on(data: JsonObject, name: str, *, default: bool = False, not_valid: bool | None = None) -> bool:
    """The field ``name``, true or false. Nothing is guessed from another type: that is ``not_valid``.

    ``default`` is for a file without the field, and ``not_valid`` is the same if it is not given.
    """
    value = data.get(name, default)
    if not isinstance(value, bool):
        value = default if not_valid is None else not_valid
        stays = "on" if value else "off"
        warn("settings: '%s' must be true or false, without quotes; it stays %s", name, stays)
    return value


def repeated(pairs: list[tuple[str, JsonValue]], name: str) -> list[JsonValue]:
    """The values of the field ``name`` of an object if it is there more than once, else nothing."""
    values = [value for key, value in pairs if key == name]
    return values if len(values) > 1 else []


def off_unless_all_allow(pairs: list[tuple[str, JsonValue]], data: JsonObject, name: str) -> None:
    """Turn off the permission ``name`` of ``data``.

    It goes off if it is more than once in ``pairs``, the fields as the file has them, and once is not true.
    """
    if any(value is not True for value in repeated(pairs, name)):
        warn("settings: '%s' is in the file more than once; it stays off", name)
        data[name] = False


# --- the MCP server for a USD file ---------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FileServerSettings:
    """The MCP server for a USD file: whether an AI can change it, and whether it is saved at the end.

    ``save_on_exit`` counts only for a server that was given a file to save to.
    """

    allow_writes: bool = False
    save_on_exit: bool = False


def file_server(data: JsonObject) -> FileServerSettings:
    """``file_server`` of the object of the file. What is not right is off."""
    value = data.get("file_server")
    if value is None:
        return FileServerSettings()
    if not isinstance(value, dict):
        warn("settings: 'file_server' is not an object; the MCP server for a file only reads it")
        return FileServerSettings()
    return FileServerSettings(is_on(value, "allow_writes"), is_on(value, "save_on_exit"))


def file_server_once(pairs: list[tuple[str, JsonValue]], data: JsonObject) -> None:
    """The same for the permission of ``file_server``: the group can be repeated too."""
    off_unless_all_allow(pairs, data, "allow_writes")
    servers = repeated(pairs, "file_server")
    if any(not isinstance(server, dict) or server.get("allow_writes") is not True for server in servers):
        warn("settings: 'file_server' is in the file more than once; its 'allow_writes' stays off")
        last = data["file_server"]
        data["file_server"] = {**(last if isinstance(last, dict) else {}), "allow_writes": False}


def _object_once(pairs: list[tuple[str, JsonValue]]) -> JsonObject:
    data = dict(pairs)
    file_server_once(pairs, data)
    return data


def read_file_server(named: Path | None = None) -> tuple[FileServerSettings, Path | None]:
    """Only ``file_server`` of the settings file, and that file, or None if nothing of it could be used.

    ``named`` is the file that the user gave, else it is ``default_settings_path``. Nothing here is an error:
    without a file that can be used, both settings are off. If something is wrong, the log has one warning,
    with the file and the problem and never a value. That there is no file is wrong only if the user named it.

    ``SettingsStore.load`` says the same of ``file_server``, with one exception. It forgives a comma that is
    missing next to ``allow_python_in_kit``. That file is not valid JSON, so here it gives no permission.
    """
    settings, path, _ = _read_file_server(named)
    return settings, path


def _read_file_server(named: Path | None) -> tuple[FileServerSettings, Path | None, str]:
    """``read_file_server``, and why the file allows nothing if that is not what it says."""
    nothing = FileServerSettings(), None
    path = _path_of(named)
    if path is None:
        return *nothing, "" if named is None else _NOT_USED
    try:
        settings = _file_server_at(path)
    except ConfigError:  # it is in the log already, with the path and the problem
        return *nothing, _NOT_USED
    if settings is None:
        if named is not None or os.environ.get(SETTINGS_PATH_VARIABLE, "").strip():
            _LOG.warning("settings: there is no file %s; what 'file_server' can allow is off", path)
            return *nothing, _NOT_THERE
        return *nothing, ""
    return settings, path, ""


def _path_of(named: Path | None) -> Path | None:
    """The settings file. None if this user has no home folder, or the path cannot be used."""
    try:
        return default_settings_path() if named is None else expand_user(named, ConfigError)
    except NoHomeError:  # so there is no settings file either
        return None
    except ConfigError as error:
        _LOG.warning("settings: %s", error)
        return None


def _file_server_at(path: Path) -> FileServerSettings | None:
    """``file_server`` of the file at ``path``, None if there is no file.

    Raises:
        ConfigError: the file cannot be read, or is not a JSON object. The log has it, with the path.
    """
    content = read_content(path, wait_for_lock=True)  # Windows, while another program replaces it
    if content is None:
        return None
    with problems() as found:
        settings = file_server(decode_json_object(path, content, _object_once, None))
    if found:
        texts = "; ".join(problem.removeprefix("settings: ") for problem in found)
        _LOG.warning("settings: %s: %s", path, texts)
    return settings


_NOT_USED = "the settings file of LM Chat cannot be used, and the log of this server says why"
_NOT_THERE = "the settings file that this server was given is not there"
_GONE = "the settings file of LM Chat, which allowed changes, is not there any more"


class FileServerInUse:
    """``file_server`` for a server that runs, with what its command line says over it (LMCHAT-126).

    The server calls ``look`` before each tool call. An ``allow_writes`` that is off by then is off from that
    call on. One that is on by then changes nothing until the server starts again, and the log says so once:
    an AI with a tool that writes files could have turned it on. ``save_on_exit`` gives no permission, so the
    last value counts. While the file cannot be read, or is not valid JSON, the server goes on as it was.
    """

    def __init__(
        self, named: Path | None = None, *, allow_writes: bool | None = None, save_on_exit: bool | None = None
    ) -> None:
        """Read the settings: this is the start of the server. ``named``: see ``read_file_server``.

        The other two are what the command line says. None: the file says it.
        """
        self._allow_writes, self._save_on_exit = allow_writes, save_on_exit
        self._file = _path_of(named)
        self._seen = self._digest()
        found, self.path, self._why_off = _read_file_server(named)
        self._settings = self._with_the_options(found)
        self._told = False  # that the file allows changes, and this server does not

    @property
    def settings(self) -> FileServerSettings:
        """What counts now."""
        return self._settings

    @property
    def why_off(self) -> str:
        """Why no change is allowed, if it is not that the user said so: half a sentence, or ""."""
        return "" if self._settings.allow_writes or self._allow_writes is False else self._why_off

    def look(self) -> FileServerSettings:
        """What counts from now on. It reads the file, and says in the log what changed."""
        seen = self._digest()
        if seen == self._seen or self._file is None:
            return self._settings
        self._seen = seen
        try:
            in_the_file = _file_server_at(self._file)
        except ConfigError as error:  # it is in the log already
            if not isinstance(error, CorruptFileError):
                self._seen = UNREADABLE  # so that the next look reads it again
            _LOG.info("settings: this server goes on as it was, and reads the file again when it changes")
            return self._settings
        now, before = self._with_the_options(in_the_file or FileServerSettings()), self._settings
        if in_the_file is not None:
            self._why_off = ""
        if before.allow_writes and not now.allow_writes and in_the_file is None:
            self._why_off = _GONE
            _LOG.warning("AI clients cannot change the stage any more: there is no file %s now", self._file)
        elif before.allow_writes and not now.allow_writes:
            _LOG.info(
                "AI clients cannot change the stage any more: allow_writes of file_server is off in %s",
                self._file,
            )
        elif now.allow_writes and not before.allow_writes and not self._told:
            _LOG.info(
                "allow_writes of file_server is on in %s now; it counts when this server starts again",
                self._file,
            )
        self._told = now.allow_writes and not before.allow_writes
        self._settings = replace(now, allow_writes=now.allow_writes and before.allow_writes)
        return self._settings

    def _digest(self) -> str | None:
        return None if self._file is None else file_digest(self._file)

    def _with_the_options(self, found: FileServerSettings) -> FileServerSettings:
        return FileServerSettings(
            found.allow_writes if self._allow_writes is None else self._allow_writes,
            found.save_on_exit if self._save_on_exit is None else self._save_on_exit,
        )
