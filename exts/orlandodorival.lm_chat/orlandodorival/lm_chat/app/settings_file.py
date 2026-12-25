# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Where the settings file is, what a permission in it is, and the one group of it that is read alone.

``app.settings`` reads all of the file, and takes these rules from here. The MCP server for a USD file
(``mcp_server``) needs only the group ``file_server`` (``read_file_server``), and this is the only module of
``app`` that it may import (ADR-006, LMCHAT-125). So that server builds no profile, looks at no key and has no
code that changes the settings.

Nothing is guessed towards more permission. What is not exactly ``true`` is off, and so is a permission that
the file has more than once, unless every one of them allows it.
"""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Generator
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

from ..domain.errors import ConfigError
from ..domain.values import JsonObject, JsonValue
from ..scene.user_path import expand_user
from ._files import NoHomeError, decode_json_object, read_content, user_path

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
    nothing = FileServerSettings(), None
    try:
        path = default_settings_path() if named is None else expand_user(named, ConfigError)
    except NoHomeError:  # so there is no settings file either
        return nothing
    except ConfigError as error:
        _LOG.warning("settings: %s", error)
        return nothing
    try:
        content = read_content(path, wait_for_lock=True)  # Windows, while another program replaces it
        if content is None:
            if named is not None or os.environ.get(SETTINGS_PATH_VARIABLE, "").strip():
                _LOG.warning("settings: there is no file %s; what 'file_server' can allow is off", path)
            return nothing
        with problems() as found:
            settings = file_server(decode_json_object(path, content, _object_once, None))
    except ConfigError:  # it is in the log already, with the path and the problem
        return nothing
    if found:
        texts = "; ".join(problem.removeprefix("settings: ") for problem in found)
        _LOG.warning("settings: %s: %s", path, texts)
    return settings, path
