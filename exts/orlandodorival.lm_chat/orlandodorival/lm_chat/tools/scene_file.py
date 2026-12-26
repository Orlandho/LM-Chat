# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``scene_file``: a new scene, open one, save it, or save it with another name (LMCHAT-153).

They are the entries of the menu File, without their dialogs: the file comes from the request of the user.

- The user approves every call (EXTERNAL). Only the open scene, and one USD file, are touched.
- Changes that are not saved are never lost by surprise: with some, a new or another scene is refused, unless
  the call says that they may go. The question then says it too.
- A file that is there already is written over only after the question said so.
- The scene and the disk can change while the question waits. If it would have to warn of more by then, the
  call does not run.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from ..domain.errors import ToolArgumentError, ToolExecutionError
from ..domain.scene import has_control_characters
from ..domain.tools import ToolEffect, ToolSpec
from ..domain.values import JsonObject
from ..scene.host_names import names_host
from ._text import quote_line
from .app_ports import OpenFile, StageFiles
from .base import Tool
from .omniverse_tools import check_fields

SCENE_FILE = "scene_file"
MAX_PATH = 1_000
_NEW, _OPEN, _SAVE, _SAVE_AS = "new", "open", "save", "save_as"
_ACTIONS = (_NEW, _OPEN, _SAVE, _SAVE_AS)
_DISCARD = "discard_changes"

_ABSOLUTE = re.compile(r"[/\\]|[A-Za-z]:[/\\]|(?!file:)[A-Za-z][A-Za-z0-9+.\-]+:/", re.IGNORECASE)
"""Without ``file:``: which file such an address means depends on who reads it."""
_READS = (".usd", ".usda", ".usdc", ".usdz")
_WRITES = (".usd", ".usda", ".usdc")

_SCHEMA: JsonObject = {
    "type": "object",
    "properties": {
        # "action" sorts first: some chat templates (gemma) sort the fields by name.
        "action": {"type": "string", "enum": list(_ACTIONS)},
        _DISCARD: {
            "type": "boolean",
            "description": "For new and open: true only if the user said that unsaved changes may be lost.",
        },
        "path": {
            "type": "string",
            "description": "For open and save_as: the whole path of a .usd, .usda, .usdc or .usdz file.",
        },
    },
    "required": ["action"],
    "additionalProperties": False,
}
_DESCRIPTION = (
    "The menu File of Omniverse: new (an empty scene), open {path}, save, save_as {path}. The user approves "
    "every call. Use only a path that the user gave: if there is none, ask for it."
)


@dataclass(frozen=True, slots=True)
class _Request:
    action: str
    path: str
    discard: bool


class SceneFileTool(Tool):
    """EXTERNAL tool ``scene_file`` (see the module docstring)."""

    def __init__(self, files: StageFiles) -> None:
        self._files = files
        self._asked: tuple[str, frozenset[str]] | None = None  # the last question, and its warnings
        schema = json.dumps(_SCHEMA, separators=(",", ":"))
        self._spec = ToolSpec(SCENE_FILE, _DESCRIPTION, schema, ToolEffect.EXTERNAL, on_stage=True)

    @property
    def spec(self) -> ToolSpec:
        """See ``Tool.spec``."""
        return self._spec

    def preview(self, arguments: JsonObject) -> str:
        """See ``Tool.preview``."""
        request, now = self._checked(arguments)
        title, warnings = _title(request, now), self._warnings(request, now)
        self._asked = title, frozenset(warnings)
        return "\n".join([title, *warnings, "Ctrl+Z does not undo it."])

    def _warnings(self, request: _Request, now: OpenFile | None) -> list[str]:
        """What the user has to know before a yes. To find out, no other machine is contacted."""
        found: list[str] = []
        elsewhere = bool(request.path) and names_host(request.path)
        if elsewhere:
            found.append("This path is on another machine, which Omniverse will contact.")
        if request.action == _SAVE_AS and elsewhere:
            found.append("If there is a file there already, IT WILL BE WRITTEN OVER.")
        elif request.action == _SAVE_AS and self._files.exists(request.path):
            found.append("There is a file there already. IT WILL BE WRITTEN OVER.")
        if request.action in (_NEW, _OPEN) and now is not None and now.unsaved:
            found.append("The open scene has changes that are not saved. THEY WILL BE LOST.")
        return found

    async def run(self, arguments: JsonObject) -> str:
        """See ``Tool.run``. It never waits, so a scene that it opens is the one of the turn after it."""
        (asked, warned), self._asked = self._asked or ("", frozenset[str]()), None  # a yes is for one run
        request, now = self._checked(arguments)
        if asked != _title(request, now) or not warned.issuperset(self._warnings(request, now)):
            raise ToolExecutionError(
                f"{SCENE_FILE}: not done, because something changed after the user was asked. Send it again"
            )
        path = quote_line(request.path, MAX_PATH)
        if request.action == _NEW:
            self._files.new()
            return "An empty scene is open now."
        if request.action == _OPEN:
            self._files.open(request.path)
            return f"{path} is open now."
        if request.action == _SAVE:
            self._files.save()
            return f"Saved {quote_line(now.path if now else '', MAX_PATH)}."
        self._files.save_as(request.path)
        return f"Saved as {path}, which is the open file now."

    def _checked(self, arguments: JsonObject) -> tuple[_Request, OpenFile | None]:
        request, now = _parse(arguments), self._files.open_file()
        if request.action in (_SAVE, _SAVE_AS) and now is None:
            raise ToolExecutionError(f"{SCENE_FILE}: no scene is open")
        if request.action == _SAVE and now is not None:
            if not now.path:
                raise ToolExecutionError(
                    f"{SCENE_FILE}: the open scene has no file yet. Ask the user for one, and use {_SAVE_AS}"
                )
            if not now.unsaved:
                raise ToolExecutionError(f"{SCENE_FILE}: nothing to do, all changes are saved already")
        if request.action in (_NEW, _OPEN) and now is not None and now.unsaved and not request.discard:
            raise ToolExecutionError(
                f"{SCENE_FILE}: not done, because the open scene has changes that are not saved. Ask the "
                f"user: save them first, or lose them ({_DISCARD} true)"
            )
        return request, now


def _title(request: _Request, now: OpenFile | None) -> str:
    match request.action:
        case "new":
            return "Open a new, empty scene."
        case "open":
            return f"Open the scene {quote_line(request.path, MAX_PATH)}"
        case "save":
            return f"Save the open scene in its file, {quote_line(now.path if now else '', MAX_PATH)}"
        case _:
            return f"Save the open scene as {quote_line(request.path, MAX_PATH)}"


def _parse(arguments: JsonObject) -> _Request:
    check_fields(SCENE_FILE, arguments, _SCHEMA)
    action, path, discard = arguments.get("action"), arguments.get("path"), arguments.get(_DISCARD)
    if action not in _ACTIONS:
        raise ToolArgumentError(f"{SCENE_FILE}: 'action' must be one of {', '.join(_ACTIONS)}")
    if discard is not None and not isinstance(discard, bool):
        raise ToolArgumentError(f"{SCENE_FILE}: '{_DISCARD}' must be true or false")
    if action in (_NEW, _SAVE):
        if path:
            raise ToolArgumentError(
                f"{SCENE_FILE}: {action} takes no 'path'. Did you mean {_OPEN} or {_SAVE_AS}?"
            )
        return _Request(str(action), "", bool(discard))
    endings = _READS if action == _OPEN else _WRITES
    if not isinstance(path, str) or not _ABSOLUTE.match(path) or not path.casefold().endswith(endings):
        raise ToolArgumentError(
            f"{SCENE_FILE}: {action} needs 'path', the whole path of a file that ends in {', '.join(endings)}"
        )
    if len(path) > MAX_PATH or has_control_characters(path):
        raise ToolArgumentError(f"{SCENE_FILE}: this 'path' is too long, or has a character that no path has")
    return _Request(str(action), path, bool(discard))
