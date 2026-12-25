# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Tools about the Omniverse app that is open: find what it can do, and look at the scene.

``find_omniverse_functions`` (LMCHAT-149) searches Omniverse's own lists of actions, commands, settings and
extensions. A model that remembers a name from another version, or makes one up, gets the ones that this app
has. It never leaves the computer and needs no key.

``set_view`` (LMCHAT-151) selects prims and moves the camera of the viewport, as a click does. It never asks,
because it writes nothing to the scene: it does not move a camera of the scene, but goes to Omniverse's own
one first, and says so.

What these tools show of other extensions, and of the scene, is quoted: it is data.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from itertools import islice

from ..domain.app_functions import AppFunction, FunctionDetails, FunctionKind, ViewState
from ..domain.errors import SceneError, ToolArgumentError, ToolExecutionError
from ..domain.redaction import REDACTED, argument_secrets, redact
from ..domain.tools import ToolEffect, ToolSpec
from ..domain.values import JsonObject, JsonValue
from ._function_search import query_words, search
from ._text import one_line, quote_line
from .app_ports import FunctionCatalog, SceneView
from .base import Tool

FIND_FUNCTIONS = "find_omniverse_functions"
SET_VIEW = "set_view"
OWN_EXTENSION = "orlandodorival.lm_chat"
"""LM Chat itself. What it can do is not offered: the model must not change its own permissions."""

MAX_FUNCTIONS = 20
DEFAULT_FUNCTIONS = 5
MAX_QUERY = 200
MAX_PATHS = 200
_MAX_NAME = 200
_MAX_TITLE = 60
_MAX_DESCRIPTION = 160
_MAX_PARAMETERS = 300
_MAX_VALUE = 120
_MAX_PATHS_SHOWN = 5

_NAMES_A_SECRET = re.compile(r"key$|token|secret|passw|pwd|credential|authorization", re.IGNORECASE)
_NAMES_A_PLACE = re.compile(r"[\\:]|recent", re.IGNORECASE)
"""A setting whose name has a file or an address in it says something about the user, not about Omniverse."""

PERSPECTIVE = "/OmniverseKit_Persp"
_CAMERAS: Mapping[str, str] = {
    "perspective": PERSPECTIVE,
    "top": "/OmniverseKit_Top",
    "front": "/OmniverseKit_Front",
    "right": "/OmniverseKit_Right",
}
_OWN_CAMERAS = "/OmniverseKit_"

_FIND_SCHEMA: JsonObject = {
    "type": "object",
    "properties": {
        "kind": {
            "type": "string",
            "enum": [kind.value for kind in FunctionKind],
            "description": "Search one list only. Without it, all four.",
        },
        "limit": {"type": "integer", "minimum": 1, "maximum": MAX_FUNCTIONS},
        "query": {
            "type": "string",
            "description": "What it does, in a few English words, e.g. 'film iso' or 'toggle grid'.",
        },
    },
    "required": ["query"],
    "additionalProperties": False,
}
_FIND_DESCRIPTION = (
    "Search what this Omniverse can do, by words: actions (what menus, buttons and hotkeys run), commands, "
    "settings (renderer and preferences) and extensions. Returns exact names, parameters and current values. "
    "Always look here before you use a function of Omniverse: names differ between versions. Changes nothing."
)

_SELECT, _FRAME, _USE_CAMERA = "select", "frame", "use_camera"
_VIEW_SCHEMA: JsonObject = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": [_SELECT, _FRAME, _USE_CAMERA]},
        "camera": {
            "type": "string",
            "description": "For use_camera: perspective, top, front, right, or the path of a camera prim.",
        },
        "paths": {
            "type": "array",
            "items": {"type": "string"},
            "maxItems": MAX_PATHS,
            "description": "For select (an empty list selects nothing) and frame. Absolute prim paths.",
        },
    },
    "required": ["action"],
    "additionalProperties": False,
}
_VIEW_DESCRIPTION = (
    "Change what the user looks at in Omniverse, never the scene. select {paths}: select just these prims. "
    "frame {paths?}: move the view until they fill it; without paths, the selection or the whole scene. "
    "use_camera {camera}: look through a camera."
)


def is_own(name: str) -> bool:
    """Whether ``name`` is of LM Chat itself."""
    return OWN_EXTENSION in name.casefold() or name.startswith("LMChat")


def _spec(name: str, description: str, schema: JsonObject) -> ToolSpec:
    return ToolSpec(name, description, json.dumps(schema, separators=(",", ":")), ToolEffect.READ)


def check_fields(tool: str, arguments: JsonObject, schema: JsonObject) -> None:
    """Raise ``ToolArgumentError`` if ``arguments`` has a field that is not in ``schema``."""
    known = schema["properties"]
    unknown = sorted(set(arguments) - set(known if isinstance(known, dict) else ()))
    if unknown:
        raise ToolArgumentError(
            f"{tool}: unknown field(s) {', '.join(quote_line(key, 40) for key in unknown[:8])}"
        )


# --------------------------------------------------------------------------- find_omniverse_functions


def cut(text: str, limit: int) -> str:
    """``text`` in at most ``limit`` characters, with an ellipsis if there was more."""
    return text if len(text) <= limit else f"{text[: limit - 1]}…"


def value_text(name: str, value_json: str) -> str:
    """What the setting ``name`` has, on one line. What can be a key is hidden, also inside an address."""
    if value_json.startswith('"') and value_json != '""' and _NAMES_A_SECRET.search(name.rpartition("/")[2]):
        return REDACTED
    return cut(one_line(redact(value_json, argument_secrets([value_json.strip('"')]))), _MAX_VALUE)


def described(function: AppFunction) -> str:
    """What its author says that ``function`` does."""
    title, description = " ".join(function.title.split()), " ".join(function.description.split())
    if title.casefold() == description.casefold():
        description = ""
    shown = [
        quote_line(text, limit)
        for text, limit in ((title, _MAX_TITLE), (description, _MAX_DESCRIPTION))
        if text
    ]
    return " ".join(shown)


def describe_function(function: AppFunction, details: FunctionDetails) -> str:
    """A line about ``function`` for the model: what it is, what it takes and whether it can be undone."""
    line = f"{function.kind.value} {one_line(function.name)}"
    if details.parameters:
        line += f"({cut(one_line(', '.join(details.parameters)), _MAX_PARAMETERS)})"
    if details.value_json is not None:
        if function.kind is FunctionKind.EXTENSION:
            line += " is on" if details.value_json == "true" else " is off"
        else:
            line += f" = {value_text(function.name, details.value_json)}"
    if words := described(function):
        line += f": {words}"
    if details.undoable is not None:
        line += ". Ctrl+Z undoes it" if details.undoable else ". Ctrl+Z does not undo it"
    return line


class FindFunctionsTool(Tool):
    """READ tool ``find_omniverse_functions`` over the lists of the app that is open."""

    def __init__(self, catalog: FunctionCatalog) -> None:
        self._catalog = catalog
        self._spec = _spec(FIND_FUNCTIONS, _FIND_DESCRIPTION, _FIND_SCHEMA)

    @property
    def spec(self) -> ToolSpec:
        """See ``Tool.spec``."""
        return self._spec

    def preview(self, arguments: JsonObject) -> str:
        """See ``Tool.preview``."""
        query, _, _ = self._parse(arguments)
        return f"Search what Omniverse can do: {quote_line(query, MAX_QUERY)}"

    async def run(self, arguments: JsonObject) -> str:
        """See ``Tool.run``."""
        query, kinds, limit = self._parse(arguments)
        found = search(
            (
                function
                for kind in kinds
                for function in self._catalog.functions(kind)
                if is_offered(function)
            ),
            query,
        )
        where = "Omniverse" if len(kinds) > 1 else f"the {kinds[0].value}s of Omniverse"
        if not found:
            return (
                f"Nothing in {where} is about {quote_line(query, MAX_QUERY)}. Try other English words, fewer "
                "of them, or another kind. Do not make up a name."
            )
        shown = found[:limit]
        lines = [
            f"{len(found)} found in {where}, the closest first. The words in quotes are of their authors."
        ]
        lines += [f"- {describe_function(function, self._catalog.details(function))}" for function in shown]
        if len(found) > len(shown):
            lines.append(f"({len(found) - len(shown)} more: use other words, a kind or a higher limit)")
        return "\n".join(lines)

    def _parse(self, arguments: JsonObject) -> tuple[str, Sequence[FunctionKind], int]:
        check_fields(FIND_FUNCTIONS, arguments, _FIND_SCHEMA)
        query, kind, limit = arguments.get("query"), arguments.get("kind"), arguments.get("limit")
        if not isinstance(query, str) or not query_words(query):
            raise ToolArgumentError(f"{FIND_FUNCTIONS}: 'query' must say in words what to look for")
        if len(query) > MAX_QUERY:
            raise ToolArgumentError(f"{FIND_FUNCTIONS}: 'query' is longer than {MAX_QUERY} characters")
        if limit is None:
            limit = DEFAULT_FUNCTIONS
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_FUNCTIONS:
            raise ToolArgumentError(f"{FIND_FUNCTIONS}: 'limit' must be from 1 to {MAX_FUNCTIONS}")
        if kind in (None, ""):
            return query, tuple(FunctionKind), limit
        try:
            return query, (FunctionKind(str(kind)),), limit
        except ValueError:
            names = ", ".join(FunctionKind)
            raise ToolArgumentError(f"{FIND_FUNCTIONS}: 'kind' must be one of {names}") from None


def is_offered(function: AppFunction) -> bool:
    """Whether the model may know that there is ``function``: nothing of LM Chat, and no file of the user."""
    if is_own(function.name):
        return False
    return function.kind is not FunctionKind.SETTING or not _NAMES_A_PLACE.search(function.name)


# --------------------------------------------------------------------------- set_view


def _paths_text(paths: Sequence[str]) -> str:
    if not paths:
        return "nothing"
    shown = ", ".join(quote_line(path, _MAX_NAME) for path in islice(paths, _MAX_PATHS_SHOWN))
    return shown if len(paths) <= _MAX_PATHS_SHOWN else f"{shown} and {len(paths) - _MAX_PATHS_SHOWN} more"


def _camera_text(path: str) -> str:
    named = next((name for name, camera in _CAMERAS.items() if camera == path), "")
    return f"the {named} view" if named else f"the camera {quote_line(path, _MAX_NAME)}"


class SetViewTool(Tool):
    """READ tool ``set_view``: the selection and the camera of the viewport."""

    def __init__(self, view: SceneView) -> None:
        self._view = view
        self._spec = _spec(SET_VIEW, _VIEW_DESCRIPTION, _VIEW_SCHEMA)

    @property
    def spec(self) -> ToolSpec:
        """See ``Tool.spec``."""
        return self._spec

    def preview(self, arguments: JsonObject) -> str:
        """See ``Tool.preview``."""
        action, camera, paths = self._parse(arguments)
        return f"{action} {_camera_text(camera) if action == _USE_CAMERA else _paths_text(paths)}"

    async def run(self, arguments: JsonObject) -> str:
        """See ``Tool.run``."""
        action, camera, paths = self._parse(arguments)
        try:
            before = self._view.state()
            if action == _SELECT:
                return self._select(paths, before)
            if action == _USE_CAMERA:
                await self._view.use_camera(camera)
                was = f" It was {_camera_text(before.camera)}." if before.camera else ""
                return f"The user now looks through {_camera_text(self._view.state().camera)}.{was}"
            return await self._frame(paths, before)
        except SceneError as error:
            raise ToolExecutionError(f"{SET_VIEW}: {one_line(str(error))}") from error

    def _select(self, paths: Sequence[str], before: ViewState) -> str:
        self._view.select(paths)
        now = self._view.state().selection
        return f"Selected now: {_paths_text(now)}. Before: {_paths_text(before.selection)}."

    async def _frame(self, paths: Sequence[str], before: ViewState) -> str:
        left = ""
        if before.camera and not before.camera.startswith(_OWN_CAMERAS):
            await self._view.use_camera(PERSPECTIVE)
            left = (
                f" The view was {_camera_text(before.camera)}, which is part of the scene. It was not moved: "
                "the user now looks through the perspective view."
            )
        try:
            moved = await self._view.frame(paths)
        except SceneError as error:
            raise ToolExecutionError(f"{SET_VIEW}: {one_line(str(error))}.{left}") from error
        what = _paths_text(paths) if paths else ("the selection" if before.selection else "the whole scene")
        if moved:
            return f"The view now frames {what}.{left}"
        return f"The view did not move: it may frame {what} already, or there is nothing to see there.{left}"

    def _parse(self, arguments: JsonObject) -> tuple[str, str, tuple[str, ...]]:
        check_fields(SET_VIEW, arguments, _VIEW_SCHEMA)
        action = arguments.get("action")
        if action not in (_SELECT, _FRAME, _USE_CAMERA):
            raise ToolArgumentError(f"{SET_VIEW}: 'action' must be one of {_SELECT}, {_FRAME}, {_USE_CAMERA}")
        camera, paths = _camera(arguments.get("camera")), _paths(arguments.get("paths"))
        if action == _USE_CAMERA and not camera:
            raise ToolArgumentError(
                f"{SET_VIEW}: {_USE_CAMERA} needs 'camera': {', '.join(_CAMERAS)}, or a camera prim's path"
            )
        if action == _SELECT and "paths" not in arguments:
            raise ToolArgumentError(f"{SET_VIEW}: {_SELECT} needs 'paths'. An empty list selects nothing")
        return str(action), camera, paths


def _camera(value: JsonValue) -> str:
    """The path of the camera that ``value`` names, or empty."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ToolArgumentError(f"{SET_VIEW}: 'camera' must be a string")
    name = value.strip()
    if not name or name.startswith("/"):
        return name
    if (path := _CAMERAS.get(name.casefold())) is None:
        raise ToolArgumentError(
            f"{SET_VIEW}: 'camera' must be {', '.join(_CAMERAS)}, or an absolute path such as /World/Camera"
        )
    return path


def _paths(value: JsonValue) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(
        isinstance(path, str) and path.startswith("/") for path in value
    ):
        raise ToolArgumentError(
            f"{SET_VIEW}: 'paths' must be a list of absolute prim paths, e.g. [\"/World/Cube\"]"
        )
    if len(value) > MAX_PATHS:
        raise ToolArgumentError(f"{SET_VIEW}: 'paths' has more than {MAX_PATHS} paths")
    return tuple(dict.fromkeys(str(path) for path in value))
