# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What the Omniverse app that is open can do, and what its user is looking at (LMCHAT-149, LMCHAT-151).

Omniverse keeps official lists of what its menus, hotkeys and panels run. ``FunctionKind`` names them. LM
Chat reads the lists of the app that is open, so a name is right for its version and its extensions.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from .values import JsonValue


class FunctionKind(StrEnum):
    """One of Omniverse's lists.

    ACTION: what a menu entry, a button or a hotkey runs (``omni.kit.actions.core``). Its name is that of
        its extension, a slash and its own.
    COMMAND: a change that Omniverse can undo, unless it says otherwise (``omni.kit.commands``).
    SETTING: a value of the renderer, the preferences or an extension (``carb.settings``).
    EXTENSION: a part of Omniverse that can be on or off.
    """

    ACTION = "action"
    COMMAND = "command"
    SETTING = "setting"
    EXTENSION = "extension"


@dataclass(frozen=True, slots=True)
class AppFunction:
    """An entry of one of the lists. ``title`` and ``description`` are the words of whoever wrote it."""

    kind: FunctionKind
    name: str
    title: str = ""
    description: str = ""


@dataclass(frozen=True, slots=True)
class FunctionDetails:
    """What it takes to use an ``AppFunction``. It costs more to find out, so only for the ones shown.

    ``parameters`` has a text for each, such as ``paths: list`` or ``delay = 0``. ``undoable`` None: Omniverse
    does not say, or it does not apply. ``value_json`` is, as JSON text, what a setting has now or whether an
    extension is on. None: there is no such thing, or it could not be read.
    """

    parameters: tuple[str, ...] = ()
    undoable: bool | None = None
    value_json: str | None = None

    @classmethod
    def with_value(cls, value: JsonValue, *, undoable: bool | None = None) -> FunctionDetails:
        """The details of what has the ``value`` now."""
        return cls(undoable=undoable, value_json=json.dumps(value, ensure_ascii=False))


PERSPECTIVE_CAMERA = "/OmniverseKit_Persp"
OMNIVERSE_CAMERAS: Mapping[str, str] = {
    "perspective": PERSPECTIVE_CAMERA,
    "top": "/OmniverseKit_Top",
    "front": "/OmniverseKit_Front",
    "right": "/OmniverseKit_Right",
}
"""The cameras of Omniverse itself, by name. They are in no file. Any other one is a part of the scene."""


@dataclass(frozen=True, slots=True)
class ViewState:
    """What the user is looking at. ``camera`` is empty when the app shows no 3D view."""

    selection: tuple[str, ...] = ()
    camera: str = ""
