# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What the tools about the Omniverse app that is open need of it. The adapters are in ``kit/``."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

from ..domain.app_functions import AppFunction, FunctionDetails, FunctionKind, ViewState
from ..domain.values import JsonObject, JsonValue


class FunctionCatalog(Protocol):
    """The lists of what the app can do. Reading them changes nothing. Main thread only."""

    def functions(self, kind: FunctionKind) -> Iterable[AppFunction]:
        """Everything in the list ``kind``. Empty if this app does not have that list."""
        ...

    def details(self, function: AppFunction) -> FunctionDetails:
        """What it takes to use ``function``, one that ``functions`` gave. Never raises."""
        ...

    def fault(self, function: AppFunction, parameters: JsonObject) -> str:
        """Why an action or a command cannot take ``parameters``. Empty if it can, or if nobody knows."""
        ...


@dataclass(frozen=True, slots=True)
class RunReport:
    """What came of it. ``result`` is what it returned, as text, or empty.

    ``undo_step`` is whether it left something for Ctrl+Z. None: it has not ended, so nobody knows yet.
    """

    result: str = ""
    undo_step: bool | None = False


class FunctionRunner(Protocol):
    """Uses what is in the lists of ``FunctionCatalog``. Main thread only.

    None of the methods waits: what they open or change is there when they return, or comes later by itself.
    Each raises ``ToolExecutionError`` if it did not work, with what is left of it.
    """

    def run_action(self, name: str, parameters: JsonObject) -> RunReport:
        """Run the action ``name``, as its menu entry or hotkey does."""
        ...

    def run_command(self, name: str, parameters: JsonObject) -> RunReport:
        """Run the command ``name``."""
        ...

    def change_setting(self, path: str, value: JsonValue) -> RunReport:
        """Give the setting ``path`` the ``value``."""
        ...

    def turn_extension(self, name: str, *, on: bool) -> None:
        """Turn the extension ``name`` on or off, with the ones that it needs or that need it."""
        ...


class SceneView(Protocol):
    """The selection of the user, and the camera of the active 3D view. Main thread only.

    None of it is in the file of the stage.
    """

    def state(self) -> ViewState:
        """The selection and the camera of now."""
        ...

    def select(self, paths: Sequence[str]) -> None:
        """Select ``paths`` and nothing else.

        Raises:
            SceneUnavailableError: no stage is open.
            PrimNotFoundError: one of them is not there. The selection is as it was.
        """
        ...

    async def use_camera(self, path: str) -> None:
        """Look through the camera prim ``path``.

        Raises:
            SceneUnavailableError: no stage is open.
            SceneUnsupportedError: there is no 3D view, or it did not take the camera.
            PrimNotFoundError: there is no camera at ``path``.
        """
        ...

    async def frame(self, paths: Sequence[str]) -> bool:
        """Move the camera of the view so that ``paths`` fill it. Returns whether it moved.

        Without ``paths``: the selection, or everything if nothing is selected.

        Raises:
            SceneUnavailableError: no stage is open.
            SceneUnsupportedError: there is no 3D view, or its camera is one of the scene, which this would
                change.
            PrimNotFoundError: one of ``paths`` is not there.
        """
        ...


@dataclass(frozen=True, slots=True)
class OpenFile:
    """The stage that is open. ``path`` is empty if it has no file yet, and ``unsaved`` if it has changes."""

    path: str = ""
    unsaved: bool = False


class StageFiles(Protocol):
    """Open and save the stage of the app. Main thread only.

    None of the methods waits: the stage is there when they return. Each raises ``ToolExecutionError`` if it
    did not work.
    """

    def open_file(self) -> OpenFile | None:
        """The stage that is open. None: there is none."""
        ...

    def exists(self, path: str) -> bool:
        """Whether there is a file at ``path``, one of this machine."""
        ...

    def new(self) -> None:
        """Open an empty stage. The changes of the one that is open are lost."""
        ...

    def open(self, path: str) -> None:
        """Open the file ``path``. The changes of the stage that is open are lost."""
        ...

    def save(self) -> None:
        """Save the stage in its file."""
        ...

    def save_as(self, path: str) -> None:
        """Save the stage in the file ``path``, which is its file from then on."""
        ...
