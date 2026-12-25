# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What the tools about the Omniverse app that is open need of it. The adapters are in ``kit/``."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Protocol

from ..domain.app_functions import AppFunction, FunctionDetails, FunctionKind, ViewState


class FunctionCatalog(Protocol):
    """The lists of what the app can do. Reading them changes nothing. Main thread only."""

    def functions(self, kind: FunctionKind) -> Iterable[AppFunction]:
        """Everything in the list ``kind``. Empty if this app does not have that list."""
        ...

    def details(self, function: AppFunction) -> FunctionDetails:
        """What it takes to use ``function``, one that ``functions`` gave. Never raises."""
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
