# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``SceneView`` over the selection of a Kit ``UsdContext`` and its active viewport (LMCHAT-151).

``omni.usd`` has the selection, and ``omni.kit.viewport.utility`` the viewport. An app without a viewport may
lack the second one, so it is imported when it is needed.

The selection is set as the Stage window sets it, but not with the command ``SelectPrims``, so Ctrl+Z still
undoes the last change of the scene and not a selection. To frame prims is a command of Omniverse, as it is
when the user presses F: it adds a step for Ctrl+Z, which moves the camera back.

What the viewport does shows some frames later, so the methods wait for it, up to ``_FRAMES``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from importlib import import_module
from typing import Any, cast

import omni.kit.app
import omni.usd

from ..domain.app_functions import OMNIVERSE_CAMERAS, ViewState
from ..domain.errors import PrimNotFoundError, SceneUnavailableError, SceneUnsupportedError
from ..scene.view_checks import is_camera, require_prims
from ..tools.app_ports import SceneView

_FRAMES = 5
_NO_VIEW = "no 3D view is open in this app, so there is nothing to look through"


def _viewport_utility() -> Any:  # noqa: ANN401 - omni has no stubs
    try:
        return import_module("omni.kit.viewport.utility")
    except ImportError:
        return None


async def _frames(until: Callable[[], bool] = lambda: False) -> bool:
    """Wait for some frames of the app, or until ``until`` is true. Returns whether it is."""
    for _ in range(_FRAMES):
        await omni.kit.app.get_app().next_update_async()
        if until():
            return True
    return False


class KitSceneView(SceneView):
    """The selection and the active viewport of the ``UsdContext`` ``usd_context_name``."""

    def __init__(self, usd_context_name: str = "") -> None:
        self._context_name = usd_context_name
        self._context = omni.usd.get_context(usd_context_name)

    def state(self) -> ViewState:
        """See ``SceneView.state``."""
        viewport = self._viewport()
        camera = "" if viewport is None else str(viewport.camera_path or "")
        return ViewState(self._selected(), camera)

    def select(self, paths: Sequence[str]) -> None:
        """See ``SceneView.select``."""
        require_prims(self._stage(), paths)
        self._context.get_selection().set_selected_prim_paths(list(paths), True)

    async def use_camera(self, path: str) -> None:
        """See ``SceneView.use_camera``."""
        stage, viewport = self._stage(), self._viewport_or_raise()
        if not is_camera(stage, path):
            raise PrimNotFoundError(f"{path} (as a camera)")
        viewport.camera_path = path
        await _frames()  # all of them: how the camera stands can come after which one it is
        if str(viewport.camera_path) != path:
            raise SceneUnsupportedError(f"the 3D view did not take the camera {path}")

    async def frame(self, paths: Sequence[str]) -> bool:
        """See ``SceneView.frame``."""
        stage, viewport = self._stage(), self._viewport_or_raise()
        require_prims(stage, paths)
        if str(viewport.camera_path) not in OMNIVERSE_CAMERAS.values():
            raise SceneUnsupportedError("the view is a camera of the scene, and to frame prims would move it")
        before = cast("object", viewport.transform)
        utility = _viewport_utility()
        if paths:
            utility.frame_viewport_prims(viewport, list(paths))
        else:
            utility.frame_viewport_selection(viewport)
        return await _frames(lambda: bool(cast("object", viewport.transform) != before))

    def _selected(self) -> tuple[str, ...]:
        paths = cast("Sequence[object]", self._context.get_selection().get_selected_prim_paths())
        return tuple(map(str, paths))

    def _stage(self) -> object:
        stage = cast("object", self._context.get_stage())
        if stage is None:
            raise SceneUnavailableError("no stage is open")
        return stage

    def _viewport(self) -> Any:  # noqa: ANN401 - omni has no stubs
        utility = _viewport_utility()
        return None if utility is None else utility.get_active_viewport(self._context_name)

    def _viewport_or_raise(self) -> Any:  # noqa: ANN401 - omni has no stubs
        viewport = self._viewport()
        if viewport is None:
            raise SceneUnsupportedError(_NO_VIEW)
        return viewport
