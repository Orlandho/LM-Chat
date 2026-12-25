# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""An Omniverse app in memory, for the tools about the app that is open.

The entries are real names of Kit 107 and 110, as NVIDIA documents them, plus some that must not be offered.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

from orlandodorival.lm_chat.domain.app_functions import AppFunction, FunctionDetails, FunctionKind, ViewState
from orlandodorival.lm_chat.domain.errors import PrimNotFoundError, SceneUnsupportedError
from orlandodorival.lm_chat.domain.values import JsonValue
from orlandodorival.lm_chat.tools.app_ports import FunctionCatalog, SceneView

ACTIONS = (
    ("omni.kit.selection/all", "Select All", "Select all prims"),
    ("omni.kit.selection/none", "Select None", "Deselect all prims"),
    ("omni.kit.viewport.actions/toggle_grid_visibility", "Toggle Grid", "Toggle drawing of the grid"),
    ("omni.kit.viewport.actions/frame_viewport_selection", "Frame Selection", "Frame the selected prims"),
    ("omni.kit.window.file/save", "File->Save", "Save the current stage"),
    ("omni.kit.window.file/save_as", "File->Save As", "Save the current stage under a new name"),
    ("omni.rtx.window.settings/show_render_settings", "Render Settings", ""),
    ("orlandodorival.lm_chat/toggle_window", "LM Chat", "Show the window of LM Chat"),
)
COMMANDS = (
    ("SelectAll", "Select all prims."),
    ("ChangeSetting", "Change setting **Command**."),
    ("CreateMeshPrimWithDefaultXform", "Create a mesh primitive, such as a Cube or a Torus."),
    ("HideUnselected", "Hide the prims that are not selected."),
    ("LMChatReserveTransformSpecs", "Of LM Chat."),
)
SETTINGS: Mapping[str, JsonValue] = {
    "/rtx/rendermode": "RaytracedLighting",
    "/rtx/post/tonemap/op": 6,
    "/rtx/post/tonemap/filmIso": 100.0,
    "/rtx/post/aa/op": 3,
    "/app/viewport/grid/enabled": True,
    "/app/viewport/grid/scale": 1.0,
    "/persistent/app/stage/upAxis": "Z",
    "/exts/some.cloud/apiKey": "abcdef",
    "/exts/some.cloud/address": "https://example.com/v1?token=abcdefgh12345678",
    "/exts/orlandodorival.lm_chat/window": "auto",
    "/persistent/app/file/recentFiles/0": "C:/Users/someone/secret plans.usd",
    "/persistent/app/places/C:\\Users\\someone": True,
}
EXTENSIONS = (
    ("omni.physx.bundle", "Physics", "Everything for simulating physics"),
    ("omni.kit.window.script_editor", "Script Editor", "Python script editor"),
    ("orlandodorival.lm_chat", "LM Chat", "Edit your USD scene by chatting with AI"),
)


class FakeCatalog(FunctionCatalog):
    """The lists above. ``asked`` has the kinds that were read, ``detailed`` what was looked at closely."""

    def __init__(self) -> None:
        self.asked: list[FunctionKind] = []
        self.detailed: list[str] = []

    def functions(self, kind: FunctionKind) -> Iterable[AppFunction]:
        self.asked.append(kind)
        match kind:
            case FunctionKind.ACTION:
                return [AppFunction(kind, *entry) for entry in ACTIONS]
            case FunctionKind.COMMAND:
                return [AppFunction(kind, name, description=text) for name, text in COMMANDS]
            case FunctionKind.SETTING:
                return [AppFunction(kind, name) for name in SETTINGS]
            case FunctionKind.EXTENSION:
                return [AppFunction(kind, *entry) for entry in EXTENSIONS]

    def details(self, function: AppFunction) -> FunctionDetails:
        self.detailed.append(function.name)
        match function.kind:
            case FunctionKind.ACTION:
                return FunctionDetails(undoable=False)
            case FunctionKind.COMMAND:
                return FunctionDetails(("path: str", "value: Any", "prev = None"), undoable=True)
            case FunctionKind.SETTING:
                return FunctionDetails.with_value(SETTINGS[function.name], undoable=True)
            case FunctionKind.EXTENSION:
                return FunctionDetails.with_value(function.name == "omni.physx.bundle", undoable=False)


class FakeView(SceneView):
    """A viewport over the prims ``paths``. ``camera`` empty: there is none."""

    def __init__(self, paths: Iterable[str], camera: str = "/OmniverseKit_Persp") -> None:
        self.paths = {*paths, "/OmniverseKit_Persp", "/OmniverseKit_Top"}
        self.selection: tuple[str, ...] = ()
        self.camera = camera
        self.framed: list[tuple[str, tuple[str, ...]]] = []
        self.moves = True

    def state(self) -> ViewState:
        return ViewState(self.selection, self.camera)

    def _check(self, paths: Iterable[str]) -> None:
        for path in paths:
            if path not in self.paths:
                raise PrimNotFoundError(path)

    def select(self, paths: Sequence[str]) -> None:
        self._check(paths)
        self.selection = tuple(paths)

    async def use_camera(self, path: str) -> None:
        if not self.camera:
            raise SceneUnsupportedError("no 3D view is open")
        self._check([path])
        self.camera = path

    async def frame(self, paths: Sequence[str]) -> bool:
        if not self.camera:
            raise SceneUnsupportedError("no 3D view is open")
        self._check(paths)
        self.framed.append((self.camera, tuple(paths)))
        return self.moves
