# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""An Omniverse app in memory, for the tools about the app that is open.

The entries are real names of Kit 107 and 110, as NVIDIA documents them, plus some that must not be offered.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

from orlandodorival.lm_chat.domain.app_functions import AppFunction, FunctionDetails, FunctionKind, ViewState
from orlandodorival.lm_chat.domain.errors import (
    PrimNotFoundError,
    SceneUnsupportedError,
    ToolExecutionError,
)
from orlandodorival.lm_chat.domain.values import JsonObject, JsonValue
from orlandodorival.lm_chat.tools.app_ports import (
    FunctionCatalog,
    FunctionRunner,
    OpenFile,
    RunReport,
    SceneView,
    StageFiles,
)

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
        self.settings = dict(SETTINGS)
        self.enabled = {"omni.physx.bundle"}
        self.more: list[AppFunction] = []

    def functions(self, kind: FunctionKind) -> Iterable[AppFunction]:
        self.asked.append(kind)
        return [*self._listed(kind), *(entry for entry in self.more if entry.kind is kind)]

    def _listed(self, kind: FunctionKind) -> list[AppFunction]:
        match kind:
            case FunctionKind.ACTION:
                return [AppFunction(kind, *entry) for entry in ACTIONS]
            case FunctionKind.COMMAND:
                return [AppFunction(kind, name, description=text) for name, text in COMMANDS]
            case FunctionKind.SETTING:
                return [AppFunction(kind, name) for name in self.settings]
            case FunctionKind.EXTENSION:
                return [AppFunction(kind, *entry) for entry in EXTENSIONS]

    def details(self, function: AppFunction) -> FunctionDetails:
        self.detailed.append(function.name)
        match function.kind:
            case FunctionKind.ACTION:
                return FunctionDetails()
            case FunctionKind.COMMAND:
                return FunctionDetails(("path: str", "value: Any", "prev = None"), undoable=True)
            case FunctionKind.SETTING:
                return FunctionDetails.with_value(self.settings[function.name], undoable=True)
            case FunctionKind.EXTENSION:
                return FunctionDetails.with_value(function.name in self.enabled, undoable=False)

    def fault(self, function: AppFunction, parameters: JsonObject) -> str:
        unknown = sorted(set(parameters) - {"path", "value", "prev"})
        return f"got an unexpected keyword argument '{unknown[0]}'" if unknown else ""


class FakeRunner(FunctionRunner):
    """Does it to ``catalog``. ``ran`` has the actions and commands, and ``fails`` makes everything fail."""

    def __init__(self, catalog: FakeCatalog) -> None:
        self.catalog = catalog
        self.ran: list[tuple[str, JsonObject]] = []
        self.report = RunReport()
        self.fails = ""
        self.keeps_settings = True

    def _check(self) -> None:
        if self.fails:
            raise ToolExecutionError(self.fails)

    def run_action(self, name: str, parameters: JsonObject) -> RunReport:
        self._check()
        self.ran.append((name, parameters))
        return self.report

    def run_command(self, name: str, parameters: JsonObject) -> RunReport:
        return self.run_action(name, parameters)

    def change_setting(self, path: str, value: JsonValue) -> RunReport:
        self._check()
        if self.keeps_settings:
            self.catalog.settings[path] = value
        return RunReport(undo_step=True)

    def turn_extension(self, name: str, *, on: bool) -> None:
        self._check()
        (self.catalog.enabled.add if on else self.catalog.enabled.discard)(name)


class FakeFiles(StageFiles):
    """The menu File. ``done`` has what was done, and ``there`` the files of the disk."""

    def __init__(self, now: OpenFile | None, there: Iterable[str] = ()) -> None:
        self.now = now
        self.there = set(there)
        self.done: list[str] = []

    def open_file(self) -> OpenFile | None:
        return self.now

    def exists(self, path: str) -> bool:
        return path in self.there

    def new(self) -> None:
        self.done.append("new")
        self.now = OpenFile()

    def open(self, path: str) -> None:
        if path not in self.there:
            raise ToolExecutionError(f"Omniverse could not open {path}. Its log says why")
        self.done.append(f"open {path}")
        self.now = OpenFile(path)

    def save(self) -> None:
        self.done.append("save")

    def save_as(self, path: str) -> None:
        self.done.append(f"save as {path}")
        self.now = OpenFile(path)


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
