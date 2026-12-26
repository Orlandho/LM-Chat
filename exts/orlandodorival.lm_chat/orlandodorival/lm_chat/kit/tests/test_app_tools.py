# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Kit tests of the tools about Omniverse itself, over the real lists, stage and undo stack of the app.

They run without a viewport, so what the user sees there is in the acceptance on a PC. They turn no extension
on or off, because that can download one.
"""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from importlib import import_module
from pathlib import Path
from typing import Any, cast

import carb.settings
import omni.kit.app
import omni.kit.commands
import omni.kit.test
import omni.kit.undo
import omni.usd

from ...domain.app_functions import FunctionKind
from ...domain.errors import ToolArgumentError, ToolExecutionError
from ...domain.values import JsonObject
from ...tools.app_tools import make_app_tools
from ...tools.base import Tool
from ..function_catalog import KitFunctionCatalog, action_registry
from ..function_runner import KitFunctionRunner
from ..scene_view import KitSceneView
from ..stage_files import KitStageFiles

_SETTING = "/exts/lmchat_test/value"
_EXTENSION = "lmchat_test"


class LMTestCannotCommand(omni.kit.commands.Command):
    """A command that needs a parameter."""

    def __init__(self, why: str) -> None:
        self._why = why

    def do(self) -> None:
        """Fail."""
        raise ValueError(self._why)


class LMTestForeverCommand(omni.kit.commands.Command):
    """A command that cannot be undone."""

    def do(self) -> str:
        """Do nothing."""
        return "done"


class TestAppTools(omni.kit.test.AsyncTestCase):
    """The four tools over the adapters of Kit."""

    async def setUp(self) -> None:
        """Open a new stage with two prims, and an empty undo stack."""
        self._context: Any = omni.usd.get_context()
        await self._context.new_stage_async()
        for name in ("A", "B"):
            omni.kit.commands.execute(
                "CreatePrim", prim_path=f"/{name}", prim_type="Xform", select_new_prim=False
            )
        omni.kit.undo.clear_stack()
        tools = make_app_tools(KitFunctionCatalog(), KitFunctionRunner(), KitSceneView(), KitStageFiles())
        self._tools: dict[str, Tool] = {tool.spec.name: tool for tool in tools}
        carb.settings.get_settings().set(_SETTING, 1.5)

    async def tearDown(self) -> None:
        """Leave neither undo entries nor the setting behind."""
        omni.kit.undo.clear_stack()
        carb.settings.get_settings().destroy_item(_SETTING)
        await self._context.new_stage_async()

    async def _run(self, tool: str, **arguments: object) -> str:
        """Ask, as the executor does, and run."""
        given = cast("JsonObject", arguments)
        self._tools[tool].preview(given)
        return await self._tools[tool].run(given)

    def _prims(self) -> list[str]:
        root = self._context.get_stage().GetPseudoRoot()
        return [
            str(prim.GetPath()) for prim in root.GetChildren() if str(prim.GetPath()) in ("/A", "/B", "/C")
        ]

    # What Omniverse can do

    async def test_every_list_can_be_read_and_every_entry_described(self) -> None:
        """No extension of this app breaks the search, whatever it says about itself."""
        catalog = KitFunctionCatalog()
        for kind in FunctionKind:
            functions = list(catalog.functions(kind))
            if kind is not FunctionKind.ACTION:  # an app without menus can have none
                self.assertGreater(len(functions), 0, kind)
            names = [function.name for function in functions]
            self.assertEqual(len(names), len(set(names)), f"{kind}: a name is there twice")
            for function in functions[:200]:
                catalog.details(function)

    async def test_the_search_finds_a_command_with_its_parameters(self) -> None:
        """The model gets what it needs to run it, and not a name from memory."""
        text = await self._run(
            "find_omniverse_functions", query="create prim with default xform", kind="command"
        )
        self.assertIn("command CreatePrimWithDefaultXform(prim_type", text)
        self.assertIn("Ctrl+Z undoes it", text)

    async def test_the_search_finds_a_setting_with_its_value_and_hides_lm_chat(self) -> None:
        """The settings of LM Chat are there, but not for the model."""
        self.assertIn(
            f"setting {_SETTING} = 1.5", await self._run("find_omniverse_functions", query="lmchat test")
        )
        text = await self._run("find_omniverse_functions", query="save history", limit=20)
        self.assertNotIn("orlandodorival", text)

    # Using it

    async def test_a_setting_changes_and_ctrl_z_puts_it_back(self) -> None:
        """With ChangeSetting, the command of Omniverse."""
        settings = carb.settings.get_settings()
        text = await self._run("run_omniverse_function", kind="setting", name=_SETTING, value=3)
        self.assertEqual(settings.get(_SETTING), 3.0)
        self.assertEqual(text, f"{_SETTING} was 1.5, now 3.0. It left a step for Ctrl+Z.")
        omni.kit.undo.undo()
        self.assertEqual(settings.get(_SETTING), 1.5)

    async def test_a_command_runs_and_ctrl_z_undoes_it(self) -> None:
        """One step, with all that it did."""
        parameters = {"prim_type": "Xform", "prim_path": "/C", "select_new_prim": False}
        text = await self._run(
            "run_omniverse_function", kind="command", name="CreatePrimCommand", parameters=parameters
        )
        self.assertIn("It left a step for Ctrl+Z", text)
        self.assertEqual(self._prims(), ["/A", "/B", "/C"])
        omni.kit.undo.undo()
        self.assertEqual(self._prims(), ["/A", "/B"])

    async def test_undo_run_as_an_action_does_not_promise_another_undo(self) -> None:
        """What is on top of the stack after it was there before."""
        registry: Any = action_registry()
        if registry is None:
            self.skipTest("this app has no actions")
            return
        for name in ("C", "D"):
            omni.kit.commands.execute(
                "CreatePrim", prim_path=f"/{name}", prim_type="Xform", select_new_prim=False
            )
        registry.register_action(_EXTENSION, "undo", omni.kit.undo.undo)
        try:
            text = await self._run("run_omniverse_function", kind="action", name=f"{_EXTENSION}/undo")
        finally:
            registry.deregister_all_actions_for_extension(_EXTENSION)
        self.assertIn("It left nothing for Ctrl+Z", text)
        self.assertEqual(self._prims(), ["/A", "/B", "/C"])

    async def test_a_command_says_when_it_cannot_be_undone_and_what_it_takes(self) -> None:
        """Before the user is asked, in the second case."""
        omni.kit.commands.register(LMTestForeverCommand)
        omni.kit.commands.register(LMTestCannotCommand)
        try:
            text = await self._run("run_omniverse_function", kind="command", name="LMTestForever")
            self.assertIn("It left nothing for Ctrl+Z so far. It returned: done", text)
            tool = self._tools["run_omniverse_function"]
            with self.assertRaises(ToolArgumentError) as wrong:
                tool.preview({"kind": "command", "name": "LMTestCannot", "parameters": {"because": "no"}})
            self.assertIn("It takes why: str", str(cast(object, wrong.exception)))
        finally:
            omni.kit.commands.unregister(LMTestForeverCommand)
            omni.kit.commands.unregister(LMTestCannotCommand)

    async def test_an_action_runs_with_its_parameters(self) -> None:
        """As a menu entry does. One that waits goes on by itself."""
        registry: Any = action_registry()
        if registry is None:
            self.skipTest("this app has no actions")
            return
        ran: list[object] = []

        def paint(color: str, times: int = 1) -> str:
            ran.append((color, times))
            return "painted"

        async def later() -> None:
            await omni.kit.app.get_app().next_update_async()
            ran.append("later")

        def fail() -> None:
            raise ValueError("no paint")

        for name, function in (("paint", paint), ("later", later), ("fail", fail)):
            registry.register_action(_EXTENSION, name, function, display_name=name, description="A test")
        try:
            text = await self._run(
                "run_omniverse_function",
                kind="action",
                name=f"{_EXTENSION}/paint",
                parameters={"color": "red"},
            )
            self.assertEqual(ran, [("red", 1)])
            self.assertIn("It left nothing for Ctrl+Z so far. It returned: painted", text)
            with self.assertRaises(ToolArgumentError):
                await self._run(
                    "run_omniverse_function",
                    kind="action",
                    name=f"{_EXTENSION}/paint",
                    parameters={"colour": 1},
                )
            text = await self._run("run_omniverse_function", kind="action", name=f"{_EXTENSION}/later")
            self.assertIn("It is still at work", text)
            for _ in range(3):
                await omni.kit.app.get_app().next_update_async()
            self.assertEqual(ran[-1], "later")
            with self.assertRaises(ToolExecutionError) as error:
                await self._run("run_omniverse_function", kind="action", name=f"{_EXTENSION}/fail")
            self.assertIn("It may have done a part of its work", str(cast(object, error.exception)))
        finally:
            registry.deregister_all_actions_for_extension(_EXTENSION)

    async def test_lm_chat_cannot_turn_itself_off(self) -> None:
        """Nor is the user asked about it."""
        for arguments in (
            {"kind": "extension", "name": "orlandodorival.lm_chat", "value": False},
            {"kind": "setting", "name": "/exts/orlandodorival.lm_chat/window", "value": "off"},
        ):
            with self.assertRaises(ToolExecutionError):
                self._tools["run_omniverse_function"].preview(cast("JsonObject", arguments))

    # The view

    async def test_a_selection_is_the_one_of_the_user_and_no_step_for_ctrl_z(self) -> None:
        """Else Ctrl+Z would bring back a selection, and not the scene."""
        self.assertIn("Before: nothing", await self._run("set_view", action="select", paths=["/A", "/B"]))
        selected = cast("Sequence[object]", self._context.get_selection().get_selected_prim_paths())
        self.assertEqual(sorted(map(str, selected)), ["/A", "/B"])
        with self.assertRaises(ToolExecutionError):
            await self._run("set_view", action="select", paths=["/A", "/Nope"])
        self.assertIn("Selected now: nothing", await self._run("set_view", action="select", paths=[]))
        self.assertEqual(len(cast("Sequence[object]", omni.kit.undo.get_undo_stack())), 0)

    async def test_without_a_viewport_the_view_says_so(self) -> None:
        """An app can have none, as this one."""
        try:
            viewport = import_module("omni.kit.viewport.utility").get_active_viewport()
        except ImportError:
            viewport = None
        if viewport is not None:
            self.skipTest("this app has a viewport")
        with self.assertRaises(ToolExecutionError) as error:
            await self._run("set_view", action="frame", paths=["/A"])
        self.assertIn("no 3D view is open", str(cast(object, error.exception)))

    # The files

    async def test_save_open_and_new(self) -> None:
        """The scene of the user is never lost without a word."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            path = (Path(folder) / "scene.usda").as_posix()
            with self.assertRaises(ToolExecutionError) as error:
                self._tools["scene_file"].preview({"action": "new"})
            self.assertIn("changes that are not saved", str(cast(object, error.exception)))
            await self._run("scene_file", action="save_as", path=path)
            self.assertTrue(_text_of(path))
            self.assertIn(
                "WRITTEN OVER", self._tools["scene_file"].preview({"action": "save_as", "path": path})
            )
            await self._run("scene_file", action="new")
            self.assertEqual(self._prims(), [])
            await self._run("scene_file", action="open", path=path)
            self.assertEqual(self._prims(), ["/A", "/B"])
            omni.kit.commands.execute("CreatePrim", prim_path="/C", prim_type="Xform", select_new_prim=False)
            await self._run("scene_file", action="save")
            self.assertIn('"C"', _text_of(path))
            await self._run("scene_file", action="new")
            self.assertEqual(self._prims(), [])


def _text_of(path: str) -> str:
    return Path(path).read_text("utf-8")
