# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Kit tests of ``KitPythonExecutor``. They run in the Kit test harness, not in pytest.

The examples in the description of ``run_python`` run here too, as the model gets them.

Undo steps are counted as level-0 entries of ``omni.kit.undo.get_undo_stack()``. Kit
records the commands executed inside an undo group as level-1 entries after the
group's level-0 entry, and one ``undo()`` pops entries until it has undone a level-0
one (Kit SDK ``exts/omni.kit.commands/omni/kit/undo/undo.py``, ``Undo.do``). The raw
stack length therefore grows by 1 + the number of commands of a grouped run.
"""

from __future__ import annotations

import gc
import importlib
import sys
import time
from collections.abc import Callable, Sequence
from typing import Any, cast
from unittest import mock

import carb.eventdispatcher
import omni
import omni.kit.app
import omni.kit.commands
import omni.kit.test
import omni.kit.undo
import omni.usd

from orlandodorival.lm_chat.domain.errors import ToolExecutionError
from orlandodorival.lm_chat.domain.scene import CreatePrim, SceneOp, SetTransform
from orlandodorival.lm_chat.tools.run_python import ANIMATION_CODE, FRAME_CODE, PHYSICS_CODE, PHYSX_CODE

from .. import undo
from ..python_executor import KitPythonExecutor
from ..scene_gateway import KitSceneGateway

_CREATE_TWO = """
import omni.kit.commands
omni.kit.commands.execute("CreatePrim", prim_path="/RunPyA", prim_type="Xform", select_new_prim=False)
omni.kit.commands.execute("CreatePrim", prim_path="/RunPyB", prim_type="Xform", select_new_prim=False)
print("created")
"""

_CREATE_THEN_RAISE = """
import omni.kit.commands
omni.kit.commands.execute("CreatePrim", prim_path="/RunPyC", prim_type="Xform", select_new_prim=False)
print("before")
raise ValueError("boom")
"""


class TestKitPythonExecutor(omni.kit.test.AsyncTestCase):
    """stdout capture, one undo step per run, and error reporting."""

    async def setUp(self) -> None:
        """Open a new stage with an empty undo stack."""
        self._context = omni.usd.get_context()
        await self._context.new_stage_async()
        omni.kit.undo.clear_stack()
        self._executor = KitPythonExecutor()

    async def tearDown(self) -> None:
        """Leave no undo entries behind."""
        omni.kit.undo.clear_stack()

    @staticmethod
    def _undo_stack() -> Sequence[object]:
        return cast("Sequence[object]", omni.kit.undo.get_undo_stack())

    def _undo_steps(self) -> list[str]:
        """Names of the level-0 entries: what one ``undo()`` each reverts."""
        stack = self._undo_stack()
        return [str(getattr(entry, "name", "")) for entry in stack if getattr(entry, "level", None) == 0]

    def _commands_in_last_step(self) -> list[str]:
        """Names of the entries recorded after the last level-0 entry."""
        stack = list(self._undo_stack())
        last = max(index for index, entry in enumerate(stack) if getattr(entry, "level", None) == 0)
        return [str(getattr(entry, "name", "")) for entry in stack[last + 1 :]]

    def _has_prim(self, path: str) -> bool:
        stage = self._context.get_stage()
        return bool(stage.GetPrimAtPath(path).IsValid())  # pyright: ignore[reportUnknownArgumentType]

    async def test_stdout_is_captured(self) -> None:
        """``print`` output is returned and ``stage`` is the open stage."""
        outcome = self._executor.execute("print('hello')\nprint(stage is not None)")
        self.assertIsNone(outcome.error)
        self.assertEqual(outcome.stdout, "hello\nTrue\n")
        self.assertGreaterEqual(outcome.duration_s, 0.0)

    async def test_run_is_one_undo_step(self) -> None:
        """Two commands in one run form one undo step, and a single undo reverts both."""
        depth = len(self._undo_stack())
        outcome = self._executor.execute(_CREATE_TWO)
        self.assertIsNone(outcome.error)
        self.assertTrue(self._has_prim("/RunPyA"))
        self.assertTrue(self._has_prim("/RunPyB"))
        self.assertEqual(self._undo_steps(), ["Group"])
        self.assertEqual(self._commands_in_last_step(), ["CreatePrim", "CreatePrim"])
        self.assertTrue(omni.kit.undo.undo())
        self.assertFalse(self._has_prim("/RunPyA"))
        self.assertFalse(self._has_prim("/RunPyB"))
        self.assertEqual(len(self._undo_stack()), depth)

    async def test_exception_is_reported_and_rolled_back(self) -> None:
        """An exception is reported, stdout before it is kept, and its commands are undone."""
        depth = len(self._undo_stack())
        outcome = self._executor.execute(_CREATE_THEN_RAISE)
        error = outcome.error or ""
        self.assertIn("ValueError: boom", error)
        self.assertIn("<run_python>", error)
        self.assertEqual(outcome.stdout, "before\n")
        self.assertFalse(self._has_prim("/RunPyC"))
        self.assertEqual(len(self._undo_stack()), depth)

    async def test_a_failed_rollback_is_reported(self) -> None:
        """When the commands of a failed run could not be undone, the error says so."""
        with mock.patch.object(undo.AtomicUndoGroup, "_roll_back", return_value=False):
            outcome = self._executor.execute(_CREATE_THEN_RAISE)
        self.assertIn("ValueError: boom", outcome.error or "")
        self.assertIn("the rollback FAILED", outcome.error or "")
        self.assertNotIn("FAILED", self._executor.execute("raise ValueError('boom')").error or "")

    async def test_a_kit_without_undo_groups_runs_no_code(self) -> None:
        """Code whose edits could not be undone does not run, and the message names what is missing."""
        with mock.patch.object(undo, "kit_undo", None), self.assertRaises(ToolExecutionError) as raised:
            self._executor.execute(_CREATE_TWO)
        text = str(cast("object", raised.exception))
        self.assertIn("the code did not run", text)
        self.assertIn("omni.kit.undo", text)
        self.assertFalse(self._has_prim("/RunPyA"))

    async def test_syntax_error_is_reported_without_running(self) -> None:
        """A syntax error is reported before anything runs."""
        outcome = self._executor.execute("def broken(:\n    pass")
        self.assertIn("SyntaxError", outcome.error or "")
        self.assertEqual(outcome.stdout, "")

    async def test_sys_exit_does_not_close_kit(self) -> None:
        """``sys.exit``, ``exit`` and ``quit`` are reported as errors and post no quit.

        With ``/app/fastShutdown`` on, Kit replaces ``sys.exit`` with a function that
        calls ``post_quit`` before raising ``SystemExit`` (Kit SDK
        ``kernel/py/omni/kit/app/_impl/__init__.py``), so catching ``SystemExit`` alone
        still lets Kit quit a few frames later. A quit posted here would end the whole
        test run, so the observer cancels it and the test fails instead.
        """
        app = omni.kit.app.get_app()
        posted: list[str] = []

        def on_post_quit(_event: object) -> None:
            posted.append("post_quit")
            app.try_cancel_shutdown("LM-Chat test: run_python must not quit Kit")

        observer = carb.eventdispatcher.get_eventdispatcher().observe_event(
            event_name=omni.kit.app.GLOBAL_EVENT_POST_QUIT,
            on_event=on_post_quit,
            observer_name="orlandodorival.lm_chat.tests.sys_exit",
            order=-1000,
        )
        try:
            exit_before = sys.exit
            for code in ("import sys\nsys.exit(3)", "exit(4)", "quit(5)"):
                outcome = self._executor.execute(code)
                self.assertIn("SystemExit", outcome.error or "", msg=code)
            self.assertIs(sys.exit, exit_before)
            for _ in range(5):
                await app.next_update_async()
        finally:
            del observer
        self.assertEqual(posted, [])
        self.assertTrue(app.is_running())


_WORLD, _BALL, _DOOR = "/World", "/World/Ball", "/World/Door"
_HEIGHT = 500.0
# A model makes the scene with apply_scene_ops before it runs an example. The ball is as high along Y as along
# Z, because the stage says which one is up.
_SCENE: tuple[SceneOp, ...] = (
    CreatePrim("/World/Floor", "Cube"),
    CreatePrim(_BALL, "Sphere"),
    CreatePrim(_DOOR, "Cube"),
    SetTransform(_BALL, translate=(0.0, _HEIGHT, _HEIGHT)),
    SetTransform(_DOOR, translate=(300.0, 0.0, 0.0)),
)


class TestExamplesOfRunPython(omni.kit.test.AsyncTestCase):
    """The code that the description of ``run_python`` shows to the model (LMCHAT-138)."""

    async def setUp(self) -> None:
        """Open a new stage with the scene that the examples are about."""
        # Here, and not above: without this extension, only these tests fail, and they say why.
        self._timeline = cast("Any", importlib.import_module("omni.timeline")).get_timeline_interface()
        self._context = omni.usd.get_context()
        await self._context.new_stage_async()
        world = () if self._prim(_WORLD).IsValid() else (CreatePrim(_WORLD, "Xform"),)
        KitSceneGateway().apply((*world, *_SCENE))
        self._executor = KitPythonExecutor()

    async def tearDown(self) -> None:
        """Stop the timeline, end the code on each frame, and leave no undo entries behind."""
        omni.lm_chat_step = None
        self._timeline.stop()
        await self._frames()  # Kit stops it at the start of the next one
        omni.kit.undo.clear_stack()

    def _prim(self, path: str) -> Any:  # noqa: ANN401 - a pxr Usd.Prim
        return cast("Any", self._context.get_stage()).GetPrimAtPath(path)

    def _ball(self) -> tuple[float, float, float]:
        x, y, z = self._prim(_BALL).GetAttribute("xformOp:translate").Get()
        return float(x), float(y), float(z)

    def _run(self, code: str) -> str:
        """Run ``code``, which must not fail, and return what it prints."""
        outcome = self._executor.execute(code)
        self.assertIsNone(outcome.error, outcome.error)
        return outcome.stdout

    @staticmethod
    async def _frames(count: int = 10) -> None:
        for _ in range(count):
            await omni.kit.app.get_app().next_update_async()

    async def _until(self, condition: Callable[[], bool], seconds: float = 30.0) -> bool:
        """Draw frames until ``condition``. The limit is a time, because nobody knows how long a frame is."""
        end = time.monotonic() + seconds
        while not condition():
            if time.monotonic() > end:
                return False
            await self._frames(1)
        return True

    async def _play(self) -> None:
        self._timeline.play()
        self.assertTrue(await self._until(self._timeline.is_playing), "the timeline does not play")

    async def _stop(self) -> None:
        self._timeline.stop()
        self.assertTrue(await self._until(lambda: not self._timeline.is_playing()), "it does not stop")

    async def _assert_the_ball_moves(self, why: str) -> None:
        before = self._ball()[0]
        self.assertTrue(await self._until(lambda: self._ball()[0] > before), why)

    async def _assert_the_ball_rests(self, why: str) -> None:
        await self._frames(2)
        before = self._ball()
        await self._frames()
        self.assertEqual(self._ball(), before, why)

    async def test_the_examples_of_animation_and_physics_change_the_scene(self) -> None:
        """A prim that Kit made has all the transform attributes that the description names."""
        for path in (_BALL, _DOOR):
            for name in ("translate", "rotateXYZ", "scale"):
                self.assertTrue(self._prim(path).GetAttribute(f"xformOp:{name}").IsValid(), f"{path} {name}")
        self.assertEqual(self._run(ANIMATION_CODE), "")
        turn = self._prim(_DOOR).GetAttribute("xformOp:rotateXYZ")
        angles = [tuple(turn.Get(at)) for at in (0, 24, 48)]
        self.assertEqual(angles, [(0.0, 0.0, 0.0), (0.0, 45.0, 0.0), (0.0, 90.0, 0.0)])

        self.assertEqual(self._run(PHYSICS_CODE), "")
        self.assertEqual(self._prim("/World/PhysicsScene").GetTypeName(), "PhysicsScene")
        ball, floor = (set(self._prim(path).GetAppliedSchemas()) for path in (_BALL, "/World/Floor"))
        self.assertTrue({"PhysicsRigidBodyAPI", "PhysicsCollisionAPI"} <= ball, sorted(ball))
        self.assertIn("PhysicsCollisionAPI", floor)
        self.assertNotIn("PhysicsRigidBodyAPI", floor)

    async def test_the_ball_falls_on_play_if_the_example_says_that_physics_is_there(self) -> None:
        """An app without PhysX prints False, and then the model has to say that it is missing."""
        self._run(PHYSICS_CODE)
        printed = self._run(PHYSX_CODE)
        self.assertIn(printed, ("True\n", "False\n"))
        self.assertEqual(self._ball(), (0.0, _HEIGHT, _HEIGHT))
        if printed == "True\n":
            await self._play()
            fell = await self._until(lambda: min(self._ball()[1:]) < _HEIGHT - 1)
            self.assertTrue(fell, f"physics is on, and the ball is at {self._ball()}")

    async def test_the_example_for_each_frame_moves_the_ball_only_while_it_plays(self) -> None:
        """On Play, not before it, not after Stop, and again on the next Play."""
        self.assertEqual(self._run(FRAME_CODE), "")
        await self._assert_the_ball_rests("it moves before Play")
        self.assertEqual(self._ball(), (0.0, _HEIGHT, _HEIGHT))
        for _ in range(2):
            await self._play()
            await self._assert_the_ball_moves("it does not move on Play")
            await self._stop()
            await self._assert_the_ball_rests("it moves after Stop")

    async def test_the_example_for_each_frame_goes_on_until_the_code_ends_it(self) -> None:
        """Kit forgets an observer that nobody keeps. The example keeps it, and says how to let it go."""
        self._run(FRAME_CODE)
        await self._play()
        await self._assert_the_ball_moves("it does not move on Play")
        gc.collect()
        await self._assert_the_ball_moves("it ended when Python threw away what nobody uses")
        self._run("omni.lm_chat_step = None")
        self.assertTrue(self._timeline.is_playing())
        await self._assert_the_ball_rests("it goes on after the code ended it")
