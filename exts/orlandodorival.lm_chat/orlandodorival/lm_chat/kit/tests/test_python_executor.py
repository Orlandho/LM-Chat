# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Kit tests of ``KitPythonExecutor``. They run in the Kit test harness, not in pytest.

Undo steps are counted as level-0 entries of ``omni.kit.undo.get_undo_stack()``. Kit
records the commands executed inside an undo group as level-1 entries after the
group's level-0 entry, and one ``undo()`` pops entries until it has undone a level-0
one (Kit SDK ``exts/omni.kit.commands/omni/kit/undo/undo.py``, ``Undo.do``). The raw
stack length therefore grows by 1 + the number of commands of a grouped run.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import cast
from unittest import mock

import carb.eventdispatcher
import omni.kit.app
import omni.kit.commands
import omni.kit.test
import omni.kit.undo
import omni.usd

from orlandodorival.lm_chat.domain.errors import ToolExecutionError

from .. import undo
from ..python_executor import KitPythonExecutor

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
