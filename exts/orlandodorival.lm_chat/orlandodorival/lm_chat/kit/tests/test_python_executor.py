# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Kit tests of ``KitPythonExecutor``. They run in the Kit test harness, not in pytest."""

from __future__ import annotations

import omni.kit.commands
import omni.kit.test
import omni.kit.undo
import omni.usd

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

    # omni and pxr ship no type stubs, so their return values are unknown to pyright.
    @staticmethod
    def _undo_depth() -> int:
        return len(omni.kit.undo.get_undo_stack())  # pyright: ignore[reportUnknownArgumentType]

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
        """Two commands in one run are undone by a single undo."""
        depth = self._undo_depth()
        outcome = self._executor.execute(_CREATE_TWO)
        self.assertIsNone(outcome.error)
        self.assertTrue(self._has_prim("/RunPyA"))
        self.assertTrue(self._has_prim("/RunPyB"))
        self.assertEqual(self._undo_depth(), depth + 1)
        omni.kit.undo.undo()
        self.assertFalse(self._has_prim("/RunPyA"))
        self.assertFalse(self._has_prim("/RunPyB"))

    async def test_exception_is_reported_and_rolled_back(self) -> None:
        """An exception is reported, stdout before it is kept, and its commands are undone."""
        depth = self._undo_depth()
        outcome = self._executor.execute(_CREATE_THEN_RAISE)
        error = outcome.error or ""
        self.assertIn("ValueError: boom", error)
        self.assertIn("<run_python>", error)
        self.assertEqual(outcome.stdout, "before\n")
        self.assertFalse(self._has_prim("/RunPyC"))
        self.assertEqual(self._undo_depth(), depth)

    async def test_syntax_error_is_reported_without_running(self) -> None:
        """A syntax error is reported before anything runs."""
        outcome = self._executor.execute("def broken(:\n    pass")
        self.assertIn("SyntaxError", outcome.error or "")
        self.assertEqual(outcome.stdout, "")

    async def test_sys_exit_does_not_close_kit(self) -> None:
        """``sys.exit`` is reported as an error instead of ending the process."""
        outcome = self._executor.execute("import sys\nsys.exit(3)")
        self.assertIn("SystemExit", outcome.error or "")
