# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Kit tests of the extension without its window, as in an app without an interface (LMCHAT-104).

They run in a real Kit process (``scripts/run_kit_tests.ps1``), not in pytest. That process has
``omni.ui``, so each test turns the window off with ``WINDOW_SETTING`` and restarts the extension, and puts
both back at the end. What decides whether there is a window is covered by pytest
(``tests/v2/test_kit_window_setting.py``). The graph is the real one, with a scripted provider.
"""

from __future__ import annotations

import asyncio
import logging
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TypeVar, cast
from unittest import mock

import carb.settings
import omni.kit.test
import omni.kit.undo
import omni.usd
from omni import ui
from omni.kit import ui_test

from ...agent.approval import ApprovalRule
from ...agent.tool_executor import AUTO_DENIED_TEXT
from ...app import log_view
from ...app.activity import ACTIVITY_LOGGER
from ...app.settings import AppSettings, ProviderProfile
from ...app.status import ModelState
from ...domain.events import Done, FinishReason, StreamEvent, TextDelta, ToolCallDelta
from ...domain.messages import Message, ToolCall
from ...providers.base import ProviderConfig, ProviderKind
from .. import extension as extension_module
from ..extension import (
    WINDOW_SETTING,
    DefaultServiceFactory,
    LMChatExtension,
    get_extension,
    running_count,
)
from ..window import WINDOW_TITLE
from .test_smoke import ScriptedProvider

_T = TypeVar("_T")

_BOX = "/NoWindowBox"
_NEW_BOX = "/NoWindowNewBox"


def _require(value: _T | None, what: str) -> _T:
    if value is None:
        raise AssertionError(f"missing: {what}")
    return value


def _tool_round(call: ToolCall) -> tuple[StreamEvent, ...]:
    delta = ToolCallDelta(0, call.id, call.name, call.arguments_json)
    return (delta, Done(Message.assistant(tool_calls=(call,)), FinishReason.TOOL_CALLS))


def _text_round(text: str) -> tuple[StreamEvent, ...]:
    return (TextDelta(text), Done(Message.assistant(text), FinishReason.STOP))


def _window_open(title: str) -> bool:
    """True if a visible workspace window is called ``title``; a destroyed one can stay listed for a frame."""
    windows = [window for window in ui.Workspace.get_windows() if window.title == title]
    return any(cast("bool | None", window.visible) for window in windows)


def _prim_exists(path: str) -> bool:
    valid: object = omni.usd.get_context().get_stage().GetPrimAtPath(path).IsValid()
    return valid is True


def _read(path: str) -> bytes:
    return Path(path).read_bytes()


def _write_stage(folder: str) -> tuple[str, bytes]:
    """Write a stage file with a cube at ``_BOX``. Returns its path and what is in it."""
    path = Path(folder, "source.usda").as_posix()
    Path(path).write_text(f'#usda 1.0\ndef Cube "{_BOX[1:]}"\n{{\n}}\n', encoding="utf-8")
    return path, _read(path)


class TestWithoutTheWindow(omni.kit.test.AsyncTestCase):
    """The agent works with nobody in front of it."""

    async def setUp(self) -> None:
        """Open a new stage with a cube, and restart the extension with its window turned off."""
        await omni.usd.get_context().new_stage_async()
        omni.usd.get_context().get_stage().DefinePrim(_BOX, "Cube")
        omni.kit.undo.clear_stack()
        self._previous = str(cast(object, carb.settings.get_settings().get(WINDOW_SETTING)))
        self._extension: LMChatExtension = _require(get_extension(), "running extension")
        await self._restart("off")

    async def tearDown(self) -> None:
        """Put the setting and the window back."""
        await self._restart(self._previous)
        self.assertTrue(_window_open(WINDOW_TITLE))

    async def _stop(self) -> None:
        """Turn the extension off, unless it is off already, and wait until omni.ui has removed its window."""
        if running_count():
            self._extension.on_shutdown()
        await asyncio.wait_for(_require(self._extension.closing, "release task"), timeout=10)
        await ui_test.human_delay()

    async def _restart(self, window: str) -> None:
        await self._stop()
        carb.settings.get_settings().set_string(WINDOW_SETTING, window)
        self._extension.on_startup(self._extension.ext_id)
        await ui_test.human_delay()
        self.assertEqual(running_count(), 1)

    async def _connect(self, provider: ScriptedProvider, rule: ApprovalRule = ApprovalRule.DENY_ALL) -> None:
        # The URL is never contacted: the provider factory replaces the HTTP adapter.
        config = ProviderConfig(ProviderKind.OPENAI_COMPAT, "http://127.0.0.1:9/v1")
        settings = AppSettings(
            (ProviderProfile("Scripted", config, default_model="scripted-model"),),
            "Scripted",
            approval_without_window=rule,
        )
        factory = DefaultServiceFactory(settings=settings, provider_factory=lambda _config: provider)
        await self._extension.connect(factory)
        self.assertTrue(self._extension.controller.connected, self._extension.controller.status)

    def _results(self) -> Sequence[tuple[bool, str]]:
        """``(is_error, content)`` of every tool result of the chat."""
        results = (message.tool_result for message in self._extension.controller.history)
        return [(result.is_error, result.content) for result in results if result is not None]

    async def test_the_agent_reads_the_stage_and_an_edit_is_refused(self) -> None:
        """No window and no prompt: the read runs, nobody can approve the edit, and the turn ends."""
        read = ToolCall("call-read", "describe_prim", f'{{"path": "{_BOX}"}}')
        operation = f'{{"action": "create_prim", "path": "{_NEW_BOX}", "prim_type": "Cube"}}'
        edit = ToolCall("call-edit", "apply_scene_ops", f'{{"ops": [{operation}]}}')
        answer = "There is a cube. I could not add another."
        provider = ScriptedProvider([_tool_round(read), _tool_round(edit), _text_round(answer)])
        self.assertFalse(_window_open(WINDOW_TITLE))
        for name in ("window", "approval"):
            with self.assertRaisesRegex(RuntimeError, WINDOW_SETTING):
                getattr(self._extension, name)
        with self.assertLogs(log_view.__name__, logging.INFO) as status:  # in place of the window
            await self._connect(provider)
        self.assertIn("Ready. Scripted: scripted-model", status.output[-1])

        turn = _require(self._extension.controller.submit("Add another cube"), "turn task")
        await asyncio.wait_for(turn, timeout=30)  # it would time out if it waited for an approval

        offered = {spec.name for spec in provider.requests[0].tools}
        self.assertIn("apply_scene_ops", offered)
        self.assertNotIn("run_python", offered)  # it is on in the settings, and nobody could approve the code
        (read_failed, seen), (edit_failed, refusal) = self._results()
        self.assertFalse(read_failed, seen)
        self.assertIn("type: Cube", seen)
        self.assertEqual((edit_failed, refusal), (True, AUTO_DENIED_TEXT))
        self.assertFalse(_prim_exists(_NEW_BOX))
        self.assertFalse(cast("Sequence[object]", omni.kit.undo.get_undo_stack()))
        self.assertEqual(self._extension.controller.history[-1], Message.assistant(answer))
        self.assertFalse(_window_open(WINDOW_TITLE))

    async def test_an_edit_that_the_rule_allows_is_saved_in_a_new_file(self) -> None:
        """A job on a server: open a file, an edit that is refused and then allowed, and save elsewhere."""
        context = omni.usd.get_context()
        operation = f'{{"action": "create_prim", "path": "{_NEW_BOX}", "prim_type": "Cube"}}'
        edit = ToolCall("call-edit", "apply_scene_ops", f'{{"ops": [{operation}]}}')
        with tempfile.TemporaryDirectory(prefix="lm_chat_job_") as folder:
            source, before = _write_stage(folder)
            result = Path(folder, "result.usda").as_posix()
            opened, error = await context.open_stage_async(source)
            self.assertTrue(opened, error)

            for rule in ApprovalRule:
                await self._connect(ScriptedProvider([_tool_round(edit), _text_round("Done.")]), rule)
                self.assertTrue(self._extension.controller.new_chat())
                turn = _require(self._extension.controller.submit("Add another cube"), "turn task")
                await asyncio.wait_for(turn, timeout=30)
                ((failed, content),) = self._results()
                allowed = rule is ApprovalRule.APPROVE_WRITES
                self.assertEqual((failed, _prim_exists(_NEW_BOX)), (not allowed, allowed), content)

            saved, error = (await context.save_as_stage_async(result))[:2]
            self.assertTrue(saved, error)
            self.assertEqual(_read(source), before)
            await context.new_stage_async()
            opened, error = await context.open_stage_async(result)
            self.assertTrue(opened, error)
            self.assertTrue(_prim_exists(_BOX))
            self.assertTrue(_prim_exists(_NEW_BOX))
            await context.new_stage_async()  # lets go of the files, or Windows cannot delete the folder

    async def test_the_log_and_the_status_tell_what_happened(self) -> None:
        """One line for the edit that the rule refused and one for the turn, and the state of the stage."""
        operation = f'{{"action": "create_prim", "path": "{_NEW_BOX}", "prim_type": "Cube"}}'
        edit = ToolCall("call-edit", "apply_scene_ops", f'{{"ops": [{operation}]}}')
        rounds = [_tool_round(edit), _text_round("I could not add it.")]
        await self._connect(ScriptedProvider(rounds, model="scripted-model"))
        with self.assertLogs(ACTIVITY_LOGGER, "INFO") as log:
            turn = _require(self._extension.controller.submit("Add another cube"), "turn task")
            await asyncio.wait_for(turn, timeout=30)
        call_line, turn_line = (record.getMessage() for record in log.records)
        self.assertIn("tool=apply_scene_ops effect=write outcome=auto_denied ran=false", call_line)
        self.assertIn("decided_by=rule:deny-all", call_line)
        self.assertIn("outcome=completed", turn_line)

        for unsaved in (True, False):
            omni.usd.get_context().set_pending_edit(unsaved)
            status = await self._extension.status()
            self.assertIs(status.unsaved_changes, unsaved)
            self.assertIs(status.connection, ModelState.CONNECTED)
            self.assertEqual((status.model, status.turn_running), ("scripted-model", False))

    async def test_turning_the_extension_off_stops_the_turn_and_closes_the_services(self) -> None:
        """The shutdown is the one with a window, less the window."""
        provider = ScriptedProvider(hang=True)
        await self._connect(provider)
        turn = _require(self._extension.controller.submit("Wait for me"), "turn task")
        await asyncio.wait_for(provider.started.wait(), timeout=10)

        await self._stop()

        self.assertTrue(turn.cancelled())
        self.assertTrue(provider.closed)
        self.assertEqual(running_count(), 0)

    async def test_an_app_without_omni_ui_gets_no_window(self) -> None:
        """Neither with ``auto`` nor with ``on``, and the extension starts all the same."""
        for value in ("auto", "on"):
            with mock.patch.object(extension_module, "_enabled", return_value=False):
                await self._restart(value)
            self.assertFalse(_window_open(WINDOW_TITLE), value)
            await self._connect(ScriptedProvider([_text_round("Hello.")]))
            turn = _require(self._extension.controller.submit("Hi"), "turn task")
            await asyncio.wait_for(turn, timeout=10)
            self.assertEqual(self._extension.controller.history[-1], Message.assistant("Hello."))
