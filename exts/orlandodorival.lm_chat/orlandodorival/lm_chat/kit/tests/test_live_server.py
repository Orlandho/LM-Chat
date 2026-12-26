# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Kit tests of the MCP server for the open stage: another AI reads it, and the user approves each change.

They run in a real Kit process (``scripts/run_kit_tests.ps1``), not in pytest. The server is the one of the
running extension, on a port that the system gives. The other AI is an HTTP client on Kit's own loop. The
settings file and the token are in a temporary folder, so the user's are never read or written.

The rules (the line, the times, the limits, who may connect) are covered by pytest, in
``tests/v2/live_server``. Here is what only Kit can show: the window, the undo steps and the open stage.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypeVar, cast
from unittest import mock

import aiohttp
import omni.kit.test
import omni.kit.undo
import omni.usd
from omni import ui
from omni.kit import ui_test

from ...app.live import LiveController
from ...app.live_setup import HIDDEN_TOKEN
from ...app.live_token import TOKEN_FILE, TokenStore
from ...app.panel_state import Tab
from ...app.settings import SETTINGS_PATH_VARIABLE
from ...domain.scene import CreatePrim
from ...live_server.host import DENIED_TEXT, NOT_ASKED_TEXTS, REPEATED_TEXT, STAGE_CHANGED_TEXT
from ...live_server.limits import Limits
from ...live_server.questions import NotAsked
from ..extension import EXIT_CLOSE_TIMEOUT_S, LMChatExtension, get_extension
from ..live import NOTICE_TITLE, QUESTION_TITLE
from ..scene_gateway import KitSceneGateway
from ..window import OTHER_AIS_ON, WINDOW_TITLE
from .test_acceptance import (
    _prim_exists,  # pyright: ignore[reportPrivateUsage]
    _undo_steps,  # pyright: ignore[reportPrivateUsage]
)
from .test_settings import click_in_settings, confirm, field_text, is_ticked, press, text_in_settings
from .test_smoke import (
    FakeServiceFactory,
    ScriptedProvider,
    _pending_extension_tasks,  # pyright: ignore[reportPrivateUsage]
    _wait_until,  # pyright: ignore[reportPrivateUsage]
    _window_visibility,  # pyright: ignore[reportPrivateUsage]
)

_T = TypeVar("_T")

_VERSION = "2026-07-28"
_META = "io.modelcontextprotocol/"
_BOX = "/LiveBox"
_MAKE_BOX: dict[str, list[dict[str, object]]] = {
    "ops": [
        {"action": "create_prim", "path": _BOX, "prim_type": "Cube"},
        {"action": "set_transform", "path": _BOX, "translate": [1, 2, 3]},
    ]
}
_TOOLS = {
    "scene_snapshot",
    "describe_prim",
    "find_prims",
    "audit_missing_assets",
    "get_layer_stack",
    "apply_scene_ops",
}


_OTHER_AIS = f"{WINDOW_TITLE}//Frame/**/Button[*].identifier=='lm_chat_other_ais'"
_LINES = ("live.claude_code", "live.codex", "live.codex_token")


def _in_question(kind: str, name: str) -> str:
    return f"{QUESTION_TITLE}//Frame/**/{kind}[*].identifier=='lm_chat_live_question_{name}'"


_NOTICE = f"{NOTICE_TITLE}//Frame/**/Label[*].identifier=='lm_chat_live_notice'"
_NOTICE_CLOSE = f"{NOTICE_TITLE}//Frame/**/Button[*].identifier=='lm_chat_live_notice_close'"


def _require(value: _T | None, what: str) -> _T:
    if value is None:
        raise AssertionError(f"missing: {what}")
    return value


def _token_in(folder: Path) -> str:
    return _require(TokenStore(folder / TOKEN_FILE).read(), "token")


def _lines() -> tuple[str, ...]:
    """The lines to paste, as the settings show them: for Claude Code, for Codex, and for its token."""
    return tuple(field_text(name) for name in _LINES)


async def _follow(live: LiveController) -> None:
    """Wait until the server of ``live`` is as the switch says."""
    await asyncio.wait_for(_require(live.task, "task of the server"), timeout=10)


class _OtherAI:
    """A client of the server of ``live``, with the token in ``folder``. Each request has its connection."""

    def __init__(self, live: LiveController, folder: Path) -> None:
        self._url = _require(live.url, f"address of the server ({live.state.status})")
        self._token = _token_in(folder)

    async def request(self, method: str, params: Mapping[str, object]) -> Any:  # noqa: ANN401 - JSON
        """Send a request of the protocol 2026-07-28, and give its ``result``."""
        meta = {
            f"{_META}protocolVersion": _VERSION,
            f"{_META}clientCapabilities": {},
            f"{_META}clientInfo": {"name": "kit test", "version": "1"},
        }
        message = {"jsonrpc": "2.0", "id": 1, "method": method, "params": {**params, "_meta": meta}}
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
            "MCP-Protocol-Version": _VERSION,
            "Mcp-Method": method,
        }
        if "name" in params:
            headers["Mcp-Name"] = str(params["name"])
        async with (
            aiohttp.ClientSession() as session,
            session.post(self._url, data=json.dumps(message), headers=headers) as reply,
        ):
            body = cast("dict[str, Any]", await reply.json())
        return body["result"]

    async def call(self, tool: str, arguments: Mapping[str, object]) -> tuple[bool, str]:
        """Call ``tool``: whether it did what was asked, and its text."""
        result = await self.request("tools/call", {"name": tool, "arguments": arguments})
        [block] = result["content"]
        return not result.get("isError", False), str(block["text"])

    def make_box(self) -> asyncio.Future[tuple[bool, str]]:
        """Send the change of these tests, and do not wait for its answer."""
        return asyncio.ensure_future(self.call("apply_scene_ops", _MAKE_BOX))


class TestLiveServer(omni.kit.test.AsyncTestCase):
    """The extension's own server and panel, on a new stage."""

    async def setUp(self) -> None:
        """Open a new stage, and turn the server on with settings in a new temporary folder."""
        self._folder = Path(tempfile.mkdtemp(prefix="lm_chat_live_"))
        settings = self._folder / "settings.json"
        settings.write_text('{"live_server": {"enabled": false, "port": 0}}', encoding="utf-8")
        self._previous = os.environ.get(SETTINGS_PATH_VARIABLE)
        os.environ[SETTINGS_PATH_VARIABLE] = str(settings)
        await omni.usd.get_context().new_stage_async()
        omni.kit.undo.clear_stack()
        extension: LMChatExtension = _require(get_extension(), "running extension")
        self._extension = extension
        extension.window.show()
        extension.live.switch(on=True)
        await _follow(extension.live)
        self._ai = _OtherAI(extension.live, self._folder)

    async def tearDown(self) -> None:
        """Turn the server off, which puts away an open question, and delete the folder."""
        self._extension.window.close_settings()
        live = self._extension.live
        live.switch(on=False)
        if live.task is not None:  # None after the extension was started again
            await _follow(live)
        self._extension.controller.stop()
        turn = self._extension.controller.task
        if turn is not None:
            await asyncio.gather(turn, return_exceptions=True)
        if self._previous is None:
            os.environ.pop(SETTINGS_PATH_VARIABLE, None)
        else:
            os.environ[SETTINGS_PATH_VARIABLE] = self._previous
        shutil.rmtree(self._folder, ignore_errors=True)

    async def _question(self) -> None:
        """Wait until a question is on the screen."""
        panel = self._extension.live_panel
        self.assertTrue(await _wait_until(lambda: panel.question is not None), "no question")
        await ui_test.human_delay()
        self.assertIn(True, _window_visibility(QUESTION_TITLE))

    async def _click(self, name: str) -> None:
        """Click a button of the question until it counts: it does not in the first half second."""

        async def click() -> None:
            while self._extension.live_panel.question is not None:
                await ui_test.find(_in_question("Button", name)).click()

        await asyncio.wait_for(click(), timeout=20)

    async def _open_settings(self) -> None:
        """Press what the header of the chat says, which leads to the tab MCP."""
        await ui_test.find(_OTHER_AIS).click()
        await ui_test.human_delay(10)
        self.assertTrue(self._extension.window.settings_shown())
        self.assertIs(self._extension.settings.state.tab, Tab.MCP)

    def _assert_nothing_changed(self) -> None:
        self.assertFalse(_prim_exists(_BOX))
        self.assertEqual(_undo_steps(), 0)
        self.assertNotIn(True, _window_visibility(QUESTION_TITLE))

    async def test_another_ai_lists_the_tools_and_reads_the_open_stage(self) -> None:
        """Reads bring no question. The settings show who was there."""
        KitSceneGateway().apply((CreatePrim("/OnTheStage", "Xform"),))
        tools = (await self._ai.request("tools/list", {}))["tools"]
        self.assertEqual({tool["name"] for tool in tools}, _TOOLS)
        done, text = await self._ai.call("scene_snapshot", {})
        self.assertTrue(done, text)
        self.assertIn("/OnTheStage", text)

        self.assertIsNone(self._extension.live_panel.question)
        await self._open_settings()
        activity = text_in_settings("live.activity", "help")
        self.assertIn("kit test 1", activity)
        self.assertIn("scene_snapshot", activity)

    async def test_an_approved_change_is_one_undo_step(self) -> None:
        """Nothing happens until the user clicks Approve. One undo takes the whole change back."""
        answer = self._ai.make_box()
        await self._question()
        self.assertFalse(_prim_exists(_BOX))
        who: str = ui_test.find(_in_question("Label", "who")).widget.text
        self.assertIn("kit test 1", who)
        summary = _in_question("Label", "summary")
        changes: list[Any] = [found.widget for found in ui_test.find_all(summary)]
        self.assertEqual(len(changes), len(_MAKE_BOX["ops"]))
        for change in changes:
            self.assertIn(_BOX, change.text)
            self.assertFalse(change.hide_text_after_hash)
            # Next to its number, and as wide as the window lets it, also in the first question.
            self.assertGreater(change.computed_width, 450)
        self.assertGreater(ui.Workspace.get_window(QUESTION_TITLE).width, 540)

        await self._click("approve")
        done, text = await asyncio.wait_for(answer, timeout=10)
        self.assertTrue(done, text)
        self.assertTrue(_prim_exists(_BOX))
        self.assertEqual(_undo_steps(), 1)
        omni.kit.undo.undo()
        self.assertFalse(_prim_exists(_BOX))

    async def test_a_denied_change_does_nothing_and_is_not_asked_twice(self) -> None:
        """The second time the user is not asked, until they press the button in the settings.

        The last question is answered with the button that turns the server off.
        """
        answer = self._ai.make_box()
        await self._question()
        await self._click("deny")
        self.assertEqual(await asyncio.wait_for(answer, timeout=10), (False, DENIED_TEXT))
        self._assert_nothing_changed()

        again = await asyncio.wait_for(self._ai.make_box(), timeout=10)  # it would time out if asked
        self.assertEqual(again, (False, REPEATED_TEXT))
        await self._open_settings()
        await click_in_settings("Button", "live.ask_again")
        answer = self._ai.make_box()
        await self._question()
        await self._click("stop")
        done, _ = await asyncio.wait_for(answer, timeout=10)
        self.assertFalse(done)
        await _follow(self._extension.live)
        self.assertIsNone(self._extension.live.url)
        self._assert_nothing_changed()

    async def test_closing_the_question_says_no(self) -> None:
        """As closing the chat while it asks does. This change names another machine, and it warns of that."""
        texture = {"path": _BOX, "name": "inputs:file", "value": "https://host.invalid/a.png"}
        ops = [*_MAKE_BOX["ops"], {"action": "set_attribute", **texture}]
        answer = asyncio.ensure_future(self._ai.call("apply_scene_ops", {"ops": ops}))
        await self._question()
        warning: str = ui_test.find(_in_question("Label", "warning")).widget.text
        self.assertIn("another machine", warning)
        window = ui.Workspace.get_window(QUESTION_TITLE)
        self.assertIsNotNone(window)
        window.visible = False
        self.assertEqual(await asyncio.wait_for(answer, timeout=10), (False, DENIED_TEXT))
        self._assert_nothing_changed()

    async def test_a_question_that_nobody_answers_goes_away_and_says_why(self) -> None:
        """Here the server gives the user two seconds, and not the usual time. Nothing changes."""
        live = self._extension.live
        live.switch(on=False)
        await _follow(live)
        with mock.patch.object(live, "_limits", Limits(call_seconds=2.0)):
            live.switch(on=True)
            await _follow(live)
        answer = _OtherAI(live, self._folder).make_box()
        await self._question()
        done, text = await asyncio.wait_for(answer, timeout=20)
        self.assertFalse(done, text)
        self.assertTrue(await _wait_until(lambda: True in _window_visibility(NOTICE_TITLE)), "no notice")
        await ui_test.human_delay()
        notice: str = ui_test.find(_NOTICE).widget.text
        self.assertIn("Nobody answered", notice)
        self._assert_nothing_changed()
        await ui_test.find(_NOTICE_CLOSE).click()
        self.assertNotIn(True, _window_visibility(NOTICE_TITLE))

    async def test_a_change_approved_after_opening_another_stage_is_not_made(self) -> None:
        """The server goes on, and the next call is for the stage that is open now."""
        answer = self._ai.make_box()
        await self._question()
        await omni.usd.get_context().new_stage_async()  # Kit closes the first one
        omni.kit.undo.clear_stack()
        await self._click("approve")
        self.assertEqual(await asyncio.wait_for(answer, timeout=10), (False, STAGE_CHANGED_TEXT))
        self._assert_nothing_changed()
        done, text = await self._ai.call("scene_snapshot", {})
        self.assertTrue(done, text)

    async def test_no_change_is_asked_while_the_chat_works(self) -> None:
        """A message in the chat puts the open question away too."""
        provider = ScriptedProvider(hang=True)
        await self._extension.connect(FakeServiceFactory(provider))
        answer = self._ai.make_box()
        await self._question()
        _require(self._extension.controller.submit("Work for me"), "turn task")
        refused = (False, NOT_ASKED_TEXTS[NotAsked.CHAT])
        self.assertEqual(await asyncio.wait_for(answer, timeout=10), refused)
        self.assertEqual(await asyncio.wait_for(self._ai.make_box(), timeout=10), refused)
        self._assert_nothing_changed()
        done, text = await self._ai.call("scene_snapshot", {})
        self.assertTrue(done, text)

    async def test_the_settings_show_the_token_only_when_asked_and_have_the_switch(self) -> None:
        """A button makes a new token. The token does not stay behind when the user leaves."""
        extension = self._extension
        url = _require(extension.live.url, "address")
        token = _token_in(self._folder)
        await self._open_settings()
        self.assertIn(url, text_in_settings("live.status", "help"))
        for line in _lines():
            self.assertNotIn(token, line)

        await click_in_settings("Button", "live.token")
        claude_code, codex, codex_token = _lines()
        self.assertIn(url, claude_code)
        self.assertIn(token, claude_code)
        self.assertNotIn(token, codex)
        self.assertIn(token, codex_token)
        await click_in_settings("Button", "live.token")
        self.assertIn(HIDDEN_TOKEN, _lines()[0])
        await click_in_settings("Button", "live.token")
        await press("back")
        self.assertEqual(_lines(), ("", "", ""))  # the page is only hidden
        await self._open_settings()
        self.assertIn(HIDDEN_TOKEN, _lines()[0])

        await click_in_settings("Button", "live.new_token")
        self.assertEqual(_token_in(self._folder), token)  # not yet: it asks first
        await confirm()
        await _follow(extension.live)
        self.assertNotEqual(_token_in(self._folder), token)

        await click_in_settings("CheckBox", "live_server.enabled")
        self.assertIsNotNone(extension.live.url)  # until Apply
        await press("apply")
        await _follow(extension.live)
        self.assertIsNone(extension.live.url)
        saved = json.loads((self._folder / "settings.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["live_server"], {"enabled": False, "port": 0})
        with self.assertRaises(aiohttp.ClientConnectionError):
            await self._ai.request("tools/list", {})

    async def test_the_chat_says_that_the_server_is_on(self) -> None:
        """Only while it is. The button of a question that turns it off shows in the settings too."""
        extension = self._extension
        await ui_test.human_delay(10)
        header = ui_test.find(_OTHER_AIS).widget
        self.assertEqual(header.text, OTHER_AIS_ON)
        self.assertGreater(header.computed_height, 10)
        await self._open_settings()
        self.assertTrue(is_ticked("live_server.enabled"))
        answer = self._ai.make_box()
        await self._question()
        self.assertTrue(extension.window.settings_shown())  # it has a window of its own
        await self._click("stop")
        await asyncio.wait_for(answer, timeout=10)
        await _follow(extension.live)
        await ui_test.human_delay(10)
        self.assertFalse(is_ticked("live_server.enabled"))
        self.assertFalse(extension.window.other_ais_shown())
        await press("back")

    async def test_the_extension_closes_with_a_question_open(self) -> None:
        """In less time than Kit gets at exit. Nothing is left running, and nothing changed."""
        extension = self._extension
        answer = self._ai.make_box()
        await self._question()
        ext_id = extension.ext_id
        extension.on_shutdown()
        try:
            self.assertNotIn(True, _window_visibility(QUESTION_TITLE))
            closing = _require(extension.closing, "release task")
            await asyncio.wait_for(closing, timeout=EXIT_CLOSE_TIMEOUT_S)
            await asyncio.wait_for(asyncio.gather(answer, return_exceptions=True), timeout=10)
            self.assertEqual(_pending_extension_tasks(), [])
            with self.assertRaises(aiohttp.ClientConnectionError):
                await self._ai.request("tools/list", {})
            self._assert_nothing_changed()
            await ui_test.human_delay()  # omni.ui removes the old window before the new one comes
        finally:
            extension.on_startup(ext_id)
        self.assertIsNone(extension.live.url)
        self.assertIsNone(extension.live_panel.question)
