# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Kit tests of the settings page: the gear, the rows, Apply, Back, a narrow window and a question meanwhile.

They run in a real Kit process (``scripts/run_kit_tests.ps1``), not in pytest. The window is the one of the
running extension, and the settings file is in a temporary folder, so the user's is never read or written. No
server of a model is contacted.

What a click does, what is valid and what is written is covered by pytest (``tests/v2/app``). So is where
things go (``tests/v2/test_kit_settings_plan.py``). Here is what only omni.ui can show.
"""

from __future__ import annotations

import asyncio
import gc
import json
import os
import shutil
import tempfile
import weakref
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any, TypeVar, cast
from unittest.mock import AsyncMock, patch

import omni.kit.test
import omni.usd
from omni import ui
from omni.kit import ui_test

from ...agent.approval import ApprovalDecision, StageChanges
from ...agent.tool_executor import SETTING_DENIED_TEXT
from ...app import _panel_check
from ...app.chat import ChatController
from ...app.environment import load_settings
from ...app.model_memory import Memory
from ...app.panel_state import Tab
from ...app.problems import Problem, Retry
from ...app.settings import SETTINGS_PATH_VARIABLE
from ...app.settings_panel import DOUBLE_CLICK_S, SettingsController
from ...domain.events import Done, FinishReason, StreamEvent, TextDelta
from ...domain.messages import Message, ToolCall
from ...domain.tools import ToolEffect
from ...providers.base import ChatRequest
from ...providers.lm_studio import LoadedModel
from .. import window as window_module
from .._settings_plan import identifier
from ..extension import DefaultServiceFactory, LMChatExtension, get_extension
from ..window import WINDOW_TITLE, ChatWindow
from .test_smoke import (
    FakeServiceFactory,
    RecordingTool,
    ScriptedProvider,
    _text_round,  # pyright: ignore[reportPrivateUsage]
    _tool_round,  # pyright: ignore[reportPrivateUsage]
    _wait_until,  # pyright: ignore[reportPrivateUsage]
    _window_visibility,  # pyright: ignore[reportPrivateUsage]
    wait_until_ready,
)

_T = TypeVar("_T")

_NARROW = 320
_WIDE = 480
_LONG = "Make the table 10 cm higher and the lamp warmer, and tell me what else is in the room. " * 12
_SECRET = "placeholder-key-0001"  # noqa: S105 - not a key


def _in_chat(kind: str, name: str) -> str:
    return f"{WINDOW_TITLE}//Frame/**/{kind}[*].identifier=='lm_chat_{name}'"


_GEAR = _in_chat("Button", "settings")
_PILL = _in_chat("Button", "model")
_PROMPT = _in_chat("StringField", "prompt")
_SCROLL = _in_chat("ScrollingFrame", "transcript_scroll")
_APPROVE = _in_chat("Button", "approval_approve")


def in_settings(kind: str, *names: str) -> str:
    """Where the widget is that shows the row, or is the button, with this key."""
    return f"{WINDOW_TITLE}//Frame/**/{kind}[*].identifier=='{identifier(*names)}'"


async def in_sight(path: str) -> Any:  # noqa: ANN401 - omni has no stubs
    """What ``path`` names, in the part of the page that can be seen, so that a click gets there."""
    found = ui_test.find(path)
    if found is None:
        raise AssertionError(f"missing: {path}")
    found.widget.scroll_here_y(0.5)
    await ui_test.human_delay(10)
    return ui_test.find(path)


async def click_in_settings(kind: str, *names: str) -> None:
    """Click a widget of the rows, and wait until the page is drawn again."""
    await (await in_sight(in_settings(kind, *names))).click()
    await ui_test.human_delay(10)


async def confirm() -> None:
    """Say yes to the question. It takes no click in the first half second."""
    await asyncio.sleep(DOUBLE_CLICK_S)
    await click_in_settings("Button", "confirm")


async def press(name: str) -> None:
    """Press a button of the header, or one next to Apply."""
    await ui_test.find(in_settings("Button", name)).click()
    await ui_test.human_delay(10)


async def click_tab(tab: Tab) -> None:
    """Go to ``tab`` of the settings, which are open."""
    await ui_test.find(in_settings("Button", "tab", tab.value)).click()
    await ui_test.human_delay(10)


def text_in_settings(*names: str) -> str:
    """The text of a label."""
    text: str = ui_test.find(in_settings("Label", *names)).widget.text
    return text


def _require(value: _T | None, what: str) -> _T:
    if value is None:
        raise AssertionError(f"missing: {what}")
    return value


def _field(name: str) -> Any:  # noqa: ANN401 - omni has no stubs
    """The field of a row, with its model."""
    return ui_test.find(in_settings("StringField", name)).widget


def field_text(name: str) -> str:
    """What the field of a row has now."""
    text: str = _field(name).model.get_value_as_string()
    return text


def is_ticked(*names: str) -> bool:
    """Whether a switch, or one of the options of a row, is on."""
    ticked: bool = ui_test.find(in_settings("CheckBox", *names)).widget.model.get_value_as_bool()
    return ticked


def seen_widgets(widget: Any) -> Iterator[Any]:  # noqa: ANN401 - omni has no stubs
    """``widget`` and all that is in it, without what is hidden or folded: that has no size yet."""
    if widget is not None and widget.visible:
        yield widget
        if isinstance(widget, ui.CollapsableFrame) and widget.collapsed:
            return
        for child in cast("list[Any]", ui.Inspector.get_children(widget)):
            yield from seen_widgets(child)


class TestSettings(omni.kit.test.AsyncTestCase):
    """The settings page of the extension's own window."""

    async def setUp(self) -> None:
        """Start with no settings file, in a new temporary folder."""
        self._folder = Path(tempfile.mkdtemp(prefix="lm_chat_settings_"))
        self._file = self._folder / "settings.json"
        self._previous = os.environ.get(SETTINGS_PATH_VARIABLE)
        os.environ[SETTINGS_PATH_VARIABLE] = str(self._file)
        self._extension: LMChatExtension = _require(get_extension(), "running extension")
        self._extension.window.show()
        await self._resize(_WIDE)

    async def tearDown(self) -> None:
        """Go back to an empty chat, with nothing changed, and delete the folder."""
        extension = self._extension
        extension.approval.answer(ApprovalDecision.DENIED)
        extension.controller.stop()
        if extension.controller.task is not None:
            await asyncio.gather(extension.controller.task, return_exceptions=True)
        extension.window.close_settings()
        extension.settings.open()
        extension.settings.press("discard")
        extension.settings.leave()
        extension.settings.choose_tab(Tab.MODEL)
        extension.window.set_prompt_text("")
        extension.controller.new_chat()
        await self._resize(_WIDE)
        if self._previous is None:
            os.environ.pop(SETTINGS_PATH_VARIABLE, None)
        else:
            os.environ[SETTINGS_PATH_VARIABLE] = self._previous
        shutil.rmtree(self._folder, ignore_errors=True)

    async def _resize(self, width: int) -> None:
        ui.Workspace.get_window(WINDOW_TITLE).width = width
        await ui_test.human_delay(10)

    async def _open(self, tab: Tab | None = None) -> None:
        """Press the gear, and then the tab."""
        await ui_test.find(_GEAR).click()
        await ui_test.human_delay(10)
        self.assertTrue(self._extension.window.settings_shown())
        if tab is not None:
            await click_tab(tab)

    async def test_what_is_applied_is_in_the_file_that_the_command_line_reads(self) -> None:
        """A number, a value of a list, one of the options, and a switch that asks for a second click."""
        python_off = '{"allow_python": false}'  # it is on without the field, and only turning it on asks
        self._file.write_text(python_off, encoding="utf-8")
        await self._open(Tab.LIMITS)
        _field("budgets.max_tool_rounds").model.set_value("12")
        await click_tab(Tab.GENERAL)
        record = await in_sight(in_settings("ComboBox", "activity_log", "list"))
        record.widget.model.get_item_value_model().set_value(2)
        await click_tab(Tab.PERMISSIONS)
        await click_in_settings("CheckBox", "stage_changes", "deny-all")
        self.assertTrue(is_ticked("stage_changes", "deny-all"))
        self.assertFalse(is_ticked("stage_changes", "ask"))

        await click_in_settings("CheckBox", "allow_python")
        self.assertFalse(is_ticked("allow_python"))  # not yet
        self._assert_the_question_is_in_sight()
        await confirm()
        self.assertTrue(is_ticked("allow_python"))
        self.assertIsNone(ui_test.find(in_settings("ZStack", "question")))
        self.assertEqual(self._file.read_text(encoding="utf-8"), python_off)

        await press("apply")
        self.assertEqual(text_in_settings("message"), "Saved for the window, the command line and MCP.")
        saved = json.loads(self._file.read_text(encoding="utf-8"))
        self.assertEqual(saved["budgets"], {"max_tool_rounds": 12})
        read = load_settings(self._file, {})  # the function with which the command line starts
        self.assertEqual((read.budgets.max_tool_rounds, read.allow_python), (12, True))
        self.assertEqual((read.stage_changes, read.activity_log), (StageChanges.DENY_ALL, "json"))
        self.assertFalse(ui_test.find(in_settings("Button", "apply")).widget.enabled)

    async def test_a_click_on_the_option_that_is_chosen_leaves_it_chosen(self) -> None:
        """And Cancel leaves everything as it was."""
        await self._open(Tab.PERMISSIONS)
        await click_in_settings("CheckBox", "stage_changes", "ask")
        self.assertTrue(is_ticked("stage_changes", "ask"))
        await click_in_settings("CheckBox", "stage_changes", "approve-writes")
        self.assertFalse(is_ticked("stage_changes", "approve-writes"))
        await click_in_settings("Button", "cancel")
        self.assertTrue(is_ticked("stage_changes", "ask"))
        self.assertFalse(ui_test.find(in_settings("Button", "apply")).widget.enabled)

    async def test_the_cursor_stays_in_the_field_while_the_page_changes_around_it(self) -> None:
        """Each letter makes a new state: a problem below the field comes and goes, and Apply wakes up."""
        await self._open(Tab.LIMITS)
        field = await in_sight(in_settings("StringField", "budgets.max_repairs"))
        field.widget.model.set_value("")
        await field.click()
        await ui_test.emulate_char_press("x")
        await ui_test.human_delay(10)
        self.assertIn("whole number", text_in_settings("budgets.max_repairs", "problem"))
        await ui_test.emulate_char_press("y")  # without another click
        await ui_test.human_delay(10)
        self.assertEqual(field_text("budgets.max_repairs"), "xy")
        _field("budgets.max_repairs").model.set_value("4")
        await ui_test.human_delay(10)
        problem = ui_test.find(in_settings("Label", "budgets.max_repairs", "problem")).widget
        self.assertFalse(problem.visible)

    async def test_a_question_at_the_end_of_the_page_comes_into_sight(self) -> None:
        """All of it, although it is drawn below what can be seen."""
        await self._open(Tab.MODEL)
        await click_in_settings("Button", "restore")
        self._assert_the_question_is_in_sight()
        await click_in_settings("Button", "cancel")

    async def test_the_question_about_a_new_program_comes_into_sight(self) -> None:
        """Below the form of an MCP server, which is as high as the window. Also with Apply on another tab."""
        await self._resize(520)
        await self._open(Tab.MCP)
        await click_in_settings("Button", "server.new")
        _field("server.name").model.set_value("slow")
        _field("server.command").model.set_value("C:/tools/python.exe")
        _field("server.args").model.set_value("C:/tools/servers/one_with_a_long_path.py\n--port\n8000")
        await ui_test.human_delay(10)
        scroll = ui_test.find(in_settings("ScrollingFrame", "scroll")).widget
        scroll.scroll_y = scroll.scroll_y_max
        await ui_test.human_delay(10)
        await ui_test.find(in_settings("Button", "server.finish")).click()
        await ui_test.human_delay(20)
        self._assert_the_question_is_in_sight()
        await click_in_settings("Button", "cancel")

        scroll.scroll_y = 0  # the row of the question is out of sight
        await ui_test.human_delay(10)
        await press("apply")
        await ui_test.human_delay(20)
        self._assert_the_question_is_in_sight()
        await click_in_settings("Button", "cancel")

        await click_tab(Tab.LIMITS)
        await press("apply")
        await ui_test.human_delay(20)
        self.assertIs(self._extension.settings.state.tab, Tab.MCP)
        self._assert_the_question_is_in_sight()
        await confirm()
        self.assertIsNone(ui_test.find(in_settings("ZStack", "question")))
        await press("discard")

    def _assert_the_question_is_in_sight(self) -> None:
        question = ui_test.find(in_settings("ZStack", "question")).widget
        scroll = ui_test.find(in_settings("ScrollingFrame", "scroll")).widget
        self.assertGreaterEqual(question.screen_position_y, scroll.screen_position_y - 1)
        bottom = question.screen_position_y + question.computed_height
        self.assertLessEqual(bottom, scroll.screen_position_y + scroll.computed_height + 1)

    async def test_a_new_row_does_not_move_the_page(self) -> None:
        """The button "Add" of the providers brings one, above what the user looks at."""
        await self._open(Tab.MODEL)
        scroll = ui_test.find(in_settings("ScrollingFrame", "scroll")).widget
        self.assertGreater(scroll.scroll_y_max, 100)
        scroll.scroll_y = 100
        await ui_test.human_delay(10)
        self._extension.settings.press("provider.add")
        await ui_test.human_delay(10)
        self.assertIsNotNone(ui_test.find(in_settings("ComboBox", "provider.new", "list")))
        self.assertAlmostEqual(scroll.scroll_y, 100, delta=2)
        await click_tab(Tab.LIMITS)
        self.assertAlmostEqual(scroll.scroll_y, 0, delta=1)

    async def test_the_model_in_the_header_opens_its_tab_and_back_keeps_the_chat(self) -> None:
        """An answer goes on behind the settings. The prompt and the place in the chat stay as they are."""
        more = asyncio.Event()

        class Slow(ScriptedProvider):
            async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
                yield TextDelta("The lamp ")
                await more.wait()
                yield TextDelta("is warm.")
                yield Done(Message.assistant("The lamp is warm."), FinishReason.STOP)

        extension = self._extension
        await extension.connect(FakeServiceFactory(ScriptedProvider([_text_round(_LONG)] * 3)))
        for _ in range(3):
            await asyncio.wait_for(_require(extension.controller.submit("Tell me"), "turn"), timeout=10)
        extension.window.set_prompt_text("half a question")
        await ui_test.human_delay(10)
        scroll = ui_test.find(_SCROLL).widget
        scroll.scroll_y = 60
        await ui_test.human_delay(10)

        await ui_test.find(_PILL).click()
        await ui_test.human_delay(10)
        self.assertEqual(text_in_settings("title"), "Settings: Model")
        await press("back")
        self.assertFalse(extension.window.settings_shown())
        self.assertAlmostEqual(ui_test.find(_SCROLL).widget.scroll_y, 60, delta=2)
        self.assertEqual(extension.window.prompt_text(), "half a question")

        await extension.connect(FakeServiceFactory(Slow()))
        turn = _require(extension.controller.submit("And the lamp?"), "turn")
        self.assertTrue(await _wait_until(lambda: "The lamp " in str(extension.window.transcript()[-1])))
        await self._open(Tab.PERMISSIONS)
        more.set()
        await asyncio.wait_for(turn, timeout=10)
        await press("close")  # the gear of the settings
        self.assertFalse(extension.window.settings_shown())
        self.assertIn(("assistant", "The lamp is warm."), extension.window.transcript())
        self.assertEqual(extension.window.prompt_text(), "half a question")

    async def test_a_key_is_hidden_and_does_not_stay_behind(self) -> None:
        """Not in the field, nor in what the page has for another tab. It is saved in its own file."""
        await self._open(Tab.MODEL)
        await in_sight(in_settings("StringField", "key"))
        self.assertTrue(_field("key").password_mode)
        model = _field("key").model
        model.set_value(_SECRET)
        await click_tab(Tab.LIMITS)
        await click_tab(Tab.MODEL)
        self.assertEqual(field_text("key"), _SECRET)  # not saved yet, so it is still there
        await click_in_settings("Button", "key.save")
        self.assertEqual((field_text("key"), model.get_value_as_string()), ("", ""))
        keys = json.loads((self._folder / "provider_keys.json").read_text(encoding="utf-8"))["keys"]
        self.assertEqual(keys["LM Studio"]["key"], _SECRET)

        _field("key").model.set_value(_SECRET)
        await press("back")
        self.assertEqual(model.get_value_as_string(), "")
        await self._open()
        _field("key").model.set_value(_SECRET)
        ui.Workspace.get_window(WINDOW_TITLE).visible = False  # what the close button of the window does
        await ui_test.human_delay(10)
        self.assertEqual(model.get_value_as_string(), "")
        self._extension.window.show()
        await ui_test.human_delay(10)
        self.assertFalse(self._extension.window.settings_shown())
        page = ui_test.find(in_settings("VStack", "page")).widget
        texts = [str(w.text) for w in seen_widgets(page) if isinstance(w, ui.Label | ui.Button)]
        self.assertNotIn(_SECRET, " ".join(texts))

    async def test_free_the_memory_of_lm_studio(self) -> None:
        """Nothing is asked before the first click, and nothing is freed before the second one."""
        model = LoadedModel("qwen/qwen3-8b", 8192)
        loaded = AsyncMock(return_value=Memory((model,), "1 model is in the memory of localhost:1234."))
        freed = AsyncMock(return_value=Memory((), "It is out of the memory.", freed=True))
        with (
            patch.object(_panel_check, "look_at_memory", loaded),
            patch.object(_panel_check, "free_memory", freed),
        ):
            await self._resize(_NARROW)
            await self._open(Tab.MODEL)
            self.assertEqual(text_in_settings("memory", "help"), "Not asked yet.")
            loaded.assert_not_awaited()
            await click_in_settings("Button", "memory.look")
            self.assertEqual(
                text_in_settings("memory", "help"), "1 model is in the memory of localhost:1234."
            )
            row = f"memory:{model.id}"
            self.assertIn("8192 tokens", text_in_settings(row, "help"))
            self._assert_nothing_is_cut("the loaded models")

            await click_in_settings("Button", f"memory.free:{model.id}")
            self._assert_the_question_is_in_sight()
            freed.assert_not_awaited()
            await confirm()
            freed.assert_awaited_once()
            self.assertEqual(text_in_settings("memory", "help"), "It is out of the memory.")
            self.assertIsNone(ui_test.find(in_settings("Label", row, "help")))
            self._extension.window.close_settings()
            await self._open(Tab.MODEL)
            self.assertEqual(text_in_settings("memory", "help"), "Not asked yet.")  # it can have changed

    async def test_nothing_is_cut_on_any_tab_in_a_narrow_window(self) -> None:
        """The tabs take two lines then. In a usual window they take one."""
        name = "A profile with a name that is long, and longer still"
        profile = {"name": name, "base_url": f"http://{'long-' * 9}host.example:1/v1"}
        server = {"name": "a_server_with_a_long_name_" * 3, "command": "x", "enabled": False}
        fields = {"active_profile": name, "profiles": [profile], "mcp_servers": [server]}
        python_off = {"allow_python": False}  # only turning it on asks for a second click
        self._file.write_text(json.dumps({**fields, **python_off}), encoding="utf-8")
        for width in (_NARROW, _WIDE):
            await self._resize(width)
            await self._open()
            for tab in Tab:
                await click_tab(tab)
                self._assert_nothing_is_cut(tab.value)
            first, last = (
                ui_test.find(in_settings("Button", "tab", tab.value)).widget.screen_position_y
                for tab in (Tab.MODEL, Tab.GENERAL)
            )
            self.assertEqual(last > first + 1, width == _NARROW)
            await click_tab(Tab.PERMISSIONS)
            await click_in_settings("CheckBox", "allow_python")
            self._assert_nothing_is_cut("the second click")
            await click_in_settings("Button", "cancel")
            await press("back")

    def _assert_nothing_is_cut(self, where: str) -> None:
        handle = ui.Workspace.get_window(WINDOW_TITLE)
        left, right = handle.position_x, handle.position_x + handle.width
        page = ui_test.find(in_settings("VStack", "page")).widget
        kinds = ui.Button | ui.Label | ui.StringField | ui.CheckBox | ui.ComboBox | ui.Rectangle
        widgets = [widget for widget in seen_widgets(page) if isinstance(widget, kinds)]
        self.assertGreater(len(widgets), 10, where)
        for widget in widgets:
            what = f"{where}: {type(widget).__name__} {widget.identifier or widget.name}"
            self.assertGreater(widget.computed_width, 0, what)
            self.assertGreaterEqual(widget.screen_position_x, left - 1, what)
            self.assertLessEqual(widget.screen_position_x + widget.computed_width, right + 1, what)

    async def test_a_question_turns_the_window_to_the_chat_and_what_was_typed_stays(self) -> None:
        """No click counts while the settings are in front, also if the user goes back there meanwhile.

        A key that was typed does not stay when the user closes the window in place of going back.
        """
        call = ToolCall("c1", "apply_scene_ops", "{}")
        tool = RecordingTool(call.name, ToolEffect.WRITE)
        extension = self._extension
        rounds = [_tool_round(call), _text_round("Done.")]
        await extension.connect(FakeServiceFactory(ScriptedProvider([*rounds, *rounds]), [tool]))
        await self._open(Tab.MODEL)
        _field("profile.default_model").model.set_value("another-model")
        _field("key").model.set_value(_SECRET)
        turn = _require(extension.controller.submit("Change it"), "turn")
        self.assertTrue(await _wait_until(lambda: extension.approval.pending is not None))
        self.assertFalse(extension.window.settings_shown())
        await wait_until_ready(extension.window)

        await self._open()
        waiting = ui_test.find(in_settings("Label", "waiting")).widget
        self.assertTrue(waiting.visible)
        self.assertEqual((field_text("profile.default_model"), field_text("key")), ("another-model", _SECRET))
        self.assertIsNone(extension.window.question_sight().at)
        await asyncio.sleep(1)  # time for a few looks
        self.assertFalse(extension.window.question_ready())
        self.assertEqual(tool.runs, [])

        await press("back")
        await wait_until_ready(extension.window)
        await ui_test.find(_APPROVE).click()
        await asyncio.wait_for(turn, timeout=10)
        self.assertEqual(len(tool.runs), 1)
        await self._open()
        self.assertFalse(ui_test.find(in_settings("Label", "waiting")).widget.visible)
        self.assertEqual(field_text("profile.default_model"), "another-model")
        self.assertEqual(field_text("key"), "")  # this time it was the user who left

        _field("key").model.set_value(_SECRET)
        turn = _require(extension.controller.submit("Change it again"), "turn")
        self.assertTrue(await _wait_until(lambda: extension.approval.pending is not None))
        ui.Workspace.get_window(WINDOW_TITLE).visible = False  # that says no
        await asyncio.wait_for(turn, timeout=10)
        self.assertEqual(len(tool.runs), 1)
        extension.window.show()
        await self._open()
        self.assertEqual(field_text("key"), "")

    async def test_who_refuses_changes_in_the_settings_is_not_asked_any_more(self) -> None:
        """The change that waits is refused at once, and its card is gone when the user comes back."""
        await omni.usd.get_context().new_stage_async()  # without one, nobody is asked about a change
        op = {"action": "create_prim", "path": "/RefusedBox", "prim_type": "Cube"}
        call = ToolCall("c1", "apply_scene_ops", json.dumps({"ops": [op]}))
        provider = ScriptedProvider([_tool_round(call), _text_round("Not made.")])
        extension = self._extension
        await extension.connect(DefaultServiceFactory(provider_factory=lambda _config: provider))
        try:
            turn = _require(extension.controller.submit("Make a box"), "turn")
            self.assertTrue(await _wait_until(lambda: extension.approval.pending is not None))
            await self._open(Tab.PERMISSIONS)
            await click_in_settings("CheckBox", "stage_changes", "deny-all")
            await press("apply")
            self.assertIn("An answer is running.", text_in_settings("message"))
            await asyncio.wait_for(turn, timeout=10)
            results = [message.tool_result for message in provider.requests[1].messages]
            self.assertEqual([result.content for result in results if result], [SETTING_DENIED_TEXT])
            self.assertFalse(ui_test.find(in_settings("Label", "waiting")).widget.visible)
            await press("back")
            self.assertIsNone(ui_test.find(_APPROVE))
        finally:  # the settings file of this one goes away with its folder
            await extension.connect(FakeServiceFactory(ScriptedProvider()))
            await omni.usd.get_context().close_stage_async()

    async def test_the_settings_stay_behind_another_tab_and_go_when_the_window_closes(self) -> None:
        """Going to another tab of the same dock is not leaving. It has its own window, which stays docked."""
        title, other_title = "LM Chat, one in a dock", "LM Chat, another tab"
        chat = ChatController()
        settings = SettingsController(settings_path=self._file, environ={})
        with patch.object(window_module, "WINDOW_TITLE", title):
            window = ChatWindow(chat, settings=settings)
        other = ui.Window(other_title, width=300, height=300)
        try:
            await ui_test.human_delay(10)
            handle, front = ui.Workspace.get_window(title), ui.Workspace.get_window(other_title)
            front.dock_in(handle, ui.DockPosition.SAME)
            await ui_test.human_delay(10)
            window.show()
            window.open_settings(Tab.MODEL)
            await ui_test.human_delay(10)
            front.focus()
            await ui_test.human_delay(10)
            self.assertFalse(handle.is_selected_in_dock())
            self.assertTrue(window.settings_shown())
            handle.visible = False  # what the close button of the window does
            await ui_test.human_delay(10)
            self.assertFalse(window.settings_shown())
        finally:
            settings.close()
            window.destroy()
            other.destroy()
            await ui_test.human_delay(10)

    async def test_a_window_is_gone_at_once_and_nothing_keeps_it_in_memory(self) -> None:
        """Every tab was drawn, and the chat had a card with its buttons and a message to copy.

        Python does not look for circles meanwhile, because it does so whenever it wants. Until then, a window
        that is in one stays open, next to the one of the extension that starts again (LMCHAT-133).
        """
        title = "LM Chat, one that goes"
        chat = ChatController()
        settings = SettingsController(settings_path=self._file, environ={})
        with patch.object(window_module, "WINDOW_TITLE", title):
            window = ChatWindow(chat, settings=settings)
        window.turn_started("Hello")
        window.show_problems((Problem("Nobody answered.", "The detail.", Tab.MODEL, Retry.SERVER),))
        await ui_test.human_delay(10)
        for tab in Tab:
            window.open_settings(tab)
            await ui_test.human_delay(10)
        self.assertIn(True, _window_visibility(title))
        settings.close()
        gc.collect()
        gc.disable()
        try:
            window.destroy()
            await ui_test.human_delay(10)
            self.assertNotIn(True, _window_visibility(title))  # also while something refers to the object
            new = ui.Window(title, width=200, height=100)
            await ui_test.human_delay(10)
            self.assertEqual(_window_visibility(title), [True])
            new.destroy()
            released = weakref.ref(window)
            del window
            await ui_test.human_delay(10)
            self.assertIsNone(released())
        finally:
            gc.enable()
