# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Kit tests of how the chat window looks: header, folded lines, a question, the prompt, and a narrow window.

They run in a real Kit process (``scripts/run_kit_tests.ps1``), not in pytest. Each test draws a window of its
own, with another title, next to the one of the extension: that one has no saved chats here. What goes into a
folded line, and in which words, is ``_plan``, which pytest covers. The settings have ``test_settings.py``.
"""

from __future__ import annotations

import asyncio
import gc
import importlib
import itertools
import json
import shutil
import tempfile
import weakref
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock, patch

import omni.kit.app
import omni.kit.test
from omni import ui
from omni.kit import ui_test

from ...agent.approval import ApprovalDecision, ApprovalGate, ApprovalRequest, SessionApproval
from ...app.chat import ChatController
from ...app.history import HistoryStore
from ...app.panel_state import Tab
from ...app.problems import Problem, Retry
from ...app.sessions import SessionManager
from ...app.settings_panel import SettingsController
from ...app.window_approval import WAITING, WindowApproval
from ...domain.events import Done, FinishReason, ReasoningDelta, StreamEvent, TextDelta
from ...domain.messages import Message, ToolCall
from ...domain.tools import ToolEffect
from ...providers.base import ChatRequest
from ...tools.base import Tool
from .. import _clipboard, _plan
from .. import window as window_module
from ..approval import _BOX_HEIGHT, SCROLLS_TEXT  # pyright: ignore[reportPrivateUsage]
from ..window import NO_MODEL, NOT_COPIED, ChatWindow
from .test_settings import seen_widgets
from .test_smoke import (
    FakeServiceFactory,
    RecordingTool,
    ScriptedProvider,
    _text_round,  # pyright: ignore[reportPrivateUsage]
    _tool_round,  # pyright: ignore[reportPrivateUsage]
    _wait_until,  # pyright: ignore[reportPrivateUsage]
    kit_has,
    wait_until_ready,
)

_TITLE = "LM Chat, another window"
_NARROW = 320
_MODEL = "LM Studio: gemma-4-12b-it-qat"
_LONG = "Make the table 10 cm higher and the lamp warmer, and tell me what else is in the room. " * 4


def _path(kind: str, identifier: str) -> str:
    return f"{_TITLE}//Frame/**/{kind}[*].identifier=='{identifier}'"


_SCROLL = _path("ScrollingFrame", "lm_chat_transcript_scroll")
_FOLD = _path("CollapsableFrame", "lm_chat_fold")
_PROMPT = _path("StringField", "lm_chat_prompt")
_APPROVE = _path("Button", "lm_chat_approval_approve")
_COPY = _path("Button", "lm_chat_copy")
_SHOW_IT = _path("Button", "lm_chat_show_question")
_OTHER = "LM Chat test, the window in front"
_DOCK_SPACE = "DockSpace"  # where the main window of an app takes others in


def _batch(count: int) -> ToolCall:
    """A call with ``count`` changes. The paths are long, without a space to wrap at."""
    path = "/World/" + "A_very_long_name_without_any_space_/" * 3
    ops = [
        {"action": "set_attribute", "path": f"{path}P{i}", "name": "inputs:script", "value": f"x ## {_LONG}"}
        for i in range(count)
    ]
    return ToolCall("c1", "apply_scene_ops", json.dumps({"ops": ops}))


class _YesGate(ApprovalGate):
    """Approves everything, with no prompt."""

    async def request(self, request: ApprovalRequest) -> ApprovalDecision:
        """See ``ApprovalGate.request``."""
        return ApprovalDecision.APPROVED


def _widgets_at(path: str) -> list[Any]:
    return [found.widget for found in ui_test.find_all(path)]


def _widgets(kind: str) -> list[Any]:
    """Every widget of the type ``kind`` in the window."""
    return _widgets_at(f"{_TITLE}//Frame/**/{kind}[*]")


def _folds() -> list[Any]:
    """The folded lines, from top to bottom."""
    return [found.widget for found in ui_test.find_all(_FOLD)]


def _labels() -> list[str]:
    return [str(label.text) for label in _widgets("Label")]


def _labels_of_the_chat() -> list[Any]:
    """The labels of the transcript as the user reads them. ``ui_test`` gives those that are deeper later."""
    chat = seen_widgets(ui_test.find(_path("VStack", "lm_chat_transcript")).widget)
    return [widget for widget in chat if isinstance(widget, ui.Label)]


class TestWindowLook(omni.kit.test.AsyncTestCase):
    """A chat window that is not the one of the extension, with a scripted model."""

    async def setUp(self) -> None:
        """Draw the window, with every part that it can have."""
        self._folder = Path(tempfile.mkdtemp(prefix="lm_chat_look_"))
        session = SessionApproval()
        self._approval = WindowApproval(session)
        self._controller = ChatController(SessionManager(HistoryStore(self._folder)), session)
        self._settings = SettingsController(settings_path=self._folder / "settings.json", environ={})
        with patch.object(window_module, "WINDOW_TITLE", _TITLE):
            self._window = ChatWindow(self._controller, approval=self._approval, settings=self._settings)
        self._controller.restore_latest()
        self._window.show()
        await ui_test.human_delay(10)

    async def tearDown(self) -> None:
        """Close the window, and delete the folder of its chats."""
        self._controller.stop()
        task = self._controller.task
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)
        self._controller.close()
        self._settings.close()
        self._approval.close()
        self._window.destroy()
        await ui_test.human_delay()
        shutil.rmtree(self._folder, ignore_errors=True)

    async def _connect(self, provider: ScriptedProvider, tools: Sequence[Tool] = ()) -> None:
        services = await FakeServiceFactory(provider, tools).build(_YesGate())
        self._controller.attach(services.loop, _MODEL)

    async def _chat(self, text: str) -> None:
        task = self._controller.submit(text)
        assert task is not None  # noqa: S101 - for the type checker
        await asyncio.wait_for(task, timeout=10)
        await ui_test.human_delay(10)

    async def _ask(self, call: ToolCall, *before: tuple[StreamEvent, ...]) -> asyncio.Task[None]:
        """Send a message to a model that asks for ``call``, after ``before``, and wait for the question."""
        tool = RecordingTool(call.name, ToolEffect.WRITE)
        tool.reason = "it sets an attribute that may hold code or choose which code runs (op 1)"
        provider = ScriptedProvider([*before, _tool_round(call), _text_round("Done.")])
        services = await FakeServiceFactory(provider, [tool]).build(self._approval)
        self._controller.attach(services.loop, _MODEL)
        for _ in before:
            await self._chat("Tell me more")
        task = self._controller.submit("Change it")
        assert task is not None  # noqa: S101 - for the type checker
        await wait_until_ready(self._window)
        return task

    def _assert_nothing_is_cut(self) -> None:
        """Every widget that can be seen is inside the window, from left to right."""
        handle = ui.Workspace.get_window(_TITLE)
        left, right = handle.position_x, handle.position_x + handle.width
        kinds = ui.Button | ui.Label | ui.StringField | ui.CollapsableFrame | ui.CheckBox | ui.Rectangle
        for widget in seen_widgets(ui_test.find(_path("VStack", "lm_chat_page")).widget):
            if isinstance(widget, kinds):
                what = f"{type(widget).__name__} {widget.identifier or widget.name}"
                self.assertGreater(widget.computed_width, 0, what)
                self.assertGreaterEqual(widget.screen_position_x, left - 1, what)
                self.assertLessEqual(widget.screen_position_x + widget.computed_width, right + 1, what)

    async def _resize(self, width: int) -> Any:  # noqa: ANN401 - omni has no stubs
        """Give the window ``width`` and return it."""
        handle = ui.Workspace.get_window(_TITLE)
        handle.width = width
        await ui_test.human_delay(10)
        self.assertAlmostEqual(handle.width, width, delta=1)
        return handle

    async def test_the_header_names_the_model_and_has_the_gear(self) -> None:
        """Both open the settings in the place of the chat: the model at its tab, the gear where they were."""
        model, gear = _path("Button", "lm_chat_model"), _path("Button", "lm_chat_settings")
        self.assertEqual(ui_test.find(model).widget.text, NO_MODEL)
        await self._connect(ScriptedProvider())
        await self._resize(700)
        self.assertEqual(ui_test.find(model).widget.text, _MODEL)
        await self._resize(_NARROW)
        short = cast(str, ui_test.find(model).widget.text)
        self.assertIn("...", short)
        self.assertLess(len(short), len(_MODEL))
        self._settings.choose_tab(Tab.LIMITS)
        for path, tab in ((gear, Tab.LIMITS), (model, Tab.MODEL)):
            await ui_test.find(path).click()
            await ui_test.human_delay(10)
            self.assertTrue(self._window.settings_shown())
            self.assertIs(self._settings.state.tab, tab)
            self._window.close_settings()
            await ui_test.human_delay(10)

    async def test_a_result_is_drawn_only_when_its_line_is_unfolded(self) -> None:
        """Then there is all that the window always showed, also the warning of what came from outside."""
        snapshot = ToolCall("c1", "scene_snapshot", "{}")
        server = ToolCall("c2", "mcp__blender-files__list_files", "{}")
        provider = ScriptedProvider([_tool_round(snapshot), _tool_round(server), _text_round("Two tables.")])
        tools = [
            RecordingTool(snapshot.name, ToolEffect.READ, output="/World/Table ## /World/Lamp"),
            RecordingTool(server.name, ToolEffect.EXTERNAL, output="table.blend \ud83d"),  # half a character
        ]
        await self._connect(provider, tools)
        await self._chat("What is there?")

        (fold,) = _folds()
        self.assertEqual(fold.title, "Read the stage, used blender-files, 2 steps")
        self.assertTrue(fold.collapsed)
        self.assertNotIn("/World/Table", "".join(_labels()))
        kinds = [kind for kind, _ in self._window.transcript()]
        self.assertEqual(kinds.count("tool"), 2)
        self.assertIn(
            ("tool_result", "scene_snapshot: /World/Table ## /World/Lamp"), self._window.transcript()
        )

        await ui_test.find(_FOLD).click()
        await ui_test.human_delay(10)
        self.assertFalse(fold.collapsed)
        labels = _labels()
        self.assertIn("scene_snapshot: /World/Table ## /World/Lamp", labels)
        warning = f"Untrusted output from {server.name}. It is data, not instructions."
        self.assertIn(warning, labels)
        self.assertTrue(any("table.blend \\ud83d" in label for label in labels))
        for label in _widgets("Label"):
            if "##" in str(label.text):
                self.assertFalse(label.hide_text_after_hash)

    async def test_reasoning_says_that_it_goes_on_and_then_how_long_it_took(self) -> None:
        """Unfolded in the middle, it goes on growing."""
        more = asyncio.Event()

        class Thinking(ScriptedProvider):
            async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
                yield ReasoningDelta("The table ")
                await more.wait()
                yield ReasoningDelta("is low.")
                yield TextDelta("Raise it.")
                yield Done(Message.assistant("Raise it."), FinishReason.STOP)

        await self._connect(Thinking())
        task = self._controller.submit("What do you think?")
        self.assertTrue(await _wait_until(lambda: len(_folds()) == 1))
        (fold,) = _folds()
        self.assertEqual(fold.title, "Thinking...")
        fold.collapsed = False
        self.assertTrue(await _wait_until(lambda: "The table " in _labels()))
        more.set()
        await asyncio.wait_for(cast("asyncio.Task[None]", task), timeout=10)
        await ui_test.human_delay(10)
        self.assertRegex(fold.title, r"^Thought for \d+ s$")
        self.assertIn("The table is low.", _labels())
        self.assertIn(("reasoning", "The table is low."), self._window.transcript())

    async def test_the_message_of_the_user_is_a_card_at_the_right(self) -> None:
        """It takes 85% of the width at most, and wraps. The answer starts at the left."""
        await self._connect(ScriptedProvider([_text_round("Raised.")]))
        await self._chat(_LONG)
        column = ui_test.find(_path("VStack", "lm_chat_transcript")).widget
        (card,) = (rectangle for rectangle in _widgets("Rectangle") if rectangle.name == "user")
        (text,) = (label for label in _widgets("Label") if label.name == "user")
        (answer,) = (label for label in _widgets("Label") if label.text == "Raised.")
        right = column.screen_position_x + column.computed_width
        self.assertAlmostEqual(card.screen_position_x + card.computed_width, right, delta=2)
        self.assertLessEqual(card.computed_width, 0.85 * column.computed_width + 2)
        self.assertGreater(text.computed_height, 60)  # several lines, and the card is as high
        self.assertAlmostEqual(card.computed_height, text.computed_height, delta=2)
        self.assertAlmostEqual(answer.screen_position_x, column.screen_position_x, delta=2)

    async def test_an_empty_chat_has_no_room_of_the_one_before(self) -> None:
        """Nothing to scroll to is left, as after "New"."""
        self._window.show_messages([Message.user(_LONG), Message.assistant(_LONG)] * 6)
        await ui_test.human_delay(20)
        scroll = ui_test.find(_SCROLL).widget
        self.assertGreater(scroll.scroll_y_max, 100)
        self._window.show_messages([])
        await ui_test.human_delay(20)
        self._assert_nothing_to_scroll_to()

    def _assert_nothing_to_scroll_to(self) -> None:
        (scroll,) = _widgets_at(_SCROLL)
        self.assertGreater(scroll.computed_height, 100)  # it has its room in the window
        self.assertLessEqual(scroll.scroll_y_max, 1)
        self.assertLessEqual(scroll.scroll_y, 1)

    async def test_a_click_on_new_leaves_no_room_of_a_long_chat(self) -> None:
        """LMCHAT-167: the empty chat kept the scroll bar of a long one, though the test above passed.

        The user was at the end of it. What they send next is at the top, and can be seen.
        """
        handle = ui.Workspace.get_window(_TITLE)
        long_chat = [Message.user(_LONG), Message.assistant(f"{_LONG}\n\n" * 4)] * 12
        for width in (_NARROW, 520, _NARROW):
            with self.subTest(width=width):
                handle.width = width
                self._window.show_messages(long_chat)
                await ui_test.human_delay(20)
                (scroll,) = _widgets_at(_SCROLL)
                self.assertGreater(scroll.scroll_y_max, 2000)
                scroll.scroll_y = scroll.scroll_y_max
                await ui_test.human_delay(10)
                await ui_test.find(_path("Button", "lm_chat_new")).click()
                await ui_test.human_delay(20)
                self.assertEqual(self._window.transcript(), ())
                self._assert_nothing_to_scroll_to()

                self._window.show_messages([Message.user("Hello")])
                await ui_test.human_delay(20)
                self._assert_nothing_to_scroll_to()
                (scroll,) = _widgets_at(_SCROLL)
                (sent,) = (label for label in _widgets("Label") if label.text == "Hello")
                self.assertGreater(sent.computed_height, 0)
                self.assertGreaterEqual(sent.screen_position_y, scroll.screen_position_y - 1)
                self.assertLess(sent.screen_position_y, scroll.screen_position_y + 100)

    async def test_copy_takes_the_whole_text_of_one_message(self) -> None:
        """Only after a click. A small button says which one was copied last, until its text goes on."""
        answer = "Two steps:\n\n    1. Raise it ## 10 cm\n    2. Save."
        copied: list[str] = []

        def copy(text: str) -> bool:
            copied.append(text)
            return True

        with patch.object(_clipboard, "copy", copy):
            await self._connect(ScriptedProvider([_text_round(answer)]))
            await self._chat(_LONG)
            await self._resize(_NARROW)
            self.assertEqual(copied, [])
            card, below = (found.widget for found in ui_test.find_all(_COPY))
            (text,) = (rectangle for rectangle in _widgets("Rectangle") if rectangle.name == "user")
            self.assertLessEqual(card.screen_position_x + card.computed_width, text.screen_position_x + 1)
            (label,) = (label for label in _widgets("Label") if label.text == answer)
            bottom = label.screen_position_y + label.computed_height
            self.assertGreaterEqual(below.screen_position_y, bottom - 1)

            for place, message in ((1, answer), (0, _LONG.strip()), (1, answer)):
                button, other = (below, card) if place else (card, below)
                button.scroll_here_y(0.5)
                await ui_test.human_delay(10)
                await ui_test.find_all(_COPY)[place].click()
                await ui_test.human_delay(10)
                self.assertEqual(copied[-1], message)
                self.assertEqual((button.checked, button.tooltip), (True, "Copied"))
                self.assertEqual((other.checked, other.tooltip), (False, "Copy"))
        self.assertEqual(len(copied), 3)
        self.assertEqual([kind for kind, _ in self._window.transcript()][-1], "assistant")

    async def test_an_answer_is_drawn_without_its_markdown(self) -> None:
        """Code is in a dark box and a heading is larger. What the user wrote, and "Copy", have every mark."""
        code = f"light.SetIntensity(2 ** 10)  # {_LONG}"
        answer = f"The **DomeLight** is `on` ## and:\n\n# What to do\n\n```python\n{code}\n```\n* {_LONG}\n"
        asked = "What does **DomeLight** do?"
        await self._connect(ScriptedProvider([_text_round(answer)]))
        await self._chat(asked)
        await self._resize(_NARROW)
        labels = _labels_of_the_chat()
        texts = [str(label.text) for label in labels]
        first = texts.index(asked) + 1
        labels = labels[first:]
        expected = ["The DomeLight is on ## and:", "What to do", code, f"- {_LONG}"]
        self.assertEqual(texts[first:], expected)
        self.assertEqual([str(label.name) for label in labels], ["", "heading", "code", ""])
        self.assertEqual(self._window.transcript()[-1], ("assistant", "\n\n".join(expected)))
        for label, below in itertools.pairwise(labels):
            self.assertFalse(label.hide_text_after_hash)
            self.assertGreaterEqual(
                below.screen_position_y, label.screen_position_y + label.computed_height - 1
            )
        (box,) = (rectangle for rectangle in _widgets("Rectangle") if rectangle.name == "code")
        self.assertGreater(labels[2].computed_height, 60)  # several lines, all of them in the box
        self.assertGreaterEqual(labels[2].screen_position_y, box.screen_position_y - 1)
        self.assertAlmostEqual(box.computed_height, labels[2].computed_height, delta=2)
        self._assert_nothing_is_cut()
        with patch.object(_clipboard, "copy", Mock(return_value=True)) as copy:
            button = ui_test.find_all(_COPY)[-1]
            button.widget.scroll_here_y(0.5)
            await ui_test.human_delay(10)
            await ui_test.find_all(_COPY)[-1].click()
        copy.assert_called_once_with(answer)
        self.assertEqual(self._controller.history[-1], Message.assistant(answer))

    async def test_an_answer_that_comes_in_pieces_keeps_its_labels(self) -> None:
        """Each piece changes the text of the labels that are there. Only a new part of it adds one."""
        pieces = [
            "The lamp",
            " is *on*.",
            "\n\n**What",
            " now**",
            "\nTurn",
            " it off:\n",
            "```\noff",
            "()\n",
            "```",
        ]
        pieces += ["\n**Done", "**", "\n"]
        made: list[tuple[str, str]] = []
        draw = window_module._Text._draw_label  # pyright: ignore[reportPrivateUsage]

        def counted(drawn: Any, text: str, name: str) -> Any:  # noqa: ANN401 - omni has no stubs
            made.append((name, text))
            return draw(drawn, text, name)

        text = window_module._Text  # pyright: ignore[reportPrivateUsage]
        with patch.object(_plan, "_REST", 0), patch.object(text, "_draw_label", counted):
            await self._connect(
                ScriptedProvider([[*map(TextDelta, pieces), Done(Message.assistant("x"), FinishReason.STOP)]])
            )
            await self._chat("What now?")
        names = ["user", "", "heading", "", "code", ""]
        self.assertEqual([name for name, _ in made], names)
        labels = [label for label in _labels_of_the_chat() if label.name in ("heading", "code")]
        texts = [("heading", "What now"), ("code", "off()"), ("heading", "Done")]
        self.assertEqual([(label.name, label.text) for label in labels], texts)
        self.assertGreater(labels[2].computed_height, 0)

    async def test_the_clipboard_of_the_computer_gets_the_text(self) -> None:
        """The real one. What the user had in it is there again after the test."""
        text = "Two lines,\n\tcaf\u00e9 \U0001f600."
        name = "omni.kit.clipboard"
        if not kit_has(name):
            self.skipTest(f"this Kit has no {name}")
        omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(name, True)
        clipboard = importlib.import_module(name)
        before = clipboard.paste()
        try:
            self.assertTrue(_clipboard.copy(text))
            await ui_test.human_delay()
            self.assertEqual(clipboard.paste().replace("\r\n", "\n"), text)
        finally:
            clipboard.copy(before or "")

    async def test_the_user_is_told_when_nothing_was_copied(self) -> None:
        """The note comes after the click, which is inside the container that gets it."""
        await self._connect(ScriptedProvider([_text_round("Raised.")]))
        await self._chat("Raise it")
        with patch.object(_clipboard, "copy", Mock(return_value=False)):
            await ui_test.find_all(_COPY)[-1].click()
            await ui_test.human_delay(10)
        self.assertEqual(self._window.transcript()[-1], ("notice", NOT_COPIED))
        self.assertEqual([found.widget.checked for found in ui_test.find_all(_COPY)], [False, False])

    async def test_nothing_is_cut_in_a_narrow_window(self) -> None:
        """Everything that the window can show at once, 320 points wide."""
        call = ToolCall("c1", "apply_scene_ops", "{}")
        rounds: list[tuple[StreamEvent, ...]] = [_tool_round(call), _text_round(_LONG)]
        await self._connect(ScriptedProvider(rounds), [RecordingTool(call.name, ToolEffect.WRITE)])
        await self._chat(_LONG)
        await self._resize(_NARROW)
        self._window.show_discard_offer(f"This chat stays open because it could not be saved. {_LONG[:87]}")
        self._window.show_session_approval(True)
        self._window.show_busy(True)
        self._window.set_status(f"Ready. {_MODEL}. {_LONG[:87]}")
        await ui_test.find(_path("Button", "lm_chat_chats")).click()
        await ui_test.human_delay(10)
        (chat,) = self._window.listed_sessions()
        await ui_test.find(_path("Button", f"lm_chat_delete_{chat}")).click()
        await ui_test.human_delay(10)
        self.assertIsNotNone(ui_test.find(_path("Button", f"lm_chat_confirm_delete_{chat}")))
        self._assert_nothing_is_cut()

    async def test_export_and_import_fit_in_a_narrow_window(self) -> None:
        """The path of the export, the hint, the field and the buttons, 320 points wide."""
        await self._connect(ScriptedProvider([_text_round("Done.")]))
        await self._chat(_LONG)
        await self._resize(_NARROW)
        for button in ("lm_chat_chats", "lm_chat_export", "lm_chat_import"):
            await ui_test.find(_path("Button", button)).click()
            await ui_test.human_delay(10)
        self.assertTrue(self._window.import_shown())
        self.assertNotEqual(self._window.exported_path(), "")
        self.assertGreater(
            ui_test.find(_path("StringField", "lm_chat_import_path")).widget.computed_width, 100
        )
        self._assert_nothing_is_cut()

    async def test_a_question_is_whole_in_a_narrow_window(self) -> None:
        """Two changes with long paths and values, the reason, the box and the buttons."""
        await self._resize(_NARROW)
        call = _batch(2)
        task = await self._ask(call)
        self._assert_nothing_is_cut()
        shown = "".join(_labels())
        for operation in json.loads(call.arguments_json)["ops"]:
            self.assertIn(operation["path"], shown)
            self.assertIn(operation["value"], shown)
        for label in _widgets("Label"):
            if label.identifier == "lm_chat_approval_summary":
                self.assertFalse(label.hide_text_after_hash)
                self.assertGreater(label.computed_height, 100)  # many lines: it wraps
        card = ui_test.find(_path("ZStack", "lm_chat_approval_card")).widget
        column = ui_test.find(_path("VStack", "lm_chat_transcript")).widget
        self.assertAlmostEqual(card.computed_width, column.computed_width, delta=2)
        self._window.scroll_to_question(end=True)
        await ui_test.human_delay(10)
        await asyncio.sleep(1)  # time for a few looks at its new place
        await wait_until_ready(self._window)
        await ui_test.find(_APPROVE).click()
        await asyncio.wait_for(task, timeout=10)

    def _top_and_bottom(self, widget: Any) -> tuple[float, float]:  # noqa: ANN401 - omni has no stubs
        """How far ``widget`` is inside the part of the chat that can be seen, above and below."""
        scroll = ui_test.find(_SCROLL).widget
        top = widget.screen_position_y - scroll.screen_position_y
        return top, scroll.computed_height - top - widget.computed_height

    async def _stand_still(self) -> None:
        """Wait for a few looks at the card, with frames between them."""
        for _ in range(10):
            await asyncio.sleep(0.1)
            await ui_test.human_delay()
        await wait_until_ready(self._window)

    async def test_the_buttons_of_a_question_stay_in_sight(self) -> None:
        """When the window gets narrower and all the texts take more lines. There is room for all of it."""
        change = {"action": "set_attribute", "path": "/World/Table", "name": "ui:name", "value": _LONG[:60]}
        call = ToolCall("c1", "apply_scene_ops", json.dumps({"ops": [change]}))
        task = await self._ask(call, *[_text_round(_LONG * 4)] * 3)
        for width in (_NARROW, 600, _NARROW):
            await self._resize(width)
            await self._stand_still()
            top, bottom = self._top_and_bottom(ui_test.find(_path("ZStack", "lm_chat_approval_card")).widget)
            self.assertGreaterEqual(top, -20, f"{width}")
            self.assertGreaterEqual(bottom, -16, f"{width}")
            self.assertGreaterEqual(self._top_and_bottom(ui_test.find(_APPROVE).widget)[1], -1, f"{width}")
            self.assertFalse(self._window.way_back_shown())
        await ui_test.find(_APPROVE).click()
        await asyncio.wait_for(task, timeout=10)

    async def test_a_question_that_does_not_fit_shows_its_start(self) -> None:
        """Also after the window got smaller. Then the user goes down to the buttons, and stays there."""
        task = await self._ask(_batch(2), *[_text_round(_LONG * 4)] * 3)
        handle = await self._resize(_NARROW)
        handle.height = 460
        await self._stand_still()
        card = ui_test.find(_path("ZStack", "lm_chat_approval_card")).widget
        top, bottom = self._top_and_bottom(card)
        self.assertLess(bottom, -16)  # else this window has room for it
        self.assertLessEqual(abs(top), 20)
        self.assertTrue(self._window.way_back_shown())
        await ui_test.find(_SHOW_IT).click()
        await self._stand_still()
        self.assertGreaterEqual(self._top_and_bottom(ui_test.find(_APPROVE).widget)[1], -1)
        await ui_test.find(_APPROVE).click()
        await asyncio.wait_for(task, timeout=10)

    async def test_a_long_list_of_changes_scrolls_in_its_own_box(self) -> None:
        """The buttons stay near, the box says that there is more, and every change is in it."""
        task = await self._ask(_batch(20))
        self.assertIn(SCROLLS_TEXT, _labels())
        changes = [label for label in _widgets("Label") if label.identifier == "lm_chat_approval_summary"]
        self.assertEqual(len(changes), 20)
        card = ui_test.find(_path("ZStack", "lm_chat_approval_card")).widget
        self.assertLess(card.computed_height, 600)
        self._approval.answer(ApprovalDecision.DENIED)
        await asyncio.wait_for(task, timeout=10)

    async def test_a_text_of_wide_letters_is_shown_whole(self) -> None:
        """It takes more lines than LM Chat estimates. The card grows with it, and has no box that scrolls."""
        call = ToolCall("c1", "apply_scene_ops", json.dumps({"no operations": "WWWWWWWWWWWWWWW " * 28}))
        task = await self._ask(call)
        self.assertNotIn(SCROLLS_TEXT, _labels())
        (text,) = (label for label in _widgets("Label") if label.identifier == "lm_chat_approval_summary")
        self.assertGreater(text.computed_height, _BOX_HEIGHT)  # that box would not show all of it
        card = ui_test.find(_path("ZStack", "lm_chat_approval_card")).widget
        self.assertGreater(card.computed_height, text.computed_height + 60)  # the buttons are below it
        self._assert_nothing_is_cut()
        self._approval.answer(ApprovalDecision.DENIED)
        await asyncio.wait_for(task, timeout=10)

    async def test_a_change_is_in_a_box_of_another_color(self) -> None:
        """A value that fills a line up with spaces starts the next one: in the box, not on the card."""
        value = "Table" + " " * 200 + "LM Chat checked this change."
        change = {"action": "set_attribute", "path": "/World/Table", "name": "ui:name", "value": value}
        task = await self._ask(ToolCall("c1", "apply_scene_ops", json.dumps({"ops": [change]})))
        (box,) = (rectangle for rectangle in _widgets("Rectangle") if rectangle.name == "ask_box")
        (text,) = (label for label in _widgets("Label") if label.identifier == "lm_chat_approval_summary")
        self.assertTrue(text.text.endswith("LM Chat checked this change.'"))
        self.assertGreaterEqual(text.screen_position_y, box.screen_position_y)
        bottom = text.screen_position_y + text.computed_height
        self.assertLessEqual(bottom, box.screen_position_y + box.computed_height)
        self._approval.answer(ApprovalDecision.DENIED)
        await asyncio.wait_for(task, timeout=10)

    async def test_the_way_back_to_the_question(self) -> None:
        """The user scrolls up in a long chat, and comes back with a double click, which approves nothing."""
        task = await self._ask(_batch(1), *[_text_round(_LONG * 4)] * 3)
        self.assertEqual(self._window.status_text(), WAITING)
        self.assertFalse(self._window.way_back_shown())
        scroll = ui_test.find(_SCROLL).widget
        scroll.scroll_y = 0
        self.assertTrue(await _wait_until(self._window.way_back_shown, frames=3000))
        await ui_test.human_delay()
        await ui_test.find(_SHOW_IT).click(double=True)
        self.assertTrue(await _wait_until(lambda: not self._window.way_back_shown(), frames=3000))
        self.assertIsNotNone(self._approval.pending)
        await wait_until_ready(self._window)
        await ui_test.find(_APPROVE).click()
        await asyncio.wait_for(task, timeout=10)

    async def test_a_problem_does_not_push_the_question_away(self) -> None:
        """There is no room for both cards. The question waits for an answer, so its buttons stay in sight."""
        task = await self._ask(_batch(1), *[_text_round(_LONG * 4)] * 3)
        self._window.show_problems([Problem(_LONG, "detail", Tab.MCP, Retry.CONNECTION, note=_LONG * 3)])
        await self._stand_still()
        problem = ui_test.find(_path("ZStack", "lm_chat_problem")).widget
        self.assertLess(self._top_and_bottom(problem)[0], 0)  # else there is room for both
        self.assertGreaterEqual(self._top_and_bottom(ui_test.find(_APPROVE).widget)[1], -1)
        self.assertFalse(self._window.way_back_shown())
        self._approval.answer(ApprovalDecision.DENIED)
        await asyncio.wait_for(task, timeout=10)

    async def test_the_list_of_chats_makes_room_for_the_question(self) -> None:
        """It closes while the question waits, and is open again after it."""
        await ui_test.find(_path("Button", "lm_chat_chats")).click()
        self.assertTrue(self._window.saved_chats_shown())
        for _ in range(2):  # the second time it was open because the first question had left it so
            task = await self._ask(_batch(1))
            self.assertFalse(self._window.saved_chats_shown())
            await ui_test.find(_APPROVE).click()
            await asyncio.wait_for(task, timeout=10)
            self.assertTrue(self._window.saved_chats_shown())

    async def test_a_notice_goes_above_the_question_and_does_not_push_it_away(self) -> None:
        """The card stays the last thing in the chat, with its buttons in sight."""
        task = await self._ask(_batch(1), *[_text_round(_LONG * 4)] * 3)
        self._window.show_notice(_LONG * 2)
        await ui_test.human_delay(10)
        await asyncio.sleep(1)  # time for a few looks, which would offer the way back
        self.assertFalse(self._window.way_back_shown())
        await wait_until_ready(self._window)
        column = ui_test.find(_path("VStack", "lm_chat_transcript")).widget
        card = ui_test.find(_path("ZStack", "lm_chat_approval_card")).widget
        self.assertGreaterEqual(card.screen_position_y, column.screen_position_y + column.computed_height - 1)
        self._approval.answer(ApprovalDecision.DENIED)
        await asyncio.wait_for(task, timeout=10)

    async def test_the_question_comes_to_the_front_of_its_dock(self) -> None:
        """The chat is behind another tab when the question comes. Going to that tab later does not say no.

        One window can join another only in the main window of an app, and that of the tests can have none.
        """
        space = ui.Workspace.get_window(_DOCK_SPACE)
        if space is None:
            self.skipTest(f"no window has the title {_DOCK_SPACE}")
        other = ui.Window(_OTHER, width=300, height=300)
        await ui_test.human_delay(10)
        handle, front = (cast("Any", ui.Workspace.get_window(title)) for title in (_TITLE, _OTHER))
        before = {name: getattr(handle, name) for name in ("position_x", "position_y", "width", "height")}
        try:
            front.dock_in(space, ui.DockPosition.SAME)
            await ui_test.human_delay(10)
            if not front.docked:
                self.skipTest(f"{_DOCK_SPACE} takes no window in")
            handle.dock_in(front, ui.DockPosition.SAME)
            await ui_test.human_delay(10)
            self.assertTrue(handle.docked)
            self.assertEqual(handle.dock_id, front.dock_id)
            front.focus()
            await ui_test.human_delay(10)
            self.assertFalse(handle.is_selected_in_dock())
            task = await self._ask(_batch(1))
            self.assertTrue(handle.is_selected_in_dock())
            front.focus()
            await asyncio.sleep(1)  # time for a few looks, which would say no if the window counted as closed
            self.assertFalse(handle.is_selected_in_dock())
            self.assertIsNotNone(self._approval.pending)
            self._window.show()
            await wait_until_ready(self._window)
            # Not with ``click`` of the button: that takes the window out of its dock first, which moves the
            # button, and then the click can miss it (``WidgetRef.bring_to_front``).
            await ui_test.emulate_mouse_move_and_click(ui_test.find(_APPROVE).center)
            await asyncio.wait_for(task, timeout=10)
            self.assertTrue(handle.docked)
        finally:
            handle.undock()  # Kit remembers it for the next window with this title
            front.undock()
            await ui_test.human_delay(10)
            for name, value in before.items():
                setattr(handle, name, value)
            other.destroy()
            await ui_test.human_delay(10)

    async def test_the_prompt_says_what_it_is_for_until_something_is_typed(self) -> None:
        """The hint is behind the field, so a click on it goes to the field."""
        self.assertTrue(self._window.hint_shown())
        await ui_test.find(_PROMPT).click()
        await ui_test.emulate_char_press("Hi")
        await ui_test.human_delay(10)
        self.assertEqual(self._window.prompt_text(), "Hi")
        self.assertFalse(self._window.hint_shown())
        self._window.set_prompt_text("")
        self.assertTrue(self._window.hint_shown())

    async def test_stop_is_there_only_while_something_runs(self) -> None:
        """It takes no room before and after."""
        provider = ScriptedProvider(hang=True)
        await self._connect(provider)
        self.assertFalse(self._window.stop_shown())
        task = self._controller.submit("Wait for me")
        await asyncio.wait_for(provider.started.wait(), timeout=10)
        self.assertTrue(self._window.stop_shown())
        await ui_test.human_delay(10)
        await ui_test.find(_path("Button", "lm_chat_stop")).click()
        await asyncio.gather(cast("asyncio.Task[None]", task), return_exceptions=True)
        self.assertTrue(await _wait_until(lambda: not self._window.stop_shown()))
        self.assertEqual(self._window.transcript()[-1], ("notice", "Stopped by the user."))

    async def test_a_new_chat_lets_go_of_the_folded_lines(self) -> None:
        """They have callbacks that refer back to them, and results that can be long."""
        call = ToolCall("c1", "scene_snapshot", "{}")
        await self._connect(
            ScriptedProvider([_tool_round(call), _text_round("Done.")]),
            [RecordingTool(call.name, ToolEffect.READ)],
        )
        await self._chat("Look")
        self.assertEqual(len(_folds()), 1)
        plan = self._window._plan  # pyright: ignore[reportPrivateUsage]
        items = [weakref.ref(item) for item in plan.items]
        await ui_test.find(_path("Button", "lm_chat_new")).click()
        await ui_test.human_delay(10)
        self.assertEqual(_folds(), [])
        self.assertEqual(self._window.transcript(), ())
        gc.collect()
        self.assertEqual([item() for item in items], [None] * 3)
