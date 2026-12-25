# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Kit tests of how the chat window looks: its header, folded lines, the prompt, and a narrow window.

They run in a real Kit process (``scripts/run_kit_tests.ps1``), not in pytest. Each test draws a window of its
own, with another title, next to the one of the extension: that one has no gear and no saved chats here. What
goes into a folded line, and in which words, is ``_plan``, which pytest covers.
"""

from __future__ import annotations

import asyncio
import gc
import shutil
import tempfile
import weakref
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import omni.kit.app
import omni.kit.test
from omni import ui
from omni.kit import ui_test

from ...agent.approval import ApprovalDecision, ApprovalGate, ApprovalRequest
from ...app.chat import ChatController
from ...app.history import HistoryStore
from ...app.sessions import SessionManager
from ...domain.events import Done, FinishReason, ReasoningDelta, StreamEvent, TextDelta
from ...domain.messages import Message, ToolCall
from ...domain.tools import ToolEffect
from ...providers.base import ChatRequest
from ...tools.base import Tool
from .. import window as window_module
from ..window import NO_MODEL, ChatWindow
from .test_smoke import (
    FakeServiceFactory,
    RecordingTool,
    ScriptedProvider,
    _text_round,  # pyright: ignore[reportPrivateUsage]
    _tool_round,  # pyright: ignore[reportPrivateUsage]
    _wait_until,  # pyright: ignore[reportPrivateUsage]
)

_TITLE = "LM Chat, another window"
_NARROW = 320
_MODEL = "LM Studio: gemma-4-12b-it-qat"
_LONG = "Make the table 10 cm higher and the lamp warmer, and tell me what else is in the room. " * 4


def _path(kind: str, identifier: str) -> str:
    return f"{_TITLE}//Frame/**/{kind}[*].identifier=='{identifier}'"


_FOLD = _path("CollapsableFrame", "lm_chat_fold")
_PROMPT = _path("StringField", "lm_chat_prompt")


class _YesGate(ApprovalGate):
    """Approves everything, with no prompt."""

    async def request(self, request: ApprovalRequest) -> ApprovalDecision:
        """See ``ApprovalGate.request``."""
        return ApprovalDecision.APPROVED


def _widgets(kind: str) -> list[Any]:
    """Every widget of the type ``kind`` in the window."""
    return [found.widget for found in ui_test.find_all(f"{_TITLE}//Frame/**/{kind}[*]")]


def _folds() -> list[Any]:
    """The folded lines, from top to bottom."""
    return [found.widget for found in ui_test.find_all(_FOLD)]


def _labels() -> list[str]:
    return [str(label.text) for label in _widgets("Label")]


class TestWindowLook(omni.kit.test.AsyncTestCase):
    """A chat window that is not the one of the extension, with a scripted model."""

    async def setUp(self) -> None:
        """Draw the window, with every part that it can have."""
        self._folder = Path(tempfile.mkdtemp(prefix="lm_chat_look_"))
        self._clicks: list[str] = []
        self._controller = ChatController(SessionManager(HistoryStore(self._folder)))
        with patch.object(window_module, "WINDOW_TITLE", _TITLE):
            self._window = ChatWindow(
                self._controller,
                on_settings=lambda: self._clicks.append("settings"),
                on_model=lambda: self._clicks.append("model"),
            )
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

    async def _resize(self, width: int) -> Any:  # noqa: ANN401 - omni has no stubs
        """Give the window ``width`` and return it."""
        handle = ui.Workspace.get_window(_TITLE)
        handle.width = width
        await ui_test.human_delay(10)
        self.assertAlmostEqual(handle.width, width, delta=1)
        return handle

    async def test_the_header_names_the_model_and_has_the_gear(self) -> None:
        """Both do what the window was told. The window of the extension was told nothing, and has neither."""
        model, gear = _path("Button", "lm_chat_model"), _path("Button", "lm_chat_settings")
        self.assertEqual(ui_test.find(model).widget.text, NO_MODEL)
        await self._connect(ScriptedProvider())
        await self._resize(700)
        self.assertEqual(ui_test.find(model).widget.text, _MODEL)
        await self._resize(_NARROW)
        short = cast(str, ui_test.find(model).widget.text)
        self.assertIn("...", short)
        self.assertLess(len(short), len(_MODEL))
        await ui_test.find(model).click()
        await ui_test.find(gear).click()
        self.assertEqual(self._clicks, ["model", "settings"])

        for path in (model, gear):
            self.assertIsNone(ui_test.find(path.replace(_TITLE, window_module.WINDOW_TITLE)))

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

    async def test_nothing_is_cut_in_a_narrow_window(self) -> None:
        """Everything that the window can show at once, 320 points wide."""
        call = ToolCall("c1", "apply_scene_ops", "{}")
        rounds: list[tuple[StreamEvent, ...]] = [_tool_round(call), _text_round(_LONG)]
        await self._connect(ScriptedProvider(rounds), [RecordingTool(call.name, ToolEffect.WRITE)])
        await self._chat(_LONG)
        handle = await self._resize(_NARROW)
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

        left, right = handle.position_x, handle.position_x + handle.width
        for kind in ("Button", "Label", "StringField", "CollapsableFrame", "Rectangle"):
            for widget in _widgets(kind):
                if not widget.visible:
                    continue
                what = f"{kind} {widget.identifier or widget.name}"
                self.assertGreater(widget.computed_width, 0, what)
                self.assertGreaterEqual(widget.screen_position_x, left - 1, what)
                self.assertLessEqual(widget.screen_position_x + widget.computed_width, right + 1, what)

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
