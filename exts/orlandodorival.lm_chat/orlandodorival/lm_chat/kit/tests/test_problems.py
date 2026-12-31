# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Kit tests of the cards about what went wrong (LMCHAT-133): that they are drawn, and that the buttons work.

They run in a real Kit process (``scripts/run_kit_tests.ps1``), not in pytest. What a card says, when it is
there and what is sent again is in ``app.problems`` and ``app.chat``, which pytest covers. As in
``test_window.py``, most tests draw a window of their own, next to the one of the extension.
"""

from __future__ import annotations

import asyncio
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import omni.kit.test
from omni import ui
from omni.kit import ui_test

from ...agent.approval import ApprovalDecision, ApprovalGate, ApprovalRequest
from ...app.chat import ChatController
from ...app.panel_state import Tab
from ...app.problems import ModelServer, Problem, Retry
from ...app.settings_panel import SettingsController
from ...domain.errors import ProviderErrorKind
from ...domain.events import StreamError
from ...domain.messages import Message, ToolCall
from ...domain.tools import ToolEffect
from ...tools.base import Tool
from .. import window as window_module
from ..extension import get_extension
from ..window import WINDOW_TITLE, ChatWindow
from .test_smoke import (
    FakeServiceFactory,
    LateProvider,
    RecordingTool,
    ScriptedProvider,
    _text_round,  # pyright: ignore[reportPrivateUsage]
    _tool_round,  # pyright: ignore[reportPrivateUsage]
    _wait_until,  # pyright: ignore[reportPrivateUsage]
)

_TITLE = "LM Chat, a window with problems"
_NARROW = 320
_SERVER = ModelServer("localhost:1234", "gemma-4-12b")
_LOST = StreamError(ProviderErrorKind.NETWORK, "cannot reach localhost:1234 (ClientConnectorError)")
_LONG = (
    "skipped: the program is not there ## and this is a long text that has to wrap in a narrow window. " * 4
)


def _path(kind: str, identifier: str, title: str = _TITLE) -> str:
    return f"{title}//Frame/**/{kind}[*].identifier=='{identifier}'"


_TRY_AGAIN = _path("Button", "lm_chat_try_again")
_OPEN_SETTINGS = _path("Button", "lm_chat_open_settings")
_DETAILS = _path("CollapsableFrame", "lm_chat_problem_fold")
_CARD = _path("ZStack", "lm_chat_problem")
_SCROLL = _path("ScrollingFrame", "lm_chat_transcript_scroll")


class _YesGate(ApprovalGate):
    """Approves everything, with no prompt."""

    async def request(self, request: ApprovalRequest) -> ApprovalDecision:
        """See ``ApprovalGate.request``."""
        return ApprovalDecision.APPROVED


def _widgets(path: str) -> list[Any]:
    return [found.widget for found in ui_test.find_all(path)]


def _texts(identifier: str, title: str = _TITLE) -> list[str]:
    """The texts of the labels with ``identifier``, from top to bottom."""
    return [str(label.text) for label in _widgets(_path("Label", identifier, title))]


class TestProblemCards(omni.kit.test.AsyncTestCase):
    """A chat window that is not the one of the extension, with a scripted model."""

    async def setUp(self) -> None:
        """Draw the window, with settings of its own for "Open settings"."""
        folder = tempfile.TemporaryDirectory(prefix="lmchat_problems_")
        self.addCleanup(folder.cleanup)
        self._controller = ChatController()
        self._settings = SettingsController(settings_path=Path(folder.name) / "settings.json", environ={})
        with patch.object(window_module, "WINDOW_TITLE", _TITLE):
            self._window = ChatWindow(self._controller, settings=self._settings)
        self._window.show()
        await ui_test.human_delay(10)

    async def tearDown(self) -> None:
        """Close the window."""
        self._controller.stop()
        task = self._controller.task
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)
        self._controller.close()
        self._settings.close()
        self._window.destroy()
        await ui_test.human_delay()

    async def _connect(self, provider: ScriptedProvider, tools: Sequence[Tool] = ()) -> None:
        services = await FakeServiceFactory(provider, tools).build(_YesGate())
        self._controller.attach(services.loop, "LM Studio: gemma-4-12b", server=_SERVER)

    async def _chat(self, text: str) -> None:
        task = self._controller.submit(text)
        assert task is not None  # noqa: S101 - for the type checker
        await asyncio.wait_for(task, timeout=10)
        await ui_test.human_delay(10)

    async def _click_try_again(self) -> None:
        """Click, and wait for the turn that it starts."""
        before = self._controller.task
        await ui_test.find(_TRY_AGAIN).click()
        self.assertTrue(await _wait_until(lambda: self._controller.task is not before))
        await asyncio.wait_for(cast("asyncio.Task[None]", self._controller.task), timeout=10)
        await ui_test.human_delay(10)

    async def test_a_failed_turn_is_a_card_and_try_again_sends_it(self) -> None:
        """One sentence, the details folded, the way to the settings, and the same message again.

        The failed turn had nothing else, so the message is in the chat once, without the error.
        """
        provider = ScriptedProvider([[_LOST], _text_round("Here I am.")])
        await self._connect(provider)
        await self._chat("Are you there?")
        (said,) = _texts("lm_chat_problem_text")
        self.assertIn("localhost:1234", said)
        self.assertEqual(_texts("lm_chat_problem_note"), [])
        fold = ui_test.find(_DETAILS)
        self.assertTrue(fold.widget.collapsed)
        self.assertNotIn(_LOST.message, "".join(text for _, text in self._window.transcript()))

        await ui_test.find(_OPEN_SETTINGS).click()
        await ui_test.human_delay(10)
        self.assertTrue(self._window.settings_shown())
        self.assertIs(self._settings.state.tab, Tab.MODEL)
        self._window.close_settings()
        await ui_test.human_delay(10)
        self._window.set_prompt_text("half a sentence")
        await self._click_try_again()
        self.assertEqual(provider.requests[1].messages[-1], Message.user("Are you there?"))
        history = (Message.user("Are you there?"), Message.assistant("Here I am."))
        self.assertEqual(self._controller.history, history)
        self.assertEqual(self._window.prompt_text(), "half a sentence")
        self.assertEqual(_texts("lm_chat_problem_text"), [])
        self.assertIsNone(ui_test.find(_TRY_AGAIN))
        chat = self._window.transcript()
        self.assertEqual([text for kind, text in chat if kind == "user"], ["Are you there?"])
        self.assertEqual(chat[-1], ("assistant", "Here I am."))
        self.assertNotIn("error", [kind for kind, _ in chat])

    async def test_the_details_unfold(self) -> None:
        """They are whole, and "##" hides nothing."""
        self._window.show_problems([Problem("It failed.", _LONG, None, Retry.MESSAGE)])
        await ui_test.human_delay(10)
        self.assertIsNone(ui_test.find(_OPEN_SETTINGS))  # no setting can help
        await ui_test.find(_DETAILS).click()
        await ui_test.human_delay(10)
        self.assertFalse(ui_test.find(_DETAILS).widget.collapsed)
        label = ui_test.find(_path("Label", "lm_chat_problem_detail")).widget
        self.assertEqual(label.text, _LONG)
        self.assertFalse(label.hide_text_after_hash)
        self.assertGreater(label.computed_height, 20)

    async def test_a_change_is_not_made_twice(self) -> None:
        """The card says that the stage changed, and the model hears it with the message."""
        call = ToolCall("c1", "apply_scene_ops", '{"ops": []}')
        tool = RecordingTool(call.name, ToolEffect.WRITE, output="applied 1 op(s)")
        provider = ScriptedProvider([_tool_round(call), [_LOST], _text_round("Done.")])
        await self._connect(provider, [tool])
        await self._chat("Make a cube")
        (note,) = _texts("lm_chat_problem_note")
        self.assertIn("had already changed the stage", note)
        await self._click_try_again()
        self.assertEqual(len(tool.runs), 1)
        self.assertIn("- apply_scene_ops: applied 1 op(s)", provider.requests[-1].messages[-1].content)
        self.assertEqual(self._controller.history[-2], Message.user("Make a cube"))
        entry = ("error", f"Provider error (network): {_LOST.message}")
        self.assertIn(entry, self._window.transcript())  # that turn stays, with what its card said

    async def test_two_cards_in_a_narrow_window(self) -> None:
        """Nothing is cut, and the last card is in sight."""
        self._window.show_messages([Message.user(_LONG), Message.assistant(_LONG)] * 3)
        handle = ui.Workspace.get_window(_TITLE)
        handle.width = _NARROW
        problems = [
            Problem(_LONG, "detail", Tab.MODEL, Retry.MESSAGE, note=_LONG),
            Problem("The MCP server did not start.", "detail", Tab.MCP, Retry.CONNECTION),
        ]
        self._window.show_problems(problems)
        await ui_test.human_delay(20)
        left, right = handle.position_x, handle.position_x + handle.width
        widgets = [*_widgets(_CARD), *_widgets(_TRY_AGAIN), *_widgets(_OPEN_SETTINGS)]
        self.assertEqual(len(widgets), 3 * 2)
        for widget in widgets:
            self.assertGreaterEqual(widget.screen_position_x, left - 1, widget.identifier)
            self.assertLessEqual(
                widget.screen_position_x + widget.computed_width, right + 1, widget.identifier
            )
        self._assert_in_sight(_widgets(_CARD)[-1])

        scroll = ui_test.find(_SCROLL).widget
        end = scroll.scroll_y_max
        height = sum(card.computed_height for card in _widgets(_CARD))
        self._window.show_problems([])
        await ui_test.human_delay(10)
        self.assertEqual(_widgets(_CARD), [])
        self.assertLessEqual(scroll.scroll_y_max, end - height)  # they leave no room behind

    def _assert_in_sight(self, widget: Any) -> None:  # noqa: ANN401 - omni has no stubs
        """All of ``widget`` is in the part of the chat that can be seen."""
        scroll = ui_test.find(_SCROLL).widget
        self.assertGreater(widget.computed_height, 0)
        self.assertGreaterEqual(widget.screen_position_y, scroll.screen_position_y - 1)
        bottom = scroll.screen_position_y + scroll.computed_height
        self.assertLessEqual(widget.screen_position_y + widget.computed_height, bottom + 1)

    async def test_a_card_stays_in_sight_when_something_takes_room_from_the_chat(self) -> None:
        """LMCHAT-167: the list of saved chats went over it, with the button that helps."""
        self._window.show_messages([Message.user(_LONG), Message.assistant(_LONG)] * 3)
        self._window.show_problems([Problem(_LONG[:200], "detail", Tab.MODEL, Retry.SERVER)])
        await ui_test.human_delay(20)
        scroll = ui_test.find(_SCROLL).widget
        room = scroll.computed_height
        for shown in (True, False):
            self._window.show_discard_offer(_LONG if shown else "")
            await ui_test.human_delay(20)
            self.assertEqual(scroll.computed_height < room, shown)
            self._assert_in_sight(_widgets(_CARD)[0])
            self._assert_in_sight(_widgets(_TRY_AGAIN)[0])
        self._window.set_status(_LONG)
        await ui_test.human_delay(20)
        self.assertLess(scroll.computed_height, room)
        self._assert_in_sight(_widgets(_CARD)[0])

        scroll.scroll_y = 0  # the user reads something above, so nothing may move
        await ui_test.human_delay(10)
        self._window.set_status("Ready")
        self._window.show_discard_offer(_LONG)
        await ui_test.human_delay(20)
        self.assertEqual(scroll.scroll_y, 0)

    async def test_an_empty_chat_has_no_room_of_the_one_before(self) -> None:
        """LMCHAT-167: after New, the chat could still go down as far, and a card was far above.

        It needs a card that came and went. Until one comes, omni.ui does count what is empty.
        """
        self._window.show_problems([Problem("Nobody answered.", "detail", Tab.MODEL, Retry.SERVER)])
        await ui_test.human_delay(10)
        self._window.show_problems([])
        self._window.show_messages([Message.user(_LONG), Message.assistant(_LONG)] * 6)
        await ui_test.human_delay(20)
        scroll = ui_test.find(_SCROLL).widget
        self.assertGreater(scroll.scroll_y_max, 0)
        self._window.show_messages([])
        await ui_test.human_delay(10)
        self.assertLessEqual(ui_test.find(_SCROLL).widget.scroll_y_max, 1)
        self._window.show_problems([Problem(_LONG[:200], "detail", Tab.MODEL, Retry.SERVER)])
        await ui_test.human_delay(20)
        self._assert_in_sight(_widgets(_CARD)[0])

    async def test_a_card_that_was_there_before_new_is_in_sight_after_it(self) -> None:
        """LMCHAT-167: the server is still off after New. The card is all that the chat has, at its top."""
        problem = Problem(_LONG[:200], "detail", Tab.MODEL, Retry.SERVER)
        self._window.show_messages([Message.user(_LONG), Message.assistant(_LONG)] * 20)
        self._window.show_problems([problem])
        await ui_test.human_delay(20)
        self.assertGreater(ui_test.find(_SCROLL).widget.scroll_y_max, 1000)
        await ui_test.find(_path("Button", "lm_chat_new")).click()
        await ui_test.human_delay(30)
        self.assertEqual(self._window.transcript(), ())
        self.assertLessEqual(ui_test.find(_SCROLL).widget.scroll_y_max, 1)
        self.assertEqual(_texts("lm_chat_problem_text"), [problem.text])
        self._assert_in_sight(_widgets(_CARD)[0])
        self._assert_in_sight(_widgets(_TRY_AGAIN)[0])

    async def test_the_buttons_of_a_card_stay_in_sight(self) -> None:
        """When it comes up in a narrow window, when its details unfold, and when the window changes."""
        self._window.show_messages([Message.user(_LONG), Message.assistant(_LONG)] * 3)
        handle = ui.Workspace.get_window(_TITLE)
        handle.width = _NARROW
        await ui_test.human_delay(20)
        self._window.show_problems([Problem(_LONG[:200], _LONG[:120], Tab.MODEL, Retry.MESSAGE)])
        await ui_test.human_delay(20)
        self._assert_in_sight(ui_test.find(_CARD).widget)
        self._assert_in_sight(ui_test.find(_TRY_AGAIN).widget)
        await ui_test.find(_DETAILS).click()
        await ui_test.human_delay(20)
        self.assertFalse(ui_test.find(_DETAILS).widget.collapsed)
        self._assert_in_sight(ui_test.find(_CARD).widget)
        for width in (600, 450, _NARROW):
            handle.width = width
            await ui_test.human_delay(20)
            self._assert_in_sight(ui_test.find(_CARD).widget)

        scroll = ui_test.find(_SCROLL).widget
        scroll.scroll_y = 0
        await ui_test.human_delay(20)
        handle.width = 450
        await ui_test.human_delay(20)
        self.assertAlmostEqual(scroll.scroll_y, 0, delta=1)  # the user reads what is above

    async def test_a_card_that_comes_behind_the_settings_is_in_sight_after_them(self) -> None:
        """As when the user applies a server that does not answer, and goes back to a long chat."""
        self._window.show_messages([Message.user(_LONG), Message.assistant(_LONG)] * 6)
        await ui_test.human_delay(20)
        self._window.open_settings(Tab.MODEL)
        await ui_test.human_delay(20)
        self._window.show_problems([Problem("No server.", "detail", Tab.MODEL, Retry.CONNECTION)])
        await ui_test.human_delay(20)
        self._window.close_settings()
        await ui_test.human_delay(20)
        self._assert_in_sight(ui_test.find(_CARD).widget)
        self._assert_in_sight(ui_test.find(_TRY_AGAIN).widget)

    async def test_no_server_in_the_window_of_the_extension(self) -> None:
        """The message is back in the prompt. "Try again" sends it once the server is there."""
        extension = get_extension()
        assert extension is not None  # noqa: S101 - for the type checker
        extension.window.show()
        self.assertTrue(extension.controller.new_chat())  # another test can have left a turn that failed
        extension.window.set_prompt_text("")
        provider = LateProvider([_text_round("Here I am.")])
        await extension.connect(provider.factory())
        await ui_test.human_delay(10)
        (said,) = _texts("lm_chat_problem_text", WINDOW_TITLE)
        self.assertIn("127.0.0.1:9", said)
        turn = extension.controller.submit("Are you there?")
        await asyncio.wait_for(cast("asyncio.Task[None]", turn), timeout=10)
        self.assertEqual(extension.window.prompt_text(), "Are you there?")

        provider.up = True
        await ui_test.find(_path("Button", "lm_chat_try_again", WINDOW_TITLE)).click()
        self.assertTrue(await _wait_until(lambda: extension.controller.task is not turn))
        await asyncio.wait_for(cast("asyncio.Task[None]", extension.controller.task), timeout=10)
        await ui_test.human_delay(10)
        self.assertEqual(extension.window.prompt_text(), "")
        self.assertEqual(extension.controller.history[-1], Message.assistant("Here I am."))
        self.assertEqual(_texts("lm_chat_problem_text", WINDOW_TITLE), [])
