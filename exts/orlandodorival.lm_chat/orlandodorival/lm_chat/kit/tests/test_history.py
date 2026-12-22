# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Kit tests of the saved chats: save, reload, list, open, new, delete, quarantine.

They run in a real Kit process (``scripts/run_kit_tests.ps1``), not in pytest. The test
run starts the extension with chat history off (``config/extension.toml``); each test
here turns it on with ``LM_CHAT_STORAGE_PATH`` pointing at a temporary folder, restarts
the extension, and restores both afterwards, so the user's history is never read or
written. The headless logic (``app.sessions``, ``app.history``) is covered by pytest.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TypeVar, cast
from unittest.mock import patch

import carb.settings
import omni.kit.test
from omni import ui
from omni.kit import ui_test

from ...agent.events import AgentEvent, TurnFinished
from ...app.history import QUARANTINE_DIR, STORAGE_PATH_VARIABLE, ChatSession
from ...app.settings import AppSettings, ProviderProfile
from ...domain.errors import ConfigError, ProviderErrorKind
from ...domain.events import Done, FinishReason, StreamError, StreamEvent, TextDelta
from ...domain.messages import Message
from ...providers.base import ProviderConfig, ProviderKind
from ..extension import SAVE_HISTORY_SETTING, DefaultServiceFactory, LMChatExtension, get_extension
from ..window import WINDOW_TITLE, ChatWindow
from .test_smoke import FakeServiceFactory, ScriptedProvider

_T = TypeVar("_T")

_FRAME = f"{WINDOW_TITLE}//Frame/**/CollapsableFrame[*].identifier=='lm_chat_saved_chats'"
_NEW = f"{WINDOW_TITLE}//Frame/**/Button[*].identifier=='lm_chat_new'"
_REFRESH = f"{WINDOW_TITLE}//Frame/**/Button[*].identifier=='lm_chat_refresh'"
_FAKE_KEY = "sk-lmchat-kit-test-placeholder"


def _button(kind: str, session_id: str) -> str:
    return f"{WINDOW_TITLE}//Frame/**/Button[*].identifier=='lm_chat_{kind}_{session_id}'"


def _require(value: _T | None, what: str) -> _T:
    if value is None:
        raise AssertionError(f"missing: {what}")
    return value


def _answer(text: str) -> tuple[StreamEvent, ...]:
    return (TextDelta(text), Done(Message.assistant(text), FinishReason.STOP))


def _window_open(title: str) -> bool:
    """True if a visible workspace window is called ``title``.

    A destroyed window can stay listed for a frame, with no visibility.
    """
    for window in ui.Workspace.get_windows():
        if window.title == title and cast("bool | None", window.visible):
            return True
    return False


async def _restart(extension: LMChatExtension) -> None:
    """Shut the extension down and start it again, as a reload does.

    A few frames pass between the two, as in the smoke test, so omni.ui has removed the
    old window before the new one, with the same title, is created.
    """
    ext_id = extension.ext_id
    extension.on_shutdown()
    await asyncio.wait_for(_require(extension.closing, "release task"), timeout=10)
    await ui_test.human_delay()
    if _window_open(WINDOW_TITLE):
        raise AssertionError("the old LM-Chat window is still open after shutdown")
    extension.on_startup(ext_id)
    await ui_test.human_delay()


class TestSavedChats(omni.kit.test.AsyncTestCase):
    """The window saves and restores chats in a temporary history folder."""

    async def setUp(self) -> None:
        """Turn chat history on, in a new temporary folder, and restart the extension."""
        self._folder = Path(tempfile.mkdtemp(prefix="lm_chat_history_"))
        self._previous = os.environ.get(STORAGE_PATH_VARIABLE)
        os.environ[STORAGE_PATH_VARIABLE] = str(self._folder)
        carb.settings.get_settings().set_bool(SAVE_HISTORY_SETTING, True)
        self._extension = _require(get_extension(), "running extension")
        await _restart(self._extension)
        self.assertIsNotNone(self._extension.controller.sessions)

    async def tearDown(self) -> None:
        """Turn chat history off again, restart, and delete the folder."""
        extension = self._extension
        extension.controller.stop()
        task = extension.controller.task
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)
        carb.settings.get_settings().set_bool(SAVE_HISTORY_SETTING, False)
        if self._previous is None:
            os.environ.pop(STORAGE_PATH_VARIABLE, None)
        else:
            os.environ[STORAGE_PATH_VARIABLE] = self._previous
        await _restart(extension)
        self.assertIsNone(extension.controller.sessions)
        shutil.rmtree(self._folder, ignore_errors=True)

    def _files(self) -> list[Path]:
        return sorted(self._folder.glob("*.json"))

    async def _connect(self, provider: ScriptedProvider) -> None:
        await self._extension.connect(FakeServiceFactory(provider))
        self.assertTrue(self._extension.controller.connected, self._extension.controller.status)

    async def _chat(self, text: str) -> None:
        turn = _require(self._extension.controller.submit(text), "turn task")
        await asyncio.wait_for(turn, timeout=10)

    async def _open_saved_chats(self) -> None:
        ui_test.find(_FRAME).widget.collapsed = False
        await ui_test.human_delay()

    async def test_a_chat_is_saved_and_restored_after_a_reload(self) -> None:
        """A finished turn is written to the folder; a restart shows it again."""
        await self._connect(ScriptedProvider([_answer("Hello back.")]))
        await self._chat("Hello history")
        files = self._files()
        self.assertEqual(len(files), 1)
        self.assertIn("Hello history", files[0].read_text(encoding="utf-8"))

        await _restart(self._extension)
        controller = self._extension.controller
        expected = (Message.user("Hello history"), Message.assistant("Hello back."))
        self.assertEqual(controller.history, expected)
        transcript = self._extension.window.transcript()
        self.assertIn(("user", "Hello history"), transcript)
        self.assertIn(("assistant", "Hello back."), transcript)
        self.assertEqual(self._extension.window.listed_sessions(), (files[0].stem,))

        # The restored chat goes on in the same file.
        await self._connect(ScriptedProvider([_answer("Still here.")]))
        await self._chat("Are you there?")
        self.assertEqual([f.name for f in self._files()], [files[0].name])
        self.assertEqual(len(controller.history), 4)

    async def test_list_open_new_filter_and_delete(self) -> None:
        """The saved-chats list opens, filters and deletes chats; New chat starts an empty one."""
        await self._connect(ScriptedProvider([_answer("A1"), _answer("B1")]))
        await self._chat("First topic")
        await ui_test.find(_NEW).click()
        self.assertEqual(self._extension.controller.history, ())
        self.assertEqual(self._extension.window.transcript(), ())
        await self._chat("Second topic")
        window = self._extension.window
        newer, older = window.listed_sessions()
        await self._open_saved_chats()

        await ui_test.find(_button("open", older)).click()
        self.assertEqual(self._extension.controller.history[0], Message.user("First topic"))
        self.assertIn(("user", "First topic"), window.transcript())

        window.set_session_filter("second")
        await ui_test.human_delay()
        self.assertEqual(window.listed_sessions(), (newer,))
        window.set_session_filter("")
        await ui_test.human_delay()

        await ui_test.find(_button("delete", newer)).click()
        self.assertEqual(len(self._files()), 2)  # nothing is deleted before Confirm
        await ui_test.find(_button("confirm_delete", newer)).click()
        self.assertEqual(window.listed_sessions(), (older,))
        self.assertEqual([f.stem for f in self._files()], [older])
        self.assertEqual(self._extension.controller.history[0], Message.user("First topic"))

        await ui_test.find(_button("delete", older)).click()
        await ui_test.find(_button("confirm_delete", older)).click()
        self.assertEqual(self._files(), [])
        self.assertEqual(self._extension.controller.history, ())  # it was the open chat
        self.assertEqual(window.transcript(), ())

    async def test_chats_cannot_change_while_a_turn_runs(self) -> None:
        """New chat, Open and Delete are refused until the turn ends."""
        await self._connect(ScriptedProvider([_answer("Saved.")]))
        await self._chat("Keep me")
        saved = self._extension.window.listed_sessions()[0]
        provider = ScriptedProvider(hang=True)
        await self._connect(provider)
        controller = self._extension.controller
        turn = _require(controller.submit("This hangs"), "turn task")
        await asyncio.wait_for(provider.started.wait(), timeout=10)

        self.assertFalse(controller.new_chat())
        self.assertFalse(controller.open_session(saved))
        self.assertFalse(controller.delete_session(saved))
        self.assertIn("Stop the running turn", controller.status)
        self.assertEqual(len(self._files()), 1)

        controller.stop()
        await asyncio.gather(turn, return_exceptions=True)
        self.assertEqual(controller.history[-1], Message.assistant("Saved."))  # a stop saves nothing

    async def test_a_corrupt_file_is_quarantined_with_a_notice(self) -> None:
        """A broken file is moved aside at startup; the window shows why and keeps working."""
        (self._folder / "broken.json").write_text("{ not json", encoding="utf-8")
        await _restart(self._extension)

        notices = [text for kind, text in self._extension.window.transcript() if kind == "notice"]
        self.assertEqual(len(notices), 1, notices)
        self.assertIn("could not be read and was moved to", notices[0])
        self.assertEqual(self._files(), [])
        moved = list((self._folder / QUARANTINE_DIR).glob("*.json"))
        self.assertEqual([p.read_text(encoding="utf-8") for p in moved], ["{ not json"])
        self.assertIn(moved[0].name, notices[0])

        await self._connect(ScriptedProvider([_answer("Works.")]))
        await self._chat("Still working?")
        self.assertEqual(len(self._files()), 1)

        # A file that breaks while the window runs is caught when it is opened.
        broken = self._files()[0]
        await ui_test.find(_NEW).click()
        broken.write_text("[]", encoding="utf-8")
        self.assertFalse(self._extension.controller.open_session(broken.stem))
        self.assertIn("moved to", self._extension.window.transcript()[-1][1])
        self.assertEqual(self._extension.window.listed_sessions(), ())

    async def test_a_lone_surrogate_never_stops_the_window(self) -> None:
        """Half a surrogate pair in a saved chat is shown escaped at startup, and when streamed."""
        half = "half \ud83d"
        messages = [
            {"role": "user", "content": half},
            {"role": "assistant", "content": half, "tool_calls": [{"id": "c1", "name": half}]},
            {
                "role": "tool",
                "content": "",
                "tool_result": {"call_id": "c1", "tool_name": half, "content": half, "trusted": False},
            },
        ]
        data = {"schema_version": 2, "title": half, "messages": messages}
        (self._folder / "half.json").write_text(json.dumps(data), encoding="utf-8")
        await _restart(self._extension)  # raised TypeError in on_startup before the fix

        window = self._extension.window
        for kind in ("user", "assistant", "untrusted"):
            self.assertIn((kind, "half \\ud83d"), window.transcript())
        await self._open_saved_chats()
        await ui_test.find(_NEW).click()
        self.assertEqual(window.transcript(), ())
        row = ui_test.find(_button("open", "half"))
        self.assertTrue(row.widget.text.startswith("half \\ud83d ("), row.widget.text)
        await row.click()
        self.assertEqual(self._extension.controller.history[0], Message.user(half))

        # Two deltas bring the halves of one character; then one half stays alone.
        answer = "\ud83d\ude00 \ud83d"
        deltas = (TextDelta("\ud83d"), TextDelta("\ude00 "), TextDelta("\ud83d"))
        done = Done(Message.assistant(answer), FinishReason.STOP)
        await self._connect(ScriptedProvider([(*deltas, done)]))
        await self._chat("Go on")
        self.assertIn(("assistant", "\U0001f600 \\ud83d"), window.transcript())
        self.assertEqual(self._extension.controller.history[-1], Message.assistant(answer))

    async def test_a_chat_the_view_cannot_show_does_not_stop_startup(self) -> None:
        """An error while the restored chat is rendered becomes a notice."""
        text = '{"schema_version": 2, "title": "T", "messages": [{"role": "user", "content": "hi"}]}'
        (self._folder / "one.json").write_text(text, encoding="utf-8")

        # A function, not side_effect: a mock keeps the exception, whose traceback keeps the window.
        def refuse(_view: ChatWindow, _messages: Sequence[Message]) -> None:
            raise TypeError("refused")

        logger = logging.getLogger(ChatWindow.__module__)
        logger.disabled = True  # the traceback is expected; Kit fails tests that log errors
        try:
            with patch.object(ChatWindow, "show_messages", refuse):
                await _restart(self._extension)
        finally:
            logger.disabled = False
        kinds = dict(self._extension.window.transcript())
        self.assertIn("could not be shown", kinds["notice"])
        self.assertEqual(self._extension.window.listed_sessions(), ("one",))

    async def test_a_turn_that_ends_with_a_provider_error_is_not_saved(self) -> None:
        """It stays in the open chat; the next turn that ends well saves both."""
        error = StreamError(ProviderErrorKind.SERVER, "Down.")
        await self._connect(ScriptedProvider([(error,), _answer("Back.")]))
        await self._chat("First try")
        self.assertEqual(self._files(), [])
        self.assertEqual(self._extension.controller.history, (Message.user("First try"),))
        await self._chat("Second try")
        self.assertEqual(len(self._files()), 1)
        saved = self._files()[0].read_text(encoding="utf-8")
        self.assertIn("First try", saved)
        self.assertIn("Back.", saved)

    async def _fail_a_turn(self) -> tuple[Message, ...]:
        """One saved turn, then one a provider error ends; returns the three messages."""
        error = StreamError(ProviderErrorKind.SERVER, "Down.")
        await self._connect(ScriptedProvider([_answer("Saved."), (error,)]))
        await self._chat("First")
        await self._chat("Failed")
        messages = (Message.user("First"), Message.assistant("Saved."), Message.user("Failed"))
        self.assertEqual(self._extension.controller.history, messages)
        current = _require(self._extension.controller.sessions, "sessions").current.id
        saved = (self._folder / f"{current}.json").read_text(encoding="utf-8")
        self.assertNotIn("Failed", saved)
        return messages

    async def test_opening_the_open_chat_or_refresh_keeps_an_unsaved_turn(self) -> None:
        """A click on the chat that is already open, or Refresh, changes nothing on screen."""
        messages = await self._fail_a_turn()
        window = self._extension.window
        before = window.transcript()
        await self._open_saved_chats()
        await ui_test.find(_button("open", window.listed_sessions()[0])).click()
        self.assertEqual(self._extension.controller.history, messages)
        await ui_test.find(_REFRESH).click()
        self.assertEqual(self._extension.controller.history, messages)
        self.assertEqual(window.transcript(), before)

    async def test_leaving_a_chat_saves_its_unsaved_turn(self) -> None:
        """New chat, and opening another chat, save it first; deleting another chat keeps it."""
        controller, window = self._extension.controller, self._extension.window
        messages = await self._fail_a_turn()
        first = window.listed_sessions()[0]
        await ui_test.find(_NEW).click()
        self.assertEqual(controller.history, ())
        self.assertTrue(controller.open_session(first))
        self.assertEqual(controller.history, messages)

        self.assertTrue(controller.new_chat())
        messages = await self._fail_a_turn()
        second = next(i for i in window.listed_sessions() if i != first)
        self.assertTrue(controller.open_session(first))
        self.assertTrue(controller.open_session(second))
        self.assertEqual(controller.history, messages)

        error = StreamError(ProviderErrorKind.SERVER, "Down.")
        await self._connect(ScriptedProvider([(error,)]))
        await self._chat("Failed again")
        self.assertTrue(controller.delete_session(first))
        self.assertEqual(controller.history, (*messages, Message.user("Failed again")))

    async def test_a_chat_that_cannot_be_saved_is_not_left_silently(self) -> None:
        """The first New chat is refused with a notice; the second one discards."""
        messages = await self._fail_a_turn()
        controller = self._extension.controller
        store = _require(controller.sessions, "sessions").store

        def fail(_session: ChatSession) -> None:
            raise ConfigError("disk full")

        with patch.object(store, "save", fail):
            self.assertFalse(controller.new_chat())
            self.assertEqual(controller.history, messages)
            notices = [text for kind, text in self._extension.window.transcript() if kind == "notice"]
            self.assertIn("disk full", notices[-2])
            self.assertIn("Repeat to discard", notices[-1])
            self.assertTrue(controller.new_chat())
        self.assertEqual(controller.history, ())

    async def test_a_turn_is_saved_even_if_its_end_cannot_be_shown(self) -> None:
        """The file is written before the final event is rendered."""
        await self._connect(ScriptedProvider([_answer("Kept.")]))
        window = self._extension.window
        show = window.show_event

        def refuse_the_end(event: AgentEvent) -> None:
            if isinstance(event, TurnFinished):
                raise TypeError("refused")
            show(event)

        logger = logging.getLogger(ChatWindow.__module__)
        logger.disabled = True  # the traceback is expected; Kit fails tests that log errors
        try:
            with patch.object(window, "show_event", refuse_the_end):
                await self._chat("Save me")
        finally:
            logger.disabled = False
        self.assertIn("Kept.", self._files()[0].read_text(encoding="utf-8"))

    async def test_api_keys_are_never_written(self) -> None:
        """The real agent graph with an API key in its settings saves no trace of it."""
        provider = ScriptedProvider([_answer("No secrets here.")])
        config = ProviderConfig(ProviderKind.OPENAI_COMPAT, "http://127.0.0.1:9/v1", api_key=_FAKE_KEY)
        settings = AppSettings((ProviderProfile("Test", config, default_model="fake-model"),), "Test")
        factory = DefaultServiceFactory(settings=settings, provider_factory=lambda _config: provider)
        await self._extension.connect(factory)
        self.assertTrue(self._extension.controller.connected, self._extension.controller.status)
        await self._chat("Say something")
        files = self._files()
        self.assertEqual(len(files), 1)
        self.assertNotIn(_FAKE_KEY, files[0].read_text(encoding="utf-8"))

    async def test_refresh_lists_chats_saved_elsewhere(self) -> None:
        """Refresh re-reads the folder."""
        await self._open_saved_chats()
        self.assertEqual(self._extension.window.listed_sessions(), ())
        other = self._folder / "other_instance.json"
        other.write_text('{"schema_version": 2, "title": "From elsewhere", "messages": []}', encoding="utf-8")
        await ui_test.find(_REFRESH).click()
        self.assertEqual(self._extension.window.listed_sessions(), ("other_instance",))
