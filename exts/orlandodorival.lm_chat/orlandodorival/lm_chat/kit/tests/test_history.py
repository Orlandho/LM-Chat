# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Kit tests of the saved chats: save, reload, list, open, new, delete, quarantine.

They run in a real Kit process (``scripts/run_kit_tests.ps1``), not in pytest. The test
run starts the extension with chat history off (``config/extension.toml``); each test
here turns it on with ``LM_CHAT_STORAGE_PATH`` pointing at a temporary folder, restarts
the extension, and restores both afterwards, so the user's history is never read or
written. ``LM_CHAT_SETTINGS_PATH`` points at another one, because ``save_history`` of the user's
settings file has a say too. The headless logic (``app.sessions``, ``app.history``) is covered by pytest.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import tempfile
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, Generator, Sequence
from contextlib import AbstractContextManager, contextmanager
from functools import partial
from pathlib import Path
from typing import TypeVar, cast
from unittest.mock import patch

import carb.settings
import omni.kit.app
import omni.kit.test
from omni import ui
from omni.kit import ui_test

from ...agent.approval import ApprovalDecision
from ...agent.events import (
    UNFINISHED_TEXT,
    UNSENT_TEXT,
    AgentEvent,
    ToolCallFinished,
    ToolCallStarted,
    TurnFinished,
)
from ...agent.tool_calling_loop import ToolCallingAgentLoop
from ...app import chat as chat_module
from ...app.chat import IMPORT_NOTE, ChatController
from ...app.history import EXPORTS_DIR, QUARANTINE_DIR, STORAGE_PATH_VARIABLE, ChatSession, HistoryStore
from ...app.sessions import SessionManager
from ...app.settings import SETTINGS_PATH_VARIABLE, AppSettings, ProviderProfile
from ...domain.errors import ConfigError, ProviderErrorKind
from ...domain.events import Done, FinishReason, StreamError, StreamEvent, TextDelta, ToolCallDelta
from ...domain.messages import Message, Role, ToolCall
from ...domain.tools import ToolEffect
from ...providers.base import ProviderConfig, ProviderKind
from ...tools.base import Tool
from .. import _transcript
from ..extension import SAVE_HISTORY_SETTING, DefaultServiceFactory, LMChatExtension, get_extension
from ..window import WINDOW_TITLE, ChatWindow
from .test_smoke import FakeServiceFactory, RecordingTool, ScriptedProvider

_T = TypeVar("_T")

_CHATS = f"{WINDOW_TITLE}//Frame/**/Button[*].identifier=='lm_chat_chats'"
_NEW = f"{WINDOW_TITLE}//Frame/**/Button[*].identifier=='lm_chat_new'"
_REFRESH = f"{WINDOW_TITLE}//Frame/**/Button[*].identifier=='lm_chat_refresh'"
_SEND = f"{WINDOW_TITLE}//Frame/**/Button[*].identifier=='lm_chat_send'"
_EXPORT = f"{WINDOW_TITLE}//Frame/**/Button[*].identifier=='lm_chat_export'"
_EXPORTED = f"{WINDOW_TITLE}//Frame/**/StringField[*].identifier=='lm_chat_exported'"
_OPEN_FOLDER = f"{WINDOW_TITLE}//Frame/**/Button[*].identifier=='lm_chat_open_folder'"
_IMPORT = f"{WINDOW_TITLE}//Frame/**/Button[*].identifier=='lm_chat_import'"
_IMPORT_FILE = f"{WINDOW_TITLE}//Frame/**/Button[*].identifier=='lm_chat_import_file'"
_DISCARD = f"{WINDOW_TITLE}//Frame/**/Button[*].identifier=='lm_chat_discard'"
_KEEP = f"{WINDOW_TITLE}//Frame/**/Button[*].identifier=='lm_chat_keep'"
_FAKE_KEY = "sk-lmchat-kit-test-placeholder"
_VARIABLES = (STORAGE_PATH_VARIABLE, SETTINGS_PATH_VARIABLE)


def _button(kind: str, session_id: str) -> str:
    return f"{WINDOW_TITLE}//Frame/**/Button[*].identifier=='lm_chat_{kind}_{session_id}'"


def _require(value: _T | None, what: str) -> _T:
    if value is None:
        raise AssertionError(f"missing: {what}")
    return value


def _answer(text: str) -> tuple[StreamEvent, ...]:
    return (TextDelta(text), Done(Message.assistant(text), FinishReason.STOP))


async def _crash(*_args: object) -> AsyncIterator[AgentEvent]:
    """Stands in for ``AgentLoop.run_turn``: a bug before the first event."""
    raise RuntimeError("bug")
    yield  # makes this an async generator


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
    still_open = _window_open(WINDOW_TITLE)
    extension.on_startup(ext_id)  # also if this test fails: the next ones need it
    await ui_test.human_delay()
    if still_open:
        raise AssertionError("the old LM-Chat window is still open after shutdown")


class TestSavedChats(omni.kit.test.AsyncTestCase):
    """The window saves and restores chats in a temporary history folder."""

    async def setUp(self) -> None:
        """Turn chat history on, in a new temporary folder, and restart the extension."""
        self._folder = Path(tempfile.mkdtemp(prefix="lm_chat_history_"))
        self._settings_folder = Path(tempfile.mkdtemp(prefix="lm_chat_settings_"))
        self._previous = {name: os.environ.get(name) for name in _VARIABLES}
        os.environ[STORAGE_PATH_VARIABLE] = str(self._folder)
        os.environ[SETTINGS_PATH_VARIABLE] = str(self._settings_folder / "settings.json")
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
        for name, value in self._previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        await _restart(extension)
        self.assertIsNone(extension.controller.sessions)
        shutil.rmtree(self._folder, ignore_errors=True)
        shutil.rmtree(self._settings_folder, ignore_errors=True)

    def _files(self) -> list[Path]:
        """The chat files, those of 2.0 (``.json``) included."""
        return sorted(p for p in self._folder.iterdir() if p.suffix in (".json", ".jsonl"))

    async def _connect(self, provider: ScriptedProvider, tools: Sequence[Tool] = ()) -> None:
        await self._extension.connect(FakeServiceFactory(provider, tools))
        self.assertTrue(self._extension.controller.connected, self._extension.controller.status)

    async def _chat(self, text: str) -> None:
        turn = _require(self._extension.controller.submit(text), "turn task")
        await asyncio.wait_for(turn, timeout=10)

    async def _open_saved_chats(self) -> None:
        self.assertFalse(self._extension.window.saved_chats_shown())
        await ui_test.find(_CHATS).click()
        await ui_test.human_delay()
        self.assertTrue(self._extension.window.saved_chats_shown())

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

    async def test_the_settings_file_can_turn_the_saved_chats_off_too(self) -> None:
        """``save_history`` ``false``: no list of chats, and a finished turn writes no file."""
        settings = self._settings_folder / "settings.json"
        settings.write_text('{"save_history": false}', encoding="utf-8")
        await _restart(self._extension)
        self.assertIsNone(self._extension.controller.sessions)
        self.assertIsNone(ui_test.find(_CHATS))
        await self._connect(ScriptedProvider([_answer("Hello back.")]))
        await self._chat("Hello")
        self.assertEqual(self._files(), [])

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

    async def test_another_chat_ends_the_session_approval(self) -> None:
        """Opening a saved chat and deleting the open one both ask again before the next edit."""
        call = ToolCall("c1", "apply_scene_ops", '{"ops": []}')
        delta = ToolCallDelta(0, call.id, call.name, call.arguments_json)
        edit = (delta, Done(Message.assistant(tool_calls=(call,)), FinishReason.TOOL_CALLS))
        provider = ScriptedProvider([_answer("A1"), edit, _answer("B1"), edit, _answer("A2")])
        tool = RecordingTool(call.name, ToolEffect.WRITE)
        extension = self._extension
        await extension.connect(FakeServiceFactory(provider, (tool,)))
        await self._chat("First topic")
        older = extension.window.listed_sessions()[0]
        await ui_test.find(_NEW).click()

        async def edit_and_opt_in(text: str) -> None:
            turn = _require(extension.controller.submit(text), "turn task")
            for _ in range(100):
                if extension.approval.pending is not None:
                    break
                await ui_test.human_delay()
            extension.approval.answer(ApprovalDecision.APPROVED, remember=True)
            await asyncio.wait_for(turn, timeout=10)
            self.assertTrue(extension.window.session_approval_shown())

        await edit_and_opt_in("Second topic")
        self.assertTrue(extension.controller.open_session(extension.window.listed_sessions()[0]))
        self.assertTrue(extension.approval.remembers_writes)  # it is the open chat
        self.assertTrue(extension.controller.open_session(older))
        self.assertFalse(extension.approval.remembers_writes)
        self.assertFalse(extension.window.session_approval_shown())

        await edit_and_opt_in("Go on")
        self.assertTrue(extension.controller.delete_session(older))
        self.assertFalse(extension.approval.remembers_writes)
        self.assertFalse(extension.window.session_approval_shown())

    async def test_a_chat_is_exported_and_imported_with_the_buttons(self) -> None:
        """Export shows the path of the file, and Import adds its chat as another one and opens it."""
        await self._connect(ScriptedProvider([_answer("A1")]))
        await self._chat("Make a table")
        window, controller = self._extension.window, self._extension.controller
        await self._open_saved_chats()
        self.assertEqual(window.exported_path(), "")
        await ui_test.find(_EXPORT).click()
        await ui_test.human_delay()
        (file,) = (self._folder / EXPORTS_DIR).iterdir()
        self.assertEqual(window.exported_path(), str(file))
        self.assertIn(str(file), window.transcript()[-1][1])
        self.assertEqual(ui_test.find(_EXPORTED).widget.model.get_value_as_string(), str(file))
        with patch.object(chat_module, "show_folder", return_value=True) as show_folder:
            await ui_test.find(_OPEN_FOLDER).click()
        show_folder.assert_called_once_with(file.parent)

        (exported,) = window.listed_sessions()
        self.assertFalse(window.import_shown())
        await ui_test.find(_IMPORT).click()
        await ui_test.human_delay()
        self.assertTrue(window.import_shown())
        window.set_import_path(f'"{file}"')  # as Windows copies a path
        await ui_test.find(_IMPORT_FILE).click()
        await ui_test.human_delay()
        self.assertFalse(window.import_shown())
        self.assertEqual(len(window.listed_sessions()), 2)
        imported = _require(controller.sessions, "saved chats").current.id
        self.assertNotEqual(imported, exported)
        self.assertIn(imported, window.listed_sessions())
        self.assertEqual(controller.history, (Message.user("Make a table"), Message.assistant("A1")))
        self.assertEqual(window.transcript()[-1], ("notice", IMPORT_NOTE))

    async def test_a_file_that_is_no_chat_is_not_imported(self) -> None:
        """A notice says why, and the path stays there to correct it."""
        file = self._settings_folder / "package.json"
        file.write_text('{"name": "web"}', encoding="utf-8")
        window = self._extension.window
        await self._open_saved_chats()
        await ui_test.find(_IMPORT).click()
        await ui_test.human_delay()
        window.set_import_path(str(file))
        await ui_test.find(_IMPORT_FILE).click()
        await ui_test.human_delay()
        problem = "No chat was imported. package.json: it is not a chat of LM Chat."
        self.assertIn(("notice", problem), window.transcript())
        self.assertTrue(window.import_shown())
        self.assertEqual(window.import_path(), str(file))
        self.assertEqual(window.listed_sessions(), ())
        self.assertEqual(self._files(), [])

        await ui_test.find(_IMPORT).click()  # a second click takes the question away
        await ui_test.human_delay()
        self.assertFalse(window.import_shown())
        self.assertEqual(window.import_path(), "")

    async def test_chats_cannot_change_while_a_turn_runs(self) -> None:
        """New chat, Open, Delete, Export and Import are refused until the turn ends."""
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
        self.assertIsNone(controller.export_chat())
        self.assertFalse(controller.import_chat(str(self._files()[0])))
        self.assertIn("Stop the running turn", controller.status)
        self.assertEqual(len(self._files()), 1)

        controller.stop()
        await asyncio.gather(turn, return_exceptions=True)
        # A stop before any change saves nothing.
        self.assertEqual(controller.history[-1], Message.assistant("Saved."))

    async def test_a_corrupt_file_is_quarantined_with_a_notice(self) -> None:
        """A broken file is moved aside at startup; the window shows why and keeps working."""
        # A damaged file is moved only if its name is one that LM Chat gives: another one can be of anybody.
        (self._folder / f"{'d' * 32}.json").write_text("{ not json", encoding="utf-8")
        (self._folder / "tsconfig.json").write_text("{ // not a chat\n}", encoding="utf-8")
        await _restart(self._extension)

        notices = [text for kind, text in self._extension.window.transcript() if kind == "notice"]
        self.assertEqual(len(notices), 1, notices)
        self.assertIn("could not be read and was moved to", notices[0])
        self.assertEqual([f.name for f in self._files()], ["tsconfig.json"])
        (self._folder / "tsconfig.json").unlink()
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

        logger = logging.getLogger(ChatController.__module__)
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

    async def _change_and_hang(self) -> asyncio.Task[None]:
        """Start a turn that changes the stage and then waits for the provider; returns its task."""
        call = ToolCall("c1", "apply_scene_ops", "{}")
        done = Done(Message.assistant(tool_calls=(call,)), FinishReason.TOOL_CALLS)
        provider = ScriptedProvider([(done,)], hang=True)
        await self._connect(provider, (RecordingTool("apply_scene_ops", ToolEffect.WRITE, "applied"),))
        turn = _require(self._extension.controller.submit("Make a cube"), "turn task")
        for _ in range(300):
            if self._extension.approval.pending is not None:
                break
            await omni.kit.app.get_app().next_update_async()
        self._extension.approval.answer(ApprovalDecision.APPROVED)
        await asyncio.wait_for(provider.hanging.wait(), timeout=10)
        return turn

    def _assert_change_kept(self, history: Sequence[Message]) -> None:
        self.assertEqual([m.role for m in history[-3:]], [Role.USER, Role.ASSISTANT, Role.TOOL])
        self.assertEqual(_require(history[-1].tool_result, "tool result").content, "applied")

    async def test_a_turn_stopped_after_a_change_is_saved(self) -> None:
        """It comes back after a restart, so the model still knows about the change."""
        turn = await self._change_and_hang()
        self.assertEqual(self._files(), [])
        self._extension.controller.stop()
        await asyncio.gather(turn, return_exceptions=True)
        self.assertEqual(len(self._files()), 1)
        await _restart(self._extension)
        self._assert_change_kept(self._extension.controller.history)

    async def test_connecting_again_keeps_the_turn_that_it_stops(self) -> None:
        """The new connection goes on with a chat that knows about the change."""
        turn = await self._change_and_hang()
        provider = ScriptedProvider([_answer("A cube.")])
        await self._connect(provider)
        self.assertTrue(turn.cancelled())
        self._assert_change_kept(self._extension.controller.history)
        self.assertEqual(len(self._files()), 1)
        await self._chat("What did you change?")
        self.assertIn("applied", repr(provider.requests[0].messages))

    async def test_closing_saves_the_turn_that_it_stops(self) -> None:
        """That turn ends after the window is gone, and it is saved once. The next window says so."""
        turn = await self._change_and_hang()
        await _restart(self._extension)
        self.assertTrue(turn.cancelled())
        self.assertEqual(len(self._files()), 1)
        self._assert_change_kept(self._extension.controller.history)
        self.assertEqual(self._extension.window.transcript()[-1], ("notice", UNFINISHED_TEXT))

    async def test_closing_during_a_turn_keeps_the_turns_another_app_saved(self) -> None:
        """The stopped turn goes to a separate chat, as every other save at closing."""
        await self._connect(ScriptedProvider([_answer("Saved.")]))
        await self._chat("First")
        path = self._files()[0]
        await self._change_and_hang()
        theirs = self._change_elsewhere(path)
        written = path.read_bytes()

        await _restart(self._extension)

        self.assertEqual(path.read_bytes(), written)
        self.assertEqual(len(self._files()), 2)
        controller = self._extension.controller
        self._assert_change_kept(controller.history)  # the copy is the newest chat
        self.assertEqual(controller.history[0], Message.user("First"))
        self.assertTrue(controller.open_session(path.stem))
        self.assertEqual(controller.history, theirs)

    async def test_a_declined_turn_says_so_again_after_a_reload(self) -> None:
        """The mark that keeps it out of the requests is in the file."""
        refusal = StreamError(ProviderErrorKind.REFUSAL, "the model declined this request")
        await self._connect(ScriptedProvider([(refusal,), _answer("Hello.")]))
        await self._chat("Declined words")
        await self._chat("Hi")
        await _restart(self._extension)

        transcript = self._extension.window.transcript()
        self.assertEqual(transcript[1:3], (("user", "Declined words"), ("notice", UNSENT_TEXT)))
        self.assertEqual([m.unsent for m in self._extension.controller.history], [True, False, False])

    async def _fail_a_turn(self) -> tuple[Message, ...]:
        """One saved turn, then one a provider error ends; returns the three messages."""
        error = StreamError(ProviderErrorKind.SERVER, "Down.")
        await self._connect(ScriptedProvider([_answer("Saved."), (error,)]))
        await self._chat("First")
        await self._chat("Failed")
        messages = (Message.user("First"), Message.assistant("Saved."), Message.user("Failed"))
        self.assertEqual(self._extension.controller.history, messages)
        current = _require(self._extension.controller.sessions, "sessions").current.id
        saved = (self._folder / f"{current}.jsonl").read_text(encoding="utf-8")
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

    def _disk_full(self) -> AbstractContextManager[object]:
        """While active, every save of the current extension fails."""

        def fail(_session: ChatSession) -> None:
            raise ConfigError("disk full")

        store = _require(self._extension.controller.sessions, "sessions").store
        return patch.multiple(store, save=fail, save_if_unchanged=fail)

    @contextmanager
    def _window_refuses(self, *kinds: type[AgentEvent]) -> Generator[None]:
        """While active, the window raises when it is told to show an event of ``kinds``."""
        window = self._extension.window
        show = window.show_event

        def refuse(event: AgentEvent) -> None:
            if isinstance(event, kinds):
                raise TypeError("refused")
            show(event)

        logger = logging.getLogger(ChatController.__module__)
        logger.disabled = True  # the traceback is expected; Kit fails tests that log errors
        try:
            with patch.object(window, "show_event", refuse):
                yield
        finally:
            logger.disabled = False

    async def _two_chats(self) -> tuple[str, tuple[Message, ...]]:
        """Make a saved chat, then an open one with an unsaved turn.

        Returns the id of the first and the messages of the second.
        """
        await self._connect(ScriptedProvider([_answer("Other.")]))
        await self._chat("Other chat")
        other = self._extension.window.listed_sessions()[0]
        self.assertTrue(self._extension.controller.new_chat())
        return other, await self._fail_a_turn()

    async def test_a_double_click_never_discards_an_unsaved_turn(self) -> None:
        """New chat and Open only try to save again; the separate button discards."""
        other, messages = await self._two_chats()
        controller, window = self._extension.controller, self._extension.window
        await self._open_saved_chats()
        with self._disk_full():
            for path in (_NEW, _button("open", other)):
                button = ui_test.find(path)
                x, y = button.center.x, button.center.y
                await button.click(human_delay_speed=0)
                await ui_test.human_delay()
                moved = ui_test.find(path)  # the offer must not slide in under the pointer
                self.assertEqual((moved.center.x, moved.center.y), (x, y))
                await button.click(human_delay_speed=0)
                self.assertEqual(controller.history, messages)
                await ui_test.find(path).double_click()
                self.assertEqual(controller.history, messages)
            offer = window.discard_offer()
            for part in ("disk full", '1 turn ("Failed")', 'opens "Other chat"', "again tries to save first"):
                self.assertIn(part, offer)

            await ui_test.find(_NEW).click()
            self.assertIn("starts a new chat", window.discard_offer())
            await ui_test.human_delay()
            await ui_test.find(_DISCARD).click()
        self.assertEqual(controller.history, ())
        self.assertEqual(window.discard_offer(), "")
        self.assertFalse(controller.discard_and_continue())

    async def test_discard_opens_the_refused_chat_and_a_retry_saves(self) -> None:
        """Discard does the refused action only; once the disk works, the original button saves."""
        other, messages = await self._two_chats()
        controller, window = self._extension.controller, self._extension.window
        current = _require(controller.sessions, "sessions").current.id
        with self._disk_full():
            self.assertFalse(controller.open_session(other))
        self.assertTrue(controller.open_session(other))
        self.assertEqual(window.discard_offer(), "")
        self.assertTrue(controller.open_session(current))
        self.assertEqual(controller.history, messages)  # the retry saved it

        error = StreamError(ProviderErrorKind.SERVER, "Down.")
        await self._connect(ScriptedProvider([(error,)]))
        await self._chat("Dropped")
        with self._disk_full():
            self.assertFalse(controller.open_session(other))
            self.assertTrue(controller.discard_and_continue())
        self.assertEqual(controller.history[0], Message.user("Other chat"))
        self.assertTrue(controller.open_session(current))
        self.assertEqual(controller.history, messages)

    async def test_any_other_action_withdraws_the_discard_offer(self) -> None:
        """After it, nothing can be discarded until an action is refused again."""
        other, messages = await self._two_chats()
        controller, window = self._extension.controller, self._extension.window
        current = _require(controller.sessions, "sessions").current.id
        await self._open_saved_chats()

        async def click(path: str) -> None:
            await ui_test.find(path).click()

        async def reconnect(provider: ScriptedProvider) -> None:
            await self._connect(provider)

        async def send_and_stop() -> None:
            turn = _require(controller.submit("Hangs"), "turn task")
            self.assertEqual(window.discard_offer(), "")  # already withdrawn by sending
            await asyncio.wait_for(hanging.started.wait(), timeout=10)
            controller.stop()
            await asyncio.gather(turn, return_exceptions=True)

        async def send_and_crash() -> None:
            logger = logging.getLogger(ChatController.__module__)
            logger.disabled = True  # the traceback is expected; Kit fails tests that log errors
            try:
                with patch.object(ToolCallingAgentLoop, "run_turn", _crash):
                    await self._chat("Crashes")
            finally:
                logger.disabled = False

        async def stop() -> None:
            controller.stop()  # its button is not there, because nothing runs

        async def filter_the_list() -> None:
            window.set_session_filter("other")
            window.set_session_filter("")

        hanging = ScriptedProvider(hang=True)
        actions: list[tuple[str, Callable[[], Awaitable[None]]]] = [
            ("keep", partial(click, _KEEP)),
            ("open the open chat", partial(click, _button("open", current))),
            ("refresh", partial(click, _REFRESH)),
            ("filter", filter_the_list),
            ("reconnect", partial(reconnect, hanging)),
            ("send, then stop", send_and_stop),
            ("send, then crash", send_and_crash),
            ("stop", stop),
            ("first click on delete", partial(click, _button("delete", other))),
        ]
        with self._disk_full():
            for name, action in actions:
                self.assertFalse(controller.new_chat(), name)
                self.assertNotEqual(window.discard_offer(), "", name)
                await ui_test.human_delay()
                await action()
                self.assertEqual(window.discard_offer(), "", name)
                self.assertFalse(controller.discard_and_continue(), name)
                self.assertEqual(controller.history, messages, name)

            self.assertFalse(controller.new_chat())
            self.assertTrue(controller.delete_session(other))
            self.assertEqual(window.discard_offer(), "")
            self.assertFalse(controller.discard_and_continue())
            self.assertEqual(controller.history, messages)

    async def test_closing_the_extension_saves_an_unsaved_turn(self) -> None:
        """A turn that a provider error ended comes back after a restart."""
        messages = await self._fail_a_turn()
        await _restart(self._extension)
        self.assertEqual(self._extension.controller.history, messages)
        self.assertEqual(len(self._files()), 1)

    def _change_elsewhere(self, path: Path) -> tuple[Message, ...]:
        """Add a turn to the chat in ``path`` as another Kit app does; returns its messages."""
        other = SessionManager(HistoryStore(self._folder))
        saved = other.open(path.stem).messages
        theirs = (*saved, Message.user("Elsewhere"), Message.assistant("Good."))
        other.record(theirs)
        return theirs

    async def test_a_turn_after_another_app_changed_the_chat_goes_on_apart_and_says_so_once(self) -> None:
        """Both versions are listed, and the notice does not come with every turn."""
        await self._connect(ScriptedProvider([_answer("Saved."), _answer("Mine."), _answer("Mine too.")]))
        await self._chat("First")
        path = self._files()[0]
        theirs = self._change_elsewhere(path)
        await self._chat("Go on")
        await self._chat("Go on again")
        controller, window = self._extension.controller, self._extension.window
        notices = [text for kind, text in window.transcript() if kind == "notice"]
        split = '"First" had changed in another window, so yours goes on as a separate chat.'
        self.assertEqual(notices, [split])
        self.assertEqual(len(controller.history), 6)
        self.assertEqual(len(window.listed_sessions()), 2)
        self.assertTrue(controller.open_session(path.stem))
        self.assertEqual(controller.history, theirs)

    async def test_leaving_keeps_the_turns_another_app_saved(self) -> None:
        """New chat saves a separate copy and says so."""
        messages = await self._fail_a_turn()
        path = self._files()[0]
        theirs = self._change_elsewhere(path)
        await ui_test.find(_NEW).click()
        controller, window = self._extension.controller, self._extension.window
        notice = '"First" had changed in another window, so a separate copy was saved.'
        self.assertEqual(list(window.transcript()), [("notice", notice)])
        self.assertEqual(len(self._files()), 2)
        copy = next(i for i in window.listed_sessions() if i != path.stem)
        self.assertTrue(controller.open_session(copy))
        self.assertEqual(controller.history, messages)
        self.assertTrue(controller.open_session(path.stem))
        self.assertEqual(controller.history, theirs)

    async def test_leaving_a_chat_another_app_deleted_saves_a_new_one(self) -> None:
        """Opening another chat keeps the unsaved turn in a new chat and says so."""
        other, messages = await self._two_chats()
        controller, window = self._extension.controller, self._extension.window
        deleted = _require(controller.sessions, "sessions").current.id
        (self._folder / f"{deleted}.jsonl").unlink()
        self.assertTrue(controller.open_session(other))
        notice = '"First" is no longer in the history folder, so it was saved as a new chat.'
        self.assertEqual(window.transcript()[-1], ("notice", notice))
        self.assertEqual(len(self._files()), 2)
        self.assertNotIn(deleted, window.listed_sessions())
        copy = next(i for i in window.listed_sessions() if i != other)
        self.assertTrue(controller.open_session(copy))
        self.assertEqual(controller.history, messages)

    async def test_leaving_offers_to_discard_when_the_copy_cannot_be_saved(self) -> None:
        """As for any failed save: the chat stays open until a retry works."""
        messages = await self._fail_a_turn()
        path = self._files()[0]
        self._change_elsewhere(path)
        written = path.read_bytes()
        controller, window = self._extension.controller, self._extension.window

        def fail(_session: ChatSession) -> ChatSession:
            raise ConfigError("disk full")

        with patch.object(_require(controller.sessions, "sessions").store, "save", fail):
            self.assertFalse(controller.new_chat())
        self.assertIn("disk full", window.discard_offer())
        self.assertEqual(controller.history, messages)
        self.assertEqual(path.read_bytes(), written)
        self.assertEqual(len(self._files()), 1)
        self.assertTrue(controller.new_chat())
        self.assertEqual(window.discard_offer(), "")
        self.assertEqual(len(self._files()), 2)

    async def test_closing_keeps_the_turns_another_app_saved(self) -> None:
        """Both versions of the chat are kept, and closing twice saves only one copy."""
        messages = await self._fail_a_turn()
        path = self._files()[0]
        theirs = self._change_elsewhere(path)
        written = path.read_bytes()

        self._extension.controller.close()
        await _restart(self._extension)
        self.assertEqual(path.read_bytes(), written)
        self.assertEqual(len(self._files()), 2)
        controller = self._extension.controller
        self.assertEqual(controller.history, messages)  # the copy is the newest chat
        self.assertTrue(controller.open_session(path.stem))
        self.assertEqual(controller.history, theirs)

    async def test_closing_does_not_restore_a_chat_another_app_deleted(self) -> None:
        """Its file does not come back, under any name."""
        await self._fail_a_turn()
        self._files()[0].unlink()
        await _restart(self._extension)
        self.assertEqual(self._files(), [])
        self.assertEqual(self._extension.controller.history, ())

    async def test_closing_saves_a_chat_another_app_quarantined(self) -> None:
        """Its file was damaged, so this window may hold the only good version."""
        messages = await self._fail_a_turn()
        path = self._files()[0]
        path.write_bytes(b"{damaged")
        HistoryStore(self._folder).quarantine(path.name)
        await _restart(self._extension)
        self.assertEqual(len(self._files()), 1)
        self.assertEqual(self._extension.controller.history, messages)

    async def test_a_failed_write_never_shows_the_folder(self) -> None:
        """The offer after a refused New chat, and the notice after a turn, name only the file."""
        await self._fail_a_turn()
        controller, window = self._extension.controller, self._extension.window

        def fail(_src: object, _dst: object) -> None:
            raise OSError(28, "No space left on device")

        self._files()[0].write_bytes(b"{}")  # changed, so a copy is needed
        with patch("os.replace", fail):
            self.assertFalse(controller.new_chat())
            offer = window.discard_offer()
            await self._connect(ScriptedProvider([_answer("Not saved.")]))
            await self._chat("Once more")
        failed = re.compile(r"cannot write [0-9a-f]+\.jsonl: No space left on device")
        self.assertRegex(offer, failed)
        notices = [text for kind, text in window.transcript() if kind == "notice"]
        self.assertRegex("\n".join(notices), f"Chat history not saved: {failed.pattern}")
        for text in (offer, *notices):
            self.assertNotIn(self._folder.name, text)

    async def test_a_save_that_breaks_does_not_make_a_good_turn_a_failed_one(self) -> None:
        """Whatever stops the save, the answer stays, the window is ready, and a notice says it."""
        await self._connect(ScriptedProvider([_answer("Here it is."), _answer("Again.")]))
        logger = logging.getLogger(SessionManager.__module__)
        logger.disabled = True  # the traceback is expected; Kit fails tests that log errors
        try:
            with patch.object(HistoryStore, "save", side_effect=PermissionError(13, "Permission denied")):
                await self._chat("Hello")
        finally:
            logger.disabled = False
        controller, window = self._extension.controller, self._extension.window
        self.assertTrue(controller.status.startswith("Ready."), controller.status)
        self.assertEqual([text for kind, text in window.transcript() if kind == "error"], [])
        self.assertIn(("assistant", "Here it is."), window.transcript())
        notices = [text for kind, text in window.transcript() if kind == "notice"]
        self.assertEqual(notices, ["Chat history not saved: unexpected error. See the log for details."])

        await self._chat("And now?")  # this save works, and has both turns
        self.assertIn("Here it is.", self._files()[0].read_text(encoding="utf-8"))

    @contextmanager
    def _slow_disk(self) -> Generator[None]:
        """While active, a save after a turn ends only once the window starts to wait for it."""
        store = _require(self._extension.controller.sessions, "sessions").store
        save, finish_save = store.save, SessionManager.finish_save
        gate = threading.Event()

        def wait_and_save(session: ChatSession) -> ChatSession:
            if not gate.wait(30):
                raise ConfigError("nothing waited for this save")
            return save(session)

        def open_and_finish(manager: SessionManager, limit_s: float | None = None) -> str | None:
            gate.set()
            return finish_save(manager, limit_s)

        with (
            patch.object(store, "save", wait_and_save),
            patch.object(SessionManager, "finish_save", open_and_finish),
        ):
            try:
                yield
            finally:
                gate.set()

    async def _turn_over(self) -> None:
        """Wait until the running turn ends. Its save can go on."""
        for _ in range(300):
            if not self._extension.controller.busy:
                return
            await omni.kit.app.get_app().next_update_async()
        raise AssertionError("the turn did not end")

    async def test_the_window_is_ready_while_a_turn_is_saved_and_closing_waits_for_it(self) -> None:
        """With a slow disk the user sends the next message at once, and nothing is lost."""
        await self._connect(ScriptedProvider([_answer("One."), _answer("Two.")]))
        controller, window = self._extension.controller, self._extension.window
        with self._slow_disk():
            first = _require(controller.submit("First"), "turn task")
            await self._turn_over()
            self.assertTrue(controller.status.startswith("Ready."), controller.status)
            window.set_prompt_text("Second")
            await ui_test.find(_SEND).click()
            self.assertEqual(window.prompt_text(), "")  # it was sent
            await self._turn_over()
            self.assertEqual(len(controller.history), 4)
            self.assertFalse(first.done())
            self.assertEqual(self._files(), [])
            await _restart(self._extension)
        self.assertEqual(self._extension.controller.history, controller.history)
        self.assertEqual(len(self._files()), 1)

    async def test_a_long_chat_shows_its_newest_turns_and_stays_whole(self) -> None:
        """While it grows and when it is opened: the first line says that there is more."""
        provider = ScriptedProvider([_answer(f"Answer {number}") for number in range(1, 6)])
        await self._connect(provider)

        def turn(number: int) -> tuple[tuple[str, str], ...]:
            question, answer = ("user", f"Question {number}"), ("assistant", f"Answer {number}")
            return ("role", "You"), question, ("role", "Assistant"), answer

        older = ("older", _transcript.OLDER_TEXT)
        with patch.object(_transcript, "MAX_BLOCKS", 12):  # three turns, and one stays
            for number in range(1, 5):
                await self._chat(f"Question {number}")
            transcript = self._extension.window.transcript()
            self.assertEqual(transcript, (*turn(1), *turn(2), *turn(3), *turn(4)))
            await self._chat("Question 5")
            self.assertEqual(self._extension.window.transcript(), (older, *turn(4), *turn(5)))
            self.assertIn("Question 1", repr(provider.requests[-1].messages))

            history = self._extension.controller.history
            self.assertEqual(len(history), 10)
            await _restart(self._extension)
            self.assertEqual(self._extension.controller.history, history)
            self.assertEqual(self._extension.window.transcript(), (older, *turn(5)))

    async def test_with_no_home_folder_the_window_works_and_says_that_chats_are_not_saved(self) -> None:
        """As in a container. The chats stay in memory, as with the setting off."""
        del os.environ[STORAGE_PATH_VARIABLE]  # ``tearDown`` puts back what there was
        with patch.object(Path, "home", side_effect=RuntimeError("Could not determine home directory.")):
            await _restart(self._extension)
        controller, window = self._extension.controller, self._extension.window
        self.assertIsNone(controller.sessions)
        notices = [text for kind, text in window.transcript() if kind == "notice"]
        self.assertEqual(len(notices), 1, notices)
        self.assertIn("Chats are not saved: this user has no home folder", notices[0])

        await self._connect(ScriptedProvider([_answer("Hi.")]))
        await self._chat("Hello")
        self.assertIn(("assistant", "Hi."), window.transcript())
        self.assertTrue(controller.new_chat())
        self.assertEqual(self._files(), [])

    async def test_a_failed_save_does_not_stop_the_shutdown(self) -> None:
        """What was saved before is still there after the restart."""
        messages = await self._fail_a_turn()
        with self._disk_full():
            await _restart(self._extension)
        self.assertEqual(self._extension.controller.history, messages[:2])

    async def test_a_turn_is_saved_even_if_its_end_cannot_be_shown(self) -> None:
        """The window that refuses the final event does not stop the save."""
        await self._connect(ScriptedProvider([_answer("Kept.")]))
        with self._window_refuses(TurnFinished):
            await self._chat("Save me")
        self.assertIn("Kept.", self._files()[0].read_text(encoding="utf-8"))

    async def test_a_change_that_cannot_be_shown_does_not_end_the_turn(self) -> None:
        """The turn goes on and is kept, and one notice says that a part is missing."""
        with self._window_refuses(ToolCallStarted, ToolCallFinished):
            turn = await self._change_and_hang()
        self._extension.controller.stop()
        await asyncio.gather(turn, return_exceptions=True)
        self.assertTrue(turn.cancelled())
        self._assert_change_kept(self._extension.controller.history)
        notices = [text for kind, text in self._extension.window.transcript() if kind == "notice"]
        self.assertEqual(len([text for text in notices if "could not be shown" in text]), 1)

        provider = ScriptedProvider([_answer("A cube.")])
        await self._connect(provider)
        await self._chat("What did you change?")
        self.assertIn("applied", repr(provider.requests[0].messages))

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
