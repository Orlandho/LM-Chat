# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The settings panel of a window that is connected, put together as in ``kit/extension.py`` (LMCHAT-129).

The files, the controllers, the connection, the agent graph and the MCP server process are the real ones. The
model is scripted, and ``Widgets`` stands for omni.ui. The rules of what waits are in
``test_settings_in_use.py``.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from orlandodorival.lm_chat.agent import StageChanges
from orlandodorival.lm_chat.agent.tool_executor import DENIED_TEXT, SETTING_DENIED_TEXT
from orlandodorival.lm_chat.app._panel_servers import SERVER_RISK
from orlandodorival.lm_chat.app._panel_settings import APPROVE_RISK, PYTHON_RISK
from orlandodorival.lm_chat.app._panel_waiting import NOT_HERE, STILL_HERE
from orlandodorival.lm_chat.app.connection import Connection
from orlandodorival.lm_chat.app.panel_state import Kind, Row, Tab, Tone
from orlandodorival.lm_chat.app.settings_in_use import SettingsInUse, Waiting
from orlandodorival.lm_chat.app.settings_panel import SettingsController
from orlandodorival.lm_chat.domain import StreamEvent

from ..agent.fakes import text_round, tool_round
from .panel_support import NextClock, Panel
from .test_open_window import OpenWindow
from .test_shared_permissions import EDIT, RUNS, calls, mcp_server

SAVED = "Saved for the window, the command line and MCP."
USED = "This window uses it from your next message on."
GEAR = "To use it in this window now, press the gear."


class WindowPanel(Panel):
    """The settings of ``window``, whose settings file it shows."""

    def __init__(self, window: OpenWindow) -> None:
        super().__init__(window.settings.parent, is_open=False)
        connection: Connection = window.connection
        self.controller = SettingsController(
            settings_path=self.file,
            change_settings=connection.apply_click,
            on_saved=connection.follow_settings,
            waiting=connection.look_for_waiting,
            use_waiting=connection.use_waiting,
            clock=NextClock(),
            environ={},
        )
        self.view.controller = self.controller
        self.controller.bind_view(self.view)

    @property
    def waiting(self) -> list[Row]:
        return [row for row in self.state.rows if row.key.startswith("waiting.")]


async def test_a_permission_that_the_file_has_waits_for_two_clicks_in_this_window(tmp_path: Path) -> None:
    window = await OpenWindow(tmp_path).open()
    window.write(stage_changes="approve-writes")
    panel = WindowPanel(window)
    panel.controller.open()  # it looks at the file, without a message before
    panel.go(Tab.PERMISSIONS)
    keys = [row.key for row in panel.state.rows]
    (row,) = panel.waiting
    assert keys.index(row.key) == keys.index("stage_changes") + 1
    assert (row.kind, row.risk) == (Kind.NOTE, APPROVE_RISK)
    assert row.help.startswith('stage_changes is "approve-writes" in the settings now')

    (button,) = row.buttons
    panel.press(button.id)
    question = panel.waiting[0].question
    assert question is not None
    assert (question.text, question.confirm.label) == (APPROVE_RISK, "Use it here")
    assert await window.results(EDIT) == [DENIED_TEXT]  # one click is not enough
    panel.press("cancel")
    assert panel.waiting[0].question is None

    panel.press(button.id)
    panel.press("confirm")
    assert (panel.waiting, panel.message, panel.state.tone) == ([], USED, Tone.GOOD)
    assert window.view.statuses[-1] == RUNS
    assert (await window.results(EDIT))[0].startswith("applied 1 op(s)")
    await window.close()


async def test_the_options_say_what_this_window_does_while_the_file_has_another_one(tmp_path: Path) -> None:
    """The file decides which one is marked, and that one would look as if it counted here already."""
    window = await OpenWindow(tmp_path).open()
    panel = WindowPanel(window)
    panel.controller.open()
    panel.go(Tab.PERMISSIONS)

    def helps() -> list[str]:
        (row,) = (row for row in panel.state.rows if row.key == "stage_changes")
        return [option.help for option in row.options]

    usual = helps()
    assert not any(NOT_HERE in text or STILL_HERE in text for text in usual)
    window.write(stage_changes="approve-writes")
    panel.controller.open()
    assert panel.row("stage_changes").value == "approve-writes"
    here, waits, never = usual
    assert helps() == [f"{here} {STILL_HERE}", f"{waits} {NOT_HERE}", never]
    assert await window.results(EDIT) == [DENIED_TEXT]  # it is true: the window asked

    panel.press(panel.waiting[0].buttons[0].id)
    panel.press("confirm")
    assert helps() == usual
    window.controller.ask_again()  # the user takes it back, and the file still has it
    panel.controller.leave()
    panel.controller.open()
    assert helps() == [f"{here} {STILL_HERE}", f"{waits} {NOT_HERE}", never]
    await window.close()


async def test_each_thing_that_waits_is_below_its_setting_with_its_own_risk(tmp_path: Path) -> None:
    window = await OpenWindow(tmp_path, {"stage_changes": "deny-all", "allow_python": False}).open()
    window.write(
        stage_changes="ask",
        allow_python_in_kit=True,
        save_history=False,
        activity_log="json",
        mcp_servers=[mcp_server(tmp_path)],
    )
    panel = WindowPanel(window)
    panel.controller.open()
    asks, python = panel.go(Tab.PERMISSIONS).waiting
    assert (asks.risk, python.risk) == ("", PYTHON_RISK)  # to be asked takes nothing away
    (server,) = panel.go(Tab.MCP).waiting
    assert server.risk == SERVER_RISK
    panel.press(server.buttons[0].id)
    question = panel.waiting[0].question
    assert question is not None
    assert Path(str(mcp_server(tmp_path)["command"])).name in question.detail
    history, record = panel.go(Tab.GENERAL).waiting
    assert history.buttons == ()  # only a new start can use it
    assert (record.risk, len(record.buttons)) == ("", 1)

    panel.press(record.buttons[0].id)  # no risk, so one click
    assert (panel.message, [row.help for row in panel.waiting]) == (USED, [history.help])
    panel.go(Tab.PERMISSIONS)
    panel.press(asks.buttons[0].id)
    assert window.in_use.settings.stage_changes is StageChanges.ASK
    assert not window.in_use.settings.allow_python_in_kit
    assert not window.in_use.settings.allow_python
    await window.close()


async def test_what_is_used_during_an_answer_is_gone_from_the_panel_and_counts_after_it(
    tmp_path: Path,
) -> None:
    window = await OpenWindow(tmp_path).open()
    window.write(stage_changes="approve-writes")
    panel = WindowPanel(window)
    panel.controller.open()
    panel.go(Tab.PERMISSIONS)

    async def clicked() -> AsyncIterator[StreamEvent]:
        panel.press(panel.waiting[0].buttons[0].id)
        panel.press("confirm")
        assert panel.waiting == []
        for event in tool_round(("c2", "apply_scene_ops", json.dumps({"ops": [EDIT]}))):
            yield event

    assert await window.send(clicked, text_round("ok")) == [DENIED_TEXT]
    assert (await window.results(EDIT))[0].startswith("applied 1 op(s)")
    window.controller.ask_again()
    panel.controller.leave()
    panel.controller.open()
    assert len(panel.waiting) == 1  # it waits again, because the user took it back
    await window.close()


async def test_what_is_applied_during_an_answer_says_what_counts_in_it(tmp_path: Path) -> None:
    window = await OpenWindow(tmp_path, {"stage_changes": "approve-writes"}).open()
    panel = WindowPanel(window)
    panel.controller.open()
    panel.go(Tab.PERMISSIONS).set("stage_changes", "ask")

    async def clicked() -> AsyncIterator[StreamEvent]:
        panel.press("apply")
        for event in tool_round(("c2", "apply_scene_ops", json.dumps({"ops": [EDIT]}))):
            yield event

    assert await window.send(clicked, text_round("ok")) == [DENIED_TEXT]  # the user, who was asked
    assert (panel.message, panel.state.tone) == (
        f"{SAVED} An answer is running. Of the settings of the chat, stricter stage changes and Python off "
        "count in it from now on, and the others from your next message.",
        Tone.GOOD,
    )
    panel.set("stage_changes", "deny-all")
    panel.press("apply")
    assert panel.message == SAVED
    assert await window.results(EDIT) == [SETTING_DENIED_TEXT]
    await window.close()


@pytest.mark.parametrize("rule", ["ask", "deny-all"])
async def test_a_stricter_choice_counts_in_an_answer_also_if_another_program_made_it_just_before(
    tmp_path: Path, rule: str
) -> None:
    """The user refuses changes in one Omniverse, and then in the other, whose settings were open already."""
    window = await OpenWindow(tmp_path, {"stage_changes": "approve-writes"}).open()
    panel = WindowPanel(window)
    panel.controller.open()
    panel.go(Tab.PERMISSIONS).set("stage_changes", rule)

    async def clicked() -> AsyncIterator[StreamEvent]:
        window.write(stage_changes=rule)
        panel.press("apply")
        for event in tool_round(("c2", "apply_scene_ops", json.dumps({"ops": [EDIT]}))):
            yield event

    refused = DENIED_TEXT if rule == "ask" else SETTING_DENIED_TEXT
    assert await window.send(clicked, text_round("ok")) == [refused]
    await window.close()


async def test_what_the_user_applies_in_this_window_does_not_wait_in_it(tmp_path: Path) -> None:
    window = await OpenWindow(tmp_path, {"allow_python": False}).open()
    panel = WindowPanel(window)
    panel.controller.open()
    panel.go(Tab.PERMISSIONS).set("allow_python", True)
    panel.press("confirm")
    assert panel.apply() == SAVED
    assert panel.waiting == []
    await window.send(calls(EDIT), text_round("ok"))
    assert "run_python" in window.offered
    await window.close()


@pytest.mark.parametrize("has_gear", [False, True])
def test_only_a_window_with_the_gear_sends_the_user_there(tmp_path: Path, has_gear: bool) -> None:
    file = tmp_path / "settings.json"
    file.write_text('{"allow_python": false}', encoding="utf-8")
    in_use = SettingsInUse(file, environ={}, has_gear=has_gear)
    _ = in_use.settings
    file.write_text('{"allow_python": true}', encoding="utf-8")
    change = in_use.look()
    assert change is not None
    assert (GEAR in change.notices) is has_gear
    file.write_text('{"allow_python": true, "save_history": false}', encoding="utf-8")
    change = in_use.look()
    assert change is not None
    assert len(change.notices) == 1  # a click there does not help


def test_a_window_that_cannot_tell_what_waits_still_shows_its_settings(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    def broken() -> tuple[Waiting, ...]:
        raise RuntimeError("no")

    controller = SettingsController(settings_path=tmp_path / "settings.json", waiting=broken, environ={})
    controller.open()
    assert "could not tell which settings this window does not use" in caplog.text
    assert controller.state.rows
