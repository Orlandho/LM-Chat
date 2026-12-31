# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The window takes its permissions from the settings file, as the command line does (LMCHAT-124, LMCHAT-65).

The settings file, the controller, the connection, the agent graph, the tools and the MCP server process are
the real ones, put together as in ``kit/extension.py``. The model is scripted, ``FakeScene`` stands for the
stage, and ``WindowGate`` for the card: it asks ``SessionApproval`` first, as ``WindowApproval`` of
``app/window_approval.py`` does. The command line has its own tests in ``tests/v2/cli``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest

from orlandodorival.lm_chat.agent import (
    ApprovalDecision,
    ApprovalGate,
    ApprovalRequest,
    DecidedBy,
    SessionApproval,
)
from orlandodorival.lm_chat.agent.tool_executor import (
    AUTO_DENIED_TEXT,
    DENIED_TEXT,
    REPEATED_DENIAL_TEXT,
    SETTING_DENIED_TEXT,
)
from orlandodorival.lm_chat.app.chat import ChatController
from orlandodorival.lm_chat.app.compose import Services, build_services
from orlandodorival.lm_chat.app.connection import Connection, ServiceFactory
from orlandodorival.lm_chat.app.environment import load_settings
from orlandodorival.lm_chat.app.history import STORAGE_PATH_VARIABLE, HistoryStore
from orlandodorival.lm_chat.app.sessions import SessionManager, open_saved_chats
from orlandodorival.lm_chat.app.settings import ActivityLog, default_settings_path
from orlandodorival.lm_chat.domain import JsonObject, Message
from orlandodorival.lm_chat.providers.base import ModelInfo
from orlandodorival.lm_chat.tools.run_python import ExecutionOutcome

from ..agent.fakes import FakeProvider, Script, text_round, tool_round
from ..cli.helpers import factory_for
from ..tools.fake_scene import FakeScene
from ..tools.test_mcp import SERVER
from .test_chat import RecordingView

Fields = Mapping[str, object]
TIMEOUT_S = 60.0  # only a broken test waits this long
EDIT: JsonObject = {"action": "delete_prims", "paths": ["/World/Cube"]}
CODE_EDIT: JsonObject = {
    "action": "set_attribute",
    "path": "/World/N",
    "name": "inputs:script",
    "value": "print(1)",
}
"""An edit that always asks."""
READY = "Ready. P: m-1"
RUNS = f"{READY}. Stage changes run without asking (stage_changes in the settings file)."
REFUSES = (
    f"{READY}. Stage changes, Python code and MCP tools are refused (stage_changes in the settings file)."
)


class WindowGate(ApprovalGate):
    """The prompt of the window. The user answers ``answer``."""

    def __init__(self, session: SessionApproval) -> None:
        self._session = session
        self.answer = ApprovalDecision.DENIED
        self.asked: list[str] = []

    async def request(self, request: ApprovalRequest) -> ApprovalDecision:
        if (decided := self._session.decide(request)) is not None:
            return decided
        self.asked.append(request.tool_name)
        request.tell(DecidedBy.USER)
        return self.answer


class Executor:
    """Kit always passes one: the settings decide."""

    def execute(self, code: str) -> ExecutionOutcome:
        return ExecutionOutcome(f"ran {code}\n", None, 0.01)


class Model(FakeProvider):
    """The model of the profile, on a server that lists it."""

    async def list_models(self) -> tuple[ModelInfo, ...]:
        return (ModelInfo("m-1"),)


class Window(ServiceFactory):
    """LM Chat in Omniverse with the settings file of ``folder``, as ``kit/extension.py`` puts it together.

    ``has_window`` False: there is nobody to ask, and no gate.
    """

    def __init__(self, folder: Path, fields: Fields | None = None, *, has_window: bool = True) -> None:
        self.settings = folder / "settings.json"
        profile = {"name": "P", "base_url": "http://127.0.0.1:9/v1", "default_model": "m-1"}
        self.settings.write_text(
            json.dumps({"schema_version": 2, "active_profile": "P", "profiles": [profile], **(fields or {})}),
            encoding="utf-8",
        )
        self.scene = FakeScene()
        self.provider = Model()
        self.view = RecordingView()
        self.approval = SessionApproval(self.scene.stage_key)
        self.gate = WindowGate(self.approval)
        self.controller = ChatController(SessionManager(HistoryStore(folder / "chats")), self.approval)
        self.controller.bind_view(self.view)
        self.connection = Connection(self.controller, self.gate if has_window else None)

    async def build(self, approval: ApprovalGate | None) -> Services:
        """As ``DefaultServiceFactory.build``."""
        return await build_services(
            load_settings(self.settings, {}),
            approval=approval,
            scene=self.scene,
            executor=Executor(),
            provider_factory=factory_for(self.provider),
            environ={},
            activity_log=ActivityLog.TEXT,
        )

    async def connect(self, *scripts: Script) -> None:
        """Connect. The model answers with ``scripts``."""
        self.provider = Model(*scripts)
        await asyncio.wait_for(self.connection.connect(self), TIMEOUT_S)
        assert self.controller.connected, self.controller.status

    async def turn(self) -> list[str]:
        """One turn, and what the model was told about each of its calls."""
        before = len(self.controller.history)
        task = self.controller.submit("Go")
        assert task is not None
        await asyncio.wait_for(task, TIMEOUT_S)
        return [m.tool_result.content for m in self.controller.history[before:] if m.tool_result]

    @property
    def offered(self) -> set[str]:
        assert self.connection.services is not None
        return set(self.connection.services.tool_names)

    async def close(self) -> None:
        await asyncio.wait_for(self.connection.close(), TIMEOUT_S)


def calls(*ops: JsonObject) -> Script:
    """A round with one ``apply_scene_ops`` call for each of ``ops``."""
    return tool_round(*((f"c{n}", "apply_scene_ops", json.dumps({"ops": [op]})) for n, op in enumerate(ops)))


# ``stage_changes``


@pytest.mark.parametrize("fields", [{}, {"stage_changes": "ask"}], ids=["no field", "ask"])
async def test_by_default_the_window_asks_about_each_change(tmp_path: Path, fields: Fields) -> None:
    window = Window(tmp_path, fields)
    await window.connect(calls(EDIT, CODE_EDIT), text_round("ok"))
    assert (window.view.statuses[-1], window.view.approved) == (READY, False)
    assert await window.turn() == [DENIED_TEXT, DENIED_TEXT]
    assert (len(window.gate.asked), window.scene.applied) == (2, [])
    await window.close()


PYTHON_ON = pytest.mark.parametrize("python", [{}, {"allow_python": True}], ids=["no field", "true"])


@PYTHON_ON
async def test_the_window_makes_plain_changes_without_asking_and_asks_about_the_rest(
    tmp_path: Path, python: Fields
) -> None:
    code = ("p", "run_python", '{"code": "print(1)"}')
    window = Window(tmp_path, {"stage_changes": "approve-writes", **python})
    await window.connect(calls(EDIT, CODE_EDIT), text_round("ok"), tool_round(code), text_round("ok"))
    assert (window.view.statuses[-1], window.view.approved) == (RUNS, True)

    plain, always_asks = await window.turn()
    assert plain.startswith("applied 1 op(s)")
    assert always_asks == DENIED_TEXT
    assert await window.turn() == [DENIED_TEXT]
    assert window.gate.asked == ["apply_scene_ops", "run_python"]
    assert len(window.scene.applied) == 1
    assert window.view.statuses[-1] == RUNS  # after a turn too
    await window.close()


@PYTHON_ON
async def test_the_window_refuses_every_change_and_the_model_can_say_why(
    tmp_path: Path, python: Fields
) -> None:
    code = ("p", "run_python", '{"code": "print(1)"}')
    window = Window(tmp_path, {"stage_changes": "deny-all", **python})
    window.gate.answer = ApprovalDecision.APPROVED
    await window.connect(calls(EDIT, CODE_EDIT), text_round("ok"), tool_round(code), text_round("ok"))
    assert (window.view.statuses[-1], window.view.approved) == (REFUSES, False)
    assert [*await window.turn(), *await window.turn()] == [SETTING_DENIED_TEXT] * 3
    assert (window.gate.asked, window.scene.applied) == ([], [])
    window.controller.ask_again()  # that is not a way out
    assert window.view.statuses[-1] == REFUSES
    await window.close()


async def test_the_setting_goes_on_in_another_chat_and_ask_again_ends_it(tmp_path: Path) -> None:
    window = Window(tmp_path, {"stage_changes": "approve-writes"})
    await window.connect(*(calls(EDIT), text_round("ok")) * 3)
    await window.turn()
    assert window.controller.new_chat()
    assert (window.view.statuses[-1], window.view.approved) == (RUNS, True)
    await window.turn()
    assert (len(window.scene.applied), window.gate.asked) == (2, [])

    window.controller.ask_again()  # the button in the window
    assert (window.view.statuses[-1], window.view.approved) == (READY, False)
    assert await window.turn() == [DENIED_TEXT]
    assert len(window.gate.asked) == 1

    await window.connect(calls(EDIT), text_round("ok"))  # to connect again does not bring it back
    assert (window.view.statuses[-1], window.view.approved) == (READY, False)
    assert await window.turn() == [DENIED_TEXT]
    await window.close()


@pytest.mark.parametrize("here", ["ask", "approve-writes", "deny-all"])
@pytest.mark.parametrize("without_window", ["deny-all", "approve-writes"])
async def test_without_a_window_only_the_rule_for_that_decides(
    tmp_path: Path, here: str, without_window: str
) -> None:
    fields = {"stage_changes": here, "approval_without_window": without_window}
    window = Window(tmp_path, fields, has_window=False)
    await window.connect(calls(EDIT, CODE_EDIT), text_round("ok"))
    assert (window.view.statuses[-1], window.view.approved) == (READY, False)
    plain, always_asks = await window.turn()
    assert plain.startswith("applied 1 op(s)" if without_window == "approve-writes" else AUTO_DENIED_TEXT)
    assert always_asks == AUTO_DENIED_TEXT
    await window.close()


async def test_the_log_says_that_the_setting_decided(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    window = Window(tmp_path, {"stage_changes": "approve-writes"})
    await window.connect(calls(EDIT), text_round("ok"))
    with caplog.at_level(logging.INFO):
        await window.turn()
    (line,) = [text for text in caplog.messages if text.startswith("LM-Chat tool:")]
    assert "decided_by=setting:approve-writes" in line
    await window.close()


# ``allow_python``, and ``allow_python_in_kit`` in a file without it


@pytest.mark.parametrize("rule", ["ask", "approve-writes"])
async def test_each_run_of_python_asks_and_no_yes_is_kept(tmp_path: Path, rule: str) -> None:
    """Python is on as LM Chat comes, because of this: a yes is for the code that the user has seen."""
    same = tool_round(*((f"p{n}", "run_python", '{"code": "print(1)"}') for n in range(2)))
    window = Window(tmp_path, {"stage_changes": rule})
    await window.connect(*(same, text_round("ok")) * 3)
    window.approval.remember(window.scene.stage_key())  # the box of the prompt, which is about plain changes
    window.gate.answer = ApprovalDecision.APPROVED
    assert all("ran print(1)" in result for result in await window.turn())
    assert window.gate.asked == ["run_python"] * 2
    window.gate.answer = ApprovalDecision.DENIED
    assert await window.turn() == [DENIED_TEXT, REPEATED_DENIAL_TEXT]  # the same code, refused in this turn
    assert window.gate.asked == ["run_python"] * 3
    assert window.controller.new_chat()
    assert (await window.turn())[0] == DENIED_TEXT
    assert window.gate.asked == ["run_python"] * 4
    await window.close()


@pytest.mark.parametrize("without_window", ["deny-all", "approve-writes"])
@pytest.mark.parametrize("fields", [{}, {"allow_python": True}, {"allow_python_in_kit": True}])
async def test_without_a_window_no_setting_offers_python(
    tmp_path: Path, fields: Fields, without_window: str
) -> None:
    code = ("p", "run_python", '{"code": "print(1)"}')
    window = Window(tmp_path, {**fields, "approval_without_window": without_window}, has_window=False)
    await window.connect(tool_round(code), text_round("ok"))
    (result,) = await window.turn()
    assert result.startswith("Error: unknown tool 'run_python'")
    request = window.provider.requests[0]
    assert "run_python" not in {spec.name for spec in request.tools}
    assert "Python code cannot run here, because there is no window" in request.messages[0].content
    await window.close()


@pytest.mark.parametrize(
    ("fields", "offered"),
    [
        ({}, True),
        ({"allow_python": False}, False),
        ({"allow_python_in_kit": False}, False),
        ({"allow_python_in_kit": "true"}, False),
        ({"allow_python": False, "allow_python_in_kit": False}, False),
        ({"allow_python": True}, True),
        ({"allow_python_in_kit": True}, True),
        ({"allow_python": True, "allow_python_in_kit": False}, True),
        ({"allow_python": False, "allow_python_in_kit": True}, False),
        ({"allow_python": "true"}, False),
        ({"allow_python": "true", "allow_python_in_kit": True}, False),
    ],
)
async def test_the_window_offers_python_unless_the_file_says_no(
    tmp_path: Path, fields: Fields, offered: bool
) -> None:
    window = Window(tmp_path, fields)
    await window.connect(text_round("ok"))
    await window.turn()
    (request,) = window.provider.requests
    assert ("run_python" in {spec.name for spec in request.tools}) is offered
    assert ("Python code is turned off here" in request.messages[0].content) is not offered
    await window.close()


# ``use_mcp_servers`` and ``mcp_start_timeout_s``


def mcp_server(folder: Path, mode: str = "modern") -> JsonObject:
    return {
        "name": "fake",
        "command": sys.executable,
        "args": ["-I", SERVER, mode, str(folder / "pid")],
    }


@pytest.mark.parametrize("fields", [{}, {"use_mcp_servers": True}, {"use_mcp_servers": False}])
async def test_the_window_starts_mcp_servers_only_if_the_file_lets_it(tmp_path: Path, fields: Fields) -> None:
    wanted = fields.get("use_mcp_servers", True)
    window = Window(tmp_path, {"mcp_servers": [mcp_server(tmp_path)], **fields})
    await window.connect()
    try:
        assert any(name.startswith("mcp__") for name in window.offered) is wanted
        assert (tmp_path / "pid.starts").exists() is wanted
    finally:
        await window.close()


@pytest.mark.parametrize("silent", ["mute", "listless"])
async def test_the_time_to_start_an_mcp_server_is_that_of_the_file_and_the_error_names_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, silent: str
) -> None:
    """With the default, a server that does not answer would hold the window for a minute."""
    server = mcp_server(tmp_path, f"modern+{silent}")
    window = Window(tmp_path, {"mcp_servers": [server], "mcp_start_timeout_s": 0.5})
    with caplog.at_level(logging.WARNING):
        await window.connect()
    await window.close()
    skipped = next(text for text in caplog.messages if text.startswith("MCP server 'fake' skipped"))
    assert "To give it more time, raise mcp_start_timeout_s in the settings; LM Chat goes on" in skipped


# ``save_history``


@pytest.mark.parametrize("kit_saves", [True, False], ids=["saveHistory on", "saveHistory off"])
@pytest.mark.parametrize(
    ("file", "file_saves"),
    [
        (None, True),
        ("{}", True),
        ('{"save_history": true}', True),
        ('{"save_history": false}', False),
        ('{"providers": {}, "save_history": false}', False),
        ('{"save_history": "false"}', True),  # its default, as the documentation says
        ("not JSON", True),
    ],
)
def test_chats_are_saved_only_if_kit_and_the_file_both_say_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kit_saves: bool, file: str | None, file_saves: bool
) -> None:
    monkeypatch.setenv(STORAGE_PATH_VARIABLE, str(tmp_path / "chats"))
    path = default_settings_path()
    if file is not None:
        path.parent.mkdir()
        path.write_text(file, encoding="utf-8")
    sessions, notice = open_saved_chats(wanted=kit_saves)
    assert (sessions is not None, notice) == (kit_saves and file_saves, None)


def test_chats_that_are_there_stay_while_none_is_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder, settings = tmp_path / "chats", tmp_path / "settings.json"
    monkeypatch.setenv(STORAGE_PATH_VARIABLE, str(folder))
    SessionManager(HistoryStore(folder)).record([Message.user("Hello"), Message.assistant("Hi")])
    before = {file.name: file.read_bytes() for file in folder.iterdir()}
    settings.write_text('{"save_history": false}', encoding="utf-8")
    assert open_saved_chats(settings_path=settings) == (None, None)
    assert {file.name: file.read_bytes() for file in folder.iterdir()} == before


def test_a_wrong_field_is_in_the_log_once_when_the_window_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The file is read before the window is made, and again to connect."""
    monkeypatch.setenv(STORAGE_PATH_VARIABLE, str(tmp_path / "chats"))
    settings = tmp_path / "settings.json"
    settings.write_text('{"save_history": 1}', encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        open_saved_chats(settings_path=settings)
        load_settings(settings, {})
    assert len([text for text in caplog.messages if "'save_history'" in text]) == 1
