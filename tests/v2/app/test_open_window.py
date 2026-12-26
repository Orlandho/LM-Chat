# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The window while its settings files change: before each message, and after a click (LMCHAT-126).

As ``test_shared_permissions.py``: real settings files, controller, connection, agent graph and MCP server
process, put together as in ``kit/extension.py``, with a scripted model. The rules have their own tests in
``test_settings_in_use.py``.
"""

from __future__ import annotations

import ast
import asyncio
import json
import logging
import sys
from collections.abc import AsyncIterator, Callable
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest

from orlandodorival.lm_chat.agent import ApprovalDecision, ApprovalGate, StageChanges, TemperatureLeftOut
from orlandodorival.lm_chat.agent.tool_executor import (
    AUTO_DENIED_TEXT,
    DENIED_TEXT,
    PYTHON_OFF_TEXT,
    SETTING_DENIED_TEXT,
)
from orlandodorival.lm_chat.app.compose import Services, build_services
from orlandodorival.lm_chat.app.provider_keys import ProviderKeys
from orlandodorival.lm_chat.app.settings import ActivityLog, AppSettings, SettingsStore
from orlandodorival.lm_chat.app.settings_in_use import SettingsInUse
from orlandodorival.lm_chat.domain import JsonObject, ProviderError, ProviderErrorKind, StreamEvent
from orlandodorival.lm_chat.providers import ChatProvider, ChatRequest, ModelInfo, ProviderConfig
from orlandodorival.lm_chat.providers.presets import create_provider
from orlandodorival.lm_chat.tools.mcp import McpServerConfig

from ..agent.fakes import FakeProvider, Script, text_round, tool_round
from ..package_scan import PACKAGE, scan
from ..providers.fake_server import FakeServer, Recorded, sse
from ..providers.fake_server import Script as ServerScript
from ..tools.test_mcp import SERVER, has_ended
from .test_shared_permissions import (
    CODE_EDIT,
    EDIT,
    READY,
    REFUSES,
    RUNS,
    TIMEOUT_S,
    Executor,
    Fields,
    Window,
    calls,
    mcp_server,
)

URL = "http://127.0.0.1:9/v1"
CODE = tool_round(("p", "run_python", '{"code": "print(1)"}'))
KEY = "placeholder-key-0001"
LATER = "when you open LM Chat again."


class Model:
    """The programs that serve the models. They answer with ``scripts``, whoever asks."""

    def __init__(self) -> None:
        self.scripts: list[Script] = []
        self.requests: list[tuple[str, ChatRequest]] = []
        self.down: set[str] = set()  # the addresses that nobody can reach
        self.asked = asyncio.Event()  # for the list of the models
        self.answers = asyncio.Event()  # that question
        self.answers.set()
        self.connected: list[str] = []

    def client(self, config: ProviderConfig) -> ChatProvider:
        self.connected.append(config.base_url)
        return Client(self, config.base_url)


class Client(FakeProvider):
    def __init__(self, model: Model, url: str) -> None:
        super().__init__()
        self._model, self._url = model, url

    async def list_models(self) -> tuple[ModelInfo, ...]:
        self._model.asked.set()
        await self._model.answers.wait()
        if self._url in self._model.down:
            raise ProviderError(ProviderErrorKind.NETWORK, f"cannot reach {self._url}", retryable=True)
        return (ModelInfo("first"),)

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        self._model.requests.append((self._url, request))
        return self._play(self._model.scripts.pop(0) if self._model.scripts else text_round("ok"))


class OpenWindow(Window):
    """``Window`` with the factory of ``kit/extension.py``: it looks at the files before each message."""

    def __init__(self, folder: Path, fields: Fields | None = None, *, has_window: bool = True) -> None:
        super().__init__(folder, fields, has_window=has_window)
        self.start = json.loads(self.settings.read_text(encoding="utf-8"))
        self.model = Model()
        self.provider_factory: Callable[[ProviderConfig], ChatProvider] = self.model.client
        self._in_use = SettingsInUse(self.settings, asks=has_window, environ={})

    @property
    def in_use(self) -> SettingsInUse:
        return self._in_use

    async def build(self, approval: ApprovalGate | None) -> Services:
        return await build_services(
            self._in_use.settings,
            approval=approval,
            scene=self.scene,
            executor=Executor(),
            provider_factory=self.provider_factory,
            environ={},
            activity_log=ActivityLog.TEXT,
        )

    async def open(self) -> OpenWindow:
        """Start, as the extension does."""
        await asyncio.wait_for(self.connection.connect(self), TIMEOUT_S)
        assert self.controller.connected, self.controller.status
        return self

    def write(self, **fields: object) -> None:
        """Another program writes the settings file: that of the start, with ``fields``."""
        self.settings.write_text(json.dumps({**self.start, **fields}), encoding="utf-8")

    async def send(self, *scripts: Script) -> list[str]:
        """The user sends a message. What the model was told about its calls."""
        self.model.scripts = list(scripts)
        return await self.turn()

    async def results(self, *ops: JsonObject) -> list[str]:
        """What the model is told when it asks for ``ops``, one call each."""
        return await self.send(calls(*ops), text_round("ok"))

    @property
    def last(self) -> ChatRequest:
        return self.model.requests[-1][1]

    def new_notices(self) -> list[object]:
        """What the window showed since the last time that this was asked."""
        notices = self.view.notices()
        self.view.transcript = [entry for entry in self.view.transcript if entry[0] != "notice"]
        return notices


def _profile(**fields: object) -> list[JsonObject]:
    profile = {"name": "P", "base_url": URL, "default_model": "m-1", **fields}
    return [json.loads(json.dumps(profile))]


def _edit(**changes: object) -> Callable[[AppSettings], AppSettings]:
    return lambda settings: replace(settings, **changes)  # pyright: ignore[reportArgumentType]


async def _mcp_window(tmp_path: Path, **fields: object) -> tuple[OpenWindow, int]:
    """An open window with an MCP server, and the number of its process."""
    window = await OpenWindow(tmp_path, {"mcp_servers": [mcp_server(tmp_path)], **fields}).open()
    assert any(name.startswith("mcp__") for name in window.offered)
    return window, int((tmp_path / "pid").read_text(encoding="utf-8"))


def _starts(tmp_path: Path) -> int:
    """How often the MCP server was started."""
    return len((tmp_path / "pid.starts").read_text(encoding="utf-8").split())


# The model, its address and the limits -------------------------------------------------------


async def test_the_next_message_goes_to_the_model_of_the_file_and_the_chat_goes_on(tmp_path: Path) -> None:
    window = await OpenWindow(tmp_path).open()
    await window.send(text_round("Hello."))
    assert (window.last.model, window.new_notices()) == ("m-1", [])

    window.write(profiles=_profile(base_url="http://127.0.0.1:10/v1", default_model="m-2"))
    asked = len(window.model.requests)
    seen: list[object] = []
    connect = window.provider_factory

    def noted(config: ProviderConfig) -> ChatProvider:
        seen.extend(window.view.notices())  # what the user has read before the new address gets anything
        return connect(config)

    window.provider_factory = noted
    await window.send(text_round("Hello again."))
    notice = (
        'The settings changed. LM Chat now uses the model "m-2" of the profile "P", at http://127.0.0.1:10. '
        "No key is sent."
    )
    assert seen == window.new_notices() == [notice]
    ((url, request),) = window.model.requests[asked:]
    assert (url, request.model) == ("http://127.0.0.1:10/v1", "m-2")
    assert [message.content for message in request.messages[1:]] == ["Go", "Hello.", "Go"]
    assert window.view.statuses[-1] == "Ready. P: m-2"
    await window.send(text_round("ok"))
    assert window.new_notices() == []
    await window.close()


async def test_a_limit_counts_from_the_next_message_and_closes_nothing(tmp_path: Path) -> None:
    window, _pid = await _mcp_window(tmp_path)
    try:
        window.write(
            mcp_servers=[mcp_server(tmp_path)],
            budgets={"max_tool_rounds": 1},
            mcp_start_timeout_s=7,
            profiles=_profile(temperature=0.5, max_output_tokens=9),
        )
        await window.send(calls(EDIT), text_round("ok"))
        assert window.new_notices() == ["The settings changed. The new limits count from now on."]
        assert (window.last.temperature, window.last.max_output_tokens) == (0.5, 9)
        assert window.last.tools == ()  # the only round is over
        assert (window.model.connected, _starts(tmp_path)) == ([URL], 1)
        assert any(name.startswith("mcp__") for name in window.offered)
    finally:
        await window.close()


async def test_a_message_that_the_new_settings_cannot_send_comes_back_and_the_next_one_goes(
    tmp_path: Path,
) -> None:
    window = await OpenWindow(tmp_path).open()
    elsewhere = "http://127.0.0.1:10/v1"
    window.model.down.add(elsewhere)
    window.write(profiles=_profile(base_url=elsewhere, default_model=""))
    await window.turn()
    why = f"Not connected: cannot reach {elsewhere}. LM Chat keeps trying."
    assert window.view.returned == [("Go", why)]
    assert (window.controller.history, window.model.requests) == ((), [])

    window.write()  # the user puts the old address back
    await window.send(text_round("Hello."))
    assert [url for url, _request in window.model.requests] == [URL]
    assert len(window.controller.history) == 2
    await window.close()


async def test_a_message_goes_out_once_the_file_that_was_wrong_at_the_start_is_right(tmp_path: Path) -> None:
    window = OpenWindow(tmp_path)
    window.settings.write_text('{"profiles": ', encoding="utf-8")
    await asyncio.wait_for(window.connection.connect(window), TIMEOUT_S)
    assert window.controller.status.startswith("Not connected: settings.json is not valid JSON (line 1,")
    assert window.controller.submit("Go") is None
    window.write(stage_changes="approve-writes", allow_python=True)
    await window.send(text_round("Hello."))
    # This is the start: no agent has run in this window, so also what allows more counts.
    assert ("run_python" in window.offered, window.view.statuses[-1]) == (True, RUNS)
    await window.close()


@pytest.mark.parametrize("url", ["http://[::1/v1", "http://", "http://user:pw@host:no/v1"])
async def test_an_address_that_is_not_valid_is_told_and_the_message_comes_back(
    tmp_path: Path, url: str
) -> None:
    window = await OpenWindow(tmp_path).open()
    window.provider_factory = create_provider
    window.write(profiles=_profile(base_url=url, default_model=""))
    await window.turn()
    assert window.new_notices() == [
        'The settings changed. LM Chat now uses the first model of the profile "P", at an address that is '
        "not valid. No key is sent."
    ]
    why = "Not connected: the base URL is not a valid URL; check it"
    assert window.view.returned == [("Go", why)]
    window.write()
    await window.send(text_round("Hello."))
    await window.close()


@pytest.fixture
async def servers() -> AsyncIterator[tuple[FakeServer, FakeServer]]:
    two = (FakeServer(), FakeServer())
    for server in two:
        await server.start()
        server.script("GET", "/v1/models", ServerScript(body='{"data": [{"id": "m-1"}]}'))
    try:
        yield two
    finally:
        for server in two:
            await server.stop()


async def test_a_key_that_was_saved_meanwhile_is_used_and_another_address_does_not_get_it(
    tmp_path: Path, servers: tuple[FakeServer, FakeServer], caplog: pytest.LogCaptureFixture
) -> None:
    """With the real HTTP adapter, which asks the server for its models to connect."""
    first, second = servers
    window = OpenWindow(tmp_path)
    window.start["profiles"] = _profile(base_url=first.base_url, default_model="")
    window.write()
    window.provider_factory = create_provider
    caplog.set_level(logging.DEBUG)
    await window.open()
    store = SettingsStore(window.settings)
    ProviderKeys(store).save(store.load().profile(), KEY)
    await window.turn()
    assert [request.headers.get("Authorization") for request in first.requests[:2]] == [None, f"Bearer {KEY}"]
    (notice, *_others) = window.new_notices()
    origin = first.base_url.removesuffix("/v1")
    assert notice == (
        f'The settings changed. LM Chat now uses the first model of the profile "P", at {origin}. '
        f"Key: Saved for {origin}."
    )
    window.write(profiles=_profile(base_url=second.base_url, default_model=""))
    await window.turn()
    assert {request.headers.get("Authorization") for request in second.requests} == {None}
    assert KEY not in caplog.text
    assert KEY not in repr(window.view.transcript)
    await window.close()


REFUSED = ServerScript(status=400, body='{"error": {"message": "Unsupported value: \'temperature\'"}}')
STREAMS: dict[str, tuple[str, list[JsonObject]]] = {
    "openai_compat": (
        "/v1/chat/completions",
        [{"choices": [{"index": 0, "delta": {"content": "Hello."}, "finish_reason": "stop"}]}],
    ),
    "gemini": (
        "/v1/models/m-1:streamGenerateContent",
        [{"candidates": [{"content": {"parts": [{"text": "Hello."}]}, "finishReason": "STOP"}]}],
    ),
}


@pytest.mark.parametrize("kind", STREAMS)
async def test_a_model_that_takes_no_temperature_answers_all_the_same(
    tmp_path: Path, servers: tuple[FakeServer, FakeServer], kind: str
) -> None:
    """With the real HTTP adapters. The one of Anthropic never sends it."""
    server, _other = servers
    path, answer = STREAMS[kind]
    taken = ServerScript(chunks=[sse(chunk) for chunk in answer])
    server.script(
        "POST", path, ServerScript(choose=lambda body: REFUSED if "temperature" in str(body) else taken)
    )
    window = OpenWindow(tmp_path)

    def asked() -> list[Recorded]:
        """The questions to the model. The others ask how large its context is, which has its own tests."""
        return [request for request in server.requests if request.path == path]

    window.start["profiles"] = _profile(kind=kind, base_url=server.base_url)
    window.write()
    window.provider_factory = create_provider
    await window.open()
    window.write(profiles=_profile(kind=kind, base_url=server.base_url, temperature=0.3))
    assert not window.connection.refuses_temperature("P", 0.3)
    await window.turn()
    assert window.controller.history[-1].content == "Hello."
    sent = len(asked())
    await window.turn()
    assert window.controller.history[-1].content == "Hello."
    assert len(asked()) == sent + 1  # it does not try again
    refused = window.connection.refuses_temperature
    assert [refused("P", 0.3), refused("P", 0.5), refused("Q", 0.3)] == [True, False, False]

    limits = {"kind": kind, "base_url": server.base_url, "max_output_tokens": 77}
    window.write(profiles=_profile(**limits, temperature=0.3))
    await window.turn()
    assert len(asked()) == sent + 2  # nor with another limit
    window.write(profiles=_profile(**limits, temperature=0.5))
    await window.turn()
    another = asked()[sent + 2]
    assert '"temperature": 0.5' in json.dumps(another.body)
    told = [event for event in window.view.events() if isinstance(event, TemperatureLeftOut)]
    assert told == [TemperatureLeftOut("m-1", 0.3), TemperatureLeftOut("m-1", 0.5)]
    window.write(profiles=_profile(**limits, default_model="m-2", temperature=0.5))
    window.connection.follow_settings()  # as after Apply
    assert not refused("P", 0.5)  # another model may take it
    await window.close()


LIMITS: dict[str, dict[str, object]] = {
    "openai_compat": {"temperature": 0.3, "max_tokens": 77},
    "gemini": {"generationConfig": {"temperature": 0.3, "maxOutputTokens": 77}},
    "anthropic": {"max_tokens": 77},  # its API takes no temperature
}


@pytest.mark.parametrize("kind", LIMITS)
async def test_the_limits_of_the_settings_are_in_what_really_goes_out(
    tmp_path: Path, servers: tuple[FakeServer, FakeServer], kind: str
) -> None:
    """From the settings file to the bytes for each kind of server. Without them, the request has neither."""
    server, _other = servers
    window = OpenWindow(tmp_path)
    window.start["profiles"] = _profile(kind=kind, base_url=server.base_url)
    window.write()
    window.provider_factory = create_provider
    await window.open()
    await window.turn()  # the server knows no such path: only what is asked matters here
    window.write(
        profiles=_profile(kind=kind, base_url=server.base_url, temperature=0.3, max_output_tokens=77)
    )
    await window.turn()
    before, after = (request.body for request in server.requests if request.method == "POST")
    assert before is not None
    assert after is not None
    names = LIMITS[kind].keys() | {"temperature"}
    assert {name: after[name] for name in names if name in after} == LIMITS[kind]
    usual = {"max_tokens": before.get("max_tokens")} if kind == "anthropic" else {}  # which it always needs
    assert {name: before[name] for name in names if name in before} == usual
    assert usual != LIMITS[kind]
    await window.close()


# What allows less ------------------------------------------------------------------------------


async def test_changes_are_refused_from_the_next_message_and_that_restarts_nothing(tmp_path: Path) -> None:
    window, _pid = await _mcp_window(tmp_path, stage_changes="approve-writes")
    try:
        assert (await window.results(EDIT))[0].startswith("applied 1 op(s)")
        servers = [mcp_server(tmp_path)]
        window.write(mcp_servers=servers, stage_changes="ask")
        assert await window.results(EDIT) == [DENIED_TEXT]  # the user, who was asked
        assert (len(window.gate.asked), window.view.statuses[-1], window.view.approved) == (1, READY, False)
        window.write(mcp_servers=servers, stage_changes="deny-all")
        window.gate.answer = ApprovalDecision.APPROVED
        assert await window.results(EDIT) == [SETTING_DENIED_TEXT]
        assert (len(window.gate.asked), window.view.statuses[-1]) == (1, REFUSES)
        assert window.new_notices() == [
            "LM Chat asks about each stage change again (stage_changes in the settings file).",
            "Stage changes, Python code and MCP tools are refused (stage_changes in the settings file).",
        ]
        assert (len(window.scene.applied), window.model.connected, _starts(tmp_path)) == (1, [URL], 1)
    finally:
        await window.close()


async def test_refusing_also_ends_the_approval_for_the_session(tmp_path: Path) -> None:
    window = await OpenWindow(tmp_path).open()
    window.approval.remember(window.scene.stage_key())  # the box of the prompt
    assert (await window.results(EDIT))[0].startswith("applied 1 op(s)")
    window.write(stage_changes="deny-all")
    assert await window.results(EDIT) == [SETTING_DENIED_TEXT]
    window.write(stage_changes="ask")
    assert await window.results(EDIT) == [SETTING_DENIED_TEXT]  # that allows more, so it waits
    await window.close()


@pytest.mark.parametrize("retry", [False, True])
async def test_what_comes_while_the_window_connects_counts_for_the_first_message(
    tmp_path: Path, retry: bool
) -> None:
    """The try that runs has begun with the settings of before, and the user was told the new ones."""
    model = _profile(default_model="")
    window = OpenWindow(tmp_path, {"stage_changes": "approve-writes", "profiles": model})
    window.model.answers.clear()
    if retry:  # the server was down at the start, and does not answer the message either
        window.model.answers.set()
        window.model.down.add(URL)
        await asyncio.wait_for(window.connection.connect(window), TIMEOUT_S)
        window.model.down.clear()
        window.model.answers.clear()
        window.model.asked.clear()
        first = window.controller.submit("Go")
        await asyncio.wait_for(window.model.asked.wait(), TIMEOUT_S)
        window.controller.stop()
        assert first is not None
        await asyncio.wait([first])
    connecting = window.connection.connect(window) if not retry else None
    await asyncio.wait_for(window.model.asked.wait(), TIMEOUT_S)
    window.write(stage_changes="deny-all", profiles=model)
    window.connection.follow_settings()
    assert window.new_notices() == [
        "Stage changes, Python code and MCP tools are refused (stage_changes in the settings file)."
    ]
    window.model.answers.set()
    if connecting is not None:
        await asyncio.wait_for(connecting, TIMEOUT_S)
    assert await window.results(EDIT) == [SETTING_DENIED_TEXT]
    await window.close()


async def test_ask_again_while_the_window_connects_counts_for_the_message_that_waits(tmp_path: Path) -> None:
    window = await OpenWindow(tmp_path, {"stage_changes": "approve-writes"}).open()
    window.model.answers.clear()
    window.write(stage_changes="approve-writes", profiles=_profile(default_model=""))
    window.model.scripts = [calls(EDIT), text_round("ok")]
    turn = window.controller.submit("Go")
    assert turn is not None
    await asyncio.wait_for(window.model.asked.wait(), TIMEOUT_S)
    window.controller.ask_again()
    window.connection.apply_click(_edit(mcp_start_timeout_s=9.0))  # a click about something else
    window.model.answers.set()
    await asyncio.wait_for(turn, TIMEOUT_S)
    assert [m.tool_result.content for m in window.controller.history if m.tool_result] == [DENIED_TEXT]
    assert not window.view.approved
    await window.close()


@pytest.mark.parametrize("what", ["stage changes", "python"])
async def test_a_click_that_takes_away_counts_for_a_message_that_waits_for_the_connection(
    tmp_path: Path, what: str
) -> None:
    more: dict[str, object] = {"stage_changes": "approve-writes", "allow_python": True}
    window = await OpenWindow(tmp_path, more).open()
    window.model.answers.clear()
    window.write(**more, profiles=_profile(default_model=""))
    window.model.scripts = [calls(EDIT), text_round("ok")]
    turn = window.controller.submit("Go")
    assert turn is not None
    await asyncio.wait_for(window.model.asked.wait(), TIMEOUT_S)
    if what == "stage changes":
        window.connection.apply_click(_edit(stage_changes=StageChanges.DENY_ALL))
    else:
        window.connection.apply_click(_edit(allow_python=False))
    window.model.answers.set()
    await asyncio.wait([turn], timeout=TIMEOUT_S)
    results = [m.tool_result.content for m in window.controller.history if m.tool_result]
    if what == "stage changes":
        assert (results, window.view.returned) == ([SETTING_DENIED_TEXT], [])
    else:  # that needs another connection, so the user gets the message back
        assert (results, [text for text, _why in window.view.returned]) == ([], ["Go"])
        await window.send(text_round("ok"))
        assert "run_python" not in {spec.name for spec in window.last.tools}
    await window.close()


@pytest.mark.parametrize(
    ("start", "field"),
    [
        ({}, "allow_python"),
        ({}, "allow_python_in_kit"),  # the field of 2.1, which somebody adds to a file without the other one
        ({"allow_python": True}, "allow_python"),
        ({"allow_python_in_kit": True}, "allow_python_in_kit"),
        ({"allow_python": True, "allow_python_in_kit": True}, "allow_python"),  # both
    ],
)
async def test_python_goes_with_the_next_message(tmp_path: Path, start: Fields, field: str) -> None:
    window = await OpenWindow(tmp_path, start).open()
    window.gate.answer = ApprovalDecision.APPROVED
    assert "ran print(1)" in (await window.send(CODE, text_round("ok")))[0]
    window.write(**{field: False})
    (result,) = await window.send(CODE, text_round("ok"))
    assert "ran print(1)" not in result
    assert "run_python" not in window.offered
    assert "run_python" not in {spec.name for spec in window.last.tools}
    assert window.new_notices() == ["Python code is off now, as the settings file says."]
    await window.close()


@pytest.mark.parametrize("how", ["off", "gone", "all off", "changed", "switch not valid"])
async def test_an_mcp_server_stops_before_the_next_message(tmp_path: Path, how: str) -> None:
    window, pid = await _mcp_window(tmp_path)
    try:
        server = mcp_server(tmp_path)
        changes: dict[str, dict[str, object]] = {
            "off": {"mcp_servers": [{**server, "enabled": False}]},
            "gone": {"mcp_servers": []},
            "all off": {"mcp_servers": [server], "use_mcp_servers": False},
            "changed": {"mcp_servers": [{**server, "env": {"A": "b"}}]},
            "switch not valid": {"mcp_servers": [server], "use_mcp_servers": "true"},
        }
        window.write(**changes[how])
        await window.send(text_round("ok"))
        assert not any(name.startswith("mcp__") for name in window.offered)
        assert has_ended(pid)
        assert _starts(tmp_path) == 1
        stopped, *others = window.new_notices()
        assert stopped == 'MCP server "fake" is stopped: it is off, gone or changed in the settings.'
        new = f'MCP server "fake" is new in the settings, or changed; it starts {LATER}'
        assert others == ([new] if how == "changed" else [])
    finally:
        await window.close()


async def test_without_a_window_the_rule_for_that_goes_with_the_next_message(tmp_path: Path) -> None:
    window = await OpenWindow(
        tmp_path, {"approval_without_window": "approve-writes"}, has_window=False
    ).open()
    assert (await window.results(EDIT))[0].startswith("applied 1 op(s)")
    window.write(approval_without_window="deny-all")
    assert await window.results(EDIT) == [AUTO_DENIED_TEXT]
    window.write(approval_without_window="approve-writes")
    assert await window.results(EDIT) == [AUTO_DENIED_TEXT]
    assert window.new_notices() == [
        "Every change is refused now (approval_without_window in the settings file).",
        'approval_without_window is "approve-writes" in the settings now, which allows more; it counts '
        f"{LATER}",
    ]
    await window.close()


async def test_without_a_window_a_change_of_python_is_not_told_and_restarts_nothing(tmp_path: Path) -> None:
    window = await OpenWindow(tmp_path, has_window=False).open()
    for on in (False, True):
        window.write(allow_python=on)
        await window.send(text_round("ok"))
        assert "run_python" not in window.offered
        assert (window.new_notices(), window.model.connected) == ([], [URL])
    await window.close()


# What allows more --------------------------------------------------------------------------------


async def test_nothing_more_is_allowed_until_the_window_starts_again(tmp_path: Path) -> None:
    window = await OpenWindow(tmp_path, {"allow_python": False}).open()
    window.gate.answer = ApprovalDecision.APPROVED
    more: dict[str, object] = {
        "stage_changes": "approve-writes",
        "allow_python": True,
        "mcp_servers": [mcp_server(tmp_path)],
    }
    window.write(**more)
    for told in (
        [
            f'stage_changes is "approve-writes" in the settings now, which allows more; it counts {LATER}',
            f"Python code is on in the settings now; the model can use it {LATER}",
            f'MCP server "fake" is new in the settings, or changed; it starts {LATER}',
        ],
        [],
    ):
        asked = len(window.gate.asked)
        await window.results(EDIT)
        assert len(window.gate.asked) == asked + 1
        assert window.offered == {spec.name for spec in window.last.tools}
        assert not {name for name in window.offered if name == "run_python" or name.startswith("mcp__")}
        assert (window.new_notices(), window.view.statuses[-1]) == (told, READY)
    await asyncio.wait_for(window.connection.connect(window), TIMEOUT_S)  # to connect again is no start
    assert window.view.statuses[-1] == READY
    assert not (tmp_path / "pid.starts").exists()
    await window.close()

    folder = tmp_path / "again"
    folder.mkdir()
    again = await OpenWindow(folder, more).open()
    assert again.view.statuses[-1] == RUNS
    assert "run_python" in again.offered
    assert any(name.startswith("mcp__") for name in again.offered)
    await again.close()


@pytest.mark.parametrize(
    "start", [{"allow_python": False}, {"allow_python_in_kit": False}], ids=["2.2", "2.1"]
)
@pytest.mark.parametrize("how", ["no field", "no file"])
async def test_the_default_does_not_turn_python_on_in_a_window_that_began_without_it(
    tmp_path: Path, start: Fields, how: str
) -> None:
    """Python is on without the field, so an agent that takes the field out, or the file, would get it."""
    window = await OpenWindow(tmp_path, start).open()
    window.gate.answer = ApprovalDecision.APPROVED
    if how == "no file":
        window.settings.unlink()
    else:
        window.start = {name: value for name, value in window.start.items() if name not in start}
        window.write()
    for told in ([f"Python code is on in the settings now; the model can use it {LATER}"], []):
        (result,) = await window.send(CODE, text_round("ok"))
        assert result.startswith("Error: unknown tool 'run_python'")
        assert "run_python" not in window.offered
        assert "run_python" not in {spec.name for spec in window.last.tools}
        assert [text for text in window.new_notices() if "Python" in str(text)] == told
    (item,) = window.connection.waiting
    window.connection.use_waiting(item)  # and now the user clicks on it
    assert "ran print(1)" in (await window.send(CODE, text_round("ok")))[0]
    await window.close()


# During a turn, and a file that is broken ------------------------------------------------------------


async def test_a_turn_ends_with_the_settings_that_it_began_with(tmp_path: Path) -> None:
    window = await OpenWindow(tmp_path, {"stage_changes": "approve-writes"}).open()

    async def changes_the_file() -> AsyncIterator[StreamEvent]:
        window.write(stage_changes="deny-all", profiles=_profile(default_model="m-2"))
        window.connection.follow_settings()  # as if the panel were opened now
        for event in tool_round(("c2", "apply_scene_ops", json.dumps({"ops": [EDIT]}))):
            yield event

    results = await window.send(calls(EDIT), changes_the_file, text_round("ok"))
    assert [result.startswith("applied 1 op(s)") for result in results] == [True, True]
    assert [request.model for _url, request in window.model.requests] == ["m-1"] * 3
    assert window.new_notices() == []
    assert await window.results(EDIT) == [SETTING_DENIED_TEXT]
    assert window.last.model == "m-2"
    await window.close()


async def test_a_file_in_the_middle_of_an_edit_does_not_cut_the_chat(tmp_path: Path) -> None:
    window = await OpenWindow(tmp_path, {"stage_changes": "approve-writes"}).open()
    whole = window.settings.read_text(encoding="utf-8")
    window.settings.write_text(whole[: len(whole) // 2], encoding="utf-8")
    for notices in (1, 0):
        assert (await window.results(EDIT))[0].startswith("applied 1 op(s)")
        assert len(window.new_notices()) == notices
    window.write(stage_changes="deny-all")
    assert await window.results(EDIT) == [SETTING_DENIED_TEXT]
    assert window.model.connected == [URL]
    await window.close()


# A click in the settings of this window --------------------------------------------------------------


async def test_after_a_click_the_window_uses_all_that_it_changed(tmp_path: Path) -> None:
    window = await OpenWindow(tmp_path, {"allow_python": False}).open()
    window.gate.answer = ApprovalDecision.APPROVED
    from_the_file = SettingsStore(tmp_path / "other.json")
    from_the_file.path.write_text(json.dumps({"mcp_servers": [mcp_server(tmp_path)]}), encoding="utf-8")
    (server,) = from_the_file.load().mcp_servers
    load = window.connection.apply_click(
        lambda s: replace(
            s.with_mcp_server(server), stage_changes=StageChanges.APPROVE_WRITES, allow_python=True
        )
    )
    assert SettingsStore(window.settings).load() == load.settings
    plain, always_asks, code = await window.send(calls(EDIT, CODE_EDIT), CODE, text_round("ok"))
    assert plain.startswith("applied 1 op(s)")
    assert always_asks.startswith("applied 1 op(s)")
    assert "ran print(1)" in code
    assert window.gate.asked == ["apply_scene_ops", "run_python"]  # it gives what the setting gives, no more
    assert any(name.startswith("mcp__") for name in window.offered)
    assert (window.connection.waiting, window.view.approved) == ((), True)
    await window.close()


async def test_a_click_during_a_turn_counts_from_the_next_message(tmp_path: Path) -> None:
    window = await OpenWindow(tmp_path).open()

    async def clicked() -> AsyncIterator[StreamEvent]:
        window.connection.apply_click(_edit(stage_changes=StageChanges.APPROVE_WRITES))
        for event in tool_round(("c2", "apply_scene_ops", json.dumps({"ops": [EDIT]}))):
            yield event

    assert await window.send(clicked, text_round("ok")) == [DENIED_TEXT]
    assert (await window.results(EDIT))[0].startswith("applied 1 op(s)")
    assert len(window.gate.asked) == 1
    await window.close()


def _then(events: Script, *actions: Callable[[], object]) -> Script:
    """``events``, right after ``actions`` of the user, while the turn runs."""
    assert not callable(events)

    async def clicked() -> AsyncIterator[StreamEvent]:
        for action in actions:
            action()
        for event in events:
            yield event

    return clicked


ASK, REFUSE, APPROVE = StageChanges.ASK, StageChanges.DENY_ALL, StageChanges.APPROVE_WRITES


@pytest.mark.parametrize(
    ("clicks", "in_the_turn", "next_message"),
    [
        ((ASK,), DENIED_TEXT, DENIED_TEXT),
        ((REFUSE,), SETTING_DENIED_TEXT, SETTING_DENIED_TEXT),
        ((ASK, APPROVE), DENIED_TEXT, "applied 1 op(s)"),
        ((REFUSE, ASK), SETTING_DENIED_TEXT, DENIED_TEXT),
        ((REFUSE, APPROVE), SETTING_DENIED_TEXT, "applied 1 op(s)"),
    ],
)
async def test_a_click_that_asks_or_refuses_counts_in_the_turn_that_runs(
    tmp_path: Path, clicks: tuple[StageChanges, ...], in_the_turn: str, next_message: str
) -> None:
    """The user, who is asked, says no. What allows more waits for the next message, as always."""
    window = await OpenWindow(tmp_path, {"stage_changes": "approve-writes"}).open()
    actions = [partial(window.connection.apply_click, _edit(stage_changes=rule)) for rule in clicks]
    first, second = await window.send(calls(EDIT), _then(calls(EDIT), *actions), text_round("ok"))
    assert first.startswith("applied 1 op(s)")
    assert (second, window.view.approved) == (in_the_turn, False)
    assert len(window.gate.asked) == (in_the_turn == DENIED_TEXT)
    assert window.view.statuses[-1] == (READY if in_the_turn == DENIED_TEXT else REFUSES)
    (third,) = await window.results(EDIT)
    assert third.startswith(next_message)
    assert window.model.connected == [URL]  # nothing was started again for it
    await window.close()


async def test_a_click_in_a_turn_ends_the_approval_for_the_session_only_if_it_is_about_that(
    tmp_path: Path,
) -> None:
    window = await OpenWindow(tmp_path).open()
    window.approval.remember(window.scene.stage_key())  # the box of the prompt
    apply_click = window.connection.apply_click
    other = partial(apply_click, _edit(mcp_start_timeout_s=9.0))
    # Another program: that waits here, and "ask" is one of the choices again.
    approves = partial(window.write, stage_changes="approve-writes")
    asks = partial(apply_click, _edit(stage_changes=ASK))
    rounds = _then(calls(EDIT), other), _then(calls(EDIT), approves, asks), text_round("ok")
    results = await window.send(*rounds)
    assert [result.startswith("applied 1 op(s)") for result in results] == [True, False]
    assert await window.results(EDIT) == [DENIED_TEXT]
    await window.close()


@pytest.mark.parametrize("again", [False, True])
async def test_python_that_a_click_turned_off_is_refused_in_the_turn_that_runs(
    tmp_path: Path, again: bool
) -> None:
    window = await OpenWindow(tmp_path, {"allow_python": True, "allow_python_in_kit": True}).open()
    window.gate.answer = ApprovalDecision.APPROVED
    apply_click = window.connection.apply_click
    actions = [partial(apply_click, _edit(allow_python=False))]
    if again:
        actions.append(partial(apply_click, _edit(allow_python=True)))
    about_something_else = _then(CODE, partial(apply_click, _edit(mcp_start_timeout_s=9.0)))
    first, second = await window.send(about_something_else, _then(CODE, *actions), text_round("ok"))
    assert "ran print(1)" in first
    assert (second, window.gate.asked) == (PYTHON_OFF_TEXT, ["run_python"])
    (third,) = await window.send(CODE, text_round("ok"))
    assert ("ran print(1)" in third, "run_python" in window.offered) == (again, again)
    await window.close()


@pytest.mark.parametrize("how", ["written again", "as it was", "broken"])
async def test_what_a_click_took_away_in_a_turn_stays_away_whatever_the_agent_writes_then(
    tmp_path: Path, how: str
) -> None:
    more: dict[str, object] = {
        "stage_changes": "approve-writes",
        "allow_python": True,
        "mcp_servers": [mcp_server(tmp_path)],
    }
    window = await OpenWindow(tmp_path, more).open()
    window.gate.answer = ApprovalDecision.DENIED
    before = window.settings.read_bytes()

    async def clicked() -> AsyncIterator[StreamEvent]:
        less = _edit(stage_changes=StageChanges.ASK, allow_python=False, mcp_servers=())
        window.connection.apply_click(less)
        if how == "written again":
            window.write(**more, budgets={"max_repairs": 1})
        else:
            window.settings.write_bytes(before if how == "as it was" else b"{")
        for event in text_round("ok"):
            yield event

    try:
        await window.send(clicked)
        assert await window.results(EDIT) == [DENIED_TEXT]
        assert window.offered == {spec.name for spec in window.last.tools}
        assert not {name for name in window.offered if name == "run_python" or name.startswith("mcp__")}
        assert len(window.connection.waiting) == (0 if how == "broken" else 3)
    finally:
        await window.close()


async def test_of_the_clicks_in_a_turn_the_last_one_about_each_thing_counts(tmp_path: Path) -> None:
    window = await OpenWindow(tmp_path, {"allow_python": False}).open()

    async def clicked() -> AsyncIterator[StreamEvent]:
        more, less = StageChanges.APPROVE_WRITES, StageChanges.ASK
        window.connection.apply_click(_edit(stage_changes=more, allow_python=True))
        window.connection.apply_click(_edit(stage_changes=less, allow_python=False))
        window.write(stage_changes="approve-writes", allow_python=True)  # the agent
        window.connection.apply_click(_edit(mcp_start_timeout_s=9.0))
        for event in text_round("ok"):
            yield event

    await window.send(clicked)
    assert await window.results(EDIT) == [DENIED_TEXT]
    assert "run_python" not in window.offered
    assert [item.field for item in window.connection.waiting] == ["stage_changes", "allow_python"]
    await window.close()


async def test_a_click_on_ask_counts_in_a_window_that_refuses_and_a_file_that_approves(
    tmp_path: Path,
) -> None:
    window = await OpenWindow(tmp_path, {"stage_changes": "deny-all"}).open()
    window.write(stage_changes="approve-writes")  # another program: that waits here
    assert await window.results(EDIT) == [SETTING_DENIED_TEXT]
    window.connection.apply_click(_edit(stage_changes=StageChanges.ASK))
    assert (await window.results(EDIT), window.connection.waiting) == ([DENIED_TEXT], ())
    await window.close()


async def test_a_click_does_not_give_what_another_program_wrote(tmp_path: Path) -> None:
    """An agent with a tool that writes files waits for the user to save anything at all."""
    window = await OpenWindow(tmp_path, {"allow_python": False}).open()
    window.write(stage_changes="approve-writes", allow_python=True)
    window.connection.apply_click(_edit(save_history=True, activity_log=ActivityLog.JSON))
    assert await window.results(EDIT) == [DENIED_TEXT]
    assert "run_python" not in window.offered
    assert [item.field for item in window.connection.waiting] == ["stage_changes", "allow_python"]

    window.connection.use_waiting(window.connection.waiting[0])  # and now the user clicks on that one
    assert window.view.statuses[-1] == RUNS
    assert (await window.results(EDIT))[0].startswith("applied 1 op(s)")
    assert "run_python" not in window.offered
    await window.close()


@pytest.mark.parametrize("how", ["use it", "ask, and approve again"])
async def test_a_click_brings_back_the_approval_after_ask_again(tmp_path: Path, how: str) -> None:
    window = await OpenWindow(tmp_path, {"stage_changes": "approve-writes"}).open()
    window.controller.ask_again()
    assert await window.results(EDIT) == [DENIED_TEXT]
    window.write(stage_changes="approve-writes", budgets={"max_repairs": 1})  # no click of the user
    assert await window.results(EDIT) == [DENIED_TEXT]

    if how == "use it":
        (item,) = window.connection.waiting
        window.connection.use_waiting(item)
    else:
        window.connection.apply_click(_edit(stage_changes=StageChanges.ASK))
        assert await window.results(EDIT) == [DENIED_TEXT]
        window.connection.apply_click(_edit(stage_changes=StageChanges.APPROVE_WRITES))
    assert (window.view.statuses[-1], window.view.approved) == (RUNS, True)
    assert (await window.results(EDIT))[0].startswith("applied 1 op(s)")

    window.controller.ask_again()  # and that ends it again
    assert await window.results(EDIT) == [DENIED_TEXT]
    await window.close()


async def test_a_click_on_another_model_connects_at_once_and_a_message_waits_for_it(tmp_path: Path) -> None:
    window = await OpenWindow(tmp_path).open()
    window.connection.apply_click(lambda s: s.with_profile(replace(s.profile(), default_model="m-2")))
    assert window.view.statuses[-1] == "Connecting..."
    await window.send(text_round("Hello."))
    assert (window.last.model, window.view.returned) == ("m-2", [])
    window.connection.apply_click(lambda s: s.with_profile(replace(s.profile(), default_model="m-3")))
    async with asyncio.timeout(TIMEOUT_S):
        await window.view.ready.wait()  # without a message
    assert window.view.statuses[-1] == "Ready. P: m-3"
    await window.close()


@pytest.mark.parametrize("starts", [False, True], ids=["alone", "while an MCP server starts"])
async def test_a_message_does_not_wait_for_the_list_of_a_slow_server(tmp_path: Path, starts: bool) -> None:
    """The profile names its model, so the message can go as soon as the window is connected. Meanwhile, the
    server is asked whether it is there, for the status."""
    window = await OpenWindow(tmp_path).open()
    window.model.answers.clear()
    server = McpServerConfig("fake", sys.executable, ("-I", SERVER, "modern", str(tmp_path / "pid")))
    servers = (server,) if starts else ()
    window.connection.apply_click(
        lambda s: replace(s.with_profile(replace(s.profile(), default_model="m-2")), mcp_servers=servers)
    )
    await window.send(text_round("Hello."))
    assert (window.last.model, window.view.returned) == ("m-2", [])
    assert any(name.startswith("mcp__") for name in window.offered) == starts
    assert not [status for status in window.view.statuses if "no answer in" in status]  # which takes 5 s
    assert window.view.statuses[-1] == "Ready. P: m-2"
    await window.close()


async def test_a_message_that_waited_does_not_hide_that_an_mcp_server_did_not_start(tmp_path: Path) -> None:
    """Its turn begins as soon as the window is connected, so the user gets the card after it."""
    window = await OpenWindow(tmp_path).open()
    server = McpServerConfig("notes", str(tmp_path / "no such program"))
    window.connection.apply_click(_edit(mcp_servers=(server,)))
    await window.send(text_round("Hello."))
    (card,) = window.view.problems
    assert card.text == 'The MCP server "notes" did not start, so the AI goes on without its tools.'
    await window.send(text_round("Hello."))
    assert window.view.problems == ()
    await window.close()


CLICKS = frozenset({"apply_click", "use_waiting", "approve_again", "choose_again"})
"""The ways to more permission without a new start."""
MAY_NAME_A_CLICK = frozenset(
    {"agent.approval", "app.chat", "app.connection", "app.settings_in_use", "app.settings_panel"}
)


def test_only_the_settings_of_the_window_name_the_ways_of_a_click() -> None:
    """No tool, no message of an MCP client and no answer of a model leads to code that calls one."""
    naming: set[str] = set()
    for module in scan():
        names: set[str] = set()
        for node in ast.walk(ast.parse(module.path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute):
                names.add(node.attr)
            elif isinstance(node, ast.FunctionDef | ast.Name):
                names.add(node.name if isinstance(node, ast.FunctionDef) else node.id)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in CLICKS:
                names.add(node.value)  # getattr
        if names & CLICKS:
            naming.add(module.name.removeprefix(f"{PACKAGE}."))
    drawing = {name for name in naming if name.startswith("kit.")}  # what passes the clicks on
    assert naming - drawing <= MAY_NAME_A_CLICK
    assert {"app.connection", "app.settings_in_use"} <= naming
