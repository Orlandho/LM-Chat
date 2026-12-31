# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The window says "Ready" only when the server of the model answers, and shows a card if not (LMCHAT-133).

The profile names its model here, so connecting costs no request (``test_connection.py`` has the other case).
The controller, the connection and the agent graph are the real ones, and so are the HTTP adapter and the MCP
servers where they are used. The waits between the tries are simulated.
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import sys
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from functools import partial
from math import inf
from pathlib import Path

import pytest

from orlandodorival.lm_chat.agent import ApprovalGate, StageChanges
from orlandodorival.lm_chat.agent.approval import STAGE_CHANGES_NOTES
from orlandodorival.lm_chat.app.chat import THINKING
from orlandodorival.lm_chat.app.compose import ProviderFactory, Services, build_services, close_resources
from orlandodorival.lm_chat.app.connection import Connection, ServiceFactory
from orlandodorival.lm_chat.app.panel_state import Kind, Tab
from orlandodorival.lm_chat.app.problems import ModelServer, Problem, Retry
from orlandodorival.lm_chat.app.settings import AppSettings, ProviderProfile
from orlandodorival.lm_chat.app.settings_panel import SettingsController
from orlandodorival.lm_chat.app.status import ModelState, StatusProbe
from orlandodorival.lm_chat.domain import (
    Message,
    ProviderError,
    ProviderErrorCause,
    ProviderErrorKind,
    StreamError,
    StreamEvent,
)
from orlandodorival.lm_chat.providers import ProviderConfig, ProviderKind
from orlandodorival.lm_chat.providers.presets import create_provider
from orlandodorival.lm_chat.tools.mcp import McpHub, McpServerConfig, McpServerState, kill_all_now

from ..agent.fakes import FakeGate, text_round, tool_round
from ..providers.fake_server import FakeServer, Script, nobody
from ..tools.test_mcp import SERVER, has_ended
from .test_chat import Hang, RecordingView
from .test_connection import (
    DOWN,
    NOT_SENT,
    TIMEOUT_S,
    Host,
    Model,
    _until,  # pyright: ignore[reportPrivateUsage]
)
from .test_open_window import OpenWindow

KEEPS_TRYING = f"Not connected: {DOWN}. LM Chat keeps trying."
READY = "Ready. P: m-1"
NO_LIST = 'localhost:1234 gives no list of models, so nobody knows yet if the model "m-1" works.'
OFF = ProviderError(ProviderErrorKind.NETWORK, DOWN, retryable=True)
LOST = StreamError(ProviderErrorKind.NETWORK, DOWN, retryable=True)
REJECTED = ProviderError(ProviderErrorKind.AUTH, "HTTP 401: wrong key", status=401)


class Named(ServiceFactory):
    """The factory of a host, for a profile that names its model."""

    def __init__(
        self,
        provider_factory: ProviderFactory = create_provider,
        *,
        base_url: str = "http://localhost:1234/v1",
        model: str = "m-1",
        api_key: str = "",
        servers: Sequence[McpServerConfig] = (),
        stage_changes: StageChanges = StageChanges.ASK,
        mcp_grace_s: float | None = None,
    ) -> None:
        config = ProviderConfig(ProviderKind.OPENAI_COMPAT, base_url, api_key)
        self.profile = ProviderProfile("P", config, model)
        self._settings = AppSettings((self.profile,), "P", tuple(servers), stage_changes=stage_changes)
        self._provider_factory = provider_factory
        self._mcp_grace_s = mcp_grace_s

    @property
    def server(self) -> ModelServer:
        return ModelServer.of(self.profile, {})

    async def build(self, approval: ApprovalGate | None) -> Services:
        return await build_services(
            self._settings,
            approval=approval,
            scene=None,
            provider_factory=self._provider_factory,
            environ={},
            mcp_grace_s=self._mcp_grace_s,
        )


class ServedWindow(OpenWindow):
    """``OpenWindow`` that names the server of the model, as ``kit/extension.py`` does."""

    @property
    def server(self) -> ModelServer:
        return ModelServer.of(self.in_use.settings.profile(), {})


async def _connect(host: Host, factory: Named) -> None:
    await asyncio.wait_for(host.connection.connect(factory), TIMEOUT_S)


def _card(view: RecordingView) -> Problem:
    (problem,) = view.problems
    return problem


async def _state(host: Host) -> ModelState:
    """What ``await get_extension().status()`` says of the connection."""
    services = host.connection.services
    assert services is not None
    assert services.status is not None
    return (await services.status.ask(turn_running=False, unsaved_changes=None)).connection


# At the start


async def test_with_its_server_off_a_named_model_is_not_ready() -> None:
    """2.1.0 said "Ready" until the first message failed, and after it."""
    host, model = Host(stop_at=10), Model(error=OFF)
    await _connect(host, Named(model.client))
    assert host.view.statuses == ["Not connected.", "Connecting...", KEEPS_TRYING]
    assert await _state(host) is ModelState.NOT_CONNECTED
    card = _card(host.view)
    assert card.text.startswith("Nobody answered at localhost:1234")
    assert (card.fix, card.detail) == (Tab.MODEL, DOWN)
    assert card.retry is Retry.SERVER

    await asyncio.wait_for(host.time.stopped.wait(), TIMEOUT_S)
    assert host.time.waits == [2, 4, 8]  # as when the profile names no model
    assert (model.clients, model.most_clients) == (1, 1)  # the graph stays
    model.error = None
    host.time.go_on.set()
    await asyncio.wait_for(host.view.ready.wait(), TIMEOUT_S)
    assert host.view.statuses[-1] == READY
    assert host.view.problems == ()
    assert await _state(host) is ModelState.CONNECTED
    await host.close()
    assert model.clients == 0


async def test_a_message_goes_at_once_also_while_nobody_answers() -> None:
    """It is the best question: a server can answer it and be slow with its list."""
    host, model = Host(stop_at=0), Model(text_round("Hello."), error=OFF)
    await _connect(host, Named(model.client))
    asked = model.asked
    model.error = None
    await host.chat("Hi")
    assert host.controller.history == (Message.user("Hi"), Message.assistant("Hello."))
    assert host.view.returned == []
    assert host.view.statuses[-2:] == ["Thinking...", READY]
    assert host.view.problems == ()
    assert model.asked == asked  # the answer said enough, and ends the tries
    host.time.go_on.set()
    for _ in range(20):
        await asyncio.sleep(0)
    assert model.asked == asked
    await host.close()


async def test_a_message_can_be_sent_while_the_server_is_asked() -> None:
    """A server that is slow with its list holds nobody, and its late answer says nothing new."""
    host, model = Host(stop_at=inf), Model(text_round("Hello."))
    model.hang()
    connecting = host.connection.connect(Named(model.client))
    await asyncio.wait_for(model.waiting.wait(), TIMEOUT_S)
    assert host.controller.connected
    assert host.controller.status == "Connecting..."  # and not Ready: nobody knows
    await host.chat("Hi")
    assert host.controller.history[-1] == Message.assistant("Hello.")
    assert host.controller.status == READY
    model.error = OFF  # what the question gets is older than the answer
    model.answers.set()
    await asyncio.wait_for(connecting, TIMEOUT_S)
    assert (host.controller.status, host.view.problems, host.time.waits) == (READY, (), [])
    await host.close()


@pytest.mark.parametrize(
    "error",
    [
        ProviderError(ProviderErrorKind.AUTH, "HTTP 403", status=403),
        ProviderError(ProviderErrorKind.NOT_FOUND, "HTTP 404", status=404),
        ProviderError(ProviderErrorKind.BAD_REQUEST, "HTTP 405", status=405),
        ProviderError(ProviderErrorKind.SERVER, "HTTP 501", status=501, retryable=True),
        ProviderError(ProviderErrorKind.PROTOCOL, "response is not valid JSON"),
        RuntimeError("a bug of the adapter"),
    ],
    ids=str,
)
async def test_a_server_that_gives_no_list_is_not_off(error: Exception) -> None:
    """It can work all the same, and nobody knows it until there is an answer."""
    host, model = Host(stop_at=inf), Model(text_round("Hello."))
    model.error = error
    await _connect(host, Named(model.client))
    nobody_knows = "" if isinstance(error, RuntimeError) else f". {NO_LIST}"
    assert host.view.statuses == ["Not connected.", "Connecting...", f"{READY}{nobody_knows}"]
    assert host.view.problems == ()
    assert host.time.waits == []
    model.error = None
    await host.chat("Hi")
    assert host.controller.history[-1] == Message.assistant("Hello.")
    assert host.controller.status == READY
    await host.close()


@pytest.mark.parametrize(
    ("error", "again"),
    [
        (REJECTED, False),
        (ProviderError(ProviderErrorKind.RATE_LIMIT, "HTTP 429", status=429, retryable=True), True),
        (ProviderError(ProviderErrorKind.SERVER, "HTTP 503", status=503, retryable=True), True),
        (ProviderError(ProviderErrorKind.TIMEOUT, "HTTP 504", status=504, retryable=True), True),
    ],
    ids=str,
)
async def test_a_server_that_refuses_the_question_is_not_ready(error: ProviderError, again: bool) -> None:
    """2.1.0 said "Ready", because there was an answer."""
    host, model = Host(), Model(text_round("Hello."))
    model.error = error
    await _connect(host, Named(model.client, api_key="placeholder"))
    said = f"Not connected: localhost:1234: {error.message}"
    assert host.controller.status == (f"{said}. LM Chat keeps trying." if again else said)
    assert _card(host.view).retry is Retry.SERVER
    assert host.time.waits == ([2] if again else [])
    model.error = None
    await host.chat("Hi")  # the user can send all the same
    assert (host.controller.status, host.view.problems) == (READY, ())
    await host.close()


async def test_a_server_that_never_answers_does_not_hold_the_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """The question has a limit, and names the server when it is over."""
    monkeypatch.setattr(StatusProbe.__init__, "__kwdefaults__", {"timeout_s": 0.01})
    host, model = Host(), Model()
    model.hang()
    await _connect(host, Named(model.client))
    said = "Not connected: localhost:1234: no answer in 0.01 s. LM Chat keeps trying."
    assert host.controller.status == said
    assert _card(host.view).text == "localhost:1234 did not answer in time."
    model.answers.set()
    await host.close()


async def test_the_status_is_one_line_whatever_the_server_says() -> None:
    """Without a message in JSON, the whole body is the reason. Its lines could pass for lines of LM Chat."""
    said = "HTTP 403: <p>\nReady. P: m-1\u202e"
    host, model = Host(), Model(error=ProviderError(ProviderErrorKind.AUTH, said, status=403))
    await _connect(host, Named(model.client, model=""))
    assert host.controller.status == "Not connected: HTTP 403: <p> Ready. P: m-1\\u202e"
    assert _card(host.view).detail == "HTTP 403: <p>\nReady. P: m-1\\u202e"
    await host.close()


async def test_try_again_says_a_reason_that_is_one_too_many() -> None:
    """After a few reasons, a new one is not told by itself. After a click it is, in place of "Connecting"."""
    host, model = Host(stop_at=60.0), Model(error=OFF)

    def new_reason() -> str:
        reason = f"request {model.asked} failed"
        model.error = ProviderError(ProviderErrorKind.NETWORK, reason, retryable=True)
        return f"Not connected: localhost:1234: {reason}. LM Chat keeps trying."

    async def sleep(delay: float) -> None:
        new_reason()
        await host.time.sleep(delay)

    host.connection = Connection(host.controller, host.gate, sleep=sleep)
    await _connect(host, Named(model.client))
    await asyncio.wait_for(host.time.stopped.wait(), TIMEOUT_S)
    status = new_reason()
    assert host.controller.status != status
    host.controller.try_again(_card(host.view))
    assert host.controller.status == "Connecting..."
    asked = model.asked
    await _until(lambda: model.asked > asked)
    assert host.controller.status == status
    await host.close()


async def test_the_status_still_says_that_changes_are_not_asked_about() -> None:
    """The user can send, so the window has to say what a turn may do without asking."""
    host, model = Host(), Model(error=OFF)
    await _connect(host, Named(model.client, stage_changes=StageChanges.APPROVE_WRITES))
    assert host.controller.status.startswith(f"{KEEPS_TRYING} ")
    assert "stage_changes in the settings file" in host.controller.status
    host.controller.ask_again()
    assert host.controller.status == KEEPS_TRYING
    await host.close()


async def test_a_new_chat_does_not_make_it_ready() -> None:
    host, model = Host(), Model(error=OFF)
    await _connect(host, Named(model.client))
    assert host.controller.new_chat()
    assert host.controller.status == KEEPS_TRYING
    assert _card(host.view).retry is Retry.SERVER  # it is not about the chat
    await host.close()


async def test_a_new_limit_does_not_make_it_ready(tmp_path: Path) -> None:
    """Another limit in the settings file counts over the same connection, which has not changed."""
    window, model = OpenWindow(tmp_path), Model(error=OFF)
    window.provider_factory = model.client
    await window.open()
    before = _card(window.view)
    window.write(budgets={"max_tool_rounds": 1})
    window.connection.follow_settings()
    assert len(window.view.notices()) == 1  # it was read
    assert window.controller.status == KEEPS_TRYING
    assert _card(window.view) == before
    assert (model.clients, model.most_clients) == (1, 1)
    await window.close()


# After a turn


async def test_after_a_turn_that_lost_its_server_the_status_says_so(caplog: pytest.LogCaptureFixture) -> None:

    async def goes_off() -> AsyncIterator[StreamEvent]:
        model.error = OFF
        yield LOST

    host, model = Host(stop_at=1), Model(text_round("One."), goes_off, text_round("Two."))
    await _connect(host, Named(model.client))
    await host.chat("One?")
    assert host.controller.status == READY
    await host.chat("Two?")
    assert host.controller.status == KEEPS_TRYING
    assert await _state(host) is ModelState.NOT_CONNECTED
    card = _card(host.view)  # one card, and not one more for the connection
    assert (card.retry, card.fix) == (Retry.MESSAGE, Tab.MODEL)
    assert "localhost:1234" in card.text

    model.error = None
    host.time.go_on.set()
    await asyncio.wait_for(host.view.ready.wait(), TIMEOUT_S)
    assert host.controller.status == READY
    assert _card(host.view) == card  # that message has no answer yet
    assert host.controller.try_again(card, "typed") == "typed"
    turn = host.controller.task
    assert turn is not None
    await asyncio.wait_for(turn, TIMEOUT_S)
    assert host.controller.history[2:] == (Message.user("Two?"), Message.assistant("Two."))
    assert host.view.problems == ()
    logged = [r.getMessage() for r in caplog.records if r.name.endswith("app.connection")]
    assert logged == [f"LM-Chat is not connected: {DOWN}. LM Chat keeps trying."]
    await host.close()


@pytest.mark.parametrize(
    ("error", "said"),
    [
        (
            StreamError(ProviderErrorKind.AUTH, "HTTP 401", 401),
            "localhost:1234 wants a key, and there is none",
        ),
        (
            StreamError(ProviderErrorKind.AUTH, "HTTP 402", 402, cause=ProviderErrorCause.NO_CREDIT),
            "wants a payment before it answers",
        ),
        (StreamError(ProviderErrorKind.NOT_FOUND, "HTTP 404", 404), 'did not find the model "m-1"'),
        (StreamError(ProviderErrorKind.BAD_REQUEST, "HTTP 400", 400), "did not accept the request for"),
        (StreamError(ProviderErrorKind.RATE_LIMIT, "HTTP 429", 429, True), "takes no more requests now"),
        (StreamError(ProviderErrorKind.SERVER, "HTTP 500", 500, True), "answered with an error of its own"),
        (StreamError(ProviderErrorKind.CONTEXT_LENGTH, "HTTP 400", 400), ""),  # the model works
        (StreamError(ProviderErrorKind.REFUSAL, "HTTP 400", 400), ""),
    ],
    ids=lambda value: str(value)[:60],
)
async def test_after_a_turn_that_the_server_refused_the_status_says_so(error: StreamError, said: str) -> None:
    host, model = Host(stop_at=0), Model(*[[error]] * 9, error=OFF)
    await _connect(host, Named(model.client))
    assert host.controller.status == KEEPS_TRYING
    model.error = None
    await host.chat("Hi")
    asked = model.asked
    for _ in range(20):  # the list of models is all right, and changes nothing about it
        await asyncio.sleep(0)
    assert model.asked >= asked
    status = host.controller.status
    assert status.startswith("No answer to your last message: localhost:1234 ") if said else status == READY
    assert said in status
    assert _card(host.view).retry is Retry.MESSAGE
    assert host.controller.new_chat()  # which has no last message
    assert host.controller.status == status.removeprefix("No answer to your last message: ")
    model.scripts[:] = [text_round("Hello.")]
    await host.chat("Again")
    assert host.controller.status == READY
    await host.close()


async def test_after_stop_the_user_still_sees_that_nobody_answers() -> None:
    hang = Hang()
    host, model = Host(), Model(hang, error=OFF)
    await _connect(host, Named(model.client))
    card = _card(host.view)
    model.error = None
    turn = host.send("Hi")
    await asyncio.wait_for(hang.reached.wait(), TIMEOUT_S)
    assert host.view.problems == ()  # none while a turn runs
    host.controller.stop()
    with pytest.raises(asyncio.CancelledError):
        await turn
    assert host.controller.status == "Stopped."
    assert _card(host.view) == card
    await host.close()


# "Try again" on the card of the connection


@pytest.mark.parametrize("model_name", ["m-1", ""], ids=["named", "the first one"])
async def test_try_again_looks_for_the_server_at_once(model_name: str) -> None:
    host, model = Host(), Model(error=OFF)
    await _connect(host, Named(model.client, model=model_name))
    for error, status in ((OFF, KEEPS_TRYING), (None, READY)):
        model.error, asked = error, model.asked
        model.hang()
        assert host.controller.try_again(_card(host.view), "half a mess") == "half a mess"
        assert host.controller.status == "Connecting..."
        assert host.controller.try_again(_card(host.view)) == ""  # a second click joins the first
        model.answers.set()
        await _until(lambda: host.controller.status != "Connecting...")
        assert (host.controller.status, model.asked) == (status, asked + 1)
    assert host.view.problems == ()
    assert host.controller.history == ()
    await host.close()


@pytest.mark.parametrize(
    ("typed", "left"),
    [
        ("Make a cube", ""),  # as the window gave it back
        ("Make a cube\nAnd now?", "And now?"),  # with what was typed meanwhile
        ("Make a red cube", None),  # the user changed it, so it is not that message any more
        ("", None),
    ],
)
async def test_try_again_sends_the_message_that_found_no_server(typed: str, left: str | None) -> None:
    host, model = Host(), Model(text_round("Done."), error=OFF)
    await _connect(host, Named(model.client, model=""))
    await host.chat("Make a cube")
    assert host.view.returned == [("Make a cube", KEEPS_TRYING)]
    assert host.controller.status == f"{KEEPS_TRYING} {NOT_SENT}"
    model.error = None
    before = host.controller.task
    assert host.controller.try_again(_card(host.view), typed) == (typed if left is None else left)
    if left is None:
        assert host.controller.task is before
        await asyncio.wait_for(host.view.ready.wait(), TIMEOUT_S)
        assert host.controller.history == ()
    else:
        turn = host.controller.task
        assert turn is not None
        await asyncio.wait_for(turn, TIMEOUT_S)
        assert host.controller.history == (Message.user("Make a cube"), Message.assistant("Done."))
    await host.close()


async def test_try_again_sends_that_message_also_when_it_has_to_connect_from_the_start() -> None:
    host, model = Host(), Model(text_round("Done."), error=OFF)
    await _connect(host, Named(model.client, model=""))
    model.error = REJECTED  # so nothing is tried again by itself
    await host.chat("Make a cube")
    model.error = None
    assert host.controller.try_again(_card(host.view), "Make a cube") == ""
    turn = host.controller.task
    assert turn is not None
    await asyncio.wait_for(turn, TIMEOUT_S)
    assert host.controller.history == (Message.user("Make a cube"), Message.assistant("Done."))
    await host.close()


@pytest.mark.parametrize("then", ["Stop", "New chat"])
async def test_try_again_does_not_send_what_the_user_took_back(then: str) -> None:
    """The text is in the prompt, as after a message that found no server. Only the user sends it now."""
    host, model = Host(), Model(text_round("Done."), error=OFF)
    await _connect(host, Named(model.client, model=""))
    if then == "Stop":
        model.hang()
        turn = host.send("Make a cube")
        await asyncio.wait_for(model.waiting.wait(), TIMEOUT_S)
        host.controller.stop()
        await asyncio.gather(turn, return_exceptions=True)
        model.answers.set()
    else:
        await host.chat("Make a cube")
        assert host.controller.new_chat()
    assert [text for text, _why in host.view.returned] == ["Make a cube"]
    model.error = None
    assert host.controller.try_again(_card(host.view), "Make a cube") == "Make a cube"
    await asyncio.wait_for(host.view.ready.wait(), TIMEOUT_S)
    assert (host.controller.history, model.requests) == ((), [])
    assert host.controller.status == READY
    await host.close()


async def test_try_again_connects_when_waiting_did_not_help() -> None:
    """The server rejected the key, so nothing was tried again. Then its owner let it in."""
    host, model = Host(stop_at=inf), Model(error=REJECTED)
    await _connect(host, Named(model.client, model="", api_key="placeholder"))
    card = _card(host.view)
    assert card.text == "localhost:1234 refused the key."
    assert (card.fix, card.note, host.time.waits) == (Tab.MODEL, "", [])
    model.error = None
    assert host.controller.try_again(card) == ""
    await asyncio.wait_for(host.view.ready.wait(), TIMEOUT_S)
    assert (host.controller.status, host.view.problems) == (READY, ())
    assert (model.clients, model.most_clients) == (1, 1)
    await host.close()


async def test_a_failed_message_can_be_sent_again_over_another_connection() -> None:
    """The user corrected the settings. The first connection with them fails too, and says so."""
    host, old, new = Host(stop_at=inf), Model([LOST]), Model(text_round("Done."), error=REJECTED)
    await _connect(host, Named(old.client))
    await host.chat("Make a cube")
    failed = _card(host.view)
    await _connect(host, Named(new.client, model=""))
    assert len(host.view.problems) == 2  # the message has no answer, and there is no connection
    assert host.view.problems[0] == failed

    for error in (REJECTED, None):
        new.error = error
        host.controller.try_again(failed, "typed")
        turn = host.controller.task
        assert turn is not None
        await asyncio.wait_for(turn, TIMEOUT_S)
        assert host.view.returned == []  # it is in the chat, so it does not go to the prompt
        assert (host.view.problems == ()) is (error is None)
    assert host.controller.history == (Message.user("Make a cube"), Message.assistant("Done."))
    await host.close()


async def test_after_a_failed_turn_the_server_of_new_settings_has_its_own_card() -> None:
    """The user changed the address, and nobody answers there either. The first card names the old one."""
    host, old, new = Host(), Model([LOST]), Model(error=OFF)
    await _connect(host, Named(old.client))
    await host.chat("Make a cube")
    await _connect(host, Named(new.client, base_url="http://gpu.example:8000/v1"))
    assert [(problem.text.split(":")[0], problem.retry) for problem in host.view.problems] == [
        ("Nobody answered at localhost", Retry.MESSAGE),
        ("Nobody answered at gpu.example", Retry.SERVER),
    ]
    await host.close()


# MCP servers


async def test_an_mcp_server_that_does_not_start_is_a_card(tmp_path: Path) -> None:
    """Until the next message. "Try again" starts it again, and then all is well."""
    script = tmp_path / "server.py"
    config = McpServerConfig("notes", sys.executable, ("-I", str(script), "modern", str(tmp_path / "pid")))
    host, model = Host(stop_at=inf), Model(text_round("Hello."), text_round("Hello."))
    await _connect(host, Named(model.client, servers=[config]))
    card = _card(host.view)
    assert card.text == 'The MCP server "notes" did not start, so the AI goes on without its tools.'
    assert (card.fix, card.retry) == (Tab.MCP, Retry.CONNECTION)
    assert card.detail.startswith("notes: skipped: ")
    assert host.controller.status == READY
    await host.chat("Hi")
    assert host.view.problems == ()  # the user knows it

    await _connect(host, Named(model.client, servers=[config]))
    card = _card(host.view)
    shutil.copy(SERVER, script)
    host.view.ready.clear()
    assert host.controller.try_again(card, "typed") == "typed"
    await asyncio.wait_for(host.view.ready.wait(), TIMEOUT_S)
    assert host.view.problems == ()
    services = host.connection.services
    assert services is not None
    assert "mcp__notes__echo" in services.tool_names
    await host.close()


async def test_an_mcp_server_that_stops_after_its_start_is_a_card_until_it_runs_again(tmp_path: Path) -> None:
    """LMCHAT-167. The next call of one of its tools starts it again, if it can."""
    script = tmp_path / "server.py"
    shutil.copy(SERVER, script)
    config = McpServerConfig("notes", sys.executable, ("-I", str(script), "modern", str(tmp_path / "pid")))
    crash, echo = tool_round(("c1", "mcp__notes__crash", "{}")), tool_round(("c2", "mcp__notes__echo", "{}"))
    said = text_round("Hello.")
    host, model = Host(stop_at=inf), Model(crash, said, echo, said, crash, said, echo, said)
    changes: list[tuple[McpServerState, ...]] = []
    await _connect(host, Named(model.client, servers=[config]))
    services = host.connection.services
    assert services is not None
    assert services.status is not None
    status = services.status
    host.connection.on_mcp_servers = lambda: changes.append(status.mcp_servers)
    assert host.view.problems == ()
    await host.chat("Hi")
    card = _card(host.view)
    assert card.text == 'The MCP server "notes" stopped, and LM Chat starts it again when the AI needs it.'
    assert (card.fix, card.retry) == (Tab.MCP, Retry.CONNECTION)
    await host.chat("Use it")
    assert host.view.problems == ()

    await host.chat("Hi")
    script.unlink()
    await host.chat("Use it")
    card = _card(host.view)
    assert card.text == (
        'The MCP server "notes" stopped, and could not be started again, so the AI goes on without its tools.'
    )
    assert card.detail.startswith("notes: could not be restarted: ")
    assert [state.runs for (state,) in changes] == [False, True, False, False]  # the settings show it too
    await host.close()


async def test_try_again_on_the_card_of_an_mcp_server_starts_it_also_while_the_model_is_off(
    tmp_path: Path,
) -> None:
    script = tmp_path / "server.py"
    config = McpServerConfig("notes", sys.executable, ("-I", str(script), "modern", str(tmp_path / "pid")))
    host, model = Host(), Model(error=OFF)
    await _connect(host, Named(model.client, servers=[config]))
    server, mcp = host.view.problems
    assert (server.retry, mcp.retry) == (Retry.SERVER, Retry.CONNECTION)
    shutil.copy(SERVER, script)
    host.controller.try_again(mcp)
    await _until(lambda: host.view.problems == (server,))
    services = host.connection.services
    assert services is not None
    assert "mcp__notes__echo" in services.tool_names
    await host.close()


async def test_the_card_goes_when_the_server_starts_late(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hub tries again by itself, and the card says what is still so."""
    installed = asyncio.Event()

    async def sleep(_delay: float) -> None:
        await installed.wait()

    monkeypatch.setattr("orlandodorival.lm_chat.app.compose.McpHub", partial(McpHub, sleep=sleep))
    script = tmp_path / "server.py"
    config = McpServerConfig("notes", sys.executable, ("-I", str(script), "modern", str(tmp_path / "pid")))
    host, model = Host(stop_at=inf), Model()
    await _connect(host, Named(model.client, servers=[config, replace(config, name="other")]))
    assert _card(host.view).text.startswith("2 MCP servers")
    services = host.connection.services
    assert services is not None
    assert services.status is not None
    shutil.copy(SERVER, script)
    installed.set()
    await _until(lambda: not host.view.problems)
    assert all(state.runs and not state.problem for state in services.status.mcp_servers)
    await host.close()


# MCP servers that are slow to start (LMCHAT-65). The window waits for none of them here: ``mcp_grace_s=0``.


STARTING = 'The MCP server "slow" is still starting. Once it is ready, its tools come with your next message.'


def _slow(tmp_path: Path, mode: str = "modern") -> tuple[McpServerConfig, Path]:
    """A server that runs and does not answer, for as long as a file is there."""
    config = McpServerConfig("slow", sys.executable, ("-I", SERVER, mode, str(tmp_path / "pid")))
    hold = tmp_path / "pid.hold"
    hold.touch()
    return config, hold


@pytest.mark.parametrize("rule", [StageChanges.ASK, StageChanges.APPROVE_WRITES], ids=lambda rule: rule.value)
async def test_a_slow_mcp_server_holds_nothing_back_and_the_status_says_it(
    tmp_path: Path, rule: StageChanges
) -> None:
    config, hold = _slow(tmp_path)
    host, model = Host(stop_at=inf), Model(text_round("Hello."), text_round("Hello."))
    await _connect(host, Named(model.client, servers=[config], stage_changes=rule, mcp_grace_s=0.0))
    note = f". {STAGE_CHANGES_NOTES[rule]}" if rule in STAGE_CHANGES_NOTES else ""
    ready = f"{READY}{note}"
    waiting = f"{ready.rstrip('.')}. {STARTING}"
    assert host.view.statuses[1:] == ["Connecting...", waiting]
    assert host.view.problems == ()  # it is no error
    await host.chat("Hi")
    assert host.controller.status == waiting
    hold.unlink()
    await _until(lambda: host.controller.status != waiting)
    assert host.controller.status == ready
    await host.chat("Hi")
    assert [len(request.tools) for request in model.requests] == [0, 6]
    assert host.view.problems == ()
    await host.close()


@pytest.mark.parametrize("in_a_turn", [False, True])
async def test_a_slow_mcp_server_that_fails_is_a_card_when_it_fails(tmp_path: Path, in_a_turn: bool) -> None:
    """Also after a message: it is news then."""
    config, hold = _slow(tmp_path, "modern-future")
    missing = McpServerConfig("missing", str(tmp_path / "no-such-program"))
    hang = Hang()
    host, model = Host(stop_at=inf), Model(text_round("Hello."), hang)
    await _connect(host, Named(model.client, servers=[missing, config], mcp_grace_s=0.0))
    services = host.connection.services
    assert services is not None
    assert services.status is not None
    status = services.status
    await _until(lambda: not status.mcp_servers[0].starting)
    assert _card(host.view).text.startswith('The MCP server "missing" did not start')
    await host.chat("Hi")
    assert host.view.problems == ()
    assert host.controller.status.endswith(STARTING)

    if in_a_turn:
        host.send("Hi")
        await asyncio.wait_for(hang.reached.wait(), TIMEOUT_S)
    hold.unlink()
    await _until(lambda: not status.mcp_servers[1].starting)
    if in_a_turn:
        assert (host.controller.status, host.view.problems) == (THINKING, ())
        host.controller.stop()
        await _until(lambda: not host.controller.busy)
    else:
        assert host.controller.status == READY
    card = _card(host.view)
    assert card.text.startswith("2 MCP servers did not start")
    assert "supports none of" in card.detail
    await host.close()


async def test_the_settings_that_are_open_say_when_a_slow_mcp_server_is_ready(tmp_path: Path) -> None:
    config, hold = _slow(tmp_path)
    host, model = Host(stop_at=inf), Model()

    def servers() -> tuple[McpServerState, ...]:
        services = host.connection.services
        return () if services is None or services.status is None else services.status.mcp_servers

    def shown() -> str:
        (row,) = (row for row in panel.state.rows if row.kind is Kind.ITEM)
        return row.help

    entry = {"name": config.name, "command": config.command, "args": [*config.args]}
    file = tmp_path / "settings.json"
    file.write_text(json.dumps({"mcp_servers": [entry]}), encoding="utf-8")
    panel = SettingsController(settings_path=file, mcp_servers=servers, environ={})
    host.connection.on_mcp_servers = panel.mcp_servers_changed  # as ``kit/extension.py``
    panel.open()
    panel.choose_tab(Tab.MCP)
    assert shown() == "Not started"
    await _connect(host, Named(model.client, servers=[config], mcp_grace_s=0.0))
    assert shown() == "Still starting"
    hold.unlink()
    await _until(lambda: shown() != "Still starting")
    assert shown() == "Running, 6 tools"
    await host.close()
    assert host.connection.on_mcp_servers is None  # else the two would hold each other


async def test_another_connection_ends_a_server_that_is_still_starting(tmp_path: Path) -> None:
    config, _hold = _slow(tmp_path)
    others = asyncio.all_tasks()
    host, model = Host(stop_at=inf), Model()

    def pids() -> list[int]:
        starts = tmp_path / "pid.starts"
        return [int(line) for line in starts.read_text(encoding="utf-8").split()] if starts.exists() else []

    for number in (1, 2):
        before = pids()
        await _connect(host, Named(model.client, servers=[config], mcp_grace_s=0.0))
        assert all(map(has_ended, before))
        assert host.controller.status == f"{READY}. {STARTING}"
        await _until(lambda number=number: len(pids()) == number)
    await _connect(host, Named(model.client))
    assert host.controller.status == READY
    assert all(map(has_ended, pids()))
    await host.close()
    assert kill_all_now() == 0
    await _until(lambda: asyncio.all_tasks() == others)


# The real adapter


@asynccontextmanager
async def _server(*scripts: tuple[str, str, Script]) -> AsyncGenerator[FakeServer]:
    server = FakeServer()
    await server.start()
    try:
        for method, path, script in scripts:
            server.script(method, path, script)
        yield server
    finally:
        await server.stop()


def _answer(text: str) -> Script:
    choice = {"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": "stop"}
    return Script(chunks=[f"data: {json.dumps({'choices': [choice]})}\n\n".encode(), b"data: [DONE]\n\n"])


async def test_a_real_server_that_is_off_and_one_without_a_list(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    address = nobody()
    host = Host()
    await _connect(host, Named(base_url=f"http://{address}/v1"))
    assert host.controller.status.startswith("Not connected: cannot reach ")
    assert address in host.controller.status
    assert address in _card(host.view).text
    assert await _state(host) is ModelState.NOT_CONNECTED
    await host.chat("Hi")
    assert host.controller.status.startswith("Not connected: cannot reach ")
    assert _card(host.view).retry is Retry.MESSAGE
    await host.close()

    scope = {"message": "Missing scopes: api.model.read.", "code": "missing_scope"}  # OpenAI
    for refuses in (
        Script(status=403, body="this key may not list models"),
        Script(status=401, body=json.dumps({"error": scope})),
    ):
        async with _server(
            ("GET", "/v1/models", refuses), ("POST", "/v1/chat/completions", _answer("Hi."))
        ) as server:
            host = Host(stop_at=inf)
            await _connect(host, Named(base_url=server.base_url, api_key="placeholder"))
            where = server.base_url[7:-3]
            assert host.controller.status.startswith(f"{READY}. {where} gives no list of models")
            assert host.view.problems == ()
            await host.chat("Hello")
            assert host.controller.history[-1] == Message.assistant("Hi.")
            await host.close()


@pytest.mark.parametrize("model_name", ["m-1", ""])
@pytest.mark.parametrize("error", [None, ProviderError(ProviderErrorKind.AUTH, "HTTP 403", status=403)])
async def test_a_server_of_the_internet_without_a_key_is_not_known_to_answer(
    model_name: str, error: ProviderError | None
) -> None:
    """NVIDIA gives its list to everybody, and wants a key for a message."""
    if error is not None and not model_name:
        pytest.skip("without a list there is no model to choose")
    refused = StreamError(ProviderErrorKind.AUTH, "HTTP 401", 401)
    host, model = Host(), Model([refused], text_round("Hello."), error=error)
    url = "https://api.example.com/v1"
    await _connect(host, Named(model.client, base_url=url, model=model_name))
    doubt = "LM Chat has no key for api.example.com, so give it one if no answer comes."
    assert (host.controller.status, host.view.problems) == (f"{READY}. {doubt}", ())
    assert await _state(host) is ModelState.UNKNOWN
    model.error = None
    await host.chat("Hi")
    assert host.controller.status.endswith(": api.example.com wants a key, and there is none.")
    await host.chat("Hi")  # some need none
    assert host.controller.status == READY
    await host.close()

    host = Host()
    await _connect(host, Named(model.client, base_url=url, model=model_name, api_key="placeholder"))
    assert host.controller.status == READY
    await host.close()


@pytest.mark.parametrize("model_name", ["m-1", ""])
async def test_a_server_that_answered_without_a_key_is_ready_also_with_a_new_limit(
    tmp_path: Path, model_name: str
) -> None:
    profile = {"name": "P", "base_url": "https://api.example.com/v1", "default_model": model_name}
    window, model = ServedWindow(tmp_path, {"profiles": [profile]}), Model(text_round("Hello."))
    window.provider_factory = model.client
    await window.open()
    assert "LM Chat has no key for api.example.com" in window.controller.status
    window.write(budgets={"max_tool_rounds": 1})
    window.connection.follow_settings()
    assert "LM Chat has no key for api.example.com" in window.controller.status  # still nobody knows
    turn = window.controller.submit("Hi")
    assert turn is not None
    await asyncio.wait_for(turn, TIMEOUT_S)
    assert window.controller.status == READY
    window.write(budgets={"max_tool_rounds": 2})
    window.connection.follow_settings()
    assert window.controller.status == READY
    await window.close()


async def test_another_saved_chat_has_no_last_message(tmp_path: Path) -> None:
    refused = StreamError(ProviderErrorKind.BAD_REQUEST, "HTTP 400", 400)
    window, model = ServedWindow(tmp_path), Model(text_round("Hello."), [refused])
    window.provider_factory = model.client
    await window.open()
    saved: list[str] = []
    for _ in range(2):
        assert window.controller.new_chat()
        turn = window.controller.submit("Hi")
        assert turn is not None
        await asyncio.wait_for(turn, TIMEOUT_S)
        saved.append(window.view.current)
    assert window.controller.status.startswith("No answer to your last message: 127.0.0.1:9 did not accept")
    assert window.controller.open_session(saved[0])
    assert window.controller.status.startswith("127.0.0.1:9 did not accept the request")
    await window.close()


async def test_a_key_that_no_request_can_carry_is_not_ready() -> None:
    """Nothing got to the server, so it is not known to answer. A message changes nothing about that."""
    async with _server(("GET", "/v1/models", Script(body='{"data": []}'))) as server:
        host = Host(stop_at=inf)
        await _connect(host, Named(base_url=server.base_url, api_key="placeholder\nkey"))
        why = host.controller.status
        assert why.startswith("Not connected: unexpected ")
        assert _card(host.view).fix is Tab.MODEL
        await host.chat("Hello")
        assert host.controller.status == why
        assert (server.requests, host.time.waits) == ([], [])  # waiting cannot change it
        await host.close()


async def test_who_does_not_ask_connects_without_a_request() -> None:
    """The command line: with a named model, its first message is the first thing that the server gets."""
    async with _server(("GET", "/v1/models", Script(status=404, body=""))) as server:
        factory = Named(base_url=server.base_url)
        services = await factory.build(FakeGate())
        assert services.unasked
        assert server.requests == []
        await close_resources(services.resources)
        listed = Script(body=json.dumps({"data": [{"id": "m-1"}]}))
        server.script("GET", "/v1/models", listed)
        services = await Named(base_url=server.base_url, model="").build(FakeGate())
        assert not services.unasked
        await close_resources(services.resources)
