# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``app.connection.Connection``: a model that is not there yet, or goes away, and closing (LMCHAT-105).

The controller, the connection, the agent graph and, where one is used, the MCP server process are the real
ones. ``Model`` stands for the program that serves the model: it can be off. The waits are simulated, so an
hour takes no time. The last test uses the real HTTP adapter and a server that starts late.
"""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import socket
import sys
import weakref
from collections.abc import AsyncIterator, Callable, Sequence
from math import inf
from pathlib import Path

import pytest
from aiohttp import web

from orlandodorival.lm_chat.agent import ApprovalGate, RoundStarted, TurnEndReason, TurnFinished
from orlandodorival.lm_chat.app.chat import ChatController
from orlandodorival.lm_chat.app.compose import ProviderFactory, Services, build_services
from orlandodorival.lm_chat.app.connection import Connection, ServiceFactory
from orlandodorival.lm_chat.app.settings import AppSettings, ProviderProfile
from orlandodorival.lm_chat.domain import (
    LMChatError,
    Message,
    ProviderError,
    ProviderErrorKind,
    StreamError,
    StreamEvent,
    ToolEffect,
)
from orlandodorival.lm_chat.providers import (
    ChatRequest,
    ModelInfo,
    ProviderConfig,
    ProviderKind,
)
from orlandodorival.lm_chat.providers.presets import create_provider
from orlandodorival.lm_chat.tools.base import Tool
from orlandodorival.lm_chat.tools.mcp import McpServerConfig, kill_all_now

from ..agent.fakes import FakeGate, FakeProvider, FakeTool, Script, text_round, tool_round
from ..tools.test_mcp import SERVER, has_ended
from .test_chat import Hang, RecordingView

TIMEOUT_S = 60.0  # only a broken test waits this long
HOUR = 3600.0
DOWN = "cannot reach localhost:1234 (ClientConnectorError)"
KEEPS_TRYING = f"Not connected: {DOWN}. LM Chat keeps trying."
NOT_SENT = "The message was not sent."
READY = "Ready. P: m-1"


def _down(message: str = DOWN) -> ProviderError:
    return ProviderError(ProviderErrorKind.NETWORK, message, retryable=True)


class Model:
    """The program that serves the model. ``error`` is what a request gets; None when it is on."""

    def __init__(self, *scripts: Script, error: LMChatError | None = None) -> None:
        self.error: Exception | None = error
        self.scripts = list(scripts)
        self.models: tuple[ModelInfo, ...] = (ModelInfo("m-1"), ModelInfo("m-2"))
        self.requests: list[ChatRequest] = []
        self.asked = 0  # how many times for the models, which is once for each try to connect
        self.clients = 0  # that are open
        self.most_clients = 0
        self.answers = asyncio.Event()  # while it is not set, nobody gets the list of models
        self.answers.set()
        self.waiting = asyncio.Event()  # somebody waits for it

    def client(self, _config: ProviderConfig) -> Client:
        self.clients += 1
        self.most_clients = max(self.most_clients, self.clients)
        return Client(self)

    def hang(self) -> None:
        self.answers.clear()
        self.waiting.clear()


class Client(FakeProvider):
    """The provider of one connection to ``Model``."""

    def __init__(self, model: Model) -> None:
        super().__init__()
        self._model = model
        self._closed = False

    async def list_models(self) -> tuple[ModelInfo, ...]:
        self._model.asked += 1
        self._model.waiting.set()
        await self._model.answers.wait()
        if self._model.error is not None:
            raise self._model.error
        return self._model.models

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        assert not self._closed
        self._model.requests.append(request)
        if self._model.error is not None:
            return self._play([StreamError(ProviderErrorKind.NETWORK, str(self._model.error))])
        return self._play(self._model.scripts.pop(0))

    async def aclose(self) -> None:
        await asyncio.sleep(0)  # as the HTTP session does
        assert not self._closed
        self._closed = True
        self._model.clients -= 1


class Waits:
    """The sleep of a connection. It takes no time, except the one that would pass ``stop_at``: that one
    sets ``stopped``, and lasts until ``go_on`` is set."""

    def __init__(self, stop_at: float) -> None:
        self.now = 0.0
        self.stop_at = stop_at
        self.waits: list[float] = []
        self.stopped = asyncio.Event()
        self.go_on = asyncio.Event()

    async def sleep(self, delay: float) -> None:
        self.waits.append(delay)
        if self.now + delay > self.stop_at:
            self.stopped.set()
            await self.go_on.wait()
        self.now += delay


class Factory(ServiceFactory):
    """The factory of a host: the real graph over ``provider_factory``."""

    def __init__(
        self,
        provider_factory: ProviderFactory,
        *,
        base_url: str = "http://127.0.0.1:9/v1",
        active: str = "P",
        servers: Sequence[McpServerConfig] = (),
        tools: Sequence[Tool] = (),
    ) -> None:
        profile = ProviderProfile("P", ProviderConfig(ProviderKind.OPENAI_COMPAT, base_url))
        self._settings = AppSettings((profile,), active, tuple(servers))
        self._provider_factory = provider_factory
        self._tools = tuple(tools)

    async def build(self, approval: ApprovalGate | None) -> Services:
        return await build_services(
            self._settings,
            approval=approval,
            scene=None,
            provider_factory=self._provider_factory,
            extra_tools=self._tools,
        )


class Host:
    """The chat and its connection, as ``kit/extension.py`` makes them."""

    def __init__(self, view: RecordingView | None = None, *, stop_at: float = 0.0) -> None:
        self.controller = ChatController()
        self.view = view or RecordingView()
        self.controller.bind_view(self.view)
        self.time = Waits(stop_at)
        self.gate = FakeGate()
        self.connection = Connection(self.controller, self.gate, sleep=self.time.sleep)

    async def connect(self, model: Model, *, tools: Sequence[Tool] = ()) -> None:
        """Connect, and wait for the first try."""
        await asyncio.wait_for(self.connection.connect(Factory(model.client, tools=tools)), TIMEOUT_S)

    def send(self, text: str) -> asyncio.Task[None]:
        turn = self.controller.submit(text)
        assert turn is not None
        return turn

    async def chat(self, text: str) -> None:
        await asyncio.wait_for(self.send(text), TIMEOUT_S)

    async def close(self) -> None:
        await asyncio.wait_for(self.connection.close(), TIMEOUT_S)


async def _reached(event: asyncio.Event) -> None:
    await asyncio.wait_for(event.wait(), TIMEOUT_S)


async def _until(happened: Callable[[], bool]) -> None:
    """Wait for something that another task or process does."""
    async with asyncio.timeout(TIMEOUT_S):
        while not happened():  # noqa: ASYNC110 - the signal can come from another process
            await asyncio.sleep(0.01)


def _logged(caplog: pytest.LogCaptureFixture) -> list[tuple[int, str]]:
    return [(r.levelno, r.getMessage()) for r in caplog.records if r.name.startswith("orlandodorival")]


# The model starts late


async def test_a_message_to_a_model_that_started_late_is_answered() -> None:
    """LM Chat starts first. Nobody waits for the next try, or connects again."""
    host, model = Host(), Model(text_round("Hello."), error=_down())
    await host.connect(model)
    assert not host.controller.connected
    assert host.view.statuses[-2:] == ["Connecting...", KEEPS_TRYING]

    model.error = None
    host.view.statuses.clear()
    turn = host.send("Hi")
    assert host.controller.busy
    assert host.controller.submit("Me too") is None  # one at a time, as in a turn
    await asyncio.wait_for(turn, TIMEOUT_S)

    assert host.controller.history == (Message.user("Hi"), Message.assistant("Hello."))
    assert host.view.statuses == ["Connecting...", READY, "Thinking...", READY]
    assert host.view.transcript[0] == ("user", "Hi")
    assert host.view.returned == []
    assert host.time.now == 0
    await host.close()


async def test_a_model_that_started_late_is_found_without_a_message(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    host, model = Host(), Model(error=_down())
    await host.connect(model)
    await _reached(host.time.stopped)
    model.error = None
    host.time.go_on.set()
    await _until(lambda: host.controller.connected)
    assert host.controller.status == READY
    assert _logged(caplog) == [
        (logging.WARNING, f"LM-Chat is not connected: {DOWN}. LM Chat keeps trying."),
        (logging.INFO, "LM-Chat is connected now: P: m-1"),
    ]
    assert model.asked == 2
    await host.close()


async def test_a_server_cannot_put_codes_for_a_terminal_in_the_log(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    host, model = Host(), Model(error=_down("busy\x1b[2J\r\n[Error] a line"))
    model.models = (ModelInfo("m\x1b[2J"),)
    await host.connect(model)
    await _reached(host.time.stopped)
    model.error = None
    host.time.go_on.set()
    await _until(lambda: host.controller.connected)
    assert [text for _, text in _logged(caplog)] == [
        "LM-Chat is not connected: busy\\u001b[2J [Error] a line. LM Chat keeps trying.",
        "LM-Chat is connected now: P: m\\u001b[2J",
    ]
    await host.close()


async def test_a_server_that_lists_no_model_yet_is_tried_again() -> None:
    host, model = Host(), Model(text_round("Hello."))
    models, model.models = model.models, ()
    await host.connect(model)
    assert host.controller.status == (
        "Not connected: provider profile 'P' lists no models. LM Chat keeps trying."
    )
    model.models = models
    await host.chat("Hi")
    assert host.controller.history[-1] == Message.assistant("Hello.")
    await host.close()


async def test_an_hour_without_the_model_costs_little(caplog: pytest.LogCaptureFixture) -> None:
    """One request a minute, no client left open, and nothing new in the log or in the status."""
    caplog.set_level(logging.DEBUG)
    others = asyncio.all_tasks()
    host, model = Host(stop_at=HOUR), Model(error=_down())
    await host.connect(model)
    await _reached(host.time.stopped)
    assert host.time.waits == [2, 4, 8, 16, 32] + [60] * 59  # the last one is not over
    assert model.asked == len(host.time.waits)
    assert (model.clients, model.most_clients) == (0, 1)
    assert [text for level, text in _logged(caplog) if level >= logging.INFO] == [
        f"LM-Chat is not connected: {DOWN}. LM Chat keeps trying."
    ]
    assert len(_logged(caplog)) < 5  # at debug too
    assert host.view.statuses == ["Not connected.", "Connecting...", KEEPS_TRYING]
    assert len(asyncio.all_tasks() - others) == 1
    await host.close()


async def test_each_reason_is_logged_once_and_only_a_few_are_shown(caplog: pytest.LogCaptureFixture) -> None:
    """An error text can hold a number that changes each time. One that comes back is in the status again."""
    host, model = Host(stop_at=HOUR), Model(error=_down("A."))

    async def sleep(delay: float) -> None:
        reasons = {2: "B", 3: "A.", 4: "A."}
        model.error = _down(reasons.get(model.asked, f"C {model.asked}"))
        await host.time.sleep(delay)

    host.connection = Connection(host.controller, None, sleep=sleep)
    await host.connect(model)
    await _reached(host.time.stopped)
    logged = [
        f"LM-Chat is not connected: {why}. LM Chat keeps trying." for why in ("A", "C 1", "B", "C 5", "C 6")
    ]
    shown = [f"Not connected: {why}. LM Chat keeps trying." for why in ("A", "C 1", "B", "A", "C 5", "C 6")]
    assert [text for _, text in _logged(caplog)] == logged
    assert host.view.statuses[2:] == shown
    await host.close()


# What waiting cannot change


REJECTED = ProviderError(ProviderErrorKind.AUTH, "HTTP 401: wrong key", status=401)


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (REJECTED, "Not connected: HTTP 401: wrong key"),
        (ProviderError(ProviderErrorKind.NOT_FOUND, "HTTP 404"), "Not connected: HTTP 404"),
        (RuntimeError("a bug"), "Not connected: startup failed. See the log for details."),
    ],
    ids=["a wrong key", "a wrong address", "a bug"],
)
async def test_what_waiting_cannot_change_is_not_tried_again(error: Exception, status: str) -> None:
    others = asyncio.all_tasks()
    host, model = Host(stop_at=inf), Model()
    model.error = error
    await host.connect(model)
    assert asyncio.all_tasks() == others
    assert (model.asked, model.clients, host.time.waits) == (1, 0, [])
    assert host.controller.status == status
    assert host.controller.submit("Hi") is None
    assert host.controller.status == f"{status} Cannot send yet."
    assert host.view.returned == []  # the window did not take it out of the prompt
    await host.close()


async def test_a_profile_that_does_not_exist_is_not_tried_again() -> None:
    host, model = Host(stop_at=inf), Model()
    await host.connection.connect(Factory(model.client, active="Other"))
    assert "not defined" in host.controller.status
    assert host.controller.submit("Hi") is None
    assert (model.asked, host.time.waits) == (0, [])
    await host.close()


async def test_the_tries_end_when_waiting_can_no_longer_help(caplog: pytest.LogCaptureFixture) -> None:
    """The server came back, and rejects the key: the message that asked for the try is given back."""
    others = asyncio.all_tasks()
    host, model = Host(), Model(error=_down())
    await host.connect(model)
    model.error = REJECTED
    await host.chat("Hi")
    reason = "Not connected: HTTP 401: wrong key"
    assert host.view.returned == [("Hi", reason)]
    assert host.controller.status == f"{reason}. {NOT_SENT}"
    await _until(lambda: asyncio.all_tasks() == others)
    assert _logged(caplog)[-1] == (logging.WARNING, "LM-Chat is not connected: HTTP 401: wrong key")
    assert host.controller.submit("Hi") is None
    await host.close()


# A message while there is no model


async def test_a_message_that_cannot_be_sent_is_given_back() -> None:
    host, model = Host(), Model(text_round("Hello."), error=_down())
    await host.connect(model)
    for asked in (2, 3):
        host.view.returned.clear()
        await host.chat("Hi")
        assert host.view.returned == [("Hi", KEEPS_TRYING)]
        assert host.controller.status == f"{KEEPS_TRYING} {NOT_SENT}"
        assert not host.controller.busy
        assert model.asked == asked
    assert host.controller.history == ()
    assert host.view.transcript == []
    model.error = None
    await host.chat("Hi")
    assert host.controller.history[-1] == Message.assistant("Hello.")
    assert len(model.requests) == 1  # the ones given back were never sent
    await host.close()


@pytest.mark.parametrize("ends", ["well", "badly"])
@pytest.mark.parametrize("runs", [False, True], ids=["before it runs", "while it waits"])
async def test_stop_gives_the_message_back_and_the_try_goes_on(runs: bool, ends: str) -> None:
    host, model = Host(), Model(text_round("Hello."), error=_down())
    await host.connect(model)
    model.hang()
    turn = host.send("Hi")
    if runs:
        await _reached(model.waiting)
    host.controller.stop()
    assert host.view.returned == [("Hi", KEEPS_TRYING)]
    assert host.controller.status == f"{KEEPS_TRYING} {NOT_SENT}"
    with pytest.raises(asyncio.CancelledError):
        await turn
    assert not host.controller.busy
    if ends == "well":
        model.error = None
    model.answers.set()
    host.time.go_on.set()
    await _until(lambda: host.controller.connected if ends == "well" else model.asked > 2)
    assert host.view.returned == [("Hi", KEEPS_TRYING)]
    assert (model.requests, host.controller.history) == ([], ())
    await host.close()


async def test_stop_between_the_connection_and_the_turn() -> None:
    """The user clicks Stop when the status says Ready, before the message is sent."""

    class Stops(RecordingView):
        def set_status(self, text: str) -> None:
            super().set_status(text)
            if text == READY:
                host.controller.stop()

    host, model = Host(Stops()), Model(error=_down())
    await host.connect(model)
    model.error = None
    turn = host.send("Hi")
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(turn, TIMEOUT_S)
    assert host.view.returned == [("Hi", "Stopped.")]
    assert host.controller.status == f"Stopped. {NOT_SENT}"
    assert host.controller.connected
    assert model.requests == []
    await host.close()


@pytest.mark.parametrize("runs", [False, True], ids=["before it runs", "while it waits"])
async def test_a_task_that_its_owner_cancels_gives_the_message_back(runs: bool) -> None:
    """A script in the app can do that: ``asyncio.wait_for(controller.submit(text), 30)``."""
    host, model = Host(), Model(error=_down())
    await host.connect(model)
    model.hang()
    turn = host.send("Hi")
    if runs:
        await _reached(model.waiting)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    assert host.view.returned == [("Hi", KEEPS_TRYING)]
    assert host.controller.status == f"{KEEPS_TRYING} {NOT_SENT}"
    await host.close()


async def test_stop_in_the_turn_of_a_message_that_waited_is_the_stop_of_any_turn() -> None:
    hang = Hang()
    host, model = Host(), Model(hang, error=_down())
    await host.connect(model)
    model.error = None
    turn = host.send("Hi")
    await _reached(hang.reached)
    host.controller.stop()
    with pytest.raises(asyncio.CancelledError):
        await turn
    assert host.view.returned == []  # it was sent
    assert host.view.transcript == [("user", "Hi"), ("event", RoundStarted(0)), ("stopped", "")]
    assert host.controller.status == "Stopped."
    await host.close()


async def test_a_message_joins_the_try_that_runs() -> None:
    host, model = Host(), Model(text_round("Hello."), error=_down())
    await host.connect(model)
    await _reached(host.time.stopped)
    model.hang()
    host.time.go_on.set()
    await _reached(model.waiting)
    turn = host.send("Hi")
    model.error = None
    model.answers.set()
    await asyncio.wait_for(turn, TIMEOUT_S)
    assert host.controller.history[-1] == Message.assistant("Hello.")
    assert (model.asked, model.most_clients) == (2, 1)
    await host.close()


@pytest.mark.parametrize("error", [None, REJECTED], ids=["well", "for good"])
async def test_a_try_that_ends_just_when_a_message_is_sent(error: ProviderError | None) -> None:
    """It ends after ``submit`` and before the message asks for a try: there is no second one."""
    host, model = Host(), Model(text_round("Hello."), error=_down())
    await host.connect(model)
    await _reached(host.time.stopped)
    model.hang()
    host.time.go_on.set()
    await _reached(model.waiting)
    model.error = error
    model.answers.set()
    await host.chat("Hi")
    assert (model.asked, model.most_clients) == (2, 1)
    assert len(host.controller.history) == (2 if error is None else 0)
    assert host.view.returned == ([] if error is None else [("Hi", "Not connected: HTTP 401: wrong key")])
    await host.close()
    assert model.clients == 0


# The model goes away


async def test_a_model_that_goes_away_and_comes_back_answers_the_next_message() -> None:
    """The graph stays, with the model that was chosen first. Nothing is sent again by itself."""
    host, model = Host(stop_at=inf), Model(text_round("One."), text_round("Three."))
    await host.connect(model)
    await host.chat("One?")
    model.error = _down()
    await host.chat("Two?")
    end = host.view.events()[-1]
    assert isinstance(end, TurnFinished)
    assert (end.reason, end.error and end.error.message) == (TurnEndReason.PROVIDER_ERROR, DOWN)
    assert host.controller.connected

    model.error = None
    model.models = (ModelInfo("m-2"), ModelInfo("m-1"))
    await host.chat("Three?")
    assert host.controller.history[-1] == Message.assistant("Three.")
    assert [request.model for request in model.requests] == ["m-1"] * 3
    assert (model.asked, host.time.waits) == (1, [])
    await host.close()


async def test_a_turn_that_changed_something_is_not_repeated_when_the_model_is_back() -> None:
    edit = FakeTool("edit", ToolEffect.WRITE, output="applied")
    model = Model(error=_down())

    async def edit_and_go_away() -> AsyncIterator[StreamEvent]:
        model.error = _down()
        for event in tool_round(("c1", "edit", "{}")):
            yield event

    model.scripts += [edit_and_go_away, text_round("There is one cube.")]
    host = Host()
    await host.connect(model, tools=[edit])
    model.error = None
    await host.chat("Make a cube")
    assert (len(edit.calls), len(model.requests)) == (1, 2)

    model.error = None
    for _ in range(20):  # nothing waits for the model: no task does anything by itself
        await asyncio.sleep(0)
    assert (len(edit.calls), len(model.requests)) == (1, 2)
    await host.chat("How many are there?")
    assert host.controller.history[-1] == Message.assistant("There is one cube.")
    assert len(edit.calls) == 1
    # The model knows of the change.
    assert any(m.tool_result and m.tool_result.content == "applied" for m in model.requests[-1].messages)
    await host.close()


# Connecting again


@pytest.mark.parametrize("asked", [False, True], ids=["before it runs", "while it waits"])
async def test_two_connections_in_a_row_leave_the_last_one(asked: bool) -> None:
    host, first, second = Host(stop_at=inf), Model(), Model(text_round("Hello."))
    first.hang()
    superseded = host.connection.connect(Factory(first.client))
    if asked:
        await _reached(first.waiting)
    await host.connect(second)
    assert superseded.cancelled()
    assert (first.asked, first.clients, second.clients) == (int(asked), 0, 1)
    await host.chat("Hi")
    assert host.controller.history[-1] == Message.assistant("Hello.")
    await host.close()
    assert second.clients == 0


async def test_every_older_graph_is_closed_before_the_next_one_is_built() -> None:
    """Also with one more ``connect`` while the first graph is still closing."""
    host, model = Host(stop_at=inf), Model()
    await host.connect(model)
    first = host.connection.services
    host.connection.connect(Factory(model.client))
    assert host.connection.services is None
    await host.connect(model)
    assert host.connection.services is not first
    assert (model.clients, model.most_clients) == (1, 1)
    await host.close()
    assert model.clients == 0


@pytest.mark.parametrize("steps", [1, 2, 3])
async def test_a_newer_connection_does_not_cut_the_closing_of_the_old_graph(steps: int) -> None:
    """The second ``connect`` is cancelled while it waits until the first graph is closed."""
    host, model = Host(stop_at=inf), Model()
    await host.connect(model)
    host.connection.connect(Factory(model.client))
    for _ in range(steps):
        await asyncio.sleep(0)
    await host.connect(model)
    assert (model.clients, model.most_clients) == (1, 1)
    await host.close()
    assert model.clients == 0


@pytest.mark.parametrize("how", ["close", "connect"])
async def test_the_old_graph_is_open_until_its_turn_has_ended(how: str) -> None:
    """A turn that is stopped still ends what it was doing, such as a call of an MCP server."""
    model = Model()
    began, clients_at_the_end = asyncio.Event(), 0

    async def slow_to_stop() -> AsyncIterator[StreamEvent]:
        nonlocal clients_at_the_end
        try:
            began.set()
            await asyncio.Event().wait()
        finally:
            for _ in range(5):
                await asyncio.sleep(0)
            clients_at_the_end = model.clients
        yield StreamError(ProviderErrorKind.UNKNOWN, "never")

    model.scripts.append(slow_to_stop)
    host = Host(stop_at=inf)
    await host.connect(model)
    host.send("Hi")
    await _reached(began)
    await (host.close() if how == "close" else host.connect(Model()))
    assert clients_at_the_end == 1
    await host.close()
    assert model.clients == 0


async def test_new_settings_end_the_tries_and_start_over(caplog: pytest.LogCaptureFixture) -> None:
    others = asyncio.all_tasks()
    host, old, new = Host(), Model(error=_down()), Model(error=_down())
    await host.connect(old)
    await _reached(host.time.stopped)
    old.hang()
    host.time.go_on.set()
    await _reached(old.waiting)
    turn = host.send("Hi")

    host.time.stopped.clear()
    host.time.go_on.clear()
    await host.connect(new)
    await _reached(host.time.stopped)
    assert turn.cancelled()
    assert host.view.returned == [("Hi", KEEPS_TRYING)]
    assert host.controller.status == KEEPS_TRYING
    assert (old.asked, old.clients, new.asked) == (2, 0, 1)
    assert host.time.waits == [2, 2]
    assert len(_logged(caplog)) == 2  # the same reason is news again
    await host.close()
    assert asyncio.all_tasks() == others


# Closing


@pytest.mark.parametrize(
    "moment",
    [
        "at once",
        "the first try",
        "between two tries",
        "a later try",
        "a message waits",
        "connected",
        "a turn",
        "an old graph closes",
    ],
)
async def test_closing_leaves_nothing_at_any_moment(moment: str, caplog: pytest.LogCaptureFixture) -> None:
    others = asyncio.all_tasks()
    hang = Hang()
    works = moment in ("connected", "a turn", "an old graph closes")
    host, model = Host(), Model(hang, error=None if works else _down())
    if moment in ("at once", "the first try"):
        model.hang()
        host.connection.connect(Factory(model.client))
        if moment == "the first try":
            await _reached(model.waiting)
    else:
        await host.connect(model)
    if moment == "between two tries":
        await _reached(host.time.stopped)
    elif moment == "a later try":
        await _reached(host.time.stopped)
        model.hang()
        host.time.go_on.set()
        await _reached(model.waiting)
    elif moment == "a message waits":
        model.hang()
        host.send("Hi")
        await _reached(model.waiting)
    elif moment == "a turn":
        host.send("Hi")
        await _reached(hang.reached)
    elif moment == "an old graph closes":
        host.connection.connect(Factory(model.client))
    shown = (list(host.view.statuses), list(host.view.transcript))

    closing = host.connection.close()
    assert host.connection.close() is closing is host.connection.closing
    model.answers.set()  # too late
    host.time.go_on.set()
    await asyncio.wait_for(closing, TIMEOUT_S)
    assert model.clients == 0
    assert host.connection.services is None
    assert asyncio.all_tasks() == others
    assert (host.view.statuses, host.view.transcript) == shown  # the window is gone
    assert not [text for level, text in _logged(caplog) if level > logging.WARNING]


@pytest.mark.parametrize("how", ["close", "connect"])
async def test_an_mcp_server_that_is_starting_ends_with_its_graph(tmp_path: Path, how: str) -> None:
    config = McpServerConfig("s", sys.executable, ("-I", SERVER, "modern", str(tmp_path / "pid")))
    starts, hold = tmp_path / "pid.starts", tmp_path / "pid.hold"
    hold.touch()  # it runs, and does not answer
    host, model = Host(), Model()
    host.connection.connect(Factory(model.client, servers=[config]))
    await _until(lambda: starts.exists() and starts.read_text(encoding="utf-8").endswith("\n"))
    pid = int(starts.read_text(encoding="utf-8"))
    if how == "connect":
        await host.connect(model)
        assert has_ended(pid)
        assert model.clients == 1
    await host.close()
    assert has_ended(pid)
    assert model.clients == 0
    assert kill_all_now() == 0


@pytest.mark.parametrize("how", ["close", "connect"])
async def test_a_factory_that_ends_after_it_was_cancelled_leaves_nothing_open(how: str) -> None:
    """``ServiceFactory`` is a port: another one may finish all the same."""
    host, model = Host(), Model()

    class Stubborn(Factory):
        async def build(self, approval: ApprovalGate | None) -> Services:
            building = asyncio.ensure_future(super().build(approval))
            try:
                return await asyncio.shield(building)
            except asyncio.CancelledError:
                return await building

    model.hang()
    host.connection.connect(Stubborn(model.client))
    await _reached(model.waiting)
    other = Model()
    ends = host.connection.close() if how == "close" else host.connection.connect(Factory(other.client))
    model.answers.set()
    await asyncio.wait_for(ends, TIMEOUT_S)
    assert model.clients == 0
    assert other.clients == (how == "connect")
    await host.close()
    assert other.clients == 0
    assert host.connection.services is None
    assert not host.controller.connected


@pytest.mark.parametrize("connected", [False, True], ids=["no model", "with an MCP server"])
async def test_a_closed_connection_does_not_wait_for_the_garbage_collector(
    tmp_path: Path, connected: bool
) -> None:
    """Kit logs that an extension which was turned off is still in memory. The gate stands for its prompt."""

    async def use(host: Host, model: Model) -> None:
        config = McpServerConfig("s", sys.executable, ("-I", SERVER, "modern", str(tmp_path / "pid")))
        await host.connection.connect(Factory(model.client, servers=[config]))
        await host.chat("Hi")
        assert host.controller.connected == connected
        await host.close()

    model = Model(text_round("Hello."), error=None if connected else _down())
    host = Host()
    left = weakref.ref(host.connection), weakref.ref(host.gate), weakref.ref(host.view)
    gc.collect()
    gc.disable()
    try:
        await asyncio.create_task(use(host, model))
        model.error = None  # its traceback leads to the last try
        del host
        await asyncio.sleep(0)  # the event loop drops the finished tasks
        assert [ref() for ref in left] == [None, None, None]
    finally:
        gc.enable()


# The real adapter


async def test_a_real_server_that_starts_late_is_found() -> None:
    """The port is ours from the start, but nobody listens on it until the server starts."""

    async def models(_request: web.Request) -> web.Response:
        return web.json_response({"object": "list", "data": [{"id": "local-model", "object": "model"}]})

    async def chat(request: web.Request) -> web.Response:
        assert (await request.json())["model"] == "local-model"
        delta = {"index": 0, "delta": {"role": "assistant", "content": "Hello."}, "finish_reason": "stop"}
        body = f"data: {json.dumps({'choices': [delta]})}\n\ndata: [DONE]\n\n"
        return web.Response(text=body, content_type="text/event-stream")

    app = web.Application()
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/chat/completions", chat)
    runner = web.AppRunner(app)
    host = Host()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as port:
        port.bind(("127.0.0.1", 0))
        address = f"127.0.0.1:{port.getsockname()[1]}"
        factory = Factory(create_provider, base_url=f"http://{address}/v1")
        try:
            await asyncio.wait_for(host.connection.connect(factory), TIMEOUT_S)
            assert host.controller.status.startswith("Not connected: ")
            assert address in host.controller.status
            assert host.controller.status.endswith("LM Chat keeps trying.")
            await runner.setup()
            await web.SockSite(runner, port).start()
            await host.chat("Hi")
            assert host.controller.history == (Message.user("Hi"), Message.assistant("Hello."))
            assert host.controller.status == "Ready. P: local-model"
        finally:
            await host.close()
            await runner.cleanup()
