# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``app.log_view.LogView``: the chat with no window, as the extension runs it on a server (LMCHAT-104).

The controller, the agent graph and the USD stage are the real ones; only the model is scripted. The log
is compared line by line, so a repeated or missing line fails. The same in Kit:
``kit/tests/test_no_window.py``.
"""

from __future__ import annotations

import asyncio
import importlib
import logging
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from orlandodorival.lm_chat.agent.approval import ApprovalGate
from orlandodorival.lm_chat.agent.events import (
    CUT_TEXTS,
    CutBy,
    TemperatureLeftOut,
    TurnEndReason,
    TurnFinished,
)
from orlandodorival.lm_chat.agent.tool_executor import AUTO_DENIED_TEXT
from orlandodorival.lm_chat.app import _files
from orlandodorival.lm_chat.app.chat import END_NOTICES, ChatController
from orlandodorival.lm_chat.app.compose import Services, build_services
from orlandodorival.lm_chat.app.connection import Connection, ServiceFactory
from orlandodorival.lm_chat.app.history import HistoryStore
from orlandodorival.lm_chat.app.log_view import LogView
from orlandodorival.lm_chat.app.sessions import SessionManager
from orlandodorival.lm_chat.app.settings import AppSettings, ProviderProfile
from orlandodorival.lm_chat.domain import (
    Done,
    FinishReason,
    Message,
    ProviderError,
    ProviderErrorKind,
    StreamError,
    StreamEvent,
    TextDelta,
)
from orlandodorival.lm_chat.providers import ModelInfo, ProviderConfig, ProviderKind
from orlandodorival.lm_chat.scene.usd_gateway import UsdSceneGateway

from ..agent.fakes import FakeProvider, Script, text_round, tool_round

TIMEOUT_S = 30.0  # only a broken test waits this long
READY = "LM-Chat: Ready. P: m-1"
THINKING = "LM-Chat: Thinking..."


class Server:
    """What ``kit/extension.py`` builds without a window, over a USD stage in memory."""

    def __init__(self, folder: Path | None = None) -> None:
        usd: Any = importlib.import_module("pxr.Usd")
        self.stage: Any = usd.Stage.CreateInMemory()
        self.stage.DefinePrim("/Box", "Cube")
        self.controller = ChatController(SessionManager(HistoryStore(folder)) if folder else None)
        self.controller.bind_view(LogView())
        self.controller.restore_latest()

    async def connect(self, *scripts: Script) -> None:
        config = ProviderConfig(ProviderKind.OPENAI_COMPAT, "http://127.0.0.1:9/v1")
        provider = FakeProvider(*scripts)
        services = await build_services(
            AppSettings((ProviderProfile("P", config, default_model="m-1"),), "P"),
            approval=None,
            scene=UsdSceneGateway(self.stage),
            provider_factory=lambda _config: provider,
        )
        self.controller.attach(services.loop, services.description)

    async def chat(self, text: str) -> None:
        turn = self.controller.submit(text)
        assert turn is not None
        await asyncio.wait_for(turn, TIMEOUT_S)


@pytest.fixture
def log(caplog: pytest.LogCaptureFixture) -> pytest.LogCaptureFixture:
    caplog.set_level(logging.INFO)
    return caplog


def lines(log: pytest.LogCaptureFixture, level: int) -> list[str]:
    return [record.getMessage() for record in log.records if record.levelno == level]


async def test_a_chat_with_no_window_reads_and_is_refused_an_edit(log: pytest.LogCaptureFixture) -> None:
    server = Server()
    edit = '{"ops": [{"action": "create_prim", "path": "/New", "prim_type": "Cube"}]}'
    await server.connect(
        tool_round(("c1", "describe_prim", '{"path": "/Box"}')),
        tool_round(("c2", "apply_scene_ops", edit)),
        text_round("One cube, and I may not add another."),
    )
    await server.chat("Add a cube, my secret plan")

    results = [m.tool_result for m in server.controller.history if m.tool_result is not None]
    assert [r.is_error for r in results] == [False, True]
    assert "type: Cube" in results[0].content
    assert results[1].content == AUTO_DENIED_TEXT
    assert not server.stage.GetPrimAtPath("/New")
    assert server.controller.history[-1] == Message.assistant("One cube, and I may not add another.")
    # The status, and nothing of the conversation.
    assert [r.getMessage() for r in log.records] == ["LM-Chat: Not connected.", READY, THINKING, READY]


async def test_what_goes_wrong_is_one_warning_each(log: pytest.LogCaptureFixture) -> None:
    server = Server()
    down = StreamError(ProviderErrorKind.AUTH, "wrong key.\n[Error] a line\r\n of the server", status=401)
    cut: list[StreamEvent] = [Done(Message.assistant("The cube is"), FinishReason.LENGTH)]
    await server.connect([down], cut)
    await server.chat("Hello")
    await server.chat("Hello again")

    provider_error = "LM-Chat: Provider error (auth): wrong key. [Error] a line of the server"
    assert lines(log, logging.WARNING) == [provider_error, f"LM-Chat: {CUT_TEXTS[CutBy.OUTPUT_LIMIT]}"]
    assert not [r for r in log.records if r.levelno > logging.WARNING]


async def test_a_temperature_that_is_not_used_is_a_warning(log: pytest.LogCaptureFixture) -> None:
    LogView().show_event(TemperatureLeftOut("m\n1", 0.3))
    (line,) = lines(log, logging.WARNING)
    assert line == (
        'LM-Chat: The model "m\\n1" does not take the temperature of the settings, 0.3, so it is not used.'
    )


async def test_a_server_cannot_put_codes_for_a_terminal_in_the_log(log: pytest.LogCaptureFixture) -> None:
    server = Server()
    codes = "no credit\x1b[2J\x1b]0;x\x07 \u202eleft \x85[Error] a line. " + "Pay first. " * 27
    await server.connect([StreamError(ProviderErrorKind.AUTH, codes, status=402)])
    await server.chat("Hello")
    (line,) = lines(log, logging.WARNING)
    shown = "no credit\\u001b[2J\\u001b]0;x\\u0007 \\u202eleft \\u0085[Error] a line. " + "Pay first. " * 27
    assert line == f"LM-Chat: Provider error (auth): {shown.strip()}"  # whole: it says why the model refuses


async def test_a_request_that_is_sent_again_is_logged_once(log: pytest.LogCaptureFixture) -> None:
    server = Server()
    busy = StreamError(ProviderErrorKind.SERVER, "busy", 529, retryable=True, retry_after_s=0.0)
    await server.connect([busy], text_round("Hello."))
    await server.chat("Hi")
    assert lines(log, logging.WARNING) == ["provider error (server); retry 1 in 0 s"]  # by the agent loop


async def test_a_server_that_starts_before_the_model_says_so_and_no_more(
    log: pytest.LogCaptureFixture,
) -> None:
    """The log of a night without the model, and of the two messages that somebody sent meanwhile."""
    server = Server()
    waits: list[float] = []
    error: ProviderError | None = ProviderError(ProviderErrorKind.NETWORK, "cannot reach it", retryable=True)

    class Late(FakeProvider):
        async def list_models(self) -> tuple[ModelInfo, ...]:
            if error is not None:
                raise error
            return await super().list_models()

    class Factory(ServiceFactory):
        async def build(self, approval: ApprovalGate | None) -> Services:
            config = ProviderConfig(ProviderKind.OPENAI_COMPAT, "http://127.0.0.1:9/v1")
            return await build_services(
                AppSettings((ProviderProfile("P", config),), "P"),
                approval=approval,
                scene=None,
                provider_factory=lambda _config: Late(text_round("Hello.")),
            )

    night_is_over = asyncio.Event()

    async def sleep(delay: float) -> None:
        waits.append(delay)
        if sum(waits) > 8 * 3600:
            night_is_over.set()
            await asyncio.Event().wait()

    connection = Connection(server.controller, None, sleep=sleep)
    await connection.connect(Factory())
    await asyncio.wait_for(night_is_over.wait(), TIMEOUT_S)
    await server.chat("My secret plan")
    error = None
    await server.chat("Hi")
    await connection.close()

    off = "cannot reach it. LM Chat keeps trying."
    connecting = (logging.INFO, "LM-Chat: Connecting...")
    assert len(waits) > 480
    assert [(record.levelno, record.getMessage()) for record in log.records] == [
        (logging.INFO, "LM-Chat: Not connected."),
        connecting,
        (logging.WARNING, f"LM-Chat is not connected: {off}"),
        (logging.INFO, f"LM-Chat: Not connected: {off}"),
        connecting,
        (logging.WARNING, f"LM-Chat: A message was not sent. Not connected: {off}"),
        (logging.INFO, f"LM-Chat: Not connected: {off} The message was not sent."),
        connecting,
        (logging.INFO, "LM-Chat is connected now: P: fake"),
        (logging.INFO, "LM-Chat: Ready. P: fake"),
        (logging.INFO, THINKING),
        (logging.INFO, "LM-Chat: Ready. P: fake"),
    ]


@pytest.mark.parametrize("reason", list(END_NOTICES))
def test_a_budget_that_ends_the_turn_is_a_warning(
    log: pytest.LogCaptureFixture, reason: TurnEndReason
) -> None:
    LogView().show_event(TurnFinished(reason, (Message.user("Hi"), Message.assistant("Done."))))
    assert lines(log, logging.WARNING) == [f"LM-Chat: {END_NOTICES[reason]}"]


async def test_stop_is_logged(log: pytest.LogCaptureFixture) -> None:
    server = Server()
    waiting = asyncio.Event()

    async def hang() -> AsyncIterator[StreamEvent]:
        waiting.set()
        await asyncio.Event().wait()
        yield TextDelta("never")

    await server.connect(hang)
    turn = server.controller.submit("Wait")
    assert turn is not None
    await asyncio.wait_for(waiting.wait(), TIMEOUT_S)
    server.controller.stop()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(turn, TIMEOUT_S)
    assert lines(log, logging.INFO)[-1] == "LM-Chat: Stopped."


async def test_a_chat_that_cannot_be_saved_does_not_put_its_prompts_in_the_log(
    log: pytest.LogCaptureFixture, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = Server(tmp_path)
    await server.connect(text_round("Hello."))

    def fail(_fd: int) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(_files.os, "fsync", fail)
    await server.chat("My secret plan")
    assert not server.controller.new_chat()
    assert lines(log, logging.WARNING)[-1] == "LM-Chat: This chat stays open because it could not be saved."
    assert "secret" not in log.text


async def test_a_turn_saved_in_another_chat_is_in_the_log_by_its_id(
    log: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    server = Server(tmp_path)
    await server.connect(text_round("Hello."), text_round("Hello again."))
    await server.chat("My secret plan")
    store = HistoryStore(tmp_path)  # another host adds to the same chat
    (chat,) = store.list_sessions()
    session = store.load(chat.id)
    store.save(replace(session, messages=(*session.messages, Message.user("Hi"), Message.assistant("Hi."))))
    log.clear()

    await server.chat("More of my secret plan")
    (copy,) = (saved.id for saved in store.list_sessions() if saved.id != chat.id)
    (line,) = (line for line in lines(log, logging.INFO) + lines(log, logging.WARNING) if chat.id in line)
    assert copy in line
    assert "secret" not in log.text


async def test_a_chat_saved_as_another_one_is_in_the_log_by_its_id(
    log: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    server = Server(tmp_path)
    await server.connect(text_round("Hello."), [StreamError(ProviderErrorKind.AUTH, "wrong key")])
    await server.chat("My secret plan")
    store = HistoryStore(tmp_path)  # another host adds to the same chat
    (chat,) = store.list_sessions()
    session = store.load(chat.id)
    store.save(replace(session, messages=(*session.messages, Message.user("Hi"), Message.assistant("Hi."))))
    await server.chat("More of my secret plan")  # not saved: the provider failed
    log.clear()

    assert server.controller.new_chat()
    (copy,) = (saved.id for saved in store.list_sessions() if saved.id != chat.id)
    (warning,) = lines(log, logging.WARNING)
    assert chat.id in warning
    assert copy in warning
    assert "secret" not in log.text
