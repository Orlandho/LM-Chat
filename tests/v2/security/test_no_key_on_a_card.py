# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""No card of the chat window shows a key, the password of an address or a header (LMCHAT-133).

The server of the model is real, and answers each request with all that it got: the address, and every header.
An MCP server quotes its own arguments and variables when it does not start.
"""

from __future__ import annotations

import asyncio
import base64
import json
import sys
from dataclasses import asdict

import pytest
from aiohttp import web

from orlandodorival.lm_chat.agent import ApprovalGate
from orlandodorival.lm_chat.app.chat import ChatController
from orlandodorival.lm_chat.app.compose import Services, build_services
from orlandodorival.lm_chat.app.connection import Connection, ServiceFactory
from orlandodorival.lm_chat.app.problems import ModelServer, Problem
from orlandodorival.lm_chat.app.settings import AppSettings, ProviderProfile
from orlandodorival.lm_chat.providers import ProviderConfig, ProviderKind
from orlandodorival.lm_chat.tools.mcp import McpServerConfig

from ..agent.fakes import FakeGate
from ..app.test_chat import RecordingView

TIMEOUT_S = 60.0
# None of these is, or ever was, a real key.
KEY, HEADER, PASSWORD, QUERY = "sk-fake-key-0001", "fake-header-0002", "fake-password-0003", "fake-query-0004"
OPTION, VARIABLE = "fake-option-0005", "ghp_fakeVariable0006"
BASIC = base64.b64encode(f"me:{PASSWORD}".encode()).decode()
SECRETS = (KEY, HEADER, PASSWORD, QUERY, OPTION, VARIABLE, BASIC)

QUOTES = "import os, sys; print(sys.argv, os.environ['TOKEN'], file=sys.stderr); sys.exit(sys.argv[-1])"


async def _repeat(request: web.Request) -> web.Response:
    """The status is a part of the address. The key goes first, because the adapter cuts a long text."""
    names = ("Authorization", "X-Gateway")
    got = {name: request.headers.get(name) for name in names} | {"url": str(request.rel_url)}
    status = int(request.match_info["status"])
    return web.json_response({"error": {"message": json.dumps(got)}}, status=status)


class Factory(ServiceFactory):
    """``with_key``: the key is in the settings. Else the address has a user and a password."""

    def __init__(self, address: str, status: int, model: str, *, with_key: bool) -> None:
        user = "" if with_key else f"me:{PASSWORD}@"
        config = ProviderConfig(
            ProviderKind.OPENAI_COMPAT,
            f"http://{user}{address}/{status}/?key={QUERY}&path=",
            KEY if with_key else "",
            extra_headers=(("X-Gateway", HEADER),),
        )
        broken = McpServerConfig(
            "notes", sys.executable, ("-I", "-c", QUOTES, "--token", OPTION), (("TOKEN", VARIABLE),)
        )
        command_line = McpServerConfig("typed", f"no-such-program --token {OPTION}")
        self._profile = ProviderProfile("P", config, model)
        self._settings = AppSettings((self._profile,), "P", (broken, command_line))

    @property
    def server(self) -> ModelServer:
        return ModelServer.of(self._profile, {})

    async def build(self, approval: ApprovalGate | None) -> Services:
        return await build_services(self._settings, approval=approval, scene=None, environ={})


def _cards(view: RecordingView) -> tuple[Problem, ...]:
    """Every card, without a secret in any text of it."""
    for problem in view.problems:
        texts = f"{asdict(problem)}\n{problem!r}"
        assert [secret for secret in SECRETS if secret in texts] == []
        assert "[redacted]" in problem.detail
    return view.problems


def _the_card(view: RecordingView) -> Problem:
    (problem,) = _cards(view)
    return problem


@pytest.mark.parametrize("status", [400, 401, 404])
@pytest.mark.parametrize("with_key", [True, False], ids=["a key", "a password"])
@pytest.mark.parametrize("model", ["", "m-1"], ids=["when it connects", "in a turn"])
async def test_a_server_that_repeats_all_that_it_got(status: int, with_key: bool, model: str) -> None:
    app = web.Application()
    app.router.add_route("*", "/{status}/{rest:.*}", _repeat)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    address = f"127.0.0.1:{runner.addresses[0][1]}"
    view, controller = RecordingView(), ChatController()
    controller.bind_view(view)
    connection = Connection(controller, FakeGate())
    try:
        factory = Factory(address, status, model, with_key=with_key)
        await asyncio.wait_for(connection.connect(factory), TIMEOUT_S)
        if model:
            *of_the_server, of_mcp = _cards(view)
            assert of_mcp.text.startswith("2 MCP servers did not start")
            assert len(of_the_server) == (status == 401)  # its list of models needs the key too
            turn = controller.submit("Hello")
            assert turn is not None
            await asyncio.wait_for(turn, TIMEOUT_S)
        card = _the_card(view)  # that of the turn takes the place of the others
        assert address in card.text
        assert "X-Gateway" in card.detail  # it did repeat them
    finally:
        await asyncio.wait_for(connection.close(), TIMEOUT_S)
        await runner.cleanup()
