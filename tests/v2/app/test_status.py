# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``app.status``: the state that the owner of a server can ask for (LMCHAT-106).

The adapter, the HTTP server of the model and the MCP servers are real.
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from orlandodorival.lm_chat.app.compose import Services, build_services, close_resources
from orlandodorival.lm_chat.app.settings import AppSettings, ProviderProfile
from orlandodorival.lm_chat.app.status import AgentStatus, ModelState, StatusProbe
from orlandodorival.lm_chat.domain import ToolExecutionError
from orlandodorival.lm_chat.providers import ModelInfo, ProviderConfig, ProviderKind
from orlandodorival.lm_chat.tools.mcp import McpHub, McpServerConfig

from ..agent.fakes import FakeGate, FakeProvider
from ..providers.fake_server import FakeServer, Script

MCP_SERVER = str(Path(__file__).resolve().parents[1] / "tools" / "mcp_fake_server.py")
MODELS = json.dumps({"object": "list", "data": [{"id": "m-1"}]})


class ModelServer:
    """The server of a model, which can go off and come back at the same address."""

    def __init__(self) -> None:
        self._server: asyncio.Server | None = None
        self.port = 0
        self.asked = 0

    async def on(self) -> None:
        self._server = await asyncio.start_server(self._answer, "127.0.0.1", self.port)
        self.port = self._server.sockets[0].getsockname()[1]

    async def off(self) -> None:
        server, self._server = self._server, None
        if server is not None:
            server.close()
            await server.wait_closed()

    async def _answer(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        request = await reader.readuntil(b"\r\n\r\n")
        assert request.startswith(b"GET /v1/models ")  # it costs nothing
        self.asked += 1
        head = f"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {len(MODELS)}\r\n\r\n"
        writer.write((head + MODELS).encode())
        await writer.drain()
        writer.close()


@asynccontextmanager
async def services_at(
    base_url: str, servers: tuple[McpServerConfig, ...] = ()
) -> AsyncGenerator[tuple[Services, StatusProbe]]:
    config = ProviderConfig(ProviderKind.OPENAI_COMPAT, base_url, api_key="sk-fake")
    settings = AppSettings((ProviderProfile("P", config, default_model="m-1"),), "P", servers)
    services = await build_services(settings, approval=FakeGate(), scene=None)
    assert services.status is not None
    try:
        yield services, services.status
    finally:
        await close_resources(services.resources)


async def test_the_state_changes_when_the_model_goes_off_and_when_it_returns() -> None:
    model = ModelServer()
    await model.on()
    try:
        async with services_at(f"http://127.0.0.1:{model.port}/v1") as (_, probe):
            assert model.asked == 0  # nobody asked for the state yet
            up = AgentStatus(ModelState.CONNECTED, model="m-1", unsaved_changes=True)
            assert await probe.ask(turn_running=False, unsaved_changes=True) == up
            await model.off()
            down = await probe.ask(turn_running=False, unsaved_changes=True)
            assert down.connection is ModelState.NOT_CONNECTED
            assert down.why
            await model.on()
            assert await probe.ask(turn_running=False, unsaved_changes=True) == up
            assert model.asked == 2
    finally:
        await model.off()


@pytest.mark.parametrize(
    ("script", "connection"),
    [
        (Script(body='{"data": [{"id": "m-1"}]}'), ModelState.CONNECTED),
        (Script(body='{"data": []}'), ModelState.NO_MODEL),
        (Script(status=401, body="wrong\nkey sk-fake"), ModelState.NOT_CONNECTED),
        (Script(status=429, body="wait"), ModelState.NOT_CONNECTED),
        (Script(status=503, body="down"), ModelState.NOT_CONNECTED),
        (Script(status=404, body="no such page"), ModelState.UNKNOWN),
        (Script(status=405, body="POST only"), ModelState.UNKNOWN),
        (Script(status=501, body="not here"), ModelState.UNKNOWN),
        (Script(status=302, headers={"Location": "/x"}, body=""), ModelState.UNKNOWN),
        (Script(body="<html>Welcome</html>"), ModelState.UNKNOWN),
    ],
    ids=lambda value: str(value.status) if isinstance(value, Script) else "",
)
async def test_a_server_without_a_list_of_models_may_still_work(
    script: Script, connection: ModelState
) -> None:
    server = FakeServer()
    await server.start()
    try:
        server.script("GET", "/v1/models", script)
        async with services_at(server.base_url) as (_, probe):
            status = await probe.ask(turn_running=True, unsaved_changes=None)
    finally:
        await server.stop()
    assert status.connection is connection
    assert (status.why == "") is (connection is ModelState.CONNECTED)
    assert len(status.why.splitlines()) <= 1
    assert "sk-fake" not in status.why
    assert (status.turn_running, status.unsaved_changes) == (True, None)


async def test_a_server_that_does_not_answer_is_not_waited_for() -> None:
    class Silent(FakeProvider):
        async def list_models(self) -> tuple[ModelInfo, ...]:
            await asyncio.Event().wait()
            raise AssertionError

    probe = StatusProbe(Silent(), "m-1", None, timeout_s=0.02)
    status = await asyncio.wait_for(probe.ask(turn_running=False, unsaved_changes=False), 10)
    assert (status.connection, status.why) == (ModelState.NOT_CONNECTED, "no answer in 0.02 s")


async def test_each_mcp_server_runs_or_not(tmp_path: Path) -> None:
    def server(name: str, mode: str, *, enabled: bool = True) -> McpServerConfig:
        args = ("-I", MCP_SERVER, mode, str(tmp_path / f"{name}.pid"))
        return McpServerConfig(name, sys.executable, args, enabled=enabled)

    servers = (
        server("notes", "modern"),
        server("bad", "modern+exit"),
        server("off", "modern", enabled=False),
    )
    async with services_at("http://127.0.0.1:9/v1", servers) as (services, probe):
        status = await probe.ask(turn_running=False, unsaved_changes=False)
        assert status.mcp_servers == (("notes", True), ("bad", False))
        assert status.to_json()["mcp_servers"] == {"notes": True, "bad": False}

        hub = services.resources[0]
        assert isinstance(hub, McpHub)
        (crash,) = (tool for tool in hub.tools if tool.spec.name == "mcp__notes__crash")
        with pytest.raises(ToolExecutionError):
            await crash.run({})
        status = await probe.ask(turn_running=False, unsaved_changes=False)
        assert status.mcp_servers == (("notes", False), ("bad", False))


def test_an_mcp_server_that_is_still_starting_has_a_name_of_its_own_in_json() -> None:
    """It does not run, so a program that knows only ``mcp_servers`` is told no lie (LMCHAT-65)."""
    servers = (("fast", True), ("slow", False))
    status = AgentStatus(ModelState.CONNECTED, mcp_servers=servers, mcp_servers_starting=("slow",)).to_json()
    assert status["mcp_servers"] == {"fast": True, "slow": False}
    assert status["mcp_servers_starting"] == ["slow"]


def test_the_names_of_the_state_in_json_do_not_change() -> None:
    assert AgentStatus(ModelState.UNKNOWN).to_json() == {
        "connection": "unknown",
        "why": "",
        "model": "",
        "mcp_servers": {},
        "turn_running": False,
        "unsaved_changes": None,
    }
