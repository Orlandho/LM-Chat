# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Shared pieces of the tests of the live server: a host, a clock, and HTTP written by hand.

The host stands in for Omniverse: the real scene tools over a real usd-core stage, and the test
answers the approval. The requests go over a real socket as bytes, so that a test can send what no HTTP
library would.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from orlandodorival.lm_chat.domain.tools import ToolEffect, ToolSpec
from orlandodorival.lm_chat.domain.values import JsonObject
from orlandodorival.lm_chat.live_server.calls import ServedCall
from orlandodorival.lm_chat.live_server.limits import Limits
from orlandodorival.lm_chat.live_server.port import (
    CallDone,
    CallRefused,
    Clock,
    LiveCall,
    LiveClient,
    LiveStage,
    PreparedCall,
)
from orlandodorival.lm_chat.live_server.security import new_token
from orlandodorival.lm_chat.live_server.server import LiveServer
from orlandodorival.lm_chat.scene.usd_file import UsdFileStage
from orlandodorival.lm_chat.tools.base import Tool
from orlandodorival.lm_chat.tools.recording import RecordingGateway
from orlandodorival.lm_chat.tools.scene_tools import make_scene_tools

from ..cli.helpers import CRATE, CREATE_CRATE

TOKEN = new_token()
READ_TOOLS = ["scene_snapshot", "describe_prim", "find_prims", "audit_missing_assets", "get_layer_stack"]
ALL_TOOLS = [*READ_TOOLS, "apply_scene_ops", "apply_motion_ops"]
MAKE_CRATE: JsonObject = {"ops": [CREATE_CRATE]}
DENIED = "The user said no in LM Chat."
PATIENCE = 30.0  # seconds, for what takes milliseconds: a busy CI machine can be slow

MODERN = "2026-07-28"
META = "io.modelcontextprotocol/"
MODERN_META: JsonObject = {
    f"{META}protocolVersion": MODERN,
    f"{META}clientCapabilities": {},
    f"{META}clientInfo": {"name": "test client", "version": "1.2"},
}


class ManualClock(Clock):
    """Time that moves only when the test says so."""

    def __init__(self) -> None:
        self._now = 1000.0
        self._sleepers: list[tuple[float, asyncio.Future[None]]] = []

    def time(self) -> float:
        return self._now

    async def sleep(self, seconds: float) -> None:
        wake: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._sleepers.append((self._now + seconds, wake))
        await wake

    @property
    def sleeping(self) -> bool:
        """Whether a call waits for this clock."""
        return any(not sleeper.done() for _, sleeper in self._sleepers)

    def advance(self, seconds: float, *, wake: bool = True) -> None:
        """Move on. Without ``wake``, the time is over but the loop has not run the timers yet."""
        self._now += seconds
        for when, sleeper in self._sleepers if wake else ():
            if when <= self._now and not sleeper.done():
                sleeper.set_result(None)


@dataclass
class Question:
    """A change that waits for the user. ``call`` is what the server holds, to look at how it ends."""

    call: ServedCall
    preview: str
    answer: asyncio.Future[bool]


@dataclass
class Prepared(PreparedCall):
    """A call that may run, with what running it does."""

    work: Callable[[], Awaitable[CallDone | CallRefused]]

    async def run(self) -> CallDone | CallRefused:
        return await self.work()


@dataclass
class Host(LiveStage):
    """The scene tools of ``file``. A WRITE call puts a ``Question`` in ``questions``.

    ``extra`` are more tools that it claims to have. ``gone`` counts the questions put away unanswered.
    ``heard`` are the clients that sent something.
    """

    file: Path
    extra: Sequence[ToolSpec] = ()
    gone: int = 0
    called: list[str] = field(default_factory=list[str])
    heard: list[LiveClient] = field(default_factory=list[LiveClient])

    def __post_init__(self) -> None:
        self.stage = UsdFileStage.open(self.file)
        self.questions: asyncio.Queue[Question] = asyncio.Queue()
        self._gateway = RecordingGateway(self.stage.gateway)
        self._tools = {tool.spec.name: tool for tool in make_scene_tools(self._gateway)}

    @property
    def has_crate(self) -> bool:
        """Whether the change of ``MAKE_CRATE`` was made."""
        return bool(self.stage.usd_stage.GetPrimAtPath(CRATE))  # pyright: ignore

    def tools(self) -> Sequence[ToolSpec]:
        return [*self.extra, *(tool.spec for tool in self._tools.values())]

    def heard_from(self, client: LiveClient) -> None:
        self.heard.append(client)

    async def prepare(self, call: LiveCall) -> PreparedCall | CallRefused:
        self.called.append(call.tool.name)
        tool = self._tools[call.tool.name]
        if call.tool.effect is ToolEffect.WRITE:
            assert isinstance(call, ServedCall)
            answer: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
            self.questions.put_nowait(Question(call, tool.preview(call.arguments), answer))
            try:
                approved = await answer
            except asyncio.CancelledError:
                self.gone += 1
                raise
            if not approved:
                return CallRefused(DENIED)
        return Prepared(lambda: self._run(tool, call.arguments))

    async def _run(self, tool: Tool, arguments: JsonObject) -> CallDone:
        self._gateway.take()
        text = await tool.run(arguments)
        return CallDone(text, self._gateway.take())

    async def question(self) -> Question:
        """The next change that waits."""
        return await asyncio.wait_for(self.questions.get(), PATIENCE)


async def until(condition: Callable[[], bool]) -> None:
    """Let the loop run until ``condition`` holds."""
    async with asyncio.timeout(PATIENCE):
        while not condition():  # noqa: ASYNC110 - most conditions are about the stage: nothing sets an event
            await asyncio.sleep(0)


@asynccontextmanager
async def serving(
    host: LiveStage, *, limits: Limits | None = None, clock: Clock | None = None, port: int = 0
) -> AsyncGenerator[LiveServer]:
    server = LiveServer(host, token=TOKEN, port=port, limits=limits, clock=clock)
    await server.start()
    try:
        yield server
    finally:
        await server.aclose()


# ------------------------------------------------------------------------------- HTTP


@dataclass(frozen=True)
class Reply:
    """What came back. ``status`` is 0 when the connection ended without an answer."""

    status: int
    headers: dict[str, str]
    body: bytes

    @property
    def json(self) -> Any:  # noqa: ANN401 - JSON of the server under test
        return json.loads(self.body)

    @property
    def result(self) -> Any:  # noqa: ANN401
        assert self.status == 200, self
        return self.json["result"]

    @property
    def error(self) -> Any:  # noqa: ANN401
        return self.json["error"]

    @property
    def text(self) -> str:
        """The text of a tool result."""
        [block] = self.result["content"]
        return block["text"]


NO_ANSWER = Reply(0, {}, b"")


def port_of(server: LiveServer) -> int:
    assert server.port is not None
    return server.port


def http(
    server: LiveServer | int,
    body: bytes = b"",
    headers: Mapping[str, str | None] | None = None,
    *,
    method: str = "POST",
    path: str = "/mcp",
) -> bytes:
    """A right request with ``body``, changed by ``headers``: None takes one away."""
    port = server if isinstance(server, int) else port_of(server)
    every: dict[str, str | None] = {
        "Host": f"127.0.0.1:{port}",
        "Authorization": f"Bearer {TOKEN}",
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
        "Content-Length": str(len(body)),
        **(headers or {}),
    }
    lines = [f"{method} {path} HTTP/1.1", *(f"{k}: {v}" for k, v in every.items() if v is not None)]
    return "\r\n".join([*lines, "", ""]).encode("utf-8", "surrogateescape") + body


class Wire:
    """One connection to the server."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._reader = reader
        self._writer = writer

    def send(self, data: bytes) -> None:
        self._writer.write(data)

    async def reply(self) -> Reply:
        """The next answer, or ``NO_ANSWER`` if the server closed the connection instead."""
        try:
            async with asyncio.timeout(PATIENCE):
                head = await self._reader.readuntil(b"\r\n\r\n")
                first, *lines = head.decode("latin-1").split("\r\n")
                headers = {
                    name.lower(): value.strip()
                    for name, _, value in (line.partition(":") for line in lines if line)
                }
                body = await self._reader.readexactly(int(headers.get("content-length", "0")))
        except (asyncio.IncompleteReadError, ConnectionError):
            return NO_ANSWER
        return Reply(int(first.split(" ")[1]), headers, body)

    async def closed(self) -> bool:
        """Wait until the server closes the connection. False if it sends something instead."""
        try:
            async with asyncio.timeout(PATIENCE):
                return await self._reader.read(1) == b""
        except ConnectionError:
            return True

    async def drain(self) -> None:
        await self._writer.drain()

    def end(self) -> None:
        """Send no more, but go on reading."""
        self._writer.write_eof()

    def hang_up(self) -> None:
        self._writer.close()


@asynccontextmanager
async def connected(server: LiveServer | int) -> AsyncGenerator[Wire]:
    port = server if isinstance(server, int) else port_of(server)
    reader, writer = await asyncio.open_connection("127.0.0.1", port, limit=2**22)
    try:
        yield Wire(reader, writer)
    finally:
        writer.close()


async def exchange(server: LiveServer, request: bytes) -> Reply:
    """Send ``request`` on a connection of its own."""
    async with connected(server) as wire:
        wire.send(request)
        return await wire.reply()


@asynccontextmanager
async def asking(server: LiveServer, request: bytes) -> AsyncGenerator[asyncio.Task[Reply]]:
    """Send ``request`` and do something else while its answer, the task given, is on its way."""
    async with connected(server) as wire:
        wire.send(request)
        reply = asyncio.create_task(wire.reply())
        try:
            yield reply
        finally:
            reply.cancel()


# -------------------------------------------------------------------------------- MCP


def rpc(method: str, params: JsonObject | None = None, request_id: str | int | None = 1) -> bytes:
    """A JSON-RPC request, or a notification without ``request_id``."""
    message: JsonObject = {"jsonrpc": "2.0", "method": method}
    if request_id is not None:
        message["id"] = request_id
    if params is not None:
        message["params"] = params
    return json.dumps(message).encode()


def modern(
    server: LiveServer | int, method: str, params: JsonObject | None = None, request_id: str | int = 1
) -> bytes:
    """A request of 2026-07-28, with the headers that it needs."""
    headers = {"MCP-Protocol-Version": MODERN, "Mcp-Method": method}
    if params is not None and "name" in params:
        headers["Mcp-Name"] = str(params["name"])
    return http(server, rpc(method, {**(params or {}), "_meta": MODERN_META}, request_id), headers)


def modern_call(server: LiveServer, name: str, arguments: JsonObject, request_id: str | int = 1) -> bytes:
    return modern(server, "tools/call", {"name": name, "arguments": arguments}, request_id)


async def open_session(server: LiveServer, version: str = "2025-06-18", name: str = "old client") -> str:
    """``initialize``, and the session id."""
    params: JsonObject = {
        "protocolVersion": version,
        "capabilities": {},
        "clientInfo": {"name": name, "version": "0.1"},
    }
    reply = await exchange(server, http(server, rpc("initialize", params)))
    assert reply.result["protocolVersion"] == version
    return reply.headers["mcp-session-id"]


def in_session(
    server: LiveServer,
    session: str,
    method: str,
    params: JsonObject | None = None,
    request_id: str | int | None = 1,
) -> bytes:
    return http(server, rpc(method, params, request_id), {"Mcp-Session-Id": session})


def session_call(
    server: LiveServer, session: str, name: str, arguments: JsonObject, request_id: str | int = 1
) -> bytes:
    return in_session(server, session, "tools/call", {"name": name, "arguments": arguments}, request_id)
