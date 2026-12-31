# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""A scriptable local HTTP server and helpers shared by the provider tests."""

from __future__ import annotations

import asyncio
import json
import socket
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar, cast

from aiohttp import web
from aiohttp.test_utils import TestServer

from orlandodorival.lm_chat.domain.events import Done, StreamError, StreamEvent
from orlandodorival.lm_chat.providers.base import ChatProvider, ChatRequest

SENTINEL_KEY = "sk-test-SENTINEL-0123456789"
SENTINEL_HEADER = "hdr-SENTINEL-abcdef"


@dataclass
class Script:
    """What the fake server answers for one (method, path)."""

    status: int = 200
    # Items are bytes (written as-is) or floats (sleep, in seconds).
    chunks: Sequence[bytes | float] = ()
    body: str | None = None  # plain body instead of a stream
    hold_open: bool = False  # keep the stream open after the chunks
    delay_s: float = 0.0  # wait before answering at all
    bodies: list[str] = field(default_factory=lambda: [])  # one plain body per request, in order
    headers: Mapping[str, str] = field(default_factory=lambda: {})  # of a plain body
    choose: Callable[[dict[str, Any]], Script] | None = None  # the answer, from the request's body


@dataclass
class Recorded:
    """One request the server received."""

    method: str
    path: str
    query: dict[str, str]
    headers: dict[str, str]
    body: dict[str, Any] | None


class FakeServer:
    """Records requests and replays scripts."""

    def __init__(self) -> None:
        self.scripts: dict[tuple[str, str], Script] = {}
        self.requests: list[Recorded] = []
        self.disconnected = asyncio.Event()
        self.started = asyncio.Event()
        self._server: TestServer | None = None

    def script(self, method: str, path: str, script: Script) -> None:
        self.scripts[(method, path)] = script

    @property
    def base_url(self) -> str:
        assert self._server is not None
        return str(self._server.make_url("/v1"))

    async def start(self) -> None:
        app = web.Application()
        app.router.add_route("*", "/v1/{tail:.*}", self._handle)
        app.router.add_route("*", "/api/{tail:.*}", self._handle)  # LM Studio's own API
        self._server = TestServer(app)
        await self._server.start_server()

    async def stop(self) -> None:
        if self._server is not None:
            await self._server.close()

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        raw = await request.read()
        body: dict[str, Any] | None = None
        if raw:
            parsed: object = json.loads(raw)
            body = cast("dict[str, Any]", parsed) if isinstance(parsed, dict) else None
        self.requests.append(
            Recorded(request.method, request.path, dict(request.query), dict(request.headers), body)
        )
        script = self.scripts.get((request.method, request.path), Script(status=404, body="{}"))
        if script.choose is not None:
            script = script.choose(body or {})
        if script.delay_s:
            await asyncio.sleep(script.delay_s)
        if script.bodies:
            script = Script(
                status=script.status,
                body=script.bodies.pop(0) if len(script.bodies) > 1 else script.bodies[0],
            )
        if script.body is not None or (not script.chunks and not script.hold_open):
            return web.Response(
                status=script.status,
                text=script.body or "",
                content_type="application/json",
                headers=script.headers,
            )
        response = web.StreamResponse(status=script.status, headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        self.started.set()
        try:
            for item in script.chunks:
                if isinstance(item, bytes):
                    await response.write(item)
                else:
                    await asyncio.sleep(item)
            while script.hold_open:
                await asyncio.sleep(0.02)
                await response.write(b": keepalive\n\n")
        except (ConnectionResetError, asyncio.CancelledError):
            self.disconnected.set()
            raise
        return response


def sse(data: str | Mapping[str, Any], event: str | None = None) -> bytes:
    """Encode one SSE event."""
    payload = data if isinstance(data, str) else json.dumps(data)
    head = f"event: {event}\n" if event else ""
    return f"{head}data: {payload}\n\n".encode()


async def collect(provider: ChatProvider, request: ChatRequest, limit_s: float = 10.0) -> list[StreamEvent]:
    """Drain ``provider.stream(request)`` and return every event."""

    async def run() -> list[StreamEvent]:
        return [event async for event in provider.stream(request)]

    return await asyncio.wait_for(run(), limit_s)


def nobody() -> str:
    """The address of this computer, with a port, where nobody listens now: a connection is refused.

    The port is closed again before it is used. macOS does not answer at one that a program holds without
    listening, so a test that expects a refusal would wait for its time limit there.
    """
    with socket.socket() as port:
        port.bind(("127.0.0.1", 0))
        return f"127.0.0.1:{port.getsockname()[1]}"


def terminal_of(events: list[StreamEvent]) -> Done | StreamError:
    """Return the single terminal event, asserting the stream contract."""
    terminals = [e for e in events if isinstance(e, Done | StreamError)]
    assert len(terminals) == 1
    assert events[-1] is terminals[0]
    return terminals[0]


_CREATED: list[ChatProvider] = []


P = TypeVar("P", bound=ChatProvider)


def track(provider: P) -> P:
    """Register ``provider`` so the autouse fixture closes its HTTP session after the test."""
    _CREATED.append(provider)
    return provider


async def close_tracked() -> None:
    """Close every tracked provider."""
    while _CREATED:
        await _CREATED.pop().aclose()


async def aiter_list(items: list[bytes]) -> AsyncIterator[bytes]:
    """Turn a list of chunks into an async iterator."""
    for item in items:
        yield item
