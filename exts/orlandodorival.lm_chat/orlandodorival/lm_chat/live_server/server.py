# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The HTTP side: one address on this computer, over ``aiohttp.web``, and its start and close.

``LiveServer`` runs on the loop that starts it, which in Omniverse is Kit's: it advances once per frame, so
nothing here may block, and an answer takes a few frames. It asks nothing of the loop but what
every asyncio loop has. The Kit versions bring different versions of aiohttp, so only its documented
parts are used: ``web.Server`` with one handler for every path, and its protocol class.

aiohttp reads a request as slowly as the client sends it, and keeps as many connections as there are.
``_Connection`` adds what a server needs that must never get stuck: a time to send each request, a
limit of bytes for it, and no second request while the first one waits. It cuts such a connection
without an answer.

A connection that closes while its call waits cancels the handler (``handler_cancellation``), and that
ends the call. It takes some turns of the loop, so ``ServedCall.start`` also asks the connection itself.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import selectors
import socket
import struct
import sys
from collections.abc import Callable
from typing import Any, cast

from aiohttp import web

from .calls import CallRunner
from .limits import Limits
from .messages import INTERNAL_ERROR, INVALID_REQUEST, RpcError, error_message
from .port import Clock, LiveServerError, LiveStage, SystemClock
from .protocol import Answer, McpProtocol
from .security import LOOPBACK, NO_TOKEN, Gatekeeper, Refusal

_LOG = logging.getLogger(__name__)

PATH = "/mcp"
_MIN_PORT, _MAX_PORT = 1024, 65535  # below, Linux and macOS ask for an administrator
_ALLOWED_METHODS = "POST, DELETE"
NOT_HTTP = "The request is not valid HTTP."
# No cache may keep what the stage says, and the header that names aiohttp and Python is replaced.
_HEADERS = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Server": "LM-Chat"}


class LiveServer:
    """Serves ``stage`` to MCP clients of this computer. Use it from one asyncio loop."""

    def __init__(
        self,
        stage: LiveStage,
        *,
        token: str,
        port: int,
        limits: Limits | None = None,
        clock: Clock | None = None,
        on_wrong_token: Callable[[], None] | None = None,
    ) -> None:
        """Check the settings. Nothing listens until ``start``.

        ``token`` is what clients must show (``security.new_token`` makes one), and it is not kept.
        ``port`` is a TCP port of this computer; 0 lets the system choose a free one. ``on_wrong_token`` hears
        of each client that sent another token, such as an old one, and is refused.

        Raises:
            LiveServerError: the port or the token cannot be used.
        """
        if port != 0 and not _MIN_PORT <= port <= _MAX_PORT:
            raise LiveServerError(f"The port of the MCP server must be from {_MIN_PORT} to {_MAX_PORT}.")
        self._stage = stage
        self._gatekeeper = Gatekeeper(token)
        self._wanted_port = port
        self._limits = limits or Limits()
        self._clock = clock or SystemClock()
        self._lock = asyncio.Lock()
        self._running: _Running | None = None
        self._on_wrong_token = on_wrong_token

    @property
    def port(self) -> int | None:
        """The port it listens on, or None when it is closed."""
        return None if self._running is None else self._running.port

    @property
    def url(self) -> str | None:
        """The address for the clients, or None when it is closed. It never has the token."""
        return None if self.port is None else f"http://{LOOPBACK}:{self.port}{PATH}"

    async def start(self) -> None:
        """Listen. Does nothing if it already does. It can start again after ``aclose``.

        Raises:
            LiveServerError: the port is taken.
        """
        async with self._lock:
            if self._running is None:
                running = _Running(self._stage, self._gatekeeper, self._limits, self._clock)
                running.on_wrong_token = self._on_wrong_token
                await running.listen(self._wanted_port)
                self._running = running

    async def aclose(self) -> None:
        """Free the port, refuse the calls that wait, and end every connection.

        Does nothing if it is closed. Takes ``4 * Limits.close_seconds`` at most, and usually a few
        turns of the loop. A change that had started is not undone.
        """
        async with self._lock:
            running, self._running = self._running, None
            if running is not None:
                await running.aclose()


class _Running:
    """What exists between ``start`` and ``aclose``: the listener, the connections, sessions and calls."""

    def __init__(self, stage: LiveStage, gatekeeper: Gatekeeper, limits: Limits, clock: Clock) -> None:
        self.port = 0
        self.limits = limits
        self.on_wrong_token: Callable[[], None] | None = None
        self._gatekeeper = gatekeeper
        self._calls = CallRunner(stage, clock, limits)
        self._protocol = McpProtocol(stage, self._calls, limits)
        self._web = web.Server(self._handle, handler_cancellation=True)
        self._listener: asyncio.Server | None = None
        self._connections: dict[_Connection, None] = {}  # in the order in which they came

    async def listen(self, port: int) -> None:
        sock = _bound_socket(port)
        loop = asyncio.get_running_loop()
        try:
            self.port = int(sock.getsockname()[1])
            self._listener = await loop.create_server(
                lambda: self._new_connection(loop),
                sock=sock,
                backlog=self.limits.connections,
                start_serving=False,
            )
            await self._listener.start_serving()
        except BaseException as error:
            if self._listener is not None:
                self._listener.close()
            sock.close()
            if isinstance(error, OSError):
                raise _taken(port) from error
            raise

    async def aclose(self) -> None:
        if self._listener is not None:
            self._listener.close()
            self._listener = None
        self._calls.close()
        try:
            for connection in list(self._connections):
                if connection.is_idle:
                    connection.abort()
            await self._web.shutdown(self.limits.close_seconds)  # the others, once they are answered
        finally:
            for connection in list(self._connections):
                connection.abort()
        await self._calls.wait_closed(self.limits.close_seconds)

    # ------------------------------------------------------------------ connections

    def _new_connection(self, loop: asyncio.AbstractEventLoop) -> _Connection:
        """The protocol of a connection that asyncio accepted.

        Raises:
            ConnectionAbortedError: the server was closed since. asyncio then drops the connection. It would
                fail a little later without this, and keep it open until Python's garbage collector runs: the
                client would wait for an answer, and on Windows the port would stay taken.
        """
        if self._listener is None:
            raise ConnectionAbortedError("the MCP server was closed")
        return _Connection(self, self._web, loop)

    def admit(self, connection: _Connection) -> bool:
        """Count a new connection. If there are too many, one that is not being answered makes room.

        One that showed no token goes first, so that a program without it cannot keep the others out.
        """
        if self._listener is None:
            return False
        if len(self._connections) >= self.limits.connections:
            others = [other for other in self._connections if not other.is_working]
            if not others:
                return False
            oldest = min(others, key=lambda other: other.has_token)  # the first one of its kind
            oldest.abort()
            del self._connections[oldest]
        self._connections[connection] = None
        return True

    def forget(self, connection: _Connection) -> None:
        self._connections.pop(connection, None)

    # ------------------------------------------------------------------ requests

    async def _handle(self, request: web.BaseRequest) -> web.StreamResponse:
        """Answer one request. Any error in it is an answer too, and never a page of aiohttp."""
        refusal = self._gatekeeper.refusal(request.headers, self.port)
        if refusal is not None:
            if refusal is NO_TOKEN and "Authorization" in request.headers and self.on_wrong_token is not None:
                self.on_wrong_token()
            return _response(_refused(refusal), close=True)
        connection = cast("_Connection", request.protocol)
        connection.has_token = True
        try:
            answer = await self._answer(request, connection)
        except Exception:
            _LOG.exception("a request to the MCP server failed unexpectedly")
            answer = _error(500, "Internal error.", code=INTERNAL_ERROR)
        connection.rest()
        # After an error, the rest of the request may still be coming, and nobody will read it.
        return _response(answer, close=self._listener is None or not request.content.at_eof())

    async def _answer(self, request: web.BaseRequest, connection: _Connection) -> Answer:
        if request.raw_path != PATH:
            return _error(404, f"The address of the MCP server ends in {PATH}.")
        if request.method == "DELETE":
            return self._protocol.delete(request.headers)
        if request.method != "POST":
            return Answer(405, headers={"Allow": _ALLOWED_METHODS})
        body = await self._body(request)
        if isinstance(body, Answer):
            return body
        connection.work()
        return await self._protocol.post(request.headers, body, connection.has_hung_up)

    async def _body(self, request: web.BaseRequest) -> bytes | Answer:
        """The whole body, or the refusal of it. ``_Connection`` limits the time that it can take."""
        if request.content_type != "application/json" or "Content-Encoding" in request.headers:
            return _error(415, "The message must be plain application/json.")
        limit = self.limits.message_bytes
        too_long = _error(413, f"The message is over {limit} bytes.")
        if (request.content_length or 0) > limit:
            return too_long
        body = bytearray()
        try:
            async for chunk in request.content.iter_any():
                body += chunk
                if len(body) > limit:
                    return too_long
        except Exception:  # from aiohttp, about the bytes that came, such as a wrong chunk
            return _error(400, NOT_HTTP)
        return bytes(body)


class _Connection(web.RequestHandler):
    """One connection: aiohttp's protocol, with the limits that it lacks."""

    def __init__(self, running: _Running, server: web.Server, loop: asyncio.AbstractEventLoop) -> None:
        limits = running.limits
        options: dict[str, Any] = {
            "access_log": None,
            "logger": _LOG,
            "auto_decompress": False,  # a small compressed body can hide a huge one
            "keepalive_timeout": limits.idle_seconds + limits.request_seconds,  # ours comes first
            "lingering_time": 0,
        }
        super().__init__(server, loop=loop, **options)
        self.has_token = False
        self._running = running
        self._limits = limits
        self._time_loop = loop
        self._timer: asyncio.TimerHandle | None = None
        self._link: asyncio.Transport | None = None
        self._received = 0  # bytes of the current request
        self.is_working = False
        self._resting = False

    def work(self) -> None:
        """The request is complete: from here on the call has its own time limit."""
        self.is_working = True
        self._set_timer(None)
        if self._link is not None:
            # aiohttp stops reading when many requests came at once, and then nobody would see the client go.
            self._link.resume_reading()

    def has_hung_up(self) -> bool:
        """Whether the client went away, asked of the system: the loop learns it some turns later.

        In Omniverse a turn is a frame, and a frame can take many seconds while a stage opens. Only for a
        request that is being answered: nothing else may come then, so what there is to read is the end.
        """
        if self._link is None or self._link.is_closing():
            return True
        with selectors.DefaultSelector() as selector:
            selector.register(self._link.get_extra_info("socket"), selectors.EVENT_READ)
            return bool(selector.select(0))

    def rest(self) -> None:
        """The request is answered, and another one may come."""
        self.is_working = False
        self._resting = True
        self._received = 0
        self._set_timer(self._limits.idle_seconds)

    @property
    def is_idle(self) -> bool:
        """Whether nothing is lost by ending it now: no request waits, and the last answer was sent."""
        return not (self.is_working or (self._link and self._link.get_write_buffer_size()))

    def abort(self) -> None:
        """End the connection now, with a reset.

        The reset matters on Windows, where a port that was listened on alone cannot be used again
        while a connection of it lives on in the system, for example because the client does not read
        (https://learn.microsoft.com/windows/win32/winsock/so-exclusiveaddruse).
        """
        link = self._link
        if link is None:
            return
        linger = struct.pack("hh" if sys.platform == "win32" else "ii", 1, 0)
        with contextlib.suppress(OSError):  # it may be closed already
            link.get_extra_info("socket").setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, linger)
        link.abort()

    def _set_timer(self, seconds: float | None) -> None:
        if self._timer is not None:
            self._timer.cancel()
        self._timer = None if seconds is None else self._time_loop.call_later(seconds, self.abort)

    # ------------------------------------------------------------------ asyncio.Protocol

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        """A client connected."""
        self._link = cast("asyncio.Transport", transport)
        if not self._running.admit(self):
            self.abort()
            self._link = None
            return
        self._set_timer(self._limits.request_seconds)
        super().connection_made(transport)

    def data_received(self, data: bytes) -> None:
        """Pass the bytes on to aiohttp, within the limits."""
        if self._link is None:
            return
        if not data:  # aiohttp calls this itself, to go on with what it holds
            super().data_received(data)
            return
        self._received += len(data)
        if self.is_working or self._received > self._limits.head_bytes + self._limits.message_bytes:
            self.abort()
            return
        if self._resting:
            self._resting = False
            self._set_timer(self._limits.request_seconds)
        super().data_received(data)

    def connection_lost(self, exc: BaseException | None) -> None:
        """The connection ended. aiohttp cancels the handler, if it is running."""
        self._running.forget(self)
        self._set_timer(None)
        if self._link is not None:
            self._link = None
            super().connection_lost(exc)

    # ------------------------------------------------------------------ aiohttp

    def handle_error(
        self,
        request: web.BaseRequest,
        status: int = 500,
        exc: BaseException | None = None,
        message: str | None = None,
    ) -> web.StreamResponse:
        """Answer something that is not HTTP, or not a request that aiohttp can read."""
        return _response(_error(400, NOT_HTTP), close=True)

    def log_exception(self, *args: Any, **kw: Any) -> None:  # noqa: ANN401 - as in aiohttp
        """Log only the kind of an error that aiohttp had with a request.

        Its message quotes the faulty bytes, and they can hold the token. ``_handle`` writes the errors of
        this package to the log itself.
        """
        _LOG.warning("aiohttp could not answer a request: %s", type(kw.get("exc_info")).__name__)


def _bound_socket(port: int) -> socket.socket:
    """A socket on the loopback address and ``port``, that no other program can share.

    On Windows a second program could otherwise listen on the same port and get the tokens. Elsewhere
    ``SO_REUSEADDR`` does not allow that, and without it the port would stay taken for a minute after
    each close.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if sys.platform == "win32":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setblocking(False)
        sock.bind((LOOPBACK, port))
    except OSError as error:
        sock.close()
        raise _taken(port) from error
    return sock


def _taken(port: int) -> LiveServerError:
    return LiveServerError(
        f"The MCP server cannot use port {port} of this computer: another program uses it, or the system "
        "keeps it. Close that program, which can be a second Omniverse with LM Chat, or choose another port."
    )


def _refused(refusal: Refusal) -> Answer:
    answer = _error(refusal.status, refusal.message)
    return Answer(answer.status, answer.body, refusal.headers)


def _error(status: int, message: str, *, code: int = INVALID_REQUEST) -> Answer:
    return Answer(status, error_message(RpcError(code, message)))


def _response(answer: Answer, *, close: bool) -> web.Response:
    response = web.Response(
        status=answer.status,
        body=answer.body or None,
        content_type="application/json" if answer.body else None,
        headers={**_HEADERS, **answer.headers},
    )
    if close:
        response.force_close()
    return response
