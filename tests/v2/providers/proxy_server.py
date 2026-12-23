# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""A small real HTTP proxy on 127.0.0.1: it forwards ``http://`` requests and opens tunnels.

``hosts`` maps the names that only the proxy knows to local ports. A test uses a name that no
machine resolves, so a request that arrives went through the proxy.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

_HEAD_END = b"\r\n\r\n"
_REASONS = {200: "Connection established", 407: "Proxy Authentication Required", 502: "Bad Gateway"}


@dataclass(frozen=True)
class ProxiedRequest:
    """What the proxy was asked."""

    line: str
    headers: Mapping[str, str]  # names in lower case


@dataclass
class ProxyServer:
    """Start it with ``running_proxy``."""

    hosts: dict[str, int] = field(default_factory=dict[str, int])  # "name:port" -> local port
    refuse_with: int = 0  # answer every request with this status
    refusal_body: str = ""
    requests: list[ProxiedRequest] = field(default_factory=list[ProxiedRequest])
    tunneled: bytearray = field(default_factory=bytearray)  # what a tunnel with no server received
    port: int = 0

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """Serve one connection. After the first request it only passes bytes on."""
        try:
            await self._serve(reader, writer)
        except (OSError, asyncio.IncompleteReadError):
            pass  # the client or the server went away
        finally:
            writer.close()

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = (await reader.readuntil(_HEAD_END)).decode("latin-1").removesuffix("\r\n\r\n")
        line, *fields = head.split("\r\n")
        headers = {name.lower(): value.strip() for name, _, value in (f.partition(":") for f in fields)}
        self.requests.append(ProxiedRequest(line, headers))
        method, target, version = line.split(" ")
        if self.refuse_with:
            return await self._answer(writer, self.refuse_with, self.refusal_body)
        if method == "CONNECT":
            await self._answer(writer, 200)
            if target not in self.hosts:
                self.tunneled += await reader.read(65536)
                return None
            return await self._pipe(reader, writer, target, b"")
        host, _, path = target.removeprefix("http://").partition("/")
        kept = [f for f in fields if not f.lower().startswith("proxy-")]
        first = "\r\n".join([f"{method} /{path} {version}", *kept, "Connection: close"]).encode("latin-1")
        return await self._pipe(reader, writer, host, first + _HEAD_END)

    async def _answer(self, writer: asyncio.StreamWriter, status: int, body: str = "") -> None:
        length = "" if status == 200 else f"Content-Length: {len(body)}\r\n"
        writer.write(f"HTTP/1.1 {status} {_REASONS[status]}\r\n{length}\r\n{body}".encode())
        await writer.drain()

    async def _pipe(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, host: str, first: bytes
    ) -> None:
        up_reader, up_writer = await asyncio.open_connection("127.0.0.1", self.hosts[host])
        up_writer.write(first)
        upload = asyncio.create_task(_copy(reader, up_writer))
        try:
            await _copy(up_reader, writer)
        finally:
            upload.cancel()
            up_writer.close()


async def _copy(source: asyncio.StreamReader, target: asyncio.StreamWriter) -> None:
    with contextlib.suppress(OSError):
        while data := await source.read(65536):
            target.write(data)
            await target.drain()


@asynccontextmanager
async def running_proxy(hosts: Mapping[str, int] | None = None) -> AsyncGenerator[ProxyServer]:
    """A proxy that runs inside the ``async with``."""
    proxy = ProxyServer(dict(hosts or {}))
    server = await asyncio.start_server(proxy.handle, "127.0.0.1", 0)
    proxy.port = server.sockets[0].getsockname()[1]
    try:
        yield proxy
    finally:
        server.close()
