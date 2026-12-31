# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""MCP client session over stdio: era detection, version selection, tools.

This is a dual-era client, as defined by the MCP versioning rules:

- **Modern** servers (revision 2026-07-28 and later) are stateless. Every request
  carries ``_meta["io.modelcontextprotocol/protocolVersion"]`` and
  ``_meta["io.modelcontextprotocol/clientCapabilities"]``; there is no handshake.
- **Legacy** servers (2025-11-25 and earlier, most servers deployed today) need the
  ``initialize`` request and the ``notifications/initialized`` notification first.

Detection follows the stdio backward-compatibility rules: probe with
``server/discover`` carrying our preferred modern version.

1. A ``DiscoverResult``: modern. Pick a version from ``supportedVersions``.
2. ``UnsupportedProtocolVersionError`` (``-32022``): modern. Pick a version from
   ``error.data.supported``. Do not fall back to ``initialize``.
3. Any other error: legacy. Run the ``initialize`` handshake. The fallback is not keyed
   to one error code, because legacy servers answer unknown methods with
   implementation-defined errors.
4. No answer within the probe timeout: a legacy server that ignores the probe, or one of
   either era that is still starting (a download, an antivirus scan). Nothing tells them
   apart yet, so send ``initialize`` too and keep waiting for both. The first answer that
   settles it wins: a late answer to the probe counts as in 1 to 3. The probe is not
   cancelled, because a server must not answer a cancelled request. The official Python
   SDK does not cancel it either, and handles the same race (``mcp/client/_probe.py``).
5. Nothing settles it within the start timeout: the server is reported as failed. The
   limit covers every step, step 6 included.
6. The server exits during negotiation: some legacy servers treat a request before
   ``initialize`` as fatal. Start it once more and run ``initialize`` directly. If
   ``initialize`` had been sent too (step 4), a modern server may have exited on that:
   repeat the detection once before that, now that a slow first start is over.

The era is cached for the life of the process. Results without ``resultType`` are
treated as ``"complete"``; ``"input_required"`` (multi round-trip requests, such as
elicitation) is not supported by this client and is reported as a tool error.

Specs:
- https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning
- https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio
- https://modelcontextprotocol.io/specification/2026-07-28/server/discover
- https://modelcontextprotocol.io/specification/2026-07-28/server/tools
- https://github.com/modelcontextprotocol/python-sdk/blob/main/src/mcp/client/_probe.py
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, cast

import orlandodorival.lm_chat as package

from ..domain.values import JsonObject, JsonValue
from ._mcp_rpc import McpConnectionClosed, McpError, McpRpcError, StdioConnection
from ._text import replace_lone_surrogates

_log = logging.getLogger(__name__)

MODERN_VERSIONS: tuple[str, ...] = ("2026-07-28",)
LEGACY_VERSIONS: tuple[str, ...] = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
UNSUPPORTED_PROTOCOL_VERSION = -32022
CLIENT_INFO: JsonObject = {"name": "lm-chat", "version": package.__version__}
_MAX_TOOL_PAGES = 50
# How long the probe's answer may follow a refused initialize. The server is up by then.
_REFUSED_GRACE_S = 5.0
_FAILED_GRACE_S = 0.5  # for each step of stopping a server that did not start
MORE_TIME = "To give it more time, raise mcp_start_timeout_s in the settings"
"""The end of the error of a server that did not start in time."""


class McpStartTimeout(McpError):
    """The server ran, and did not get as far as it had to within the time it had to start."""


class _ExitedAfterBoth(McpConnectionClosed):
    """The server exited with the probe and ``initialize`` both sent and nothing settled."""


class Era(StrEnum):
    """Protocol family a server speaks."""

    MODERN = "modern"
    LEGACY = "legacy"


@dataclass(frozen=True, slots=True)
class RemoteTool:
    """A tool as listed by the server. Every field is untrusted server data."""

    name: str
    description: str
    input_schema: JsonObject


@dataclass(frozen=True, slots=True)
class CallOutcome:
    """Text form of a ``tools/call`` result. ``is_error`` mirrors ``isError``."""

    text: str
    is_error: bool


def _pick(offered: JsonValue, ours: tuple[str, ...]) -> str | None:
    if not isinstance(offered, list):
        return None
    versions = {v for v in offered if isinstance(v, str)}
    return next((v for v in ours if v in versions), None)


class McpSession:
    """One started server process plus its negotiated protocol."""

    def __init__(self, name: str, connection: StdioConnection, era: Era, version: str) -> None:
        self.name = name
        self.connection = connection
        self.era = era
        self.version = version

    @classmethod
    async def open(
        cls,
        name: str,
        command: str,
        args: tuple[str, ...],
        env: Mapping[str, str],
        *,
        probe_timeout_s: float,
        start_timeout_s: float,
        on_launch: Callable[[StdioConnection], None] | None = None,
    ) -> McpSession:
        """Start the server, detect its era and negotiate a version.

        Args:
            name: the server's name, for messages.
            command: the program to run.
            args: its arguments.
            env: variables to add to its environment.
            probe_timeout_s: how long to wait for the probe alone before also trying
                ``initialize``. A slow server is not given up at this point.
            start_timeout_s: how long it may take to settle a version, in all: starting the
                process again (step 6) does not start the limit again.
            on_launch: called with each process launched, before anything is sent to it. If
                it raises, the process is stopped and ``open`` ends with that error.

        Raises:
            McpStartTimeout: the server did not settle a version in time.
            McpError: the server cannot be started, or no common version exists.
        """
        connection: StdioConnection | None = None
        probes_left = 2
        try:
            async with asyncio.timeout(start_timeout_s):
                while True:
                    connection = await StdioConnection.start(name, command, args, env)
                    if on_launch is not None:
                        on_launch(connection)
                    try:
                        if probes_left:
                            era, version = await _negotiate(name, connection, probe_timeout_s)
                        else:
                            era, version = Era.LEGACY, await _initialize(name, connection)
                        break
                    except McpConnectionClosed as exc:  # step 6
                        if not probes_left:
                            raise
                        probes_left = probes_left - 1 if isinstance(exc, _ExitedAfterBoth) else 0
                        _log.debug("MCP server %r exited during negotiation; starting it again", name)
                        await connection.aclose(_FAILED_GRACE_S)
        except BaseException as exc:
            if connection is not None:
                await connection.aclose(_FAILED_GRACE_S)
            if isinstance(exc, TimeoutError):
                answered = connection is not None and connection.answered
                raise _start_timeout(name, start_timeout_s, answered=answered) from None
            raise
        level = connection.log_level(logging.INFO)
        _log.log(level, "MCP server %r speaks %s protocol %s", name, era.value, version)
        return cls(name, connection, era, version)

    def _params(self, params: JsonObject) -> JsonObject:
        if self.era is Era.MODERN:
            return {**params, "_meta": _modern_meta(self.version)}
        return params

    async def _request(self, method: str, params: JsonObject, timeout_s: float) -> JsonObject:
        try:
            result = await self.connection.request(method, self._params(params), timeout_s)
        except McpRpcError as exc:
            if self.era is not Era.MODERN or exc.code != UNSUPPORTED_PROTOCOL_VERSION:
                raise
            supported = exc.data.get("supported") if isinstance(exc.data, dict) else None
            version = _pick(supported, MODERN_VERSIONS)
            if version is None or version == self.version:
                raise
            self.version = version  # the server changed its supported set; retry once
            result = await self.connection.request(method, self._params(params), timeout_s)
        result_type = result.get("resultType", "complete")
        if result_type != "complete":
            raise McpError(
                f"the server returned resultType {result_type!r}; this client supports only "
                "complete results (no elicitation or other interactive input)"
            )
        return result

    async def list_tools(self, timeout_s: float) -> tuple[RemoteTool, ...]:
        """Return every tool, following ``nextCursor`` pages."""
        tools: list[RemoteTool] = []
        cursor: str | None = None
        for _ in range(_MAX_TOOL_PAGES):
            params: JsonObject = {} if cursor is None else {"cursor": cursor}
            result = await self._request("tools/list", params, timeout_s)
            raw_tools = result.get("tools")
            for raw in raw_tools if isinstance(raw_tools, list) else []:
                tool = _remote_tool(raw)
                if tool is None:
                    level = self.connection.log_level(logging.WARNING)
                    _log.log(level, "MCP server %r listed a malformed tool; skipped", self.name)
                else:
                    tools.append(tool)
            next_cursor = result.get("nextCursor")
            if not isinstance(next_cursor, str) or not next_cursor:
                return tuple(tools)
            cursor = next_cursor
        _log.warning(
            "MCP server %r has more than %d tool pages; the rest is ignored", self.name, _MAX_TOOL_PAGES
        )
        return tuple(tools)

    async def call_tool(self, name: str, arguments: JsonObject, timeout_s: float) -> CallOutcome:
        """Call one tool and convert its content blocks to text."""
        result = await self._request("tools/call", {"name": name, "arguments": arguments}, timeout_s)
        return CallOutcome(_content_text(result), result.get("isError") is True)

    async def aclose(self, grace_s: float) -> None:
        """Stop the server process."""
        await self.connection.aclose(grace_s)


def _modern_meta(version: str) -> JsonObject:
    return {
        "io.modelcontextprotocol/protocolVersion": version,
        "io.modelcontextprotocol/clientInfo": dict(CLIENT_INFO),
        "io.modelcontextprotocol/clientCapabilities": {},
    }


async def _negotiate(name: str, connection: StdioConnection, probe_timeout_s: float) -> tuple[Era, str]:
    """Steps 1 to 4 of the module docstring. The caller sets the time limit.

    Raises:
        _ExitedAfterBoth: the server exited with the probe and ``initialize`` both sent.
    """
    params: JsonObject = {"_meta": _modern_meta(MODERN_VERSIONS[0])}
    probe = asyncio.ensure_future(
        connection.request("server/discover", params, timeout_s=None, tell_server=False)
    )
    started: list[asyncio.Future[Any]] = [probe]
    try:
        await asyncio.wait({probe}, timeout=probe_timeout_s)
        if probe.done():
            version = _modern_version(name, probe)
            if version is not None:
                return Era.MODERN, version
            return Era.LEGACY, await _initialize(name, connection)
        _log.log(
            connection.log_level(logging.INFO),
            "MCP server %r has not answered in %g s: it is still starting, or ignores "
            "server/discover; also trying initialize",
            name,
            probe_timeout_s,
        )
        handshake = asyncio.ensure_future(_initialize(name, connection))
        started.append(handshake)
        await asyncio.wait({probe, handshake}, return_when=asyncio.FIRST_COMPLETED)
        try:
            return await _settle(name, probe, handshake)
        except McpConnectionClosed as exc:
            raise _ExitedAfterBoth(str(exc)) from exc
    finally:
        for task in started:
            task.cancel()
        await asyncio.gather(*started, return_exceptions=True)


async def _settle(
    name: str, probe: asyncio.Future[JsonObject], handshake: asyncio.Future[str]
) -> tuple[Era, str]:
    """Decide once the probe, ``initialize`` or both were answered."""
    if probe.done():
        version = _modern_version(name, probe)
        return (Era.MODERN, version) if version is not None else (Era.LEGACY, await handshake)
    try:
        return Era.LEGACY, handshake.result()
    except McpConnectionClosed:
        raise
    except McpError:
        # It runs, and refuses initialize or answers it with a version that is not legacy
        # (2026-07-28). A server that handles requests at the same time can still be about
        # to answer the probe.
        await asyncio.wait({probe}, timeout=_REFUSED_GRACE_S)
        version = _modern_version(name, probe) if probe.done() else None
        if version is None:
            raise
        return Era.MODERN, version


def _modern_version(name: str, probe: asyncio.Future[JsonObject]) -> str | None:
    """The modern version that an answered probe settles, or None for a legacy server.

    Raises:
        McpError: the server is modern and shares no version with this client.
    """
    try:
        result = probe.result()
    except McpRpcError as exc:
        if exc.code != UNSUPPORTED_PROTOCOL_VERSION:
            _log.debug("MCP server %r rejected server/discover (error %d)", name, exc.code)
            return None
        supported = exc.data.get("supported") if isinstance(exc.data, dict) else None
        version = _pick(supported, MODERN_VERSIONS)
        if version is None:
            raise McpError(f"MCP server {name!r} supports none of {list(MODERN_VERSIONS)}") from exc
        return version
    return _pick(result.get("supportedVersions"), MODERN_VERSIONS)


def _start_timeout(name: str, limit_s: float, *, answered: bool) -> McpStartTimeout:
    if answered:
        return McpStartTimeout(
            f"MCP server {name!r} started, but did not answer initialize within {limit_s:g} s. {MORE_TIME}"
        )
    return McpStartTimeout(
        f"MCP server {name!r} is running but answered nothing within {limit_s:g} s. If this is its "
        "first start, it may still be downloading or installing: run its command once in a "
        f"terminal, then try again. {MORE_TIME}"
    )


async def _initialize(name: str, connection: StdioConnection) -> str:
    """The legacy handshake. The caller sets the time limit."""
    result = await connection.request(
        "initialize",
        {"protocolVersion": LEGACY_VERSIONS[0], "capabilities": {}, "clientInfo": dict(CLIENT_INFO)},
        timeout_s=None,
        tell_server=False,  # initialize must not be cancelled
    )
    version = result.get("protocolVersion")
    if not isinstance(version, str) or version not in LEGACY_VERSIONS:
        raise McpError(
            f"MCP server {name!r} answered initialize with unsupported protocol version {version!r}"
        )
    await connection.notify("notifications/initialized", {})
    return version


def _remote_tool(raw: JsonValue) -> RemoteTool | None:
    if not isinstance(raw, dict):
        return None
    name = raw.get("name")
    schema = raw.get("inputSchema")
    if not isinstance(name, str) or not name or not isinstance(schema, dict):
        return None
    description = raw.get("description")
    return RemoteTool(name, description if isinstance(description, str) else "", schema)


def _content_text(result: JsonObject) -> str:
    """Flatten MCP content blocks to text. Binary payloads are summarized, not inlined."""
    parts: list[str] = []
    content = result.get("content")
    for block in content if isinstance(content, list) else []:
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind == "text" and isinstance(block.get("text"), str):
            parts.append(cast("str", block["text"]))
        elif kind in ("image", "audio"):
            data = block.get("data")
            size = len(data) * 3 // 4 if isinstance(data, str) else 0
            parts.append(
                f"[{kind} content, {block.get('mimeType', 'unknown type')}, about {size} bytes, omitted]"
            )
        elif kind == "resource_link":
            parts.append(f"[resource link: {block.get('uri', '')} {block.get('name', '')}]".rstrip())
        elif kind == "resource" and isinstance(block.get("resource"), dict):
            resource = cast("JsonObject", block["resource"])
            if isinstance(resource.get("text"), str):
                parts.append(cast("str", resource["text"]))
            else:
                parts.append(f"[binary resource {resource.get('uri', '')}, omitted]")
        else:
            parts.append(f"[unsupported content block type {kind!r}, omitted]")
    if not parts and "structuredContent" in result:
        parts.append(json.dumps(result["structuredContent"], ensure_ascii=False))
    return replace_lone_surrogates("\n".join(parts))
