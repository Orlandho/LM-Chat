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
3. Any other error, or no answer within the probe timeout: legacy. Run the
   ``initialize`` handshake. The fallback is not keyed to one error code, because
   legacy servers answer unknown methods with implementation-defined errors.
4. The server exits during negotiation: some legacy servers treat a request before
   ``initialize`` as fatal. Start it once more and run ``initialize`` directly.

The era is cached for the life of the process. Results without ``resultType`` are
treated as ``"complete"``; ``"input_required"`` (multi round-trip requests, such as
elicitation) is not supported by this client and is reported as a tool error.

Specs:
- https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning
- https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio
- https://modelcontextprotocol.io/specification/2026-07-28/server/discover
- https://modelcontextprotocol.io/specification/2026-07-28/server/tools
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import cast

from ..domain.values import JsonObject, JsonValue
from ._mcp_rpc import McpConnectionClosed, McpError, McpRpcError, StdioConnection

_log = logging.getLogger(__name__)

MODERN_VERSIONS: tuple[str, ...] = ("2026-07-28",)
LEGACY_VERSIONS: tuple[str, ...] = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
UNSUPPORTED_PROTOCOL_VERSION = -32022
CLIENT_INFO: JsonObject = {"name": "lm-chat", "version": "2.0.0"}
_MAX_TOOL_PAGES = 50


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
        request_timeout_s: float,
    ) -> McpSession:
        """Start the server, detect its era and negotiate a version.

        Raises:
            McpError: the server cannot be started or no common version exists.
        """
        connection = await StdioConnection.start(name, command, args, env)
        try:
            try:
                era, version = await cls._negotiate(name, connection, probe_timeout_s, request_timeout_s)
            except McpConnectionClosed:
                # Some legacy servers exit on a request that arrives before initialize
                # (the spec allows any error, or none). Start the server once more and
                # go straight to the legacy handshake.
                _log.debug("MCP server %r exited during negotiation; restarting it for initialize", name)
                await connection.aclose(grace_s=0.5)
                connection = await StdioConnection.start(name, command, args, env)
                era, version = Era.LEGACY, await _initialize(name, connection, request_timeout_s)
        except BaseException:
            await connection.aclose(grace_s=0.5)
            raise
        _log.info("MCP server %r speaks %s protocol %s", name, era.value, version)
        return cls(name, connection, era, version)

    @staticmethod
    async def _negotiate(
        name: str, connection: StdioConnection, probe_timeout_s: float, request_timeout_s: float
    ) -> tuple[Era, str]:
        preferred = MODERN_VERSIONS[0]
        try:
            result = await connection.request(
                "server/discover", {"_meta": _modern_meta(preferred)}, probe_timeout_s
            )
        except McpRpcError as exc:
            if exc.code == UNSUPPORTED_PROTOCOL_VERSION:
                supported = exc.data.get("supported") if isinstance(exc.data, dict) else None
                version = _pick(supported, MODERN_VERSIONS)
                if version is None:
                    raise McpError(f"MCP server {name!r} supports none of {list(MODERN_VERSIONS)}") from exc
                return Era.MODERN, version
            _log.debug("MCP server %r rejected server/discover (%s); trying initialize", name, exc)
        except TimeoutError:
            _log.debug("MCP server %r did not answer server/discover; trying initialize", name)
        else:
            version = _pick(result.get("supportedVersions"), MODERN_VERSIONS)
            if version is not None:
                return Era.MODERN, version
            _log.debug("MCP server %r offers no modern version we speak; trying initialize", name)
        return Era.LEGACY, await _initialize(name, connection, request_timeout_s)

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
                    _log.warning("MCP server %r listed a malformed tool; skipped", self.name)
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


async def _initialize(name: str, connection: StdioConnection, timeout_s: float) -> str:
    result = await connection.request(
        "initialize",
        {"protocolVersion": LEGACY_VERSIONS[0], "capabilities": {}, "clientInfo": dict(CLIENT_INFO)},
        timeout_s,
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
    return "\n".join(parts)
