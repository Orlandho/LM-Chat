# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""MCP client: exposes tools of configured MCP servers as EXTERNAL tools.

Server tool descriptions and outputs are untrusted data. Owner: work piece (c),
agent and tools.

Trust model
    MCP servers are local subprocesses the user configures. Every MCP tool is
    EXTERNAL: the agent asks the user before each call, shows the arguments, and
    wraps the output in its untrusted-data envelope. Tool descriptions are marked
    as untrusted in the text the model sees, as the MCP specification asks
    ("descriptions of tool behavior ... should be considered untrusted, unless
    obtained from a trusted server"). Input validation against ``inputSchema`` is
    left to the server, which the specification requires to validate inputs.

Transport and protocol
    stdio only, newline-delimited JSON-RPC. The client is dual-era: it probes with
    ``server/discover`` (revision 2026-07-28) and falls back to the ``initialize``
    handshake of earlier revisions (2025-11-25 back to 2024-11-05). See
    ``_mcp_session`` for the detection rules and ``_mcp_rpc`` for framing and
    shutdown.

Why an in-house client and not the official ``mcp`` SDK
    The decision rule (v2 work breakdown, open decision 2) was: use the SDK only if
    it installs cleanly into Kit's Python 3.11 without conflicts. It does not.
    Resolved against the packages Kit 107.3 prebundles
    (``omni.kit.pip_archive/pip_prebundle``), the newest compatible ``mcp`` is an old
    1.x release: current releases need newer ``pydantic``, ``starlette`` and
    ``uvicorn`` than Kit ships, and even the old release adds about ten packages,
    some compiled (``rpds-py``, ``pywin32``). Installing them next to Kit's own
    copies risks breaking other extensions. The stdio client needs only JSON-RPC
    framing and three requests, so it is kept small and dependency-free here.

Spec: https://modelcontextprotocol.io/specification/2026-07-28/basic/transports
(transports), .../basic/versioning (backward compatibility),
.../server/tools (tools and their security considerations).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..domain.errors import ToolExecutionError
from ..domain.tools import ToolEffect, ToolSpec
from ..domain.values import JsonObject
from ._mcp_rpc import (
    McpConnectionClosed,
    McpError,
    McpInvalidResponseNumber,
    McpRpcError,
    StdioConnection,
    kill_all_now,
    kill_connections_now,
    wait_to_the_end,
)
from ._mcp_session import McpSession, RemoteTool
from ._text import quote_line, replace_lone_surrogates, reveal_hidden
from .base import Tool

_log = logging.getLogger(__name__)

_NAME_MAX = 64  # ToolSpec name pattern: ^[A-Za-z0-9_-]{1,64}$
_UNSAFE_NAME_CHARS = re.compile(r"[^A-Za-z0-9_-]")
_DESCRIPTION_MAX = 1024
_SCHEMA_MAX = 32 * 1024
_REMOTE_NAME_MAX = 120
MAX_PREVIEW_ARGS_CHARS = 20_000
"""Longest arguments, as shown in the approval prompt; a longer call is refused."""
_MAX_RESTARTS = 3


@dataclass(frozen=True, slots=True, repr=False)
class McpServerConfig:
    """A stdio MCP server launched as a subprocess.

    ``repr`` shows only counts for ``args`` and ``env``: arguments often carry tokens
    or connection strings (``--api-key=...``, ``postgres://user:pass@...``).
    """

    name: str
    command: str
    args: tuple[str, ...] = ()
    env: tuple[tuple[str, str], ...] = ()
    enabled: bool = True

    def __repr__(self) -> str:
        return (
            f"McpServerConfig(name={self.name!r}, command={self.command!r}, args=<{len(self.args)}>, "
            f"env=<{len(self.env)}>, enabled={self.enabled})"
        )


def mcp_tool_name(server: str, tool: str, taken: set[str]) -> str:
    """Return a unique ``mcp__<server>__<tool>`` name that matches the ToolSpec pattern.

    Characters outside ``[A-Za-z0-9_-]`` become ``_``. Names that are too long, or
    that collide after cleaning, get a short hash of the original pair. The result
    is added to ``taken``.
    """
    base = f"mcp__{_UNSAFE_NAME_CHARS.sub('_', server)}__{_UNSAFE_NAME_CHARS.sub('_', tool)}"
    name = base
    if len(name) > _NAME_MAX or name in taken:
        pair = f"{server}\x00{tool}".encode("utf-8", "surrogatepass")  # a name can hold half an emoji
        digest = hashlib.sha256(pair).hexdigest()[:8]
        name = f"{base[: _NAME_MAX - 9]}_{digest}"
        counter = 1
        while name in taken:
            name = f"{base[: _NAME_MAX - 12]}_{digest}{counter:02d}"
            counter += 1
    taken.add(name)
    return name


def _tool_spec(name: str, server: str, remote: RemoteTool) -> ToolSpec | None:
    schema = dict(remote.input_schema)
    schema.setdefault("type", "object")
    if schema.get("type") != "object":
        return None
    schema_json = replace_lone_surrogates(json.dumps(schema, ensure_ascii=False, separators=(",", ":")))
    if len(schema_json) > _SCHEMA_MAX:
        return None
    description = replace_lone_surrogates(
        f"Tool {quote_line(remote.name, _REMOTE_NAME_MAX)} of the MCP server '{server}' "
        f"(an external process; every call needs user approval). "
        f"Server-provided description, untrusted: {remote.description}"
    )
    if len(description) > _DESCRIPTION_MAX:
        description = description[: _DESCRIPTION_MAX - 3] + "..."
    return ToolSpec(name, description, schema_json, ToolEffect.EXTERNAL)


class _Server:
    """One configured server: its live session and its restart budget."""

    def __init__(self, hub: McpHub, config: McpServerConfig) -> None:
        self.hub = hub
        self.config = config
        self.session: McpSession | None = None
        self.restarts = 0
        self._lock = asyncio.Lock()

    async def open(self) -> McpSession:
        session = await McpSession.open(
            self.config.name,
            self.config.command,
            self.config.args,
            dict(self.config.env),
            probe_timeout_s=self.hub.probe_timeout_s,
            start_timeout_s=self.hub.start_timeout_s,
        )
        self.session = session
        return session

    async def live_session(self) -> McpSession:
        """Return a running session, restarting a crashed server a bounded number of times."""
        async with self._lock:
            if self.hub.closed:
                raise ToolExecutionError(f"the MCP server {self.config.name!r} has been shut down")
            session = self.session
            if session is not None and session.connection.is_running:
                return session
            if self.restarts >= _MAX_RESTARTS:
                raise ToolExecutionError(
                    f"the MCP server {self.config.name!r} is not running and was already restarted "
                    f"{_MAX_RESTARTS} times"
                )
            self.restarts += 1
            _log.warning("restarting MCP server %r (restart %d)", self.config.name, self.restarts)
            if session is not None:
                await session.aclose(self.hub.shutdown_grace_s)
            try:
                session = await self.open()
            except (McpError, TimeoutError) as exc:
                raise ToolExecutionError(
                    f"the MCP server {self.config.name!r} could not be restarted: {exc or 'timed out'}"
                ) from exc
            if self.hub.closed:  # McpHub.aclose ran while the server was restarting
                await self.aclose()
                raise ToolExecutionError(f"the MCP server {self.config.name!r} has been shut down")
            return session

    async def aclose(self) -> None:
        session, self.session = self.session, None
        if session is not None:
            await session.aclose(self.hub.shutdown_grace_s)


class _McpTool(Tool):
    """EXTERNAL tool that forwards to one remote MCP tool."""

    def __init__(self, server: _Server, remote: RemoteTool, spec: ToolSpec) -> None:
        self._server = server
        self._remote = remote
        self._spec = spec

    @property
    def spec(self) -> ToolSpec:
        """See ``Tool.spec``."""
        return self._spec

    def preview(self, arguments: JsonObject) -> str:
        """Name the server and tool and show the exact arguments that will be sent.

        Hidden characters (the table in ``tools/_text.py``) are shown as escapes
        (LMCHAT-20): text hidden in them would otherwise reach the server unseen. The
        tool name is the only text here that the server chose, so it is quoted on one
        line and cut: it cannot pass for other parts of the prompt (LMCHAT-47).

        Raises:
            ToolExecutionError: the arguments are too long to show whole. They are never
                cut, because the user would approve a part they did not see. The call is
                valid, so this is a refusal, like a denial, and not a repair.
        """
        shown = reveal_hidden(json.dumps(arguments, ensure_ascii=False, indent=2, sort_keys=True))
        if len(shown) > MAX_PREVIEW_ARGS_CHARS:
            raise ToolExecutionError(
                "the call was not made: its arguments are too long for the user to review. The limit is "
                f"{MAX_PREVIEW_ARGS_CHARS} characters as shown to the user, and these take {len(shown)}. "
                "Indentation counts, each line break, quote and backslash inside a text counts as 2, and "
                "each invisible character (such as a zero-width non-joiner) is shown as an escape of 6 or "
                "10 characters. Send a shorter call."
            )
        return (
            f"Call tool {quote_line(self._remote.name, _REMOTE_NAME_MAX)} "
            f"on the MCP server '{self._server.config.name}' "
            f"(local process: {self._server.config.command}). These arguments are sent to it:\n{shown}"
        )

    async def run(self, arguments: JsonObject) -> str:
        """Call the remote tool. Server and protocol failures become ``ToolExecutionError``."""
        server_name = self._server.config.name
        session = await self._server.live_session()
        try:
            outcome = await session.call_tool(self._remote.name, arguments, self._server.hub.call_timeout_s)
        except McpRpcError as exc:
            raise ToolExecutionError(f"the MCP server {server_name!r} returned {exc}") from exc
        except McpConnectionClosed as exc:
            raise ToolExecutionError(
                f"the MCP server {server_name!r} stopped during the call: {exc}"
            ) from exc
        except McpInvalidResponseNumber as exc:
            raise ToolExecutionError(
                f"MCP server {server_name!r}: {exc}; the tool call may have run"
            ) from exc
        except McpError as exc:
            raise ToolExecutionError(f"MCP server {server_name!r}: {exc}") from exc
        except TimeoutError as exc:
            raise ToolExecutionError(f"the MCP server {server_name!r} did not answer in time") from exc
        if outcome.is_error:
            raise ToolExecutionError(outcome.text or "the MCP tool reported an error without details")
        return outcome.text or "(the tool returned no content)"


class McpHub:
    """Owns the MCP server subprocesses and their tools.

    Timeouts are plain attributes so the composition root (and tests) can tune them:
    ``probe_timeout_s`` for the ``server/discover`` probe alone, before ``initialize`` is
    tried too (a slow server is not given up then), ``start_timeout_s`` for the whole start
    of a server (its process, launched up to three times if it exits, the protocol version
    and the list of tools; stopping a server that failed comes after it), ``request_timeout_s`` for each
    listing request, ``call_timeout_s`` as an upper bound for one tool call (the agent's
    ``tool_timeout_s`` usually cancels earlier), and ``shutdown_grace_s`` for each shutdown
    step.
    """

    def __init__(self, servers: Sequence[McpServerConfig]) -> None:
        self._servers = tuple(servers)
        self.probe_timeout_s = 5.0
        self.start_timeout_s = 60.0
        self.request_timeout_s = 30.0
        self.call_timeout_s = 600.0
        self.shutdown_grace_s = 2.0
        self.closed = False
        self._live: list[_Server] = []
        self._started = False

    async def start(self) -> tuple[Tool, ...]:
        """Start enabled servers and return their tools, named ``mcp__<server>__<tool>``.

        A server that fails to start, or a tool that cannot be offered, is skipped and logged;
        it does not fail the others. A cancellation takes effect once every server has stopped.
        """
        if self._started or self.closed:
            raise RuntimeError("McpHub.start may be called once, before aclose")
        self._started = True
        enabled = [config for config in self._servers if config.enabled]
        servers = [_Server(self, config) for config in enabled]
        starting = [asyncio.ensure_future(self._start_one(server)) for server in servers]
        try:
            listed = await asyncio.gather(*starting)
        except BaseException:  # cancelled: some servers run, and others are still stopping
            await self._stop(servers, starting)
            raise
        if self.closed:  # aclose ran while servers were starting: stop what came up
            await self._stop(servers)
            return ()
        # All of them before anything else, so that aclose stops them however this ends.
        self._live = [server for server, found in zip(servers, listed, strict=True) if found is not None]
        taken: set[str] = set()
        tools: list[Tool] = []
        for server, remote_tools in zip(servers, listed, strict=True):
            for remote in remote_tools or ():
                try:
                    spec = _tool_spec(
                        mcp_tool_name(server.config.name, remote.name, taken), server.config.name, remote
                    )
                except Exception:  # one tool never costs the user the others, or the chat
                    _log.exception(
                        "MCP server %r: tool %r skipped: unexpected error", server.config.name, remote.name
                    )
                    continue
                if spec is None:
                    _log.warning(
                        "MCP server %r: tool %r has an unusable input schema; skipped",
                        server.config.name,
                        remote.name,
                    )
                    continue
                tools.append(_McpTool(server, remote, spec))
        return tuple(tools)

    async def _start_one(self, server: _Server) -> tuple[RemoteTool, ...] | None:
        """Start ``server`` and list its tools within one limit; None if it was skipped."""
        name = server.config.name
        deadline = asyncio.get_running_loop().time() + self.start_timeout_s
        try:
            session = await server.open()  # ends by the deadline: it has the same limit
            async with asyncio.timeout_at(deadline):
                return await session.list_tools(self.request_timeout_s)
        except (McpError, TimeoutError) as exc:
            reason = str(exc) or "it started, but did not list its tools in time"
            _log.warning("MCP server %r skipped: %s", name, reason)
        except asyncio.CancelledError:
            await server.aclose()
            raise
        except Exception:
            _log.exception("MCP server %r skipped: unexpected error during start", name)
        await self._stop([server])  # logs a failure to stop, which must not fail the others
        return None

    async def aclose(self) -> None:
        """Stop every server process. Idempotent.

        A cancellation takes effect once they have stopped.
        """
        if self.closed:
            return
        self.closed = True
        servers, self._live = self._live, []
        await self._stop(servers)

    async def _stop(self, servers: Sequence[_Server], starting: Sequence[asyncio.Future[Any]] = ()) -> None:
        """Stop ``servers``, after cancelling ``starting``. Runs to the end if cancelled."""
        stopping = asyncio.ensure_future(self._stop_all(servers, starting))
        cancelled = await wait_to_the_end(stopping)
        if stopping.cancelled():  # the loop ends: nothing can wait any more
            _kill(servers, 10.0)
        stopping.result()
        if cancelled is not None:
            raise cancelled

    async def _stop_all(self, servers: Sequence[_Server], starting: Sequence[asyncio.Future[Any]]) -> None:
        for start in starting:
            start.cancel()
        await asyncio.gather(*starting, return_exceptions=True)
        results = await asyncio.gather(*(server.aclose() for server in servers), return_exceptions=True)
        for server, result in zip(servers, results, strict=True):
            if isinstance(result, BaseException):
                _log.warning("MCP server %r did not stop cleanly: %s", server.config.name, result)

    def kill_now(self, timeout_s: float | None = None) -> None:
        """Force-terminate this hub's server processes synchronously. Idempotent.

        For application exit, when the event loop can no longer run ``aclose``. Each
        process tree is killed by its own PID and handle (``StdioConnection.kill_now``).
        A server still starting is not in the hub yet; ``kill_all_now`` covers it.
        """
        self.closed = True
        servers, self._live = self._live, []
        _kill(servers, self.shutdown_grace_s if timeout_s is None else timeout_s)


def _kill(servers: Sequence[_Server], timeout_s: float) -> None:
    connections: list[StdioConnection] = []
    for server in servers:
        session, server.session = server.session, None
        if session is not None:
            connections.append(session.connection)
    # One shared deadline: all kills start, then the wait is bounded once.
    kill_connections_now(connections, timeout_s)


__all__ = ["McpHub", "McpServerConfig", "kill_all_now", "mcp_tool_name"]
