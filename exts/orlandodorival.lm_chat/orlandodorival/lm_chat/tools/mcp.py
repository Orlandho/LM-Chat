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

A server that takes long to start (LMCHAT-65)
    It does not hold back the others. ``McpHub.start`` can wait for a while only, and then has the tools of
    the servers that are ready. The others go on starting, up to the same limit as always, and when one of
    them is ready ``McpHub.tools`` has its tools too. Until then it is ``starting``, which is no failure.

Servers that are not there (LMCHAT-105)
    A server that fails at start is tried again in the background, after waits that grow
    up to a limit. When it runs, ``McpHub.tools`` has its tools too.
    One that runs and never answers is started only a few times: each start may do something that the
    user sees, such as ``npx mcp-remote``, which opens a page to sign in. A server that ran and
    went down is started again by the next call of one of its tools, a few times in ten
    minutes at most: one that always dies stops being restarted, but not for ever. Only
    the server is started again, never a call: the call that was running fails, and the
    model is told. What is wrong with a server is a warning once, not at every try.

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
import contextlib
import hashlib
import json
import logging
import math
import re
import time
import weakref
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

from ..domain.errors import ToolExecutionError
from ..domain.redaction import argument_secrets, named_secrets, redact
from ..domain.tools import ToolEffect, ToolSpec
from ..domain.values import JsonObject
from ._mcp_rpc import (
    McpConnectionClosed,
    McpError,
    McpInvalidResponseNumber,
    McpRpcError,
    StdioConnection,
    kill_connections_now,
    wait_to_the_end,
)
from ._mcp_rpc import kill_all_now as kill_all_connections_now
from ._mcp_session import MORE_TIME, McpSession, McpStartTimeout, RemoteTool
from ._text import one_line, quote_line, replace_lone_surrogates, reveal_hidden
from .base import Tool

_log = logging.getLogger(__name__)

_NAME_MAX = 64  # ToolSpec name pattern: ^[A-Za-z0-9_-]{1,64}$
_UNSAFE_NAME_CHARS = re.compile(r"[^A-Za-z0-9_-]")
_DESCRIPTION_MAX = 1024
_SCHEMA_MAX = 32 * 1024
_REMOTE_NAME_MAX = 120
MAX_PREVIEW_ARGS_CHARS = 20_000
"""Longest arguments, as shown in the approval prompt; a longer call is refused."""
_TRIES_AGAIN = "LM Chat goes on trying to start it"
_MAX_REASONS = 5  # an error text can hold a time or a process number: each one would be new

# Hubs that can start a server, for ``kill_all_now``.
_OPEN_HUBS: weakref.WeakSet[McpHub] = weakref.WeakSet()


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

    @property
    def secrets(self) -> tuple[str, ...]:
        """What can be a key in ``args`` and ``env``, for ``domain.redaction.redact``.

        And after the first word of ``command``: a whole command line there is an easy mistake, and the
        error that the server cannot be started quotes it.
        """
        return (*argument_secrets((*self.command.split()[1:], *self.args)), *named_secrets(self.env))

    def __repr__(self) -> str:
        return (
            f"McpServerConfig(name={self.name!r}, command={self.command!r}, args=<{len(self.args)}>, "
            f"env=<{len(self.env)}>, enabled={self.enabled})"
        )


@dataclass(frozen=True, slots=True)
class McpServerState:
    """Whether a server runs now, and how many of its tools are offered, also while it is down.

    ``problem`` is why it does not run, on one line and without the keys that it was given, if it failed.
    ``starting``: its first start goes on, so it does not run yet and has not failed.
    """

    name: str
    runs: bool
    tools: int
    problem: str = ""
    starting: bool = False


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
    """One configured server: its live session, its tools and its latest restarts."""

    def __init__(self, hub: McpHub, config: McpServerConfig) -> None:
        self.hub = hub
        self.config = config
        self.session: McpSession | None = None
        self.starting: StdioConnection | None = None  # before there is a session, for ``kill_now``
        self.tools: tuple[Tool, ...] = ()
        self.is_new = True  # its first start has not ended
        self.silent_starts = 0  # the latest starts, in a row, that ended because the time ran out
        self.problem = ""  # why it does not run, as far as is known
        self._restarted_at: list[float] = []
        self._reasons: set[str] = set()  # the same, as logged since it last ran
        self._lock = asyncio.Lock()

    async def open(self) -> McpSession:
        try:
            session = await McpSession.open(
                self.config.name,
                self.config.command,
                self.config.args,
                dict(self.config.env),
                probe_timeout_s=self.hub.probe_timeout_s,
                start_timeout_s=self.hub.start_timeout_s,
                on_launch=self._launched,
            )
        finally:
            self.starting = None
        self.session = session
        return session

    def _launched(self, connection: StdioConnection) -> None:
        self.starting = connection
        connection.quiet = bool(self._reasons)
        if self.hub.closed:  # closed while the process was created, or killed and started again
            raise McpError("the server has been shut down")

    def note_up(self, session: McpSession) -> None:
        """Log that the server works, if it was logged that it did not."""
        session.connection.quiet = False
        self.problem = ""
        if self._reasons:
            self._reasons.clear()
            _log.info("MCP server %r is available now", self.config.name)

    @property
    def is_up(self) -> bool:
        """Whether it runs, and has listed its tools: until then its start goes on, and can still fail."""
        if self.is_new or self.problem or self.session is None:
            return False
        return self.session.connection.is_running

    @property
    def given_up(self) -> bool:
        """Whether it never answered in so many starts that the hub does not start it again."""
        return self.silent_starts >= self.hub.max_silent_starts

    def note_down(self, reason: str, unexpected: Exception | None = None, *, last: bool = False) -> None:
        """Log why the server does not run: each reason once, until it runs again.

        A server can be down for days, and is tried again all that time. The ``last`` reason is
        always logged: nothing comes after it. The server's own words can be in ``reason``: they can
        quote the key that it was given, or hold what passes for another line.
        """
        if self.hub.closed:
            return
        self.problem = reason = one_line(redact(reason, self.config.secrets))
        if not last and (reason in self._reasons or len(self._reasons) >= _MAX_REASONS):
            _log.debug("MCP server %r %s", self.config.name, reason)
            return
        self._reasons.add(reason)
        level = logging.WARNING if unexpected is None else logging.ERROR
        _log.log(level, "MCP server %r %s", self.config.name, reason, exc_info=unexpected)

    async def live_session(self) -> McpSession:
        """Return a running session. A server that went down is started again, if it may be.

        It may be restarted ``max_restarts`` times in any ``restart_window_s``. So the count is
        zero again once it has worked for that long, and one that always dies is left alone, but
        only for that long.
        """
        async with self._lock:
            if self.hub.closed:
                raise ToolExecutionError(f"the MCP server {self.config.name!r} has been shut down")
            session = self.session
            if session is not None and session.connection.is_running:
                return session
            self._count_restart()
            if session is not None:
                await session.aclose(self.hub.shutdown_grace_s)
            try:
                session = await self.open()
            except (McpError, TimeoutError) as exc:
                reason = f"could not be restarted: {exc or 'timed out'}"
                self.note_down(reason)
                raise ToolExecutionError(f"the MCP server {self.config.name!r} {reason}") from exc
            if self.hub.closed:  # McpHub.aclose ran while the server was restarting
                await self.aclose()
                raise ToolExecutionError(f"the MCP server {self.config.name!r} has been shut down")
            self.note_up(session)
            return session

    def _count_restart(self) -> None:
        """Count one more restart.

        Raises:
            ToolExecutionError: there were too many lately.
        """
        now, window_s, limit = self.hub.clock(), self.hub.restart_window_s, self.hub.max_restarts
        self._restarted_at = [at for at in self._restarted_at if now - at < window_s]
        if len(self._restarted_at) >= limit:
            wait_s = min(self._restarted_at, default=now) + window_s - now
            if not self.problem:
                self.note_down(f"keeps stopping: it was restarted {limit} times in {window_s:g} s")
            raise ToolExecutionError(
                f"the MCP server {self.config.name!r} is not running and was already restarted "
                f"{limit} times in the last {window_s:g} s. It can be tried again in {math.ceil(wait_s)} s"
            )
        self._restarted_at.append(now)
        level = logging.DEBUG if self._reasons else logging.WARNING  # it is known to be down
        _log.log(level, "restarting MCP server %r (restart %d)", self.config.name, len(self._restarted_at))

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
        """Call the remote tool. Server and protocol failures become ``ToolExecutionError``.

        The call is sent once. If the server stops or does not answer, nothing tells whether it
        did the work, which may have changed something. So the call fails, and is never sent again
        here, not even to the server that takes its place. The model may make a new call, which
        needs approval again. (``McpSession`` repeats a request only when the server refused it for
        its protocol version, before running it.)
        """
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

    Limits are plain attributes so the composition root (and tests) can tune them:
    ``probe_timeout_s`` for the ``server/discover`` probe alone, before ``initialize`` is
    tried too (a slow server is not given up then), ``start_timeout_s`` for the whole start
    of a server (its process, launched up to three times if it exits, the protocol version
    and the list of tools; stopping a server that failed comes after it), ``request_timeout_s`` for each
    listing request, ``call_timeout_s`` as an upper bound for one tool call (the agent's
    ``tool_timeout_s`` usually cancels earlier), and ``shutdown_grace_s`` for each shutdown
    step.

    A server that ran and went down is restarted by the next call, at most ``max_restarts``
    times in ``restart_window_s``. Ten minutes: a server that cannot work dies within seconds
    of each restart, so three in that time say that one more will not help, and it is short
    enough to find the server back in the same sitting.

    A server that failed at start is tried again in the background after ``retry_wait_s``, then
    after twice as long each time, up to ``retry_wait_max_s``. That is about 16 tries in the first
    hour and 12 in each later one, and a server that is back is found within five minutes.
    ``tools`` then has its tools too, maybe in the middle of a turn. After ``max_silent_starts``
    starts in a row that ended because the time ran out, a server is not started again: that leaves
    two more tries to one that is slow only the first time, because it downloads something. A start
    that ends in another way is not one of those.

    ``sleep`` waits between the tries, and in ``start``. ``clock`` gives the time in seconds for the restarts.
    ``on_late_start`` is called, until the hub is closed, when a server runs that did not when ``start``
    returned (True), and when a first start fails that ``start`` did not wait for (False). It is not called
    for the next tries that fail.
    """

    def __init__(
        self,
        servers: Sequence[McpServerConfig],
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.probe_timeout_s = 5.0
        self.start_timeout_s = 60.0
        self.request_timeout_s = 30.0
        self.call_timeout_s = 600.0
        self.shutdown_grace_s = 2.0
        self.max_restarts = 3
        self.restart_window_s = 600.0
        self.retry_wait_s = 5.0
        self.retry_wait_max_s = 300.0
        self.max_silent_starts = 3
        self.clock = clock
        self.closed = False
        self.on_late_start: Callable[[bool], None] | None = None
        self._sleep = sleep
        self._servers = tuple(_Server(self, config) for config in servers if config.enabled)
        self._names: set[str] = set()
        self._background: set[asyncio.Task[Any]] = set()  # the starts and the tries after ``start``
        self._started = False

    @property
    def tools(self) -> tuple[Tool, ...]:
        """Every tool offered now, in the order of the configuration.

        It grows when a server that was not ready at start, or failed, runs at last. A tool that was
        offered stays, with its name, also while its server is down.
        """
        return tuple(tool for server in self._servers for tool in server.tools)

    @property
    def servers(self) -> tuple[tuple[str, bool], ...]:
        """The name of each server, in the order of the configuration, and whether it runs now."""
        return tuple((state.name, state.runs) for state in self.states)

    @property
    def states(self) -> tuple[McpServerState, ...]:
        """How each server is doing, in the order of the configuration."""
        return tuple(
            McpServerState(server.config.name, server.is_up, len(server.tools), server.problem, server.is_new)
            for server in self._servers
        )

    async def start(self, grace_s: float | None = None) -> tuple[Tool, ...]:
        """Start enabled servers and return their tools, named ``mcp__<server>__<tool>``.

        ``grace_s`` is how long to wait for a server that is not ready. None: as long as it may take. One
        that needs longer goes on starting in the background, with the time that it has left: ``tools`` has
        its tools when it is ready. If all of them are ready before, or have failed, nothing waits.

        A server that fails to start, or a tool that cannot be offered, is skipped and logged;
        it does not fail the others. Such a server is tried again in the background, until
        ``aclose``, or until it was silent too often. A cancellation takes effect once every server
        has stopped.
        """
        if self._started or self.closed:
            raise RuntimeError("McpHub.start may be called once, before aclose")
        self._started = True
        _OPEN_HUBS.add(self)
        starting = [asyncio.ensure_future(self._start_one(server)) for server in self._servers]
        try:
            await self._wait_for(starting, grace_s)
            listed = [start.result() if start.done() else None for start in starting]
        except BaseException:  # cancelled: some servers run, and others are still stopping
            await self._stop(self._servers, starting)
            raise
        if self.closed:  # aclose ran while servers were starting: stop what came up
            await self._stop(self._servers, starting)
            return ()
        for server, start in zip(self._servers, starting, strict=True):
            server.is_new = not start.done()
            if server.is_new:
                self._go_on(start)
                start.add_done_callback(partial(self._started_late, server))
        for server, remote_tools in zip(self._servers, listed, strict=True):
            server.tools = self._tools_of(server, remote_tools or ())
        for server, remote_tools in zip(self._servers, listed, strict=True):
            if remote_tools is None and not server.is_new:
                self._try_later(server)
        return self.tools

    async def _wait_for(self, starting: Sequence[asyncio.Future[Any]], grace_s: float | None) -> None:
        """Wait until all of ``starting`` have ended, or until ``grace_s`` is over."""
        if grace_s is None:
            await asyncio.gather(*starting)
            return
        over = asyncio.ensure_future(self._sleep(grace_s))
        try:
            while not over.done() and (waiting := [start for start in starting if not start.done()]):
                await asyncio.wait((over, *waiting), return_when=asyncio.FIRST_COMPLETED)
        finally:
            over.cancel()

    def _go_on(self, work: asyncio.Task[Any]) -> None:
        """Have ``aclose`` and ``close_now`` end ``work``, which nobody waits for."""
        self._background.add(work)
        work.add_done_callback(self._background.discard)

    def _started_late(self, server: _Server, start: asyncio.Task[tuple[RemoteTool, ...] | None]) -> None:
        """The first start of ``server`` has ended, after ``start`` returned."""
        if self.closed or start.cancelled():
            return
        server.is_new = False
        remote_tools = start.result()
        if remote_tools is None:
            self._try_later(server)
        else:
            server.tools = self._tools_of(server, remote_tools)
        if self.on_late_start is not None:
            self.on_late_start(remote_tools is not None)

    def _try_later(self, server: _Server) -> None:
        """``server`` did not start: try again in the background, unless it was silent too often."""
        if not server.given_up:
            self._go_on(asyncio.ensure_future(self._start_later(server)))

    def _tools_of(self, server: _Server, remote_tools: Sequence[RemoteTool]) -> tuple[Tool, ...]:
        """The tools to offer, with names that no other tool of this hub has or had."""
        name = server.config.name
        tools: list[Tool] = []
        for remote in remote_tools:
            try:
                spec = _tool_spec(mcp_tool_name(name, remote.name, self._names), name, remote)
            except Exception:  # one tool never costs the user the others, or the chat
                _log.exception("MCP server %r: tool %r skipped: unexpected error", name, remote.name)
                continue
            if spec is None:
                _log.warning(
                    "MCP server %r: tool %r has an unusable input schema; skipped", name, remote.name
                )
                continue
            tools.append(_McpTool(server, remote, spec))
        return tuple(tools)

    async def _start_one(self, server: _Server) -> tuple[RemoteTool, ...] | None:
        """Start ``server`` and list its tools within one limit; None if it was skipped."""
        deadline = asyncio.get_running_loop().time() + self.start_timeout_s
        silent_before, server.silent_starts = server.silent_starts, 0
        try:
            session = await server.open()  # ends by the deadline: it has the same limit
            async with asyncio.timeout_at(deadline):
                remote_tools = await session.list_tools(self.request_timeout_s)
            server.note_up(session)
            return remote_tools
        except (McpStartTimeout, TimeoutError) as exc:
            server.silent_starts = silent_before + 1
            reason = str(exc) or f"it started, but did not list its tools in time. {MORE_TIME}"
            if server.given_up:
                server.note_down(
                    f"skipped: {reason}. It was started {server.silent_starts} times and never answered in "
                    "time, so LM Chat does not start it again. To try again, turn the LM Chat extension off "
                    "and on, or restart the command line",
                    last=True,
                )
            else:
                server.note_down(f"skipped: {reason}; {_TRIES_AGAIN}")
        except McpError as exc:
            server.note_down(f"skipped: {exc}; {_TRIES_AGAIN}")
        except asyncio.CancelledError:
            await server.aclose()
            raise
        except Exception as exc:
            # Not its ``repr``: that of a UnicodeEncodeError holds the whole text, a key from ``env`` too.
            server.note_down(f"skipped: unexpected error during start: {type(exc).__name__}: {exc}", exc)
        await self._stop([server])  # logs a failure to stop, which must not fail the others
        return None

    async def _start_later(self, server: _Server) -> None:
        """Try to start a server until it runs, and then offer its tools, or until it is given up."""
        wait_s = self.retry_wait_s
        await self._sleep(wait_s)
        while (remote_tools := await self._start_one(server)) is None:
            if server.given_up:
                return
            wait_s = min(wait_s * 2, self.retry_wait_max_s)
            await self._sleep(wait_s)
        server.tools = self._tools_of(server, remote_tools)
        if self.on_late_start is not None:
            self.on_late_start(True)

    async def aclose(self) -> None:
        """Stop every server process, and what starts one in the background. Idempotent.

        A cancellation takes effect once they have stopped. A server that a running ``start`` or call is
        starting at that moment is stopped when it has started or failed, up to ``start_timeout_s``
        later: cancel those first, as the window does, and nothing is left when this returns.
        """
        self.close_now()
        await self._stop(self._servers, tuple(self._background))

    def close_now(self) -> None:
        """Start no server from now on. What runs is left to ``aclose`` or ``kill_now``."""
        self.closed = True
        self.on_late_start = None  # who set it may hold this hub
        for work in self._background:
            with contextlib.suppress(RuntimeError):  # the event loop is closed: it runs no more
                work.cancel()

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
        process tree is killed by its own PID and handle (``StdioConnection.kill_now``),
        also of a server that is still starting. No server is started again. A process that
        asyncio is creating at that moment cannot be killed yet: it is stopped if the event loop
        goes on, and else it loses its stdin when this process ends.
        """
        self.close_now()
        _kill(self._servers, self.shutdown_grace_s if timeout_s is None else timeout_s)


def kill_all_now(timeout_s: float = 2.0) -> int:
    """Force-terminate every open server process tree now, without the event loop.

    For application exit. Closes every hub too, so that none starts a server again. Returns
    how many connections were open. See ``_mcp_rpc.kill_all_now``.
    """
    for hub in tuple(_OPEN_HUBS):
        hub.close_now()
    return kill_all_connections_now(timeout_s)


def _kill(servers: Sequence[_Server], timeout_s: float) -> None:
    connections: list[StdioConnection] = []
    for server in servers:
        session, server.session = server.session, None
        if session is not None:
            connections.append(session.connection)
        if server.starting is not None:
            connections.append(server.starting)
    # One shared deadline: all kills start, then the wait is bounded once.
    kill_connections_now(connections, timeout_s)


__all__ = ["McpHub", "McpServerConfig", "kill_all_now", "mcp_tool_name"]
