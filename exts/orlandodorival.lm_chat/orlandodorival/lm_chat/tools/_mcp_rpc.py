# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""JSON-RPC 2.0 over the MCP stdio transport: one subprocess, one connection.

Framing (MCP stdio transport): one JSON-RPC message per line, UTF-8, no embedded
newlines; ``stderr`` is free-form logging. Shutdown follows the transport's order:
close the server's stdin, wait, then force-terminate the process. Forced termination
always goes through this connection's own process handle (its PID), never a process
name. On Windows it uses ``taskkill /PID <pid> /T /F`` so that a wrapper such as
``npx.cmd`` does not leave its child server running; on POSIX the server runs in its
own process group, which is signalled as a whole.

Spec: https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Mapping
from typing import Any, cast

from ..domain.errors import LMChatError
from ..domain.values import JsonObject, JsonValue
from ._text import replace_lone_surrogates

_log = logging.getLogger(__name__)

# Lines can carry large tool results; asyncio's default limit is 64 KiB.
_LINE_LIMIT = 16 * 1024 * 1024
_STDERR_LOG_CHARS = 500
_CANCELLED_START_GRACE_S = 0.5
_TASKKILL_TIMEOUT_S = 10.0  # it takes about 2 s on a busy PC
_NOT_FINITE = "invalid JSON (NaN, Infinity or a number out of range)"


class McpError(LMChatError):
    """An MCP server could not be started or reached, or broke the protocol."""


class McpConnectionClosed(McpError):
    """The server process exited or closed its stdout."""


class McpInvalidResponseNumber(McpError):
    """The response to an outstanding request contains a number that cannot be read."""


class McpRpcError(McpError):
    """The server answered a request with a JSON-RPC error object."""

    def __init__(self, code: int, message: str, data: JsonValue = None) -> None:
        super().__init__(f"JSON-RPC error {code}: {message}")
        self.code = code
        self.rpc_message = message
        self.data = data


_CREATE_NO_WINDOW = 0x08000000  # Windows: no console window flashes inside Kit

# Connections whose process may still run, for ``kill_all_now`` at app exit.
_OPEN: set[StdioConnection] = set()


# Variables a server inherits from this process. Everything else, provider API keys
# included, stays out of its environment; ``McpServerConfig.env`` adds the rest. The
# list is the official MCP Python SDK's ``DEFAULT_INHERITED_ENV_VARS`` plus ``TMP``
# (Windows) and ``LANG`` (POSIX):
# https://github.com/modelcontextprotocol/python-sdk/blob/main/src/mcp/client/stdio.py
INHERITED_ENV_VARS: tuple[str, ...] = (
    (
        "APPDATA",
        "COMSPEC",
        "HOMEDRIVE",
        "HOMEPATH",
        "LOCALAPPDATA",
        "PATH",
        "PATHEXT",
        "PROCESSOR_ARCHITECTURE",
        "PROGRAMDATA",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "PROGRAMW6432",
        "SYSTEMDRIVE",
        "SYSTEMROOT",
        "TEMP",
        "TMP",
        "USERNAME",
        "USERPROFILE",
        "WINDIR",
    )
    if sys.platform == "win32"
    else ("HOME", "LANG", "LOGNAME", "PATH", "SHELL", "TERM", "USER")
)


def server_environment(
    overrides: Mapping[str, str], environ: Mapping[str, str] | None = None
) -> dict[str, str]:
    """The environment of a server process: the allowlisted variables, then ``overrides``.

    Values that start with ``()`` (exported shell functions) are not inherited, as in
    the MCP SDK.
    """
    source = os.environ if environ is None else environ
    env = {
        key: value
        for key in INHERITED_ENV_VARS
        if (value := source.get(key)) is not None and not value.startswith("()")
    }
    env.update(overrides)
    return env


def kill_all_now(timeout_s: float = 2.0) -> int:
    """Force-terminate every open server process tree now, without the event loop.

    For application exit, when the loop can no longer run ``aclose``. Kills by each
    connection's own PID and process handle, all at once, within one ``timeout_s``.
    Returns how many connections were open.
    """
    connections = list(_OPEN)
    kill_connections_now(connections, timeout_s)
    return len(connections)


def kill_connections_now(connections: list[StdioConnection], timeout_s: float) -> None:
    """Kill ``connections`` with one shared deadline: start every kill, then wait.

    Exit time stays about ``timeout_s`` however many servers run.
    """
    deadline = time.monotonic() + timeout_s
    killers = [connection.start_kill() for connection in connections]
    for killer in killers:  # taskkill /T needs the server alive to find its tree
        _wait_process(killer, deadline)
    for connection in connections:
        connection.finish_kill(deadline)


def _remaining(deadline: float) -> float:
    return max(0.0, deadline - time.monotonic())


def _wait_process(process: subprocess.Popen[bytes] | None, deadline: float) -> None:
    if process is not None:
        with contextlib.suppress(OSError, ChildProcessError, subprocess.TimeoutExpired):
            process.wait(_remaining(deadline))


def _start_taskkill(pid: int) -> subprocess.Popen[bytes] | None:
    """Windows: start ``taskkill /PID <pid> /T /F`` (by PID, never by image name)."""
    taskkill = os.path.join(os.environ.get("SYSTEMROOT", r"C:\Windows"), "System32", "taskkill.exe")
    try:
        return subprocess.Popen(  # noqa: S603 - fixed system executable and a numeric PID argument
            [taskkill, "/PID", str(pid), "/T", "/F"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=_CREATE_NO_WINDOW,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _encode(message: JsonObject) -> bytes:
    """Serialize one message as one line.

    ``json.dumps`` escapes newlines inside strings, so the message has no embedded
    newline. ``ensure_ascii`` also escapes lone surrogates, which a model can send as
    JSON escapes and which UTF-8 cannot encode.
    """
    return (json.dumps(message, ensure_ascii=True, separators=(",", ":")) + "\n").encode("ascii")


async def wait_to_the_end(work: asyncio.Future[Any]) -> asyncio.CancelledError | None:
    """Wait until ``work`` is done, however often the caller is cancelled meanwhile.

    For work that must not be left half done. Returns the last cancellation, which the
    caller must raise when it has finished. ``work`` itself is cancelled only by the end of
    the event loop (``asyncio.run`` cancels every task once). Then it gets a second cancel
    from here: after the first one, asyncio can wait forever for a process being created.
    """
    cancelled: asyncio.CancelledError | None = None
    while not work.done():
        try:
            await asyncio.wait({work})
        except asyncio.CancelledError as exc:
            cancelled = exc
            if isinstance(work, asyncio.Task) and work.cancelling():
                # On the next pass: until ``work`` has run, two cancels count as one.
                asyncio.get_running_loop().call_soon(work.cancel)
    return cancelled


async def _spawn(executable: str, args: tuple[str, ...], env: dict[str, str]) -> asyncio.subprocess.Process:
    pipe = asyncio.subprocess.PIPE
    if sys.platform == "win32":
        return await asyncio.create_subprocess_exec(
            executable,
            *args,
            stdin=pipe,
            stdout=pipe,
            stderr=pipe,
            env=env,
            limit=_LINE_LIMIT,
            creationflags=_CREATE_NO_WINDOW,
        )
    # Own process group (session), so shutdown can signal the server's whole tree.
    return await asyncio.create_subprocess_exec(
        executable,
        *args,
        stdin=pipe,
        stdout=pipe,
        stderr=pipe,
        env=env,
        limit=_LINE_LIMIT,
        start_new_session=True,
    )


class StdioConnection:
    """A started MCP server subprocess with request/response correlation.

    Responses are matched by ``id``. Server-to-client requests, which only legacy
    servers send, get ``{}`` for ``ping`` and ``-32601`` for anything else.
    Notifications from the server are ignored.
    """

    def __init__(self, name: str, process: asyncio.subprocess.Process) -> None:
        self.answered = False  # whether the server has answered any request
        self._name = name
        self._process = process
        self._next_id = 0
        self._pending: dict[int, asyncio.Future[JsonObject]] = {}
        self._closed_reason: str | None = None
        self._reader = asyncio.ensure_future(self._read_stdout())
        self._stderr_reader = asyncio.ensure_future(self._drain_stderr())
        _OPEN.add(self)

    @classmethod
    async def start(
        cls, name: str, command: str, args: tuple[str, ...], env: Mapping[str, str]
    ) -> StdioConnection:
        """Launch ``command`` with ``args``.

        The server gets only ``INHERITED_ENV_VARS`` from this process, plus ``env``: API
        keys and other secrets in this process's environment never reach it.

        A cancellation takes effect once the server was launched and stopped again: asyncio
        alone would kill only the process itself, not the children of a wrapper.

        Raises:
            McpError: the command was not found, or this event loop cannot run
                subprocesses (``SelectorEventLoop`` on Windows).
        """
        executable = shutil.which(command) or command
        spawning = asyncio.ensure_future(_spawn(executable, args, server_environment(env)))
        cancelled = await wait_to_the_end(spawning)
        if cancelled is not None:
            if not spawning.cancelled() and spawning.exception() is None:
                await cls(name, spawning.result()).aclose(_CANCELLED_START_GRACE_S)
            raise cancelled
        try:
            process = spawning.result()
        except NotImplementedError as exc:
            raise McpError(
                "this asyncio event loop cannot start subprocesses (on Windows, Kit must use "
                "the default Proactor loop, not SelectorEventLoop)"
            ) from exc
        except OSError as exc:
            raise McpError(f"cannot start {command!r}: {exc.strerror or exc}") from exc
        return cls(name, process)

    @property
    def pid(self) -> int:
        """PID of the server process."""
        return self._process.pid

    @property
    def is_running(self) -> bool:
        """True until the server exits or the connection is closed."""
        return self._closed_reason is None and self._process.returncode is None

    async def request(
        self, method: str, params: JsonObject, timeout_s: float | None, *, tell_server: bool = True
    ) -> JsonObject:
        """Send a request and return its ``result`` object.

        On timeout or cancellation, a ``notifications/cancelled`` is sent for it, unless
        ``tell_server`` is false. ``timeout_s`` None: the caller sets the limit.

        Raises:
            McpRpcError: the server answered with an error object.
            McpConnectionClosed: the server exited before answering.
            TimeoutError: no answer within ``timeout_s``.
        """
        if not self.is_running:
            raise McpConnectionClosed(self._closed_reason or "the server is not running")
        self._next_id += 1
        request_id = self._next_id
        future: asyncio.Future[JsonObject] = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        try:
            async with asyncio.timeout(timeout_s):  # also bounds a write to a server that stopped reading
                await self._write({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
                return await future
        except (TimeoutError, asyncio.CancelledError):
            # Best effort and without awaiting the pipe: a server that does not read its
            # stdin must not hold up the timeout or the cancellation.
            if tell_server and self.is_running:
                self._write_nowait(
                    {
                        "jsonrpc": "2.0",
                        "method": "notifications/cancelled",
                        "params": {"requestId": request_id, "reason": "cancelled by the client"},
                    }
                )
            raise
        finally:
            self._pending.pop(request_id, None)

    async def notify(self, method: str, params: JsonObject) -> None:
        """Send a notification (no answer expected)."""
        await self._write({"jsonrpc": "2.0", "method": method, "params": params})

    async def _write(self, message: JsonObject) -> None:
        stdin = self._process.stdin
        if stdin is None or stdin.is_closing():
            raise McpConnectionClosed(self._closed_reason or "the server stdin is closed")
        try:
            stdin.write(_encode(message))
            await stdin.drain()
        except (ConnectionError, OSError) as exc:
            raise McpConnectionClosed(f"cannot write to the server: {exc}") from exc

    def _write_nowait(self, message: JsonObject) -> None:
        """Queue ``message`` without waiting for the pipe; errors are ignored."""
        stdin = self._process.stdin
        if stdin is None or stdin.is_closing():
            return
        with contextlib.suppress(ConnectionError, OSError):
            stdin.write(_encode(message))

    async def _read_stdout(self) -> None:
        stdout = self._process.stdout
        if stdout is None:
            return
        try:
            while True:
                try:
                    line = await stdout.readline()
                except ValueError:  # one line over _LINE_LIMIT; the stream position is lost
                    _log.warning("MCP server %r sent a message over the size limit", self._name)
                    break
                if not line:
                    break
                await self._dispatch_line(line)
        except (ConnectionError, OSError) as exc:
            _log.debug("MCP server %r stdout closed: %s", self._name, exc)
        finally:
            returncode = self._process.returncode
            if returncode is None:
                with contextlib.suppress(TimeoutError):
                    async with asyncio.timeout(1.0):
                        returncode = await self._process.wait()
            reason = f"the MCP server {self._name!r} exited" + (
                f" with code {returncode}" if returncode is not None else ""
            )
            self._mark_closed(reason)

    async def _dispatch_line(self, line: bytes) -> None:
        text = line.decode("utf-8", errors="replace").strip()
        if not text:
            return
        valid = True

        def finite(literal: str) -> float:
            nonlocal valid
            number = float(literal)
            valid = valid and math.isfinite(number)
            return number

        try:
            # Python reads NaN and Infinity, which JSON does not have, and 1e999 as infinity.
            # It would write them the same way into every later request to the provider.
            decoded: object = json.loads(text, parse_constant=finite, parse_float=finite)
        except (ValueError, RecursionError):  # also an integer over the digit limit, deep nesting
            _log.warning("MCP server %r wrote a line that cannot be read as JSON; ignored", self._name)
            return
        if not valid:
            _log.warning("MCP server %r wrote %s; refused", self._name, _NOT_FINITE)
        messages = cast("list[object]", decoded) if isinstance(decoded, list) else [decoded]
        for message in messages:
            if isinstance(message, dict):
                await self._dispatch(cast("JsonObject", message), valid=valid)

    async def _dispatch(self, message: JsonObject, *, valid: bool) -> None:
        """Handle one message. One that is not ``valid`` JSON only fails the request it answers."""
        message_id = message.get("id")
        method = message.get("method")
        if isinstance(method, str):
            if message_id is not None and valid:  # a server-to-client request (legacy servers only)
                await self._answer_server_request(message_id, method)
            return
        if not isinstance(message_id, int) or isinstance(message_id, bool):
            return
        future = self._pending.get(message_id)
        if future is None or future.done():
            return  # late answer to a cancelled or timed-out request
        self.answered = True
        if not valid:  # said at once: ignoring it would let the request wait for its whole limit
            future.set_exception(McpInvalidResponseNumber(f"the server answered with {_NOT_FINITE}"))
            return
        error = message.get("error")
        if isinstance(error, dict):
            code = error.get("code")
            text = error.get("message")
            future.set_exception(
                McpRpcError(
                    code if isinstance(code, int) else 0,
                    replace_lone_surrogates(text) if isinstance(text, str) else "",
                    error.get("data"),
                )
            )
            return
        result = message.get("result")
        if isinstance(result, dict):
            future.set_result(result)
        else:
            future.set_exception(McpError("the server sent a response without a result object"))

    async def _answer_server_request(self, message_id: JsonValue, method: str) -> None:
        reply: JsonObject = {"jsonrpc": "2.0", "id": message_id}
        if method == "ping":
            reply["result"] = {}
        else:
            reply["error"] = {"code": -32601, "message": f"method not supported by this client: {method}"}
        with contextlib.suppress(McpError):
            await self._write(reply)

    async def _drain_stderr(self) -> None:
        stderr = self._process.stderr
        if stderr is None:
            return
        with contextlib.suppress(ConnectionError, OSError, ValueError):
            while line := await stderr.readline():
                text = line.decode("utf-8", errors="replace").rstrip()
                _log.debug("MCP server %r stderr: %s", self._name, text[:_STDERR_LOG_CHARS])

    def _mark_closed(self, reason: str) -> None:
        if self._closed_reason is None:
            self._closed_reason = reason
        for future in self._pending.values():
            if not future.done():
                future.set_exception(McpConnectionClosed(self._closed_reason))

    async def aclose(self, grace_s: float = 2.0) -> None:
        """Stop the server: close stdin, wait ``grace_s``, then terminate the process tree.

        Idempotent. Never raises for an already-exited process. A cancellation takes effect
        once the server has stopped, so a cancelled close leaves no process either.
        """
        stopping = asyncio.ensure_future(self._stop(grace_s))
        cancelled = await wait_to_the_end(stopping)
        if stopping.cancelled():  # the loop ends: nothing can wait any more
            self.kill_now(timeout_s=10.0)
        stopping.result()
        if cancelled is not None:
            raise cancelled

    async def _stop(self, grace_s: float) -> None:
        self._mark_closed(f"the connection to {self._name!r} was closed")
        stdin = self._process.stdin
        if stdin is not None and not stdin.is_closing():
            with contextlib.suppress(ConnectionError, OSError):
                stdin.close()
        if not await self._wait_exit(grace_s):
            await self._terminate_tree(force=False)
            if not await self._wait_exit(grace_s):
                await self._terminate_tree(force=True)
                await self._wait_exit(grace_s)
        for task in (self._reader, self._stderr_reader):
            task.cancel()
        await asyncio.gather(self._reader, self._stderr_reader, return_exceptions=True)
        if self._process.returncode is not None:
            _OPEN.discard(self)

    def kill_now(self, timeout_s: float = 2.0) -> None:
        """Force-terminate the server's process tree synchronously. Idempotent.

        For application exit, when the event loop can no longer run ``aclose``. It
        works through the process handle that asyncio's transport keeps open (so the
        PID cannot have been reused) and never by process name: ``taskkill /PID /T /F``
        then ``TerminateProcess`` on Windows, ``SIGKILL`` to the server's own process
        group on POSIX. Waits at most ``timeout_s`` in all.
        """
        kill_connections_now([self], timeout_s)

    def start_kill(self) -> subprocess.Popen[bytes] | None:
        """First half of ``kill_now``: mark closed and send the kill without waiting.

        Returns the running ``taskkill`` process on Windows, else None.
        """
        _OPEN.discard(self)
        self._mark_closed(f"the connection to {self._name!r} was killed")
        if not self._running_now():
            return None
        pid = self._process.pid
        if sys.platform == "win32":
            return _start_taskkill(pid)
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pid, signal.SIGKILL)  # our own child leads this group
        return None

    def finish_kill(self, deadline: float) -> None:
        """Second half of ``kill_now``: kill the handle and wait until ``deadline``."""
        popen = self._popen()
        if popen is not None and self._running_now():
            with contextlib.suppress(OSError):
                popen.kill()
            _wait_process(popen, deadline)
        for task in (self._reader, self._stderr_reader):
            task.cancel()

    def _running_now(self) -> bool:
        popen = self._popen()
        if popen is None:
            return self._process.returncode is None
        with contextlib.suppress(OSError, ChildProcessError):
            popen.poll()
        return popen.returncode is None

    def _popen(self) -> subprocess.Popen[bytes] | None:
        """The ``Popen`` behind the asyncio process, from its transport's documented extra info."""
        transport = getattr(self._process, "_transport", None)
        get_extra_info = getattr(transport, "get_extra_info", None)
        if get_extra_info is None:
            return None
        popen: object = get_extra_info("subprocess")
        return cast("subprocess.Popen[bytes]", popen) if isinstance(popen, subprocess.Popen) else None

    async def _wait_exit(self, timeout_s: float) -> bool:
        if self._process.returncode is not None:
            return True
        try:
            async with asyncio.timeout(timeout_s):
                await self._process.wait()
        except TimeoutError:
            return False
        return True

    async def _terminate_tree(self, *, force: bool) -> None:
        pid = self._process.pid
        if self._process.returncode is not None:
            return
        if sys.platform == "win32":
            # Windows has no graceful signal for a windowless child, so both steps force.
            # By PID, with /T for the server's own children. Never by image name.
            taskkill = os.path.join(os.environ.get("SYSTEMROOT", r"C:\Windows"), "System32", "taskkill.exe")
            with contextlib.suppress(OSError, NotImplementedError):
                killer = await asyncio.create_subprocess_exec(
                    taskkill,
                    "/PID",
                    str(pid),
                    "/T",
                    "/F",
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                try:
                    async with asyncio.timeout(_TASKKILL_TIMEOUT_S):
                        await killer.wait()
                except TimeoutError:
                    _log.warning("taskkill did not end for MCP server %r; killing it alone", self._name)
                    with contextlib.suppress(ProcessLookupError):
                        killer.kill()
            if self._process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    self._process.kill()
            return
        sig = signal.SIGKILL if force else signal.SIGTERM
        try:
            os.killpg(pid, sig)  # the group led by our own child (start_new_session=True)
        except (ProcessLookupError, PermissionError):
            with contextlib.suppress(ProcessLookupError):
                self._process.send_signal(sig)
