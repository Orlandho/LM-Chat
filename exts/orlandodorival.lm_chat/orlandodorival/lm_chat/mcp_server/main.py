# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Command line of the MCP server: open the stage, then serve it over stdio.

Stdout carries the protocol and nothing else: before USD loads, file descriptor 1 is
pointed at stderr for the rest of the process, and only the transport keeps the real one.
Logs, usage errors and USD's own messages go to stderr.

Exit codes: 0 the client disconnected (it closed stdin, or stdout before a reply), 1 the
stage could not be opened or a package is missing, 2 usage error, 130 interrupted.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import logging
import os
import signal
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from ..domain.errors import ConfigError, SceneUnavailableError

if TYPE_CHECKING:
    from .server import StageServer

_LOG = logging.getLogger(__name__)

PROGRAM = "python -m orlandodorival.lm_chat.mcp_server"
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_INTERRUPTED = 130


def build_parser() -> argparse.ArgumentParser:
    """The command-line options."""
    parser = argparse.ArgumentParser(
        prog=PROGRAM,
        description="Serve LM-Chat's USD scene tools for one stage file over MCP (stdio).",
    )
    parser.add_argument("--stage", type=Path, required=True, metavar="FILE", help="USD file to open")
    parser.add_argument(
        "--allow-writes",
        action="store_true",
        help="also serve the tools that change the stage (in memory); off by default",
    )
    parser.add_argument(
        "--save-to",
        type=Path,
        metavar="FILE",
        help="serve save_stage, which writes FILE (never a file the stage uses); needs --allow-writes",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the server until the client disconnects and return the exit code.

    Owns the process: it redirects file descriptor 1 and does not put it back.
    """
    args = build_parser().parse_args(argv)
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    client = _take_stdout()
    try:
        server = _open(args.stage, allow_writes=args.allow_writes, save_to=args.save_to)
        try:
            _LOG.info("serving %s with tools: %s", args.stage, ", ".join(server.tool_names))
            asyncio.run(_serve(server, client))
        finally:
            server.close()
    except KeyboardInterrupt:
        return EXIT_INTERRUPTED
    except ModuleNotFoundError as error:
        # The optional packages load here, so --help works without them.
        return _fail(
            EXIT_ERROR, f"missing package {error.name!r}; install the mcp-server extra (see README.md)"
        )
    except SceneUnavailableError as error:
        return _fail(EXIT_ERROR, str(error))
    except ConfigError as error:
        return _fail(EXIT_USAGE, str(error))
    return EXIT_OK


def _take_stdout() -> int:
    """Point file descriptor 1 at stderr and return a private one for the real stdout.

    The private one is always above 2. ``os.dup`` returns the lowest free number, so in a
    process started without a stdin or stderr it would take their place, and anything
    written to file descriptor 2 would reach the client.
    """
    stderr = 2
    while (null := os.open(os.devnull, os.O_RDWR)) <= stderr:
        pass  # fills a standard descriptor that was closed
    os.close(null)
    client = os.dup(1)
    os.dup2(stderr, 1)
    return client


def _open(stage: Path, *, allow_writes: bool, save_to: Path | None) -> StageServer:
    from ..scene.usd_file import UsdFileStage  # noqa: PLC0415 - pxr loads only when a stage is opened
    from .server import StageServer  # noqa: PLC0415 - the MCP SDK is an optional extra

    return StageServer(UsdFileStage.open(stage), allow_writes=allow_writes, save_to=save_to)


async def _serve(server: StageServer, client: int) -> None:
    import anyio  # noqa: PLC0415 - comes with the MCP SDK
    from mcp.server.stdio import stdio_server  # noqa: PLC0415 - the MCP SDK is an optional extra

    loop = asyncio.get_running_loop()

    def stop(code: int) -> None:
        # Between two callbacks of the loop, so never in the middle of a tool call.
        loop.call_soon_threadsafe(_exit_now, server, code)

    for name in ("SIGINT", "SIGBREAK"):  # SIGBREAK (Ctrl-Break) exists only on Windows
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda _signal, _frame: stop(EXIT_INTERRUPTED))
    output = anyio.wrap_file(_ClientOutput(client, on_closed=lambda: stop(EXIT_OK)))
    async with stdio_server(stdout=output) as (read_stream, write_stream):
        await server.server.run(read_stream, write_stream, server.server.create_initialization_options())


def _exit_now(server: StageServer, code: int) -> None:
    """End the process without waiting for the SDK's thread, which is blocked reading stdin."""
    server.close()
    logging.shutdown()
    os._exit(code)


class _ClientOutput(io.TextIOWrapper):
    """The protocol's output. A client that closed it has disconnected: that is not an error."""

    def __init__(self, descriptor: int, on_closed: Callable[[], None]) -> None:
        super().__init__(os.fdopen(descriptor, "wb"), encoding="utf-8", newline="\n")
        self._on_closed = on_closed

    def write(self, text: str, /) -> int:
        try:
            return super().write(text)
        except OSError:
            self._on_closed()
            return len(text)

    def flush(self) -> None:
        try:
            super().flush()
        except OSError:
            self._on_closed()


def _fail(code: int, message: str) -> int:
    print(f"{PROGRAM}: error: {message}", file=sys.stderr)
    return code
