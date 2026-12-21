# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Command line of the MCP server: open the stage, then serve it over stdio.

Stdout carries the protocol and nothing else. Logs and usage errors go to stderr.
Exit codes: 0 the client disconnected, 1 the stage could not be opened or a package is
missing, 2 usage error, 130 interrupted.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from collections.abc import Sequence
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
        help="serve save_stage, which writes the stage to FILE; needs --allow-writes, never the --stage file",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the server until the client disconnects and return the exit code."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        server = _open(args.stage, allow_writes=args.allow_writes, save_to=args.save_to)
    except ModuleNotFoundError as error:
        # The optional packages load here, so --help works without them.
        return _fail(
            EXIT_ERROR, f"missing package {error.name!r}; install the mcp-server extra (see README.md)"
        )
    except SceneUnavailableError as error:
        return _fail(EXIT_ERROR, str(error))
    except ConfigError as error:
        return _fail(EXIT_USAGE, str(error))
    _LOG.info("serving %s with tools: %s", args.stage, ", ".join(server.tool_names))
    try:
        asyncio.run(_serve(server))
    except KeyboardInterrupt:
        return EXIT_INTERRUPTED
    return EXIT_OK


def _open(stage: Path, *, allow_writes: bool, save_to: Path | None) -> StageServer:
    from ..scene.usd_file import UsdFileStage  # noqa: PLC0415 - pxr loads only when a stage is opened
    from .server import StageServer  # noqa: PLC0415 - the MCP SDK is an optional extra

    return StageServer(UsdFileStage.open(stage), allow_writes=allow_writes, save_to=save_to)


async def _serve(server: StageServer) -> None:
    from mcp.server.stdio import stdio_server  # noqa: PLC0415 - the MCP SDK is an optional extra

    async with stdio_server() as (read_stream, write_stream):
        await server.server.run(read_stream, write_stream, server.server.create_initialization_options())


def _fail(code: int, message: str) -> int:
    print(f"{PROGRAM}: error: {message}", file=sys.stderr)
    return code
