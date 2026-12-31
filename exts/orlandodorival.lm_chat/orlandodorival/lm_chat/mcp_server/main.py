# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Command line of the MCP server: open the stage, then serve it over stdio.

Stdout carries the protocol and nothing else: before USD loads, file descriptor 1 is
pointed at stderr for the rest of the process, and only the transport keeps the real one.
Logs, usage errors and USD's own messages go to stderr.

What no option says about changes and about saving at the end comes from the group ``file_server`` of the
settings file (``app.settings_file``), read before the stage is opened. A file that is not there or cannot be
used allows nothing, and the server starts. Before each call the server looks whether the file changed. What
it does not allow any more is refused from then on, and what it allows more waits for the next start. Whether
to save at the end is what the file says at the end.

However the server ends (``_Ending``), the call that is running finishes first, and then the
log says how many changes no file has, or, if it saves on exit, they are saved to
``--save-to``. Clients give a server about two seconds, so nothing here takes long.

Exit codes: 0 the client disconnected (it closed stdin, or stdout before a reply), 1 the
stage could not be opened, a package is missing or it could not save on exit, 2 usage
error, 130 interrupted, 143 stopped by SIGTERM, 129 by SIGHUP. While the stage is still being
opened, the signal itself ends the process, which shells show with the same codes.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import logging
import os
import signal
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

from ..app.settings_file import FileServerInUse
from ..domain.errors import ConfigError, SceneError, SceneUnavailableError
from ..scene.stopping import (
    changes_were,
    exit_code_for,
    handled_by,
    let_signals_stop_the_start,
    signals_wake,
    stop_signals,
)

if TYPE_CHECKING:
    from .server import StageServer

_LOG = logging.getLogger(__name__)

PROGRAM = "python -m orlandodorival.lm_chat.mcp_server"
COMMAND = "lmchat-mcp"
"""The same program where the Python package is installed (``[project.scripts]`` of pyproject.toml)."""
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_INTERRUPTED = 130
# SIGBREAK (Ctrl-Break) exists only on Windows.
_INTERRUPTS = tuple(getattr(signal, name) for name in ("SIGINT", "SIGBREAK") if hasattr(signal, name))


def build_parser(program: str = PROGRAM) -> argparse.ArgumentParser:
    """The command-line options. ``program`` is how the user started the server."""
    parser = argparse.ArgumentParser(
        prog=program,
        description="Serve LM-Chat's USD scene tools for one stage file over MCP (stdio).",
    )
    parser.add_argument("--stage", type=Path, required=True, metavar="FILE", help="USD file to open")
    changes = parser.add_mutually_exclusive_group()
    changes.add_argument(
        "--allow-writes",
        action="store_true",
        default=None,
        help="also serve the tools that change the stage (in memory); without this option and the next, "
        "allow_writes of file_server in the settings decides, off by default",
    )
    changes.add_argument(
        "--read-only",
        action="store_false",
        dest="allow_writes",
        default=None,
        help="serve only the tools that read, whatever the settings say",
    )
    parser.add_argument(
        "--save-to",
        type=Path,
        metavar="FILE",
        help="serve save_stage, which writes FILE (never a file the stage uses); needs --allow-writes, or "
        "the setting",
    )
    at_exit = parser.add_mutually_exclusive_group()
    at_exit.add_argument(
        "--save-on-exit",
        action="store_true",
        default=None,
        help="when the server ends with changes that are not saved, write them to the --save-to FILE, "
        "replacing it; needs --save-to. Without this option and the next, save_on_exit of file_server in the "
        "settings decides, off by default",
    )
    at_exit.add_argument(
        "--no-save-on-exit",
        action="store_false",
        dest="save_on_exit",
        default=None,
        help="do not save at the end, whatever the settings say",
    )
    parser.add_argument(
        "--settings",
        type=Path,
        metavar="FILE",
        help="LM-Chat settings file, of which only file_server is used (default: $LM_CHAT_SETTINGS_PATH, "
        "else ~/.omni_lm_chat/settings.json)",
    )
    return parser


def run_command() -> int:
    """The command ``lmchat-mcp``: ``main``, with that name in the help and in the errors."""
    return main(program=COMMAND)


def main(argv: Sequence[str] | None = None, *, program: str = PROGRAM) -> int:
    """Run the server until the client disconnects and return the exit code.

    Owns the process: it redirects file descriptor 1 and does not put it back.
    """
    args = build_parser(program).parse_args(argv)
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    let_signals_stop_the_start()
    client = _take_stdout()
    try:
        return _run(args, client)
    except KeyboardInterrupt:
        return EXIT_INTERRUPTED
    except ModuleNotFoundError as error:
        # These packages load here, so --help works without them. A clone and the ZIP come without them.
        reason = f"missing package {error.name!r}; install LM Chat's Python package again or, in a clone or "
        reason += "with the ZIP, the packages of the mcp-server extra (see README.md)"
        return _fail(program, EXIT_ERROR, reason)
    except SceneUnavailableError as error:
        return _fail(program, EXIT_ERROR, str(error))
    except ConfigError as error:
        return _fail(program, EXIT_USAGE, str(error))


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


def _run(args: argparse.Namespace, client: int) -> int:
    from ..scene.usd_file import UsdFileStage  # noqa: PLC0415 - pxr loads only when a stage is opened
    from .server import StageServer  # noqa: PLC0415 - the MCP SDK is an optional extra

    if args.save_on_exit and args.save_to is None:
        raise ConfigError("--save-on-exit needs --save-to: it is the file to save to")
    in_use = FileServerInUse(args.settings, allow_writes=args.allow_writes, save_on_exit=args.save_on_exit)
    allow_writes = in_use.settings.allow_writes
    if allow_writes and args.allow_writes is None:
        _LOG.info(
            "AI clients can change the stage, because %s says so (allow_writes of file_server)", in_use.path
        )
    stage = UsdFileStage.open(args.stage)
    ending = _Ending(save=lambda: args.save_to is not None and in_use.look().save_on_exit)
    # Before the server exists, because it starts a process that has to end with it.
    with handled_by(ending.on_signal, (*_INTERRUPTS, *stop_signals())):
        ending.server = StageServer(
            stage,
            allow_writes=allow_writes,
            save_to=args.save_to,
            still_allowed=lambda: in_use.look().allow_writes,
            why_read_only=lambda: in_use.why_off,
        )
        _LOG.info("serving %s with tools: %s", args.stage, ", ".join(ending.server.tool_names))
        try:
            asyncio.run(_serve(ending.server, client, ending))
        except BaseException:
            ending.finish(EXIT_ERROR)
            raise
        return ending.finish(EXIT_OK)


async def _serve(server: StageServer, client: int, ending: _Ending) -> None:
    import anyio  # noqa: PLC0415 - comes with the MCP SDK
    from mcp.server.stdio import stdio_server  # noqa: PLC0415 - the MCP SDK is an optional extra

    loop = asyncio.get_running_loop()
    output = anyio.wrap_file(_ClientOutput(client, on_closed=lambda: ending.ask(EXIT_OK)))
    with signals_wake(loop):
        ending.watch(loop)
        async with stdio_server(stdout=output) as (read_stream, write_stream):
            await server.server.run(read_stream, write_stream, server.server.create_initialization_options())


class _Ending:
    """How the process ends. Whoever asks first decides the exit code; what comes later changes nothing.

    A signal, or a client that closed stdout, ends the process between two callbacks of the event
    loop, so never in the middle of a tool call. It does not wait for the SDK's thread, which is
    blocked reading stdin. A client that closes stdin ends the loop itself, and ``finish`` follows.
    Either way a signal that arrives during ``finish`` cannot cut it short.
    """

    def __init__(self, *, save: Callable[[], bool]) -> None:
        self.server: StageServer | None = None
        self._save = save
        self._loop: asyncio.AbstractEventLoop | None = None
        self._code: int | None = None

    def on_signal(self, number: int, _frame: object) -> None:
        """The handler of the signals that end the server."""
        self.ask(EXIT_INTERRUPTED if number in _INTERRUPTS else exit_code_for(number))

    def ask(self, code: int) -> None:
        """End the process with ``code`` as soon as no tool call runs. From any thread."""
        if self._code is None:
            self._code = code
        if self._loop is not None:
            with contextlib.suppress(RuntimeError):  # the loop has closed: the process is ending already
                self._loop.call_soon_threadsafe(self._end_now)

    def watch(self, loop: asyncio.AbstractEventLoop) -> None:
        """Use ``loop`` from now on, also for a signal that came before it ran."""
        self._loop = loop
        if self._code is not None:
            loop.call_soon(self._end_now)

    def _end_now(self) -> NoReturn:
        code = self.finish(EXIT_OK if self._code is None else self._code)
        logging.shutdown()
        os._exit(code)

    def finish(self, code: int) -> int:
        """Save or count the changes that no file has, and end the server's own process.

        Returns the exit code: ``code``, or ``EXIT_ERROR`` if the changes should have been saved
        and were not.
        """
        server = self.server
        if server is None:
            return code
        if (count := server.unsaved_changes) and not self._save():
            _LOG.warning("the server ends, and %s not saved", changes_were(count))
        elif count:
            try:
                path = server.save_at_exit()
            except (ConfigError, SceneError) as error:
                _LOG.error("the server ends, and %s not saved: %s", changes_were(count), error)
                code = EXIT_ERROR
            except Exception:
                _LOG.exception("the server ends, and %s not saved: unexpected error", changes_were(count))
                code = EXIT_ERROR
            else:
                _LOG.info("the server ends, and %s saved to %s", changes_were(count), path)
        server.close()
        return code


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


def _fail(program: str, code: int, message: str) -> int:
    print(f"{program}: error: {message}", file=sys.stderr)
    return code
