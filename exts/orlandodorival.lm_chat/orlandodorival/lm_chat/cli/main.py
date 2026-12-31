# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Entry point of the CLI: ``main(argv) -> exit code``.

A command line about the saved chats (``--list-chats`` and so on) goes to ``cli.chats``. The rest is for a
session on a stage.

Order: parse the options, resolve the settings, open the stage (usd-core is imported
only then), build the agent with ``cli.session.open_session`` (the same
``app.compose.build_services`` as Kit, with the usd-core scene gateway, the terminal
approval gate and no Kit executor), run the scripted prompts or the REPL, save if
asked, and close the MCP hub and the provider in every case.

Ctrl-C: while the session runs, SIGINT cancels the running turn (or the prompt). A
second Ctrl-C before that turn has unwound, or one during start-up, cancels the whole
session; the resources are still closed. Exit codes: ``console.EXIT_*``.

SIGTERM and SIGHUP (``scene.stopping``) cancel the whole session at once, between two steps of
the event loop: a scene operation that is running finishes first. The console says how many
changes are lost, nothing is saved, and the resources are closed. Exit code: 128 plus the
signal's number. A session that is already closing goes on to its own end.

Output: the conversation goes to stdout (text, or JSON lines with ``--json``); the
banner, approval prompts and errors go to stderr. No API key is ever printed: the
banner shows where a key comes from (``ProviderProfile.key_source``), never its value. The record of
what the agent did (``app.activity``) goes to stderr too, and only when it is asked for.

Settings that change while the session is open (LMCHAT-126): before each message the runner looks at the
settings file, with ``app.settings_in_use``, which has the rules. The options of this run stay above the file.

MCP servers that are slow to start (LMCHAT-65): a person at a terminal waits ``MCP_GRACE_S`` for them at most,
and is told which ones are still starting. With ``--prompt``, or without a terminal, the first message can be
the only one, so it waits for every server, as long as each may take.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import os
import signal
import sys
import threading
from collections.abc import Generator, Mapping, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import FrameType
from typing import Any, TextIO
from urllib.parse import urljoin

from ..agent.approval import STAGE_CHANGES_NOTES, StageChanges
from ..app.activity import ACTIVITY_LOGGER
from ..app.compose import MCP_GRACE_S, ProviderFactory
from ..app.environment import BASE_URL_VARIABLE, NoHomeError, variable
from ..app.problems import (
    ModelServer,
    connection_problem,
    doubt_text,
    error_sentence,
    mcp_starting_text,
)
from ..app.settings import ActivityLog, AppSettings
from ..app.settings_in_use import SettingsInUse
from ..app.status import NoModelsError
from ..domain.errors import ConfigError, LMChatError, ProviderError, SceneUnavailableError
from ..domain.events import StreamError
from ..providers.base import redact_url
from ..providers.presets import create_provider
from ..scene.session_argument import without_session_argument
from ..scene.stopping import (
    exit_code_for,
    handled_by,
    let_signals_stop_the_start,
    signals_wake,
    stop_signals,
)
from ..scene.user_path import expand_user
from .chats import run_chats
from .console import EXIT_ERROR, EXIT_INTERRUPTED, EXIT_OK, EXIT_USAGE, PROMPT, Console
from .options import PROG, ChatsOptions, CliOptions, parse_args, resolve_settings
from .output import EventSink, JsonOutput, TextOutput
from .session import EditableStage, StageSession, open_session, open_stage
from .terminal import ApprovalPolicy, LineReader, TerminalApprovalGate

_PACKAGE_LOGGER = "orlandodorival.lm_chat"
_LOG_FORMAT = f"{PROG}: %(levelname)s: %(message)s"
_FIRST_LOOK_S = 3.0
"""How long the first prompt waits for a server that says nothing at all."""


def _tolerant(stream: TextIO) -> TextIO:
    """``stream``, set to replace characters the console encoding cannot show."""
    result: TextIO = stream
    if isinstance(stream, io.TextIOWrapper):
        with contextlib.suppress(ValueError, OSError):
            stream.reconfigure(errors="replace")
    return result


_NO_TERMINAL = "stdin or stderr is not a terminal"


def _is_terminal(stream: TextIO) -> bool:
    try:
        return stream.isatty()
    except (OSError, ValueError):
        return False


def _is_screen(stream: TextIO) -> bool:
    """Whether somebody sees what is written. Windows calls ``NUL`` a terminal too, but it has no size."""
    if sys.platform == "win32" and _is_file(stream):
        try:
            os.get_terminal_size(stream.fileno())
        except (OSError, ValueError):
            return False
    return _is_terminal(stream)


def _is_file(stream: TextIO) -> bool:
    try:
        return stream.fileno() >= 0
    except (OSError, ValueError):
        return False


def _exit_status(stop: SystemExit) -> int:
    code = stop.code
    if code is None:
        return EXIT_OK
    return code if isinstance(code, int) else EXIT_USAGE


def _error(err: TextIO, message: str) -> None:
    err.write(f"{PROG}: error: {message}\n")
    err.flush()


def _approvals_text(gate: TerminalApprovalGate) -> str:
    if gate.policy is ApprovalPolicy.APPROVE_WRITES:
        return "approved (--approve-writes)"
    if gate.policy is ApprovalPolicy.DENY_ALL:
        return "denied (--deny-all)"
    if gate.stage_changes is StageChanges.APPROVE_WRITES:
        return "approved (stage_changes in the settings file)"
    if gate.stage_changes is StageChanges.DENY_ALL:
        return "denied (stage_changes in the settings file)"
    return "ask y/N" if gate.interactive else f"denied ({_NO_TERMINAL})"


def _allowed_by_the_file(settings: AppSettings) -> list[str]:
    """One line for what the settings file takes of the protection, and no option of this run."""
    approves = settings.stage_changes is StageChanges.APPROVE_WRITES
    return [STAGE_CHANGES_NOTES[settings.stage_changes]] if approves else []


def _python_text(settings: AppSettings, *, offered: bool) -> str:
    if offered:
        return "on (asks every call)"
    if settings.allow_python:
        return f"off ({_NO_TERMINAL}, so nobody could approve the code)"
    return "off (--enable-run-python, or allow_python in the settings file)"


class _LogFormatter(logging.Formatter):
    """Log lines and their tracebacks, with plain layer paths."""

    def format(self, record: logging.LogRecord) -> str:
        """See ``logging.Formatter.format``."""
        return without_session_argument(super().format(record))


def _wants_record(settings: AppSettings) -> bool:
    return settings.activity_log not in (None, ActivityLog.OFF)


@contextlib.contextmanager
def _warnings_shown(err: TextIO) -> Generator[None]:
    """Write the warnings and errors that the package logs on ``err``."""
    handler = logging.StreamHandler(err)
    handler.setFormatter(_LogFormatter(_LOG_FORMAT))
    handler.setLevel(logging.WARNING)
    logger = logging.getLogger(_PACKAGE_LOGGER)
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)


@contextlib.contextmanager
def _activity_shown(err: TextIO, settings: AppSettings) -> Generator[None]:
    """Write the record of what the agent did on ``err``, if it is asked for.

    A line is written as it is: a log system reads the JSON ones. Those of a failed turn are warnings, and
    must not be shown again by the handler of the package.
    """
    if not _wants_record(settings):
        yield
        return
    logger = logging.getLogger(ACTIVITY_LOGGER)
    handler = logging.StreamHandler(err)
    handler.setFormatter(_LogFormatter("%(message)s"))
    level, propagate = logger.level, logger.propagate
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    try:
        yield
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
        logger.propagate = propagate


class _Runner:
    """Owns the event-loop part of a run and routes Ctrl-C and the stop signals."""

    def __init__(
        self,
        options: CliOptions,
        in_use: SettingsInUse,
        stage: EditableStage,
        streams: tuple[TextIO, TextIO, TextIO],
        *,
        environ: Mapping[str, str],
        provider_factory: ProviderFactory,
    ) -> None:
        self._options = options
        self._in_use = in_use
        self._settings = in_use.settings  # those of the start
        self._stage = stage
        self._in, self._out, self._err = streams
        self._environ = environ
        self._provider_factory = provider_factory
        self._loop: asyncio.AbstractEventLoop | None = None
        self._main: asyncio.Task[Any] | None = None
        self._console: Console | None = None
        self._closing = False
        self.stopped_by: signal.Signals | None = None
        """The signal that ended the session before its end: SIGTERM or SIGHUP."""

    def on_sigint(self, _signum: int, _frame: FrameType | None) -> None:
        """SIGINT handler: hand Ctrl-C to the event loop, or stop when no loop runs."""
        loop = self._loop
        if loop is None or loop.is_closed():
            raise KeyboardInterrupt
        loop.call_soon_threadsafe(self.interrupt)

    def interrupt(self) -> None:
        """Ctrl-C on the loop's thread: cancel the turn or prompt, else the whole run."""
        console = self._console
        if console is not None and console.interrupt():
            return
        if self._main is not None:
            self._main.cancel()

    def on_stop_signal(self, number: int, _frame: FrameType | None) -> None:
        """SIGTERM or SIGHUP handler: hand it to the event loop, or to ``run`` when none runs yet."""
        loop = self._loop
        if loop is None:
            self.stopped_by = signal.Signals(number)
        elif not loop.is_closed():
            loop.call_soon_threadsafe(self._stop, signal.Signals(number))

    def _stop(self, number: signal.Signals) -> None:
        if self._main is None or self._closing or self.stopped_by is not None:
            return
        self.stopped_by = number
        self._main.cancel()

    async def run(self) -> int:
        """Build the agent, run the session, save, and close everything."""
        self._loop = asyncio.get_running_loop()
        self._main = asyncio.current_task()
        try:
            with signals_wake(self._loop):
                if self.stopped_by is not None:
                    raise asyncio.CancelledError
                return await self._run()
        finally:
            self._loop = None

    async def _run(self) -> int:
        options = self._options
        reader = LineReader(self._in)
        sink: EventSink = JsonOutput(self._out) if options.json else TextOutput(self._out, self._err)
        gate = TerminalApprovalGate(
            reader,
            self._err,
            interactive=_is_terminal(self._in) and _is_screen(self._err),  # where the question is written
            policy=options.approval,
            stage_changes=self._settings.stage_changes,
            on_decision=sink.approval,
        )
        try:
            session = await open_session(
                self._stage,
                self._settings,
                approval=gate,
                enable_python=self._offers_python(self._settings, gate),
                provider_factory=self._provider_factory,
                environ=self._environ,
                mcp_grace_s=MCP_GRACE_S if gate.interactive and not options.prompts else None,
            )
        except LMChatError as error:
            sink.notice("error", f"{PROG}: error: could not start the agent: {self._why(error)}")
            return EXIT_ERROR
        if isinstance(sink, TextOutput):
            sink.explain = partial(self._explain, session)
        # Without a terminal, nobody's Enter ends the line of the prompt, and a line of the record comes next.
        ends = "\n" if _wants_record(self._settings) and not gate.interactive else ""
        console = Console(
            session,
            reader,
            sink,
            self._err,
            save_in_place=options.save,
            save_as=options.save_as,
            overwrite=options.overwrite,
            prompt=PROMPT + ends,
            before_turn=partial(self._follow_settings, session, gate, sink),
        )
        self._console = console
        try:
            self._banner(session, gate, sink)
            if options.prompts:
                code = await console.run_prompts(options.prompts)
            else:
                await self._tell_trouble(session, sink)
                code = await console.repl()
            return console.finish(code)
        except asyncio.CancelledError:
            # Before closing, which can take a few seconds.
            console.report_unsaved("Ctrl-C" if self.stopped_by is None else self.stopped_by.name)
            raise
        finally:
            self._console = None
            self._closing = True
            await session.aclose()

    async def _follow_settings(
        self, session: StageSession, gate: TerminalApprovalGate, sink: EventSink
    ) -> None:
        """Tell the user what changed in the settings, and use it for the next turn.

        Raises:
            LMChatError: there is no connection with the new settings.
        """
        change = self._in_use.look()
        for text in () if change is None else change.notices:
            sink.notice("settings", text)
        reconnect = not session.connected or (change is not None and change.reconnect)
        if not reconnect and (change is None or not change.changed):
            return
        if reconnect:
            await session.disconnect()  # also if there are no settings to connect with
        settings = self._in_use.settings
        gate.follow(settings.stage_changes)
        python = self._offers_python(settings, gate)
        try:
            await session.change_settings(settings, enable_python=python, reconnect=reconnect)
        except LMChatError as error:
            raise LMChatError(self._why(error)) from error
        if reconnect and (starting := _starting(session)):
            sink.notice("settings", starting)

    def _server(self, model: str = "") -> ModelServer:
        """The server of the model in use. Without ``model``, it is that of the settings."""
        try:
            server = ModelServer.of(self._in_use.settings.profile(), self._environ)
        except ConfigError:
            return ModelServer(model=model)
        return replace(server, model=model) if model else server

    def _why(self, error: LMChatError) -> str:
        """Why there is no connection: one plain sentence if there is one, and the text of ``error``."""
        if not isinstance(error, ProviderError | NoModelsError):
            return str(error)
        sentence = connection_problem(error, "", self._server()).text
        return f"{sentence.rstrip('.')} ({error})"

    def _explain(self, session: StageSession, error: StreamError) -> str:
        return error_sentence(error, self._server(session.model))

    async def _tell_trouble(self, session: StageSession, sink: EventSink) -> None:
        """Before the first prompt, say so if the server of the model is off, or may not have the model.

        The user can go on all the same: it can be there before the first message (LMCHAT-167).
        """
        look, server = await session.look(_FIRST_LOOK_S), self._server(session.model)
        if look.error is not None:
            why = "" if isinstance(look.error, NoModelsError) else f" ({look.why})"
            sink.notice("model", f"Not ready: {connection_problem(look.error, '', server).text}{why}")
        elif look.doubt is not None:
            sink.notice("model", doubt_text(look.doubt, server))

    def _offers_python(self, settings: AppSettings, gate: TerminalApprovalGate) -> bool:
        """Whether the model is offered ``run_python``: by the setting, only where somebody can say yes."""
        return settings.allow_python and (gate.interactive or self._options.enable_python is True)

    def _banner(self, session: StageSession, gate: TerminalApprovalGate, sink: EventSink) -> None:
        profile = self._settings.profile()
        python = _python_text(self._settings, offered=self._offers_python(self._settings, gate))
        lines = [
            f"LM-Chat CLI | {session.description} | key: {profile.key_source(self._environ)}",
            f"stage: {self._stage.path} (in memory; written only when you save)",
            f"settings: {_settings_text(self._options)}",
            f"stage changes: {_approvals_text(gate)} | run_python: {python}",
            *_allowed_by_the_file(self._settings),
            f"tools: {', '.join(session.tool_names)}",
        ]
        if starting := _starting(session):
            lines.append(starting)
        if variable(BASE_URL_VARIABLE, self._environ) == profile.config.base_url:
            # The key goes there too, so the user sees where. Only the server: the path can hold a key.
            server = redact_url(urljoin(profile.config.base_url, "/")).removesuffix("/")
            lines.insert(1, f"server: {server} ({BASE_URL_VARIABLE})")
        if not self._options.prompts:
            lines.append("Type a request, /help for commands, /quit to exit.")
        self._err.write("\n".join(lines) + "\n")
        self._err.flush()
        if isinstance(sink, JsonOutput):
            sink.emit(
                {
                    "type": "session",
                    "stage": str(self._stage.path),
                    "agent": session.description,
                    "model": session.model,
                    "tools": list(session.tool_names),
                    "approvals": (gate.policy if self._options.says_approval else gate.stage_changes).value,
                    "approvals_from": "option" if self._options.says_approval else "settings",
                    "interactive": gate.interactive,
                }
            )


def _starting(session: StageSession) -> str:
    """One line about the MCP servers that are still starting, if any."""
    text = mcp_starting_text(session.mcp_servers)
    return f"{text} /status says which MCP servers run." if text else ""


def _settings_text(options: CliOptions) -> str:
    """Where the settings come from, for the banner."""
    try:
        path = options.settings_path
    except NoHomeError:
        return "built-in (this user has no home folder)"
    return str(path) if path.is_file() else f"built-in (no {path})"


def _save_as_problem(options: CliOptions) -> str | None:
    """Why ``--save-as`` cannot work, found before any turn runs; None when it can."""
    if options.save_as is None:
        return None
    try:
        target = expand_user(options.save_as, ConfigError).resolve()
    except ConfigError as error:
        return str(error)
    return _target_problem(target, options)


def _target_problem(target: Path, options: CliOptions) -> str | None:
    """``_save_as_problem``, for the absolute path of ``--save-as``."""
    if not target.parent.is_dir():
        return f"the folder of {options.save_as} does not exist"
    if target.suffix.lower() not in (".usda", ".usdc", ".usd"):
        return "the name must end in .usda, .usdc or .usd"
    # Without a home folder, ``~`` stays as it is here, and opening the stage reports it.
    if target == Path(os.path.expanduser(options.stage)).resolve():
        return "this is the stage file; use --save to write the changes back to it"
    if target.exists() and not options.overwrite:
        return f"{target} already exists; add --overwrite to replace it"
    return None


def _prepare(
    options: CliOptions, environ: Mapping[str, str], err: TextIO
) -> tuple[SettingsInUse, EditableStage] | int:
    """Settings and the open stage, or the exit code of the problem (already reported)."""
    in_use = SettingsInUse(options.settings, lambda: resolve_settings(options, environ), environ=environ)
    try:
        _ = in_use.settings  # reads them
    except ConfigError as error:
        _error(err, str(error))
        return EXIT_USAGE
    problem = _save_as_problem(options)
    if problem is not None:
        _error(err, f"--save-as: {problem}")
        return EXIT_USAGE
    try:
        stage = open_stage(options.stage)
    except ModuleNotFoundError as error:
        if error.name is None or error.name.split(".")[0] != "pxr":
            raise
        reason = "usd-core is not installed; install LM Chat's Python package again or, in a clone or with "
        _error(err, reason + "the ZIP, run: python -m pip install usd-core")
        return EXIT_ERROR
    except SceneUnavailableError as error:
        _error(err, f"--stage: {error}")
        return EXIT_USAGE
    return in_use, stage


def main(
    argv: Sequence[str] | None = None,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    environ: Mapping[str, str] | None = None,
    provider_factory: ProviderFactory = create_provider,
) -> int:
    """Run the CLI and return its exit code (see ``cli.options.EPILOG``).

    The keyword arguments are test seams: streams, environment (API keys, provider, address
    and model; paths always come from the process's own, as the home folder does) and the
    provider factory. By default they are the process's own and the HTTP adapters.
    """
    out = stdout if stdout is not None else _tolerant(sys.stdout)
    err = stderr if stderr is not None else _tolerant(sys.stderr)
    inp = stdin if stdin is not None else sys.stdin
    try:
        options = parse_args(argv, out=out, err=err)
    except SystemExit as stop:
        return _exit_status(stop)
    if isinstance(options, ChatsOptions):
        with _warnings_shown(err):
            return run_chats(options, out, err)
    on_main_thread = threading.current_thread() is threading.main_thread()
    if on_main_thread:
        let_signals_stop_the_start()
    env = os.environ if environ is None else environ
    with _warnings_shown(err):
        prepared = _prepare(options, env, err)
    if isinstance(prepared, int):
        return prepared
    in_use, stage = prepared
    runner = _Runner(options, in_use, stage, (inp, out, err), environ=env, provider_factory=provider_factory)

    try:
        with (
            _warnings_shown(err),
            _activity_shown(err, in_use.settings),
            handled_by(runner.on_sigint, [signal.SIGINT] if on_main_thread else []),
            handled_by(runner.on_stop_signal, stop_signals() if on_main_thread else []),
        ):
            return asyncio.run(runner.run())
    except (asyncio.CancelledError, KeyboardInterrupt):
        how, code = "interrupted", EXIT_INTERRUPTED
        if (number := runner.stopped_by) is not None:
            how, code = f"stopped by {number.name}", exit_code_for(number)
        with contextlib.suppress(OSError):  # the terminal can be gone
            err.write(f"\n{PROG}: {how}\n")
            err.flush()
        return code
