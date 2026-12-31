# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Terminal host of a ``StageSession``: the REPL, scripted prompts, commands, Ctrl-C, saving.

Saving: the stage file is written only on request. ``/save`` writes to the
``--save-as`` file when one was given, else back to the stage file; ``/save FILE``
writes to FILE. At the end of a session, ``--save`` writes the changes back to the stage
file and ``--save-as`` writes the stage to its file. With none of them, unsaved changes
are reported and dropped.

The end of a session saves nothing when a turn failed in a scripted run, when Ctrl-C
ended the session, or when a cancelled turn left changes that were not undone: nobody
asked for a half-finished turn on disk. An explicit ``/save`` always saves. A scripted run
with an incomplete turn (``EXIT_INCOMPLETE``) does save: its changes were approved and
applied, and the exit code tells that the work may not be finished.

A session that is stopped before its end (SIGTERM, SIGHUP, a second Ctrl-C) saves nothing
either, for the same reason: ``report_unsaved`` says how many changes are lost.

An existing file other than the stage file is replaced only with ``--overwrite`` (the
option, or ``/save --overwrite FILE``), or when this session wrote it and nothing else
has changed it since.

Before each message the console calls ``before_turn``, with which ``cli.main`` looks whether the settings
changed (LMCHAT-126). If it raises, the message is not sent, and the object ``not_sent`` of ``--json`` has it.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable, Coroutine, Sequence
from enum import Enum
from pathlib import Path
from typing import Any, TextIO, TypeVar

from ..agent.events import (
    AgentEvent,
    ToolCallFinished,
    ToolCallStarted,
    TurnEndReason,
    TurnFinished,
    halfway_text,
)
from ..app.status import AgentStatus, ModelState
from ..domain.errors import LMChatError, SceneError
from ..domain.messages import Role
from ..domain.tools import ToolEffect
from ..domain.values import JsonValue
from ..scene.stopping import UnsavedChanges, changes_were
from ..scene.user_path import expand_user
from ..tools._text import one_line
from .output import EventSink
from .session import StageSession
from .terminal import LineReader

T = TypeVar("T")
BeforeTurn = Callable[[], Coroutine[Any, Any, None]]

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_INCOMPLETE = 3
"""A ``--prompt`` turn used up a budget (even if the model then answered), or ended with a tool
call written as text instead of an answer, or said and did nothing at all."""
EXIT_INTERRUPTED = 130

HELP_TEXT = """\
Commands:
  /undo         revert the last turn: the stage and the conversation (repeatable)
  /save [FILE]  write the stage to FILE, else to the --save-as file, else back to the stage file;
                /save --overwrite FILE replaces an existing file
  /status       say whether the model answers, which MCP servers run, and whether changes are not saved
  /help         show this help
  /quit         end the session (also Ctrl-D, or Ctrl-Z then Enter on Windows)
Ctrl-C cancels a running turn; at the prompt it ends the session without saving."""


class TurnOutcome(Enum):
    """How a turn ended, from the CLI's point of view."""

    ANSWERED = "answered"
    INCOMPLETE = "incomplete"  # a budget ran out, a tool call written as text, or nothing at all
    FAILED = "failed"
    INTERRUPTED = "interrupted"


class _Interrupted(Exception):
    """The guarded task was cancelled by Ctrl-C (not the session itself)."""


class _Mark(Enum):
    """What a turn means for saving at the end."""

    ACCEPTED = "accepted"  # ended by itself (answered or incomplete), or saved by the user since
    PARTIAL = "partial"  # cancelled after it changed the stage
    NEUTRAL = "neutral"


OVERWRITE_FLAG = "--overwrite"
PROMPT = "\nyou> "
_SLOW = "[The model has sent nothing for a while: it can be busy, or still loading. Ctrl-C ends the wait.]"
_PYTHON_TOOL = "run_python"  # the only EXTERNAL tool that can change the stage
_QUOTES = "\"'"


def _file_stamp(path: Path) -> tuple[int, int]:
    status = path.stat()
    return status.st_mtime_ns, status.st_size


def _unquoted(text: str) -> str:
    """``text`` without the pair of quotes a shell would remove."""
    quoted = len(text) > 1 and text[0] == text[-1] and text[0] in _QUOTES
    return text[1:-1] if quoted else text


_CONNECTION_TEXTS = {
    ModelState.CONNECTED: "connected",
    ModelState.NOT_CONNECTED: "not connected",
    ModelState.NO_MODEL: "not ready",
    ModelState.UNKNOWN: "not known",
}


def status_text(status: AgentStatus) -> str:
    """``status`` for a person, one thing on each line."""
    model = f"Model {one_line(status.model)}".rstrip()
    why = f" ({status.why})" if status.why else ""
    not_yet = status.mcp_servers_starting
    servers = [
        f"{one_line(name)} {'runs' if runs else 'is still starting' if name in not_yet else 'does not run'}"
        for name, runs in status.mcp_servers
    ]
    unsaved = {True: "yes", False: "no", None: "not known"}[status.unsaved_changes]
    return (
        f"{model}: {_CONNECTION_TEXTS[status.connection]}{why}\n"
        f"MCP servers: {', '.join(servers) or 'none'}\n"
        f"Changes not saved: {unsaved}"
    )


def _did_nothing(finished: TurnFinished) -> bool:
    """Whether the turn has no text and no call of a tool: the model ended it at once."""
    return not any(
        message.role is not Role.USER and (message.content.strip() or message.tool_calls)
        for message in finished.new_messages
    )


class Console:
    """Runs a ``StageSession`` from a terminal or a script."""

    def __init__(
        self,
        session: StageSession,
        reader: LineReader,
        sink: EventSink,
        prompt_stream: TextIO,
        *,
        save_in_place: bool = False,
        save_as: Path | None = None,
        overwrite: bool = False,
        prompt: str = PROMPT,
        before_turn: BeforeTurn | None = None,
    ) -> None:
        self._session = session
        self._reader = reader
        self._sink = sink
        self._prompt_stream = prompt_stream
        self._save_in_place = save_in_place
        self._save_as = save_as
        self._overwrite = overwrite
        self._prompt_text = prompt
        self._before_turn = before_turn
        self._written: dict[Path, tuple[int, int]] = {}  # files this session exported, with their stamps
        self._exported: tuple[str, Path] | None = None  # the content last exported, and where
        self._current: asyncio.Future[Any] | None = None
        self._cancel_sent: asyncio.Future[Any] | None = None
        self._marks: list[_Mark] = []  # one per turn that was not undone
        self._unsaved = UnsavedChanges()
        self._before_turns: list[int] = []  # ``_unsaved.made`` when each of those turns started
        self._can_change = False  # whether the running tool call can change the stage
        self._told_slow = False  # in this turn
        session.on_slow_answer = self._answer_is_slow

    # ------------------------------------------------------------------ Ctrl-C

    def interrupt(self) -> bool:
        """Cancel the running turn or prompt; False when there is nothing (new) to cancel.

        Call it on the event loop's thread. The caller ends the session when it returns
        False, so a second Ctrl-C while a turn is still unwinding stops everything.
        """
        task = self._current
        if task is None or task.done() or task is self._cancel_sent:
            return False
        self._cancel_sent = task
        task.cancel()
        return True

    async def _guarded(self, coroutine: Coroutine[Any, Any, T]) -> T:
        """Run ``coroutine`` as the task Ctrl-C cancels.

        Raises:
            _Interrupted: Ctrl-C cancelled it.
            asyncio.CancelledError: the session itself was cancelled.
        """
        task = asyncio.ensure_future(coroutine)
        self._current = task
        try:
            return await task
        except asyncio.CancelledError:
            this = asyncio.current_task()
            if task.cancelled() and (this is None or this.cancelling() == 0):
                raise _Interrupted from None
            raise
        finally:
            self._current = None

    # ------------------------------------------------------------------ turns

    def _answer_is_slow(self) -> None:
        """One line for a turn is enough: each of its requests can be slow."""
        if not self._told_slow:
            self._told_slow = True
            self._sink.notice("model", _SLOW)

    async def turn(self, text: str) -> TurnOutcome:
        """Run one turn for ``text``; the sink prints it as it goes."""
        if self._before_turn is not None and (outcome := await self._not_started(self._before_turn, text)):
            return outcome
        self._marks.append(_Mark.NEUTRAL)
        self._before_turns.append(self._unsaved.made)
        self._told_slow = False
        try:
            finished = await self._guarded(self._session.ask(text, self._handle))
        except _Interrupted:
            if self._session.last_turn_changed_stage:
                self._marks[-1] = _Mark.PARTIAL
            self._sink.notice(
                "cancelled", "[turn cancelled; stage changes made so far stay, /undo reverts them]"
            )
            return TurnOutcome.INTERRUPTED
        except LMChatError as error:
            self._sink.notice("error", f"lmchat: error: {error}")
            return TurnOutcome.FAILED
        if finished.reason is TurnEndReason.PROVIDER_ERROR:
            return TurnOutcome.FAILED
        self._marks[-1] = _Mark.ACCEPTED
        if finished.no_answer or finished.reason is not TurnEndReason.COMPLETED or _did_nothing(finished):
            return TurnOutcome.INCOMPLETE
        return TurnOutcome.ANSWERED

    async def _not_started(self, before_turn: BeforeTurn, text: str) -> TurnOutcome | None:
        """Call ``before_turn``. None: the turn for ``text`` can start. Else how it ended."""
        try:
            await self._guarded(before_turn())
        except _Interrupted:
            self._sink.notice("not_sent", "[the message was not sent]", text=text)
            return TurnOutcome.INTERRUPTED
        except LMChatError as error:
            message = f"lmchat: error: {str(error).rstrip('.')}. The message was not sent; send it again."
            self._sink.notice("not_sent", message, text=text)
            return TurnOutcome.FAILED
        return None

    def _handle(self, event: AgentEvent) -> None:
        """Count the calls that changed the stage, and pass every event on."""
        if isinstance(event, ToolCallStarted):
            self._can_change = event.effect is ToolEffect.WRITE or event.call.name == _PYTHON_TOOL
        elif isinstance(event, ToolCallFinished):
            halfway = halfway_text(event.result)
            if self._can_change and (halfway or not event.result.is_error):
                self._unsaved.add()
            self._can_change = False  # a call that is refused finishes without having started
            self._sink.handle(event)
            if halfway:
                self._sink.notice("error", f"[{halfway} /undo reverts the whole turn.]")
            return
        self._sink.handle(event)

    async def run_prompts(self, prompts: Sequence[str]) -> int:
        """Run one turn per prompt, in order; stop at the first that fails or is cancelled.

        An incomplete turn does not stop the run, but the run then ends with
        ``EXIT_INCOMPLETE``.
        """
        code = EXIT_OK
        for prompt in prompts:
            outcome = await self.turn(prompt)
            if outcome is TurnOutcome.INTERRUPTED:
                return EXIT_INTERRUPTED
            if outcome is TurnOutcome.FAILED:
                return EXIT_ERROR
            if outcome is TurnOutcome.INCOMPLETE:
                code = EXIT_INCOMPLETE
        return code

    async def repl(self) -> int:
        """Read prompts until /quit or the end of the input (0), or Ctrl-C at the prompt (130)."""
        while True:
            self._prompt(self._prompt_text)
            try:
                line = await self._guarded(self._reader.readline())
            except _Interrupted:
                self._prompt("\n")
                return EXIT_INTERRUPTED
            if line is None:
                self._prompt("\n")
                return EXIT_OK
            text = line.strip()
            if not text:
                continue
            if text.split()[0].lower() == "/status":
                with contextlib.suppress(_Interrupted):  # Ctrl-C goes back to the prompt
                    await self._guarded(self.status())
                continue
            if text.startswith("/"):
                if not self.command(text):
                    return EXIT_OK
                continue
            await self.turn(text)

    def command(self, text: str) -> bool:
        """Run a REPL command; False ends the session."""
        command, _, argument = text.partition(" ")
        command = command.lower()
        if command in ("/quit", "/exit", "/q"):
            return False
        if command == "/undo":
            self.undo()
        elif command == "/save":
            self._save_command(argument.strip())
        elif command == "/help":
            self._sink.notice("info", HELP_TEXT)
        else:
            self._sink.notice("info", f"Unknown command {command}. Type /help.")
        return True

    async def status(self) -> None:
        """``/status``: say how the agent is doing. It asks the server of the model."""
        status = await self._session.status()
        self._sink.notice("status", status_text(status), **status.to_json())

    def undo(self) -> bool:
        """Revert the last turn (stage and conversation); False when there is nothing to undo."""
        try:
            undone = self._session.undo()
        except SceneError as error:
            self._sink.notice("error", f"Undo failed: {error}")
            return False
        if not undone:
            dropped = self._session.dropped_undo_steps
            why = f" {dropped} earlier turn(s) took too much memory to keep." if dropped else ""
            self._sink.notice("info", f"Nothing to undo.{why}")
            return False
        if self._marks:
            self._marks.pop()
            self._unsaved.undone_to(self._before_turns.pop())
        self._sink.notice("undo", "Reverted the last turn: the stage and the conversation are as before it.")
        return True

    # ------------------------------------------------------------------ saving

    def _save_command(self, argument: str) -> None:
        first, _, rest = argument.partition(" ")
        overwrite = first == OVERWRITE_FLAG
        name = _unquoted(rest.strip() if overwrite else argument)
        self.save(Path(name) if name else None, overwrite=overwrite)

    def save(self, target: Path | None = None, *, overwrite: bool = False) -> bool:
        """``/save``: write to ``target``, else to the --save-as file, else back to the stage file.

        False when something was not saved: the target exists and may not be replaced, the
        write failed, or layers other than the root have edits (only the root is written).
        """
        destination = target if target is not None else self._save_as
        try:
            if destination is None:
                path = self._session.save()
            else:
                self._check_overwrite(destination, overwrite=overwrite or self._overwrite)
                path = self._session.export(destination)
                self._written[path] = _file_stamp(path)
                self._exported = (self._session.content_id(), path)
        except (SceneError, OSError) as error:
            self._sink.notice("error", f"lmchat: error: {error}")
            return False
        self._marks = [_Mark.ACCEPTED for _ in self._marks]
        self._unsaved.saved()
        self._sink.notice("saved", f"Saved the stage to {path}", path=str(path))
        return not self._report_sublayers()

    def _check_overwrite(self, target: Path, *, overwrite: bool) -> None:
        """Raise SceneError when ``target`` holds something that may not be replaced."""
        file = expand_user(target, SceneError).resolve()
        if overwrite or not file.is_file() or file.samefile(self._session.stage.path):
            return  # the stage itself refuses a stage file that changed on disk
        if self._written.get(file) != _file_stamp(file):
            raise SceneError(
                f"{file} already exists; replace it with {OVERWRITE_FLAG}, or choose another name"
            )

    def finish(self, code: int = EXIT_OK) -> int:
        """Save as the options say, at the end of a session that ended with ``code``.

        Returns the exit code of the run; a failed save replaces ``EXIT_INCOMPLETE``. Nothing
        is saved when ``code`` is an error or an interruption, or a cancelled turn left
        changes (see the module docstring).
        """
        wants_save = self._save_in_place or self._save_as is not None
        reason = "Ctrl-C ended the session" if code == EXIT_INTERRUPTED else "a turn failed"
        if self._has_partial_turn():
            reason = "the last turn was cancelled and not undone"
            if wants_save and code == EXIT_OK:
                code = EXIT_INTERRUPTED
        exported = self._exported_file()
        if code not in (EXIT_OK, EXIT_INCOMPLETE):
            if exported is None and (self._session.changed or self._save_as is not None):
                self._not_saved(f"The changes were not saved: {reason}.")
            return code
        if self._save_as is not None:
            return code if self.save(self._save_as) else EXIT_ERROR
        if self._save_in_place:
            if not self._session.changed:
                path = str(self._session.stage.path)
                self._sink.notice("info", f"No unsaved changes; {path} was not written.", path=path)
                return code
            return code if self.save() else EXIT_ERROR
        if self._session.changed and exported is None:
            self._not_saved("The changes were not saved (use /save, --save or --save-as to keep them).")
        return code

    def report_unsaved(self, reason: str) -> None:
        """Say how many changes are lost, because ``reason`` ended the session before its end.

        A ``run_python`` call that worked counts as one change, whatever it did.
        """
        if not self._session.changed or self._exported_file() is not None:
            return
        count = max(1, self._unsaved.count)  # code that failed, and could not be rolled back, is not counted
        with contextlib.suppress(OSError):  # the terminal can be gone
            self._not_saved(f"{changes_were(count)} not saved: {reason} ended the session.", changes=count)

    def _exported_file(self) -> Path | None:
        """The other file that already holds the stage as it is now, if any."""
        if self._exported is None or self._exported[0] != self._session.content_id():
            return None
        return self._exported[1]

    def _has_partial_turn(self) -> bool:
        """True when a cancelled turn left changes and no later turn or save accepted them."""
        for mark in reversed(self._marks):
            if mark is not _Mark.NEUTRAL:
                return mark is _Mark.PARTIAL
        return False

    def _report_sublayers(self) -> bool:
        """Warn about edits that saving does not write; True when there are any."""
        layers = self._session.unsaved_sublayers
        if layers:
            self._not_saved(
                "Not saved: edits made by run_python in other layers (only the root layer is written): "
                + ", ".join(layers)
            )
        return bool(layers)

    def _not_saved(self, message: str, **data: JsonValue) -> None:
        self._sink.notice("not_saved", message, path=str(self._session.stage.path), **data)

    def _prompt(self, text: str) -> None:
        self._prompt_stream.write(text)
        self._prompt_stream.flush()
