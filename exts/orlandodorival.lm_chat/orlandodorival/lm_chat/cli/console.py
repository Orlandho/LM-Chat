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
asked for a half-finished turn on disk. An explicit ``/save`` always saves.
"""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine, Sequence
from enum import Enum
from pathlib import Path
from typing import Any, TextIO, TypeVar

from ..agent.events import TurnEndReason
from ..domain.errors import LMChatError, SceneError
from .output import EventSink
from .session import StageSession
from .terminal import LineReader

T = TypeVar("T")

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_INTERRUPTED = 130

HELP_TEXT = """\
Commands:
  /undo         revert the last turn: the stage and the conversation (repeatable)
  /save [FILE]  write the stage to FILE, else to the --save-as file, else back to the stage file
  /help         show this help
  /quit         end the session (also Ctrl-D, or Ctrl-Z then Enter on Windows)
Ctrl-C cancels a running turn; at the prompt it ends the session without saving."""


class TurnOutcome(Enum):
    """How a turn ended, from the CLI's point of view."""

    ANSWERED = "answered"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


class _Interrupted(Exception):
    """The guarded task was cancelled by Ctrl-C (not the session itself)."""


class _Mark(Enum):
    """What a turn means for saving at the end."""

    ACCEPTED = "accepted"  # answered, or saved by the user since
    PARTIAL = "partial"  # cancelled after it changed the stage
    NEUTRAL = "neutral"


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
    ) -> None:
        self._session = session
        self._reader = reader
        self._sink = sink
        self._prompt_stream = prompt_stream
        self._save_in_place = save_in_place
        self._save_as = save_as
        self._current: asyncio.Future[Any] | None = None
        self._cancel_sent: asyncio.Future[Any] | None = None
        self._marks: list[_Mark] = []  # one per turn that was not undone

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

    async def turn(self, text: str) -> TurnOutcome:
        """Run one turn for ``text``; the sink prints it as it goes."""
        self._marks.append(_Mark.NEUTRAL)
        try:
            finished = await self._guarded(self._session.ask(text, self._sink.handle))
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
        return TurnOutcome.ANSWERED

    async def run_prompts(self, prompts: Sequence[str]) -> int:
        """Run one turn per prompt, in order; stop at the first that fails or is cancelled."""
        for prompt in prompts:
            outcome = await self.turn(prompt)
            if outcome is TurnOutcome.INTERRUPTED:
                return EXIT_INTERRUPTED
            if outcome is TurnOutcome.FAILED:
                return EXIT_ERROR
        return EXIT_OK

    async def repl(self) -> int:
        """Read prompts until /quit or the end of the input (0), or Ctrl-C at the prompt (130)."""
        while True:
            self._prompt("\nyou> ")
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
            self.save(Path(argument.strip()) if argument.strip() else None)
        elif command == "/help":
            self._sink.notice("info", HELP_TEXT)
        else:
            self._sink.notice("info", f"Unknown command {command}. Type /help.")
        return True

    def undo(self) -> bool:
        """Revert the last turn (stage and conversation); False when there is nothing to undo."""
        try:
            undone = self._session.undo()
        except SceneError as error:
            self._sink.notice("error", f"Undo failed: {error}")
            return False
        if not undone:
            self._sink.notice("info", "Nothing to undo.")
            return False
        if self._marks:
            self._marks.pop()
        self._sink.notice("undo", "Reverted the last turn: the stage and the conversation are as before it.")
        return True

    # ------------------------------------------------------------------ saving

    def save(self, target: Path | None = None) -> bool:
        """``/save``: write to ``target``, else to the --save-as file, else back to the stage file.

        False when something was not saved: the write failed, or layers other than the
        root have edits (only the root layer is written).
        """
        destination = target if target is not None else self._save_as
        try:
            path = self._session.save() if destination is None else self._session.export(destination)
        except SceneError as error:
            self._sink.notice("error", f"lmchat: error: {error}")
            return False
        self._marks = [_Mark.ACCEPTED for _ in self._marks]
        self._sink.notice("saved", f"Saved the stage to {path}", path=str(path))
        return not self._report_sublayers()

    def finish(self, code: int = EXIT_OK) -> int:
        """Save as the options say, at the end of a session that ended with ``code``.

        Returns the exit code of the run. Nothing is saved when ``code`` is not 0 or a
        cancelled turn left changes (see the module docstring).
        """
        wants_save = self._save_in_place or self._save_as is not None
        reason = "Ctrl-C ended the session" if code == EXIT_INTERRUPTED else "a turn failed"
        if self._has_partial_turn():
            reason = "the last turn was cancelled and not undone"
            if wants_save and code == EXIT_OK:
                code = EXIT_INTERRUPTED
        if code != EXIT_OK:
            if self._session.changed or self._save_as is not None:
                self._not_saved(f"The changes were not saved: {reason}.")
            return code
        if self._save_as is not None:
            return EXIT_OK if self.save(self._save_as) else EXIT_ERROR
        if self._save_in_place:
            if not self._session.changed:
                path = str(self._session.stage.path)
                self._sink.notice("info", f"No unsaved changes; {path} was not written.", path=path)
                return EXIT_OK
            return EXIT_OK if self.save() else EXIT_ERROR
        if self._session.changed:
            self._not_saved("The changes were not saved (use /save, --save or --save-as to keep them).")
        return EXIT_OK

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

    def _not_saved(self, message: str) -> None:
        self._sink.notice("not_saved", message, path=str(self._session.stage.path))

    def _prompt(self, text: str) -> None:
        self._prompt_stream.write(text)
        self._prompt_stream.flush()
