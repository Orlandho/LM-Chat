# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Terminal pieces of the CLI: text cleaning, a line reader and the approval gate.

Text that comes from the model, the stage or a tool is printed through ``clean``: line
breaks look like line breaks (Python also ends a line at a lone carriage return), and
control, bidirectional and invisible characters are written as escapes. So the text
cannot move the cursor or recolor the screen, and the user approves exactly the code
that runs. Nothing is dropped. A long text can still look like the end of a question, so
the line that asks names the tool. Only what is typed after that line answers it.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
import select
import sys
import threading
from collections.abc import Callable
from enum import StrEnum
from typing import TextIO

from ..agent.approval import (
    ApprovalDecision,
    ApprovalGate,
    ApprovalRequest,
    DecidedBy,
    SessionApproval,
    StageChanges,
)
from ..domain.tools import ToolEffect
from ..tools._text import reveal_hidden
from ..tools.scene_ops import PLAY_TOOL

_EMOJI_JOINERS = re.compile("([\u200d\ufe0e\ufe0f])")
_SHORT_LIMIT = 160
_QUIET_S = 0.1
_LOOKS = 20
"""How long nothing must come in before a question, and how many times to look in that time.

A long paste reaches the terminal in parts, on macOS of about a kilobyte."""

_EFFECT_NOTES: dict[ToolEffect, str] = {
    ToolEffect.WRITE: "changes the stage in memory; the file is written only when you save",
    ToolEffect.EXTERNAL: "acts outside the stage (run_python or an MCP server); its output is untrusted",
}
_NOTES = {PLAY_TOOL: "plays the scene and stops it; the stage is as before afterwards"}


def clean(text: str, *, emoji: bool = False) -> str:
    """``text`` safe to print, with nothing dropped.

    CRLF and a lone carriage return become line breaks; every other hidden character (the
    table in ``tools/_text.py``) becomes an escape; tabs are kept. ``emoji`` lets the
    joiners and variation selectors of emoji through, for the assistant's prose. Escapes
    are plain ASCII, so cleaning a text again changes nothing.
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n")
    if not emoji:
        return reveal_hidden(lines)
    parts = _EMOJI_JOINERS.split(lines)  # the joiners are the odd items
    return "".join(part if index % 2 else reveal_hidden(part) for index, part in enumerate(parts))


def short(text: str, limit: int = _SHORT_LIMIT) -> str:
    """``text`` on one line, whitespace collapsed, cut to ``limit`` characters."""
    flat = " ".join(clean(text).split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def _resolve(future: asyncio.Future[str | None], value: str | None) -> None:
    if not future.done():
        future.set_result(value)


def _drop_typed(terminal: int) -> bool:
    """Drop what waits in the ``terminal``, the file descriptor of the input. True if there was any."""
    if sys.platform == "win32":
        import msvcrt  # noqa: PLC0415 - each system has only one of the two

        any_key = msvcrt.kbhit()
        while msvcrt.kbhit():
            msvcrt.getwch()
        return any_key
    import termios  # noqa: PLC0415

    any_line = bool(select.select([terminal], [], [], 0)[0])
    try:
        termios.tcflush(terminal, termios.TCIFLUSH)
    except termios.error:  # the terminal is gone, and would look as if something waited for ever
        return False
    return any_line


class LineReader:
    """Reads lines from ``stream`` on a daemon thread, so waiting never blocks the event loop.

    The event loop stays free to handle Ctrl-C while the user types. A read that is
    cancelled keeps waiting, and its line goes to the next ``readline``. The thread is a
    daemon, so a read still waiting at exit does not keep the process alive.
    """

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        self._pending: asyncio.Future[str | None] | None = None

    async def forget_typed(self) -> None:
        """Drop the lines that the user typed or pasted before now and nobody read yet.

        They are no answer to a question that was not there. It waits for the end of a paste. A stream that is
        not a terminal keeps its lines, except one that was read for a question that is gone.
        """
        with contextlib.suppress(OSError, ValueError):
            if self._stream.isatty():
                terminal = self._stream.fileno()
                quiet = 0
                while quiet < _LOOKS:
                    quiet = 0 if _drop_typed(terminal) else quiet + 1
                    await asyncio.sleep(_QUIET_S / _LOOKS)
                _drop_typed(terminal)
        if self._pending is not None and self._pending.done():
            self._pending = None

    async def readline(self) -> str | None:
        """The next line without its line ending; None at the end of the input."""
        pending = self._pending
        if pending is None:
            loop = asyncio.get_running_loop()
            pending = loop.create_future()
            self._pending = pending
            thread = threading.Thread(
                target=self._read, args=(loop, pending), name="lmchat-stdin", daemon=True
            )
            thread.start()
        line = await asyncio.shield(pending)
        self._pending = None
        return line

    def _read(self, loop: asyncio.AbstractEventLoop, future: asyncio.Future[str | None]) -> None:
        try:
            line = self._stream.readline()
        except (OSError, ValueError):  # stream closed or not readable
            line = ""
        value = line.rstrip("\r\n") if line else None
        with contextlib.suppress(RuntimeError):  # the event loop closed while this thread waited
            loop.call_soon_threadsafe(_resolve, future, value)


class ApprovalPolicy(StrEnum):
    """How the CLI answers WRITE and EXTERNAL calls, as an option of the command line says it."""

    ASK = "ask"
    """Ask y/N on the terminal; deny every call when stdin or stderr is not a terminal."""
    APPROVE_WRITES = "approve-writes"
    """Approve WRITE calls without asking (a session opt-in); EXTERNAL calls as with ASK."""
    DENY_ALL = "deny-all"
    """Deny every WRITE and EXTERNAL call without asking (a read-only run)."""


DecisionListener = Callable[[ApprovalRequest, ApprovalDecision, str], None]
"""Called with each request, its decision and who decided: ``user``, ``policy`` (an option, or
``stage_changes`` of the settings), ``session`` (an earlier "a" answer) or ``no_terminal``."""


class TerminalApprovalGate(ApprovalGate):
    """Asks y/N on the terminal for each WRITE and EXTERNAL call.

    Rules (see ``agent.approval.ApprovalGate``):
        - The prompt shows the tool name, its effect and ``ApprovalRequest.text``: the ``Tool.preview``
          summary, or the changes with what there is now.
        - ``ApprovalPolicy.APPROVE_WRITES``, or the answer "a", approves WRITE calls for
          the rest of the session, also those with a ``must_ask`` reason: there may be
          nobody to ask. EXTERNAL calls are never approved without asking.
        - When stdin or stderr is not a terminal there is nobody to ask, or nobody sees the question:
          those calls are AUTO_DENIED.
        - A line that was typed before the question does not answer it.
        - ``ApprovalPolicy.DENY_ALL`` answers AUTO_DENIED to every call, without asking.
        - ``stage_changes`` is that setting, and counts with ``ApprovalPolicy.ASK``. It gives less than
          the option: its APPROVE_WRITES covers what the approval for the session covers in the
          window (``SessionApproval``). A WRITE call with a ``must_ask`` reason is asked about, with no
          answer "a", and refused where there is no terminal. Its DENY_ALL is that of the option.
        - The setting can change during the session (``follow``). When it allows less than before, an
          earlier answer "a" does not count any more either. No setting changes what the option says.
        - Any answer other than y/yes (or a/all where it is offered), and the end of the
          input, count as DENIED.
    """

    def __init__(
        self,
        reader: LineReader,
        out: TextIO,
        *,
        interactive: bool,
        policy: ApprovalPolicy = ApprovalPolicy.ASK,
        stage_changes: StageChanges = StageChanges.ASK,
        on_decision: DecisionListener | None = None,
    ) -> None:
        self._reader = reader
        self._out = out
        self._interactive = interactive
        self._policy = policy
        self._approve_writes = policy is ApprovalPolicy.APPROVE_WRITES
        self._setting = SessionApproval()  # one stage and one chat, so only the setting can say something
        self._setting.follow(stage_changes if policy is ApprovalPolicy.ASK else StageChanges.ASK)
        self._on_decision = on_decision
        self._lock = asyncio.Lock()

    @property
    def policy(self) -> ApprovalPolicy:
        """The policy given at start-up."""
        return self._policy

    @property
    def stage_changes(self) -> StageChanges:
        """The setting in use. ASK with another policy than ``ApprovalPolicy.ASK``."""
        return self._setting.rule

    def follow(self, stage_changes: StageChanges) -> None:
        """Do what the setting says from now on. It says nothing against an option (``policy``)."""
        if self._policy is not ApprovalPolicy.ASK:
            return
        if self._setting.rule.allows_more_than(stage_changes):
            self._approve_writes = False
        self._setting.follow(stage_changes)

    @property
    def interactive(self) -> bool:
        """True when the gate can ask on a terminal."""
        return self._interactive

    async def request(self, request: ApprovalRequest) -> ApprovalDecision:
        """See ``ApprovalGate.request``. Prompts are shown one at a time."""
        async with self._lock:
            decision, source = await self._decide(request)
        if self._on_decision is not None:
            self._on_decision(request, decision, source)
        return decision

    async def _decide(self, request: ApprovalRequest) -> tuple[ApprovalDecision, str]:
        self._show(request)
        return self._decide_in_advance(request) or await self._ask(request)

    def _decide_in_advance(self, request: ApprovalRequest) -> tuple[ApprovalDecision, str] | None:
        """What an option, an earlier "a" or the setting says about ``request``. None: ask the user."""
        if self._policy is ApprovalPolicy.DENY_ALL:
            request.tell(DecidedBy.OPTION_DENY_ALL)
            self._say("  [denied: --deny-all]\n")
            return ApprovalDecision.AUTO_DENIED, "policy"
        if request.effect is ToolEffect.WRITE and self._approve_writes:
            by_option = self._policy is ApprovalPolicy.APPROVE_WRITES
            request.tell(DecidedBy.OPTION_APPROVE_WRITES if by_option else DecidedBy.SESSION)
            source = "policy" if by_option else "session"
            self._say("  [approved: stage changes are approved for this session]\n")
            return ApprovalDecision.APPROVED, source
        decision = self._setting.decide(request)
        if decision is None:
            return None
        verb = "approved" if decision is ApprovalDecision.APPROVED else "denied"
        self._say(f"  [{verb}: stage_changes in the settings file]\n")
        return decision, "policy"

    async def _ask(self, request: ApprovalRequest) -> tuple[ApprovalDecision, str]:
        write = request.effect is ToolEffect.WRITE
        why = self._setting.why_ask(request)
        if why:
            self._say(f"  Stage changes run without asking, but this one always asks: {short(why)}.\n")
        if not self._interactive:
            request.tell(DecidedBy.NO_TERMINAL)
            hint = (
                "pass --approve-writes to allow stage changes" if write else "EXTERNAL calls need a terminal"
            )
            self._say(f"  [denied: stdin or stderr is not a terminal; {hint}]\n")
            return ApprovalDecision.AUTO_DENIED, "no_terminal"
        offers_all = write and not why
        choices = "[y]es / [N]o / [a]ll stage changes this session" if offers_all else "[y]es / [N]o"
        await self._reader.forget_typed()
        self._say(f"Approve {short(request.tool_name)}? {choices}: ")
        line = await self._reader.readline()
        request.tell(DecidedBy.NOBODY if line is None else DecidedBy.USER)
        answer = (line or "").strip().lower()
        if answer in ("y", "yes"):
            return ApprovalDecision.APPROVED, "user"
        if offers_all and answer in ("a", "all"):
            self._approve_writes = True
            return ApprovalDecision.APPROVED, "user"
        self._say("  [denied]\n")
        return ApprovalDecision.DENIED, "user"

    def _show(self, request: ApprovalRequest) -> None:
        effect = request.effect
        note = _NOTES.get(request.tool_name) or _EFFECT_NOTES[effect]
        lines = [f"\n[approval] {clean(request.tool_name)} ({effect.value.upper()}): {note}"]
        lines.extend(f"  {line}" for line in clean(request.text()).split("\n"))
        self._say("\n".join(lines) + "\n")

    def _say(self, text: str) -> None:
        self._out.write(text)
        self._out.flush()
