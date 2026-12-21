# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Terminal pieces of the CLI: text cleaning, a line reader and the approval gate.

Text that comes from the model, the stage or a tool is printed through ``clean``: line
breaks look like line breaks (Python also ends a line at a lone carriage return), and
control, bidirectional and invisible characters are written as escapes. So the text
cannot move the cursor, recolor the screen or fake an approval prompt, and the user
approves exactly the code that runs. Nothing is dropped.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import unicodedata
from collections.abc import Callable
from enum import StrEnum
from typing import TextIO

from ..agent.approval import ApprovalDecision, ApprovalGate, ApprovalRequest
from ..domain.tools import ToolEffect

# Local on purpose: LMCHAT-20 adds ``tools/_text.py`` with the same rule; swap it in once merged.
_HIDDEN_CATEGORIES = frozenset({"Cc", "Cf", "Co", "Cs", "Zl", "Zp"})
_BLANK_CHARS = frozenset("\u034f\u115f\u1160\u17b4\u17b5\u2800\u3164\uffa0")
_VARIATION_SELECTORS = ((0xFE00, 0xFE0F), (0xE0100, 0xE01EF))
_EMOJI_JOINERS = frozenset("\u200d\ufe0e\ufe0f")
_BMP_MAX = 0xFFFF
_SHORT_LIMIT = 160

_EFFECT_NOTES: dict[ToolEffect, str] = {
    ToolEffect.WRITE: "changes the stage in memory; the file is written only when you save",
    ToolEffect.EXTERNAL: "acts outside the stage (run_python or an MCP server); its output is untrusted",
}


def _is_hidden(char: str) -> bool:
    """True when ``char`` shows as nothing, or changes how the text around it is drawn."""
    if char in "\t\n":
        return False
    code = ord(char)
    return (
        unicodedata.category(char) in _HIDDEN_CATEGORIES
        or char in _BLANK_CHARS
        or any(low <= code <= high for low, high in _VARIATION_SELECTORS)
    )


def _escape(char: str) -> str:
    code = ord(char)
    return f"\\u{code:04x}" if code <= _BMP_MAX else f"\\U{code:08x}"


def clean(text: str, *, emoji: bool = False) -> str:
    """``text`` safe to print, with nothing dropped.

    CRLF and a lone carriage return become line breaks; every other control, bidirectional
    or invisible character becomes an escape with its code point; tabs are kept. ``emoji``
    lets the joiners and variation selectors of emoji through, for the assistant's prose.
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n")
    return "".join(
        _escape(char) if _is_hidden(char) and not (emoji and char in _EMOJI_JOINERS) else char
        for char in lines
    )


def short(text: str, limit: int = _SHORT_LIMIT) -> str:
    """``text`` on one line, whitespace collapsed, cut to ``limit`` characters."""
    flat = " ".join(clean(text).split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def _resolve(future: asyncio.Future[str | None], value: str | None) -> None:
    if not future.done():
        future.set_result(value)


class LineReader:
    """Reads lines from ``stream`` on a daemon thread, so waiting never blocks the event loop.

    The event loop stays free to handle Ctrl-C while the user types. A read that is
    cancelled keeps waiting, and its line goes to the next ``readline``. The thread is a
    daemon, so a read still waiting at exit does not keep the process alive.
    """

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        self._pending: asyncio.Future[str | None] | None = None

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
    """How the CLI answers WRITE and EXTERNAL calls."""

    ASK = "ask"
    """Ask y/N on the terminal; deny every call when stdin is not a terminal."""
    APPROVE_WRITES = "approve-writes"
    """Approve WRITE calls without asking (a session opt-in); EXTERNAL calls as with ASK."""
    DENY_ALL = "deny-all"
    """Deny every WRITE and EXTERNAL call without asking (a read-only run)."""


DecisionListener = Callable[[ApprovalRequest, ApprovalDecision, str], None]
"""Called with each request, its decision and who decided: ``user``, ``policy``,
``session`` (an earlier "a" answer) or ``no_terminal``."""


class TerminalApprovalGate(ApprovalGate):
    """Asks y/N on the terminal for each WRITE and EXTERNAL call.

    Rules (see ``agent.approval.ApprovalGate``):
        - The prompt shows the tool name, its effect and the ``Tool.preview`` summary.
        - ``ApprovalPolicy.APPROVE_WRITES``, or the answer "a", approves WRITE calls for
          the rest of the session. EXTERNAL calls are never approved without asking.
        - When stdin is not a terminal there is nobody to ask: those calls are AUTO_DENIED.
        - ``ApprovalPolicy.DENY_ALL`` answers AUTO_DENIED to every call, without asking.
        - Any answer other than y/yes (or a/all for WRITE), and the end of the input,
          count as DENIED.
    """

    def __init__(
        self,
        reader: LineReader,
        out: TextIO,
        *,
        interactive: bool,
        policy: ApprovalPolicy = ApprovalPolicy.ASK,
        on_decision: DecisionListener | None = None,
    ) -> None:
        self._reader = reader
        self._out = out
        self._interactive = interactive
        self._policy = policy
        self._approve_writes = policy is ApprovalPolicy.APPROVE_WRITES
        self._on_decision = on_decision
        self._lock = asyncio.Lock()

    @property
    def policy(self) -> ApprovalPolicy:
        """The policy given at start-up."""
        return self._policy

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
        write = request.effect is ToolEffect.WRITE
        self._show(request)
        if self._policy is ApprovalPolicy.DENY_ALL:
            self._say("  [denied: --deny-all]\n")
            return ApprovalDecision.AUTO_DENIED, "policy"
        if write and self._approve_writes:
            source = "policy" if self._policy is ApprovalPolicy.APPROVE_WRITES else "session"
            self._say("  [approved: stage changes are approved for this session]\n")
            return ApprovalDecision.APPROVED, source
        if not self._interactive:
            hint = (
                "pass --approve-writes to allow stage changes" if write else "EXTERNAL calls need a terminal"
            )
            self._say(f"  [denied: stdin is not a terminal; {hint}]\n")
            return ApprovalDecision.AUTO_DENIED, "no_terminal"
        choices = "[y]es / [N]o / [a]ll stage changes this session" if write else "[y]es / [N]o"
        self._say(f"Approve? {choices}: ")
        answer = (await self._reader.readline() or "").strip().lower()
        if answer in ("y", "yes"):
            return ApprovalDecision.APPROVED, "user"
        if write and answer in ("a", "all"):
            self._approve_writes = True
            return ApprovalDecision.APPROVED, "user"
        self._say("  [denied]\n")
        return ApprovalDecision.DENIED, "user"

    def _show(self, request: ApprovalRequest) -> None:
        effect = request.effect
        lines = [f"\n[approval] {clean(request.tool_name)} ({effect.value.upper()}): {_EFFECT_NOTES[effect]}"]
        lines.extend(f"  {line}" for line in clean(request.summary).split("\n"))
        self._say("\n".join(lines) + "\n")

    def _say(self, text: str) -> None:
        self._out.write(text)
        self._out.flush()
