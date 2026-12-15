# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``CodeExecutor`` that runs approved code in the Kit process.

Not a sandbox: the code has every right the Kit process has. Globals hold ``omni``
and ``stage``; the code imports anything else itself. Owner: work piece (c), agent
and tools.

Behavior:
- The code runs synchronously on the calling (main) thread, inside
  ``kit.undo.atomic_undo_group``: the Kit commands it executes form one undo step.
- If the code raises, the commands it executed are undone, and the formatted
  exception (traceback trimmed to the user's code) goes to ``ExecutionOutcome.error``.
  ``SystemExit`` from ``sys.exit()`` is reported the same way, so the code cannot
  close Kit through it (``os._exit`` still can: this is not a sandbox).
- Only ``omni.kit.commands`` are undoable. Direct USD API edits (``attr.Set(...)``)
  bypass Kit's undo stack and are neither undone nor rolled back.
- ``print`` output is captured with ``contextlib.redirect_stdout``. ``sys.stdout`` is
  process-wide, so output written by other code during the run is captured too.
- A long-running or endless loop blocks Kit's main thread; there is no timeout for
  synchronous code.
"""

from __future__ import annotations

import builtins
import contextlib
import io
import time
import traceback
from types import TracebackType

import omni
import omni.usd

from ..tools.run_python import CodeExecutor, ExecutionOutcome
from .undo import atomic_undo_group

_FILENAME = "<run_python>"


def _format_error(exc: BaseException) -> str:
    """Format ``exc`` with the traceback trimmed to frames of the user's code."""
    tb: TracebackType | None = exc.__traceback__
    while tb is not None and tb.tb_frame.f_code.co_filename != _FILENAME:
        tb = tb.tb_next
    return "".join(traceback.format_exception(type(exc), exc, tb or exc.__traceback__)).rstrip()


class KitPythonExecutor(CodeExecutor):
    """Runs code on the main thread inside ``kit.undo.atomic_undo_group``."""

    def __init__(self, usd_context_name: str = "") -> None:
        self._context = omni.usd.get_context(usd_context_name)

    def execute(self, code: str) -> ExecutionOutcome:
        """See ``CodeExecutor.execute``."""
        start = time.perf_counter()
        try:
            compiled = compile(code, _FILENAME, "exec")
        except SyntaxError as exc:
            error = "".join(traceback.format_exception_only(type(exc), exc)).rstrip()
            return ExecutionOutcome("", error, time.perf_counter() - start)
        namespace: dict[str, object] = {
            "__name__": "__lm_chat_run_python__",
            "__builtins__": builtins,
            "omni": omni,
            "stage": self._context.get_stage(),
        }
        buffer = io.StringIO()
        error: str | None = None
        try:
            with contextlib.redirect_stdout(buffer), atomic_undo_group():
                exec(compiled, namespace)  # noqa: S102 - user-approved code; see the module docstring
        except (Exception, SystemExit) as exc:
            error = _format_error(exc)
        return ExecutionOutcome(buffer.getvalue(), error, time.perf_counter() - start)
