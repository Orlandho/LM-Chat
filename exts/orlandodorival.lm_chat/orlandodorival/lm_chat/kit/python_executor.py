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
  The error says so if they could not be undone, such as after more commands than Kit's
  undo stack holds.
- In a Kit version without undo groups the code does not run.
- ``sys.exit()``, ``exit()`` and ``quit()`` are reported the same way and do not close
  Kit. With ``/app/fastShutdown`` on, Kit replaces ``sys.exit`` with a function that
  calls ``omni.kit.app.get_app().post_quit()`` before raising ``SystemExit`` (Kit SDK
  ``kernel/py/omni/kit/app/_impl/__init__.py``); catching ``SystemExit`` does not undo
  that posted quit. So, during the run only, ``sys.exit`` is swapped for a function
  that raises ``SystemExit`` and posts nothing, and the globals shadow the ``exit`` and
  ``quit`` builtins (which would also close ``sys.stdin``). Code that calls
  ``post_quit()`` or ``os._exit()`` itself still ends Kit: this is not a sandbox.
- Only ``omni.kit.commands`` are undoable. Direct USD API edits (``attr.Set(...)``)
  bypass Kit's undo stack and are neither undone nor rolled back.
- ``print`` output is captured with ``contextlib.redirect_stdout``. ``sys.stdout`` is
  process-wide, so output written by other code during the run is captured too.
- ``stage`` is the stage open when the code runs. The agent loop makes sure that it is the
  one of the turn (``ToolSpec.on_stage``). If the code opens another one before it ends, that
  one becomes the turn's. Code that calls ``app.update()`` lets the user act meanwhile, so a
  stage that the user opens then passes for the code's; its next edit still asks.
- A long-running or endless loop blocks Kit's main thread; there is no timeout for
  synchronous code.
"""

from __future__ import annotations

import builtins
import contextlib
import io
import sys
import time
import traceback
from types import TracebackType
from typing import NoReturn

import omni
import omni.usd

from ..domain.errors import SceneUnsupportedError, ToolExecutionError
from ..tools.run_python import CodeExecutor, ExecutionOutcome
from .undo import AtomicUndoGroup, last_undo_entry

_FILENAME = "<run_python>"


def _contained_exit(status: object = None, /) -> NoReturn:
    """``sys.exit`` without Kit's ``post_quit``: only raises ``SystemExit``."""
    raise SystemExit(status)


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
            last_undo_entry()
        except SceneUnsupportedError as exc:
            raise ToolExecutionError(f"the code did not run: {exc}") from exc
        try:
            compiled = compile(code, _FILENAME, "exec", dont_inherit=True)
        except SyntaxError as exc:
            error = "".join(traceback.format_exception_only(type(exc), exc)).rstrip()
            return ExecutionOutcome("", error, time.perf_counter() - start)
        namespace: dict[str, object] = {
            "__name__": "__lm_chat_run_python__",
            "__builtins__": builtins,
            "omni": omni,
            "stage": self._context.get_stage(),
            "exit": _contained_exit,
            "quit": _contained_exit,
        }
        buffer = io.StringIO()
        error: str | None = None
        group = AtomicUndoGroup()
        kit_exit = sys.exit
        sys.exit = _contained_exit
        try:
            with contextlib.redirect_stdout(buffer), group:
                exec(compiled, namespace)  # noqa: S102 - user-approved code; see the module docstring
        except (Exception, SystemExit) as exc:
            error = _format_error(exc)
            if group.rolled_back is False:
                error += "\nthe rollback FAILED, so the stage may be partly changed; ask the user to check it"
        finally:
            sys.exit = kit_exit
        return ExecutionOutcome(buffer.getvalue(), error, time.perf_counter() - start)
