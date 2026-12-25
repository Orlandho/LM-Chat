# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``CodeExecutor`` for the CLI: approved code runs in this process, against the open stage.

Like Kit's executor, it is not a sandbox. The code runs with every right of the user who
started the CLI (files, network, subprocesses); every call is EXTERNAL, so the user
approves the exact code first. Without a terminal the call is denied, and the CLI offers
``run_python`` there only with ``--enable-run-python``.

Behavior:
- Globals: ``stage``, the open ``pxr.Usd.Stage``. The code imports pxr modules itself.
- The code runs synchronously on the calling thread; ``print`` output is captured.
- If the code raises anything (``sys.exit()``, ``exit()`` and ``quit()`` included), the
  stage's layers and edit target are put back as they were before the run, so a failed
  run leaves no edits in memory. Files the code wrote stay written. A run that succeeds
  is reverted with the rest of its turn by the session's undo.
- There is no timeout. While the code runs on the main thread, Ctrl-C raises
  ``KeyboardInterrupt`` inside it (the event loop, which normally handles Ctrl-C, is
  blocked until the code returns); the run then fails and is rolled back. Ctrl-C is
  then handed to the handler that was installed before, so the CLI cancels the turn.
  SIGTERM and SIGHUP stop the code in the same way, if the host handles them.
"""

from __future__ import annotations

import builtins
import contextlib
import io
import signal
import threading
import time
import traceback
from collections.abc import Generator
from types import FrameType, TracebackType
from typing import NoReturn, Protocol

from ..domain.errors import SceneError
from ..scene.session_argument import without_session_argument
from ..scene.stopping import stop_signals
from ..tools.run_python import PHYSICS_CODE, CodeExecutor, ExecutionOutcome, PythonHost
from .terminal import clean

_FILENAME = "<run_python>"

ANIMATION_CODE = """\
from pxr import UsdGeom
stage.SetTimeCodesPerSecond(24)
stage.SetEndTimeCode(48)
door = UsdGeom.XformCommonAPI(stage.GetPrimAtPath("/World/Door"))
door.SetRotate((0, 0, 0), time=0)
door.SetRotate((0, 90, 0), time=48)
"""
"""An example for the model, as those of ``tools.run_python``. In Kit it would fail: its commands write the
rotation with another precision, which this class of USD does not take.
"""

CLI_PYTHON_HOST = PythonHost(
    description="Run Python in the LM-Chat command-line process, with the full rights of that process "
    "and of the user who started it (it is not sandboxed). The user reviews and approves the exact "
    "code before every run. Global: stage, the open pxr Usd.Stage (usd-core); import pxr modules "
    "yourself. Output is what the code prints. If the code raises, its stage changes are rolled "
    "back. Only edits to the root layer can be saved. Prefer apply_scene_ops for scene edits; use "
    "this only for what the typed tools cannot do. Examples that work here, with your own paths; both play "
    f"in Omniverse and not here.\nAnimation:\n{ANIMATION_CODE}Physics:\n{PHYSICS_CODE}",
    code_help="Python source. Global: stage (the open pxr Usd.Stage). print() output is returned.",
    preview_title="Python code to run in the LM-Chat CLI process (your user's full rights, not sandboxed):",
    process="LM-Chat",
    show_code=clean,  # a terminal can show a lone carriage return as the line break it is
)


class PythonStage(Protocol):
    """What the executor needs from the stage: the pxr stage and a way to roll back."""

    @property
    def usd_stage(self) -> object:
        """The ``pxr.Usd.Stage`` the code sees as ``stage``."""
        ...

    def checkpoint(self) -> str:
        """A copy of the stage's edits."""
        ...

    def restore(self, checkpoint: str) -> None:
        """Put the stage back to ``checkpoint``. Raises SceneError."""
        ...


def _contained_exit(status: object = None, /) -> NoReturn:
    """``exit``/``quit`` without closing ``sys.stdin`` (the builtins from ``site`` close it)."""
    raise SystemExit(status)


@contextlib.contextmanager
def _signals_interrupt() -> Generator[None]:
    """While the block runs on the main thread, SIGINT raises ``KeyboardInterrupt`` in it.

    So do the stop signals that the host handles. The others keep their default action.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    interrupted: list[int] = []

    def interrupt(signum: int, frame: FrameType | None) -> None:
        interrupted.append(signum)
        signal.default_int_handler(signum, frame)

    stops = [number for number in stop_signals() if callable(signal.getsignal(number))]
    previous = {number: signal.signal(number, interrupt) for number in (signal.SIGINT, *stops)}
    try:
        yield
    finally:
        for number, old in previous.items():
            signal.signal(number, old if old is not None else signal.default_int_handler)
        for number, old in previous.items():
            # The default handler would raise here; the KeyboardInterrupt in the code is enough then.
            if number in interrupted and callable(old) and old is not signal.default_int_handler:
                old(number, None)


def _format_error(exc: BaseException) -> str:
    """Format ``exc`` with the traceback trimmed to frames of the user's code."""
    tb: TracebackType | None = exc.__traceback__
    while tb is not None and tb.tb_frame.f_code.co_filename != _FILENAME:
        tb = tb.tb_next
    text = "".join(traceback.format_exception(type(exc), exc, tb or exc.__traceback__)).rstrip()
    return without_session_argument(text)


class StagePythonExecutor(CodeExecutor):
    """Runs approved code in this process with ``stage`` bound to the open usd-core stage."""

    def __init__(self, stage: PythonStage) -> None:
        self._stage = stage

    def execute(self, code: str) -> ExecutionOutcome:
        """See ``CodeExecutor.execute``. A failed run is rolled back."""
        start = time.perf_counter()
        try:
            compiled = compile(code, _FILENAME, "exec")
        except SyntaxError as exc:
            error = "".join(traceback.format_exception_only(type(exc), exc)).rstrip()
            return ExecutionOutcome("", error, time.perf_counter() - start)
        before = self._stage.checkpoint()
        namespace: dict[str, object] = {
            "__name__": "__lm_chat_run_python__",
            "__builtins__": builtins,
            "stage": self._stage.usd_stage,
            "exit": _contained_exit,
            "quit": _contained_exit,
        }
        buffer = io.StringIO()
        error: str | None = None
        try:
            with _signals_interrupt(), contextlib.redirect_stdout(buffer):
                exec(compiled, namespace)  # noqa: S102 - user-approved code; see the module docstring
        except BaseException as exc:  # also SystemExit, KeyboardInterrupt and asyncio.CancelledError
            error = f"{_format_error(exc)}\n{self._roll_back(before)}"
        return ExecutionOutcome(buffer.getvalue(), error, time.perf_counter() - start)

    def _roll_back(self, before: str) -> str:
        try:
            self._stage.restore(before)
        except SceneError as exc:
            return f"The rollback FAILED ({exc}); the stage may be partly changed."
        return "The stage was rolled back to how it was before the run (files the code wrote are not)."
