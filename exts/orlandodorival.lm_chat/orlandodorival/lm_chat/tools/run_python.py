# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``run_python``: user-approved Python executed in the Kit process.

This is trusted code with the full rights of the Kit process. It is not a sandbox.
Its effect is EXTERNAL, so every call asks the user, and its output is untrusted.
``lint`` is a usability check shown in the approval dialog, not a security control.

Owner: work piece (c), agent and tools.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ..domain.tools import ToolSpec
from ..domain.values import JsonObject
from .base import Tool


@dataclass(frozen=True, slots=True)
class ExecutionOutcome:
    """Result of one code execution. ``error`` is a formatted exception, or None."""

    stdout: str
    error: str | None
    duration_s: float


class CodeExecutor(Protocol):
    """Runs code where the stage lives. The Kit implementation is in ``kit/``."""

    def execute(self, code: str) -> ExecutionOutcome:
        """Run ``code`` synchronously on the main thread as one undo step.

        Exceptions raised by ``code`` are reported in ``ExecutionOutcome.error``.
        """
        ...


def lint(code: str) -> tuple[str, ...]:
    """Return warnings about ``code`` (syntax errors, risky calls) for the dialog."""
    raise NotImplementedError("work piece (c)")


class RunPythonTool(Tool):
    """EXTERNAL tool ``run_python`` with a single ``code`` string argument."""

    def __init__(self, executor: CodeExecutor) -> None:
        self._executor = executor

    @property
    def spec(self) -> ToolSpec:
        """See ``Tool.spec``."""
        raise NotImplementedError("work piece (c)")

    def preview(self, arguments: JsonObject) -> str:
        """See ``Tool.preview``. Returns the code and lint warnings."""
        raise NotImplementedError("work piece (c)")

    async def run(self, arguments: JsonObject) -> str:
        """See ``Tool.run``."""
        raise NotImplementedError("work piece (c)")
