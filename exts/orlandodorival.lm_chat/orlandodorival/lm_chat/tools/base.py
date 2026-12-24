# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Tool port."""

from __future__ import annotations

from typing import Protocol

from ..domain.tools import ToolSpec
from ..domain.values import JsonObject


class Tool(Protocol):
    """A capability the model can call.

    ``ToolExecutor``, not the tool, enforces approval: READ tools run directly; WRITE
    and EXTERNAL tools run only after ``ApprovalGate`` approves the call. No other code
    calls these methods.
    """

    @property
    def spec(self) -> ToolSpec:
        """Name, description, parameters schema and effect."""
        ...

    def preview(self, arguments: JsonObject) -> str:
        """Describe what ``run`` would do with ``arguments``, for the approval dialog.

        Must not change anything. ``run_python`` returns the code itself.

        Raises:
            ToolArgumentError: the arguments are invalid (counts as a repair).
            ToolExecutionError: the call is valid but refused before asking the user, for
                example because it is too long to show (does not count as a repair).
        """
        ...

    def must_ask(self, arguments: JsonObject) -> str:
        """Say why the user must be asked about ``arguments`` even after approving WRITE calls in advance.

        Empty when there is no such reason, as this default says. The text goes in the approval
        dialog, so it quotes nothing from ``arguments``. Raises as ``preview`` does.
        """
        return ""

    async def run(self, arguments: JsonObject) -> str:
        """Execute the tool and return the text sent back to the model.

        Raises:
            ToolArgumentError: the arguments are invalid (counts as a repair).
            ToolExecutionError: the tool failed for an expected reason.
        """
        ...
