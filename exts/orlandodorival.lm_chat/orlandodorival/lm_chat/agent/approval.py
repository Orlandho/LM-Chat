# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Approval port: the user decides on WRITE and EXTERNAL tool calls."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from ..domain.tools import ToolEffect


class ApprovalDecision(StrEnum):
    """User answer to an approval request."""

    APPROVED = "approved"
    DENIED = "denied"


@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    """One tool call waiting for the user.

    ``summary`` is ``Tool.preview`` output; ``arguments_json`` is the raw call
    arguments for a details view.
    """

    call_id: str
    tool_name: str
    effect: ToolEffect
    summary: str
    arguments_json: str

    def __post_init__(self) -> None:
        if self.effect == ToolEffect.READ:
            raise ValueError("READ tools never need approval")


class ApprovalGate(Protocol):
    """Asks the user to approve one tool call.

    Rules:
        - The agent calls it for every WRITE and EXTERNAL call, before ``Tool.run``.
        - An implementation may auto-approve WRITE calls only if the user opted in for
          the session. It must ask the user for every EXTERNAL call.
        - Dismissing the prompt counts as DENIED.
    """

    async def request(self, request: ApprovalRequest) -> ApprovalDecision:
        """Wait for the user decision on ``request``."""
        ...
