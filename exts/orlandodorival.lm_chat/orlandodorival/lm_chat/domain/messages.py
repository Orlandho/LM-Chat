# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Conversation messages, independent of any provider wire format."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from .errors import ToolArgumentError
from .values import JsonObject, parse_json_object


class Role(StrEnum):
    """Author of a message."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A tool invocation requested by the model.

    ``arguments_json`` is kept exactly as the model produced it and may be invalid
    JSON; that is what lets the agent ask the model to repair it.
    """

    id: str
    name: str
    arguments_json: str

    def parse_arguments(self) -> JsonObject:
        """Return the arguments as a dict.

        Raises:
            ToolArgumentError: the arguments are not a JSON object.
        """
        try:
            return parse_json_object(self.arguments_json or "{}")
        except ValueError as exc:
            raise ToolArgumentError(f"arguments for {self.name} are not a JSON object: {exc}") from exc


@dataclass(frozen=True, slots=True)
class ToolResult:
    """Outcome of one tool call, sent back to the model.

    ``trusted`` is False for EXTERNAL tools: the agent presents that content to the
    model as untrusted data, and the UI marks it as such.
    """

    call_id: str
    tool_name: str
    content: str
    is_error: bool = False
    trusted: bool = True


@dataclass(frozen=True, slots=True)
class ReasoningBlock:
    """Model reasoning attached to an assistant message.

    ``signature`` is an opaque provider token (Anthropic thinking signature). Adapters
    must send it back unchanged and must not invent one.
    """

    text: str
    signature: str | None = None


@dataclass(frozen=True, slots=True)
class Message:
    """One conversation message.

    Invariants:
        - TOOL messages carry ``tool_result`` and empty ``content``; no other role
          carries ``tool_result``.
        - Only ASSISTANT messages carry ``tool_calls`` or ``reasoning``.
    """

    role: Role
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_result: ToolResult | None = None
    reasoning: tuple[ReasoningBlock, ...] = ()

    def __post_init__(self) -> None:
        if self.role == Role.TOOL:
            if self.tool_result is None or self.content:
                raise ValueError("TOOL messages need tool_result and empty content")
        elif self.tool_result is not None:
            raise ValueError("only TOOL messages carry tool_result")
        if self.role != Role.ASSISTANT and (self.tool_calls or self.reasoning):
            raise ValueError("only ASSISTANT messages carry tool_calls or reasoning")

    @classmethod
    def system(cls, text: str) -> Message:
        """Build a system message."""
        return cls(Role.SYSTEM, text)

    @classmethod
    def user(cls, text: str) -> Message:
        """Build a user message."""
        return cls(Role.USER, text)

    @classmethod
    def assistant(
        cls,
        text: str = "",
        tool_calls: tuple[ToolCall, ...] = (),
        reasoning: tuple[ReasoningBlock, ...] = (),
    ) -> Message:
        """Build an assistant message."""
        return cls(Role.ASSISTANT, text, tool_calls=tool_calls, reasoning=reasoning)

    @classmethod
    def tool(cls, result: ToolResult) -> Message:
        """Build a tool-result message."""
        return cls(Role.TOOL, tool_result=result)
