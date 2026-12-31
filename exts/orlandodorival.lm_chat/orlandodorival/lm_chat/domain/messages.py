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

    ``signature`` is an opaque provider token that must go back with the call in later
    requests (today: Gemini's ``thought_signature`` on its OpenAI-compatible endpoint).
    Only the adapter that set it reads it; ``None`` when the provider sent none.
    """

    id: str
    name: str
    arguments_json: str
    signature: str | None = None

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


class BlockKind(StrEnum):
    """Kind of one block of an assistant message, for ``Message.blocks``."""

    TEXT = "text"
    REASONING = "reasoning"
    TOOL_CALL = "tool_call"


@dataclass(frozen=True, slots=True)
class ContentBlock:
    """Position of one block in an assistant message, in the order the model produced it.

    REASONING and TOOL_CALL blocks point into ``Message.reasoning`` and
    ``Message.tool_calls`` by ``index``. A TEXT block holds its own ``text`` segment;
    ``index`` is unused (0).
    """

    kind: BlockKind
    index: int = 0
    text: str = ""

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError("block index must be >= 0")
        if self.kind != BlockKind.TEXT and self.text:
            raise ValueError("only TEXT blocks carry text")


class CutBy(StrEnum):
    """What ended the last answer of a turn before the model had finished it."""

    OUTPUT_LIMIT = "output_limit"
    CONTENT_FILTER = "content_filter"
    CONTEXT_WINDOW = "context_window"


@dataclass(frozen=True, slots=True)
class Message:
    """One conversation message.

    Invariants:
        - TOOL messages carry ``tool_result`` and empty ``content``; no other role
          carries ``tool_result``.
        - Only ASSISTANT messages carry ``tool_calls``, ``reasoning``, ``blocks`` or ``cut_by``.
        - ``blocks`` is empty, or lists every reasoning block and every tool call
          exactly once, and its TEXT segments join to ``content``.

    ``blocks`` keeps the model's block order (interleaved thinking: reasoning, text,
    tool call, reasoning, ...), which the Anthropic API needs back unchanged. Empty
    means the canonical order: reasoning, then ``content``, then tool calls.

    ``unsent``: the message stays in the chat for the reader, and no request carries it. All
    messages of a turn that the model refused, or that a content filter left without text, have
    it, because such a turn, sent again, can make the model refuse the next ones too.

    ``cut_by``: the message is the last answer of its turn, and that ended it too soon. It is for the reader
    of a saved chat. No request carries it.
    """

    role: Role
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_result: ToolResult | None = None
    reasoning: tuple[ReasoningBlock, ...] = ()
    blocks: tuple[ContentBlock, ...] = ()
    unsent: bool = False
    cut_by: CutBy | None = None

    def __post_init__(self) -> None:
        if self.role == Role.TOOL:
            if self.tool_result is None or self.content:
                raise ValueError("TOOL messages need tool_result and empty content")
        elif self.tool_result is not None:
            raise ValueError("only TOOL messages carry tool_result")
        if self.role != Role.ASSISTANT and (self.tool_calls or self.reasoning or self.blocks):
            raise ValueError("only ASSISTANT messages carry tool_calls, reasoning or blocks")
        if self.role != Role.ASSISTANT and self.cut_by is not None:
            raise ValueError("only ASSISTANT messages are cut")
        if self.blocks:
            self._check_blocks()

    def _check_blocks(self) -> None:
        reasoning = sorted(b.index for b in self.blocks if b.kind == BlockKind.REASONING)
        calls = sorted(b.index for b in self.blocks if b.kind == BlockKind.TOOL_CALL)
        if reasoning != list(range(len(self.reasoning))) or calls != list(range(len(self.tool_calls))):
            raise ValueError("blocks must list every reasoning block and tool call exactly once")
        if "".join(b.text for b in self.blocks if b.kind == BlockKind.TEXT) != self.content:
            raise ValueError("the TEXT blocks must join to content")

    def ordered_blocks(self) -> tuple[ContentBlock, ...]:
        """Return ``blocks``, or the canonical order when it is empty.

        The canonical order is every reasoning block, then one TEXT block (when
        ``content`` is not empty), then every tool call.
        """
        if self.blocks:
            return self.blocks
        text = (ContentBlock(BlockKind.TEXT, text=self.content),) if self.content else ()
        return (
            *(ContentBlock(BlockKind.REASONING, i) for i in range(len(self.reasoning))),
            *text,
            *(ContentBlock(BlockKind.TOOL_CALL, i) for i in range(len(self.tool_calls))),
        )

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
        blocks: tuple[ContentBlock, ...] = (),
    ) -> Message:
        """Build an assistant message."""
        return cls(Role.ASSISTANT, text, tool_calls=tool_calls, reasoning=reasoning, blocks=blocks)

    @classmethod
    def tool(cls, result: ToolResult) -> Message:
        """Build a tool-result message."""
        return cls(Role.TOOL, tool_result=result)
