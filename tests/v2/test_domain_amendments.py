# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Phase-2 additive domain amendments: block order, ToolChoice, PrimDetail.world_bbox."""

from __future__ import annotations

import pytest

from orlandodorival.lm_chat.domain import (
    BlockKind,
    ContentBlock,
    Message,
    PrimDetail,
    ReasoningBlock,
    Role,
    ToolCall,
    ToolChoice,
    ToolChoiceMode,
)

CALL = ToolCall("c1", "t", "{}")
THOUGHT = ReasoningBlock("r", "sig")


def test_defaults_keep_old_constructors_working() -> None:
    assert Message.assistant("x").blocks == ()
    assert PrimDetail("/A", "Cube", (), ()).world_bbox is None


def test_ordered_blocks_is_canonical_when_blocks_are_empty() -> None:
    message = Message.assistant("hi", (CALL,), (THOUGHT,))
    assert message.ordered_blocks() == (
        ContentBlock(BlockKind.REASONING, 0),
        ContentBlock(BlockKind.TEXT, text="hi"),
        ContentBlock(BlockKind.TOOL_CALL, 0),
    )
    assert Message.assistant(tool_calls=(CALL,)).ordered_blocks() == (ContentBlock(BlockKind.TOOL_CALL, 0),)


def test_explicit_blocks_are_returned_as_given() -> None:
    blocks = (
        ContentBlock(BlockKind.TEXT, text="a"),
        ContentBlock(BlockKind.REASONING, 0),
        ContentBlock(BlockKind.TOOL_CALL, 0),
        ContentBlock(BlockKind.TEXT, text="b"),
    )
    message = Message.assistant("ab", (CALL,), (THOUGHT,), blocks)
    assert message.ordered_blocks() == blocks


@pytest.mark.parametrize(
    "blocks",
    [
        (ContentBlock(BlockKind.TEXT, text="ab"),),  # reasoning and call missing
        (
            ContentBlock(BlockKind.REASONING, 0),
            ContentBlock(BlockKind.REASONING, 0),
            ContentBlock(BlockKind.TOOL_CALL, 0),
            ContentBlock(BlockKind.TEXT, text="ab"),
        ),  # reasoning twice
        (
            ContentBlock(BlockKind.REASONING, 0),
            ContentBlock(BlockKind.TOOL_CALL, 1),
            ContentBlock(BlockKind.TEXT, text="ab"),
        ),  # call index out of range
        (
            ContentBlock(BlockKind.REASONING, 0),
            ContentBlock(BlockKind.TOOL_CALL, 0),
            ContentBlock(BlockKind.TEXT, text="a"),
        ),  # text does not join to content
    ],
)
def test_inconsistent_blocks_are_rejected(blocks: tuple[ContentBlock, ...]) -> None:
    with pytest.raises(ValueError, match="blocks"):
        Message.assistant("ab", (CALL,), (THOUGHT,), blocks)


def test_only_assistant_messages_carry_blocks() -> None:
    with pytest.raises(ValueError, match="only ASSISTANT"):
        Message(Role.USER, "x", blocks=(ContentBlock(BlockKind.TEXT, text="x"),))


def test_content_block_validation() -> None:
    with pytest.raises(ValueError, match=">= 0"):
        ContentBlock(BlockKind.REASONING, -1)
    with pytest.raises(ValueError, match="only TEXT"):
        ContentBlock(BlockKind.TOOL_CALL, 0, "text")


def test_tool_choice_constructors() -> None:
    assert ToolChoice() == ToolChoice.auto()
    assert ToolChoice.none().mode is ToolChoiceMode.NONE
    assert ToolChoice.required().mode is ToolChoiceMode.REQUIRED
    assert ToolChoice.tool("get_weather") == ToolChoice(ToolChoiceMode.TOOL, "get_weather")


@pytest.mark.parametrize("name", [None, "", "has space", "x" * 65])
def test_tool_mode_needs_a_valid_name(name: str | None) -> None:
    with pytest.raises(ValueError, match="valid tool name"):
        ToolChoice(ToolChoiceMode.TOOL, name)


def test_tool_name_only_in_tool_mode() -> None:
    with pytest.raises(ValueError, match="only allowed in TOOL mode"):
        ToolChoice(ToolChoiceMode.AUTO, "get_weather")
