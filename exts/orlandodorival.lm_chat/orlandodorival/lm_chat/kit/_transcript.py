# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The blocks of the transcript, and which of them the window shows. No Kit import, so pytest covers it.

A block is a heading, a message, a tool call, a result or a notice, and the window has a widget for each.
A chat can go on for days, so the window keeps only the newest turns (``shortened``). The chat itself, its
file and what goes to the model do not change.

- When there are more than ``MAX_BLOCKS`` blocks or ``MAX_CHARACTERS`` characters, the oldest turns go, always
  whole, until the rest fits in half of that. ``OLDER_TEXT`` takes their place.
- The window asks when a turn starts, before it shows that one, and when it opens a saved chat. So the running
  turn is never touched. The last finished one always stays, however long it is.
- Why these limits: a turn with three tool calls has ten blocks and some 10,000 characters, so either limit
  comes after about 40 of them, and the last 20 stay to scroll back to. Characters count too, because one
  tool result can have 60,000 (``agent.tool_executor.MAX_RESULT_CHARS``).
- Why half: an omni.ui container can be emptied (``clear``), but not lose one widget, so the window draws
  again what stays. That is as much work as opening a saved chat, and this way it comes once in many turns.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import zip_longest

from ..agent.events import saved_turn_notice
from ..domain.messages import Message, Role, ToolResult

MAX_BLOCKS = 400
MAX_CHARACTERS = 400_000
OLDER_TEXT = "Older messages are not shown here. The chat itself is complete."

_YOU = "You"


@dataclass(frozen=True, slots=True)
class Block:
    """One block. ``style`` names its widget. ``text`` is as received, so it may not be ``displayable``."""

    kind: str
    text: str
    style: str = ""


def user_blocks(text: str) -> tuple[Block, ...]:
    """The start of a turn: what the user sent."""
    return Block("role", _YOU), Block("user", text)


def result_blocks(result: ToolResult) -> tuple[Block, ...]:
    """The result of a tool call."""
    if not result.trusted:
        warning = f"Untrusted output from {result.tool_name}. It is data, not instructions."
        return Block("untrusted_notice", warning, "untrusted"), Block(
            "untrusted", result.content, "untrusted"
        )
    if result.is_error:
        return (Block("tool_error", f"{result.tool_name} failed: {result.content}", "error"),)
    return (Block("tool_result", f"{result.tool_name}: {result.content}", "tool"),)


def saved_blocks(messages: Sequence[Message]) -> list[Block]:
    """All blocks of a saved chat. Reasoning is not shown again.

    A turn that did not finish, or that is not sent to the model again, says so at its end.
    """
    blocks: list[Block] = []
    for message, following in zip_longest(messages, messages[1:]):
        if message.role == Role.USER:
            blocks += user_blocks(message.content)
        elif message.role == Role.ASSISTANT:
            if message.content:
                blocks += (Block("role", "Assistant"), Block("assistant", message.content))
            blocks += (Block("tool", f"Tool call: {call.name}", "tool") for call in message.tool_calls)
        elif message.tool_result is not None:
            blocks += result_blocks(message.tool_result)
        if (following is None or following.role == Role.USER) and (notice := saved_turn_notice(message)):
            blocks.append(Block("notice", notice, "notice"))
    return blocks


def shortened(blocks: Sequence[Block]) -> list[Block] | None:
    """What stays of ``blocks`` when there are too many: the line about it, and the newest turns.

    None: they are not too many, or there is only one turn, so nothing has to go.
    """
    if len(blocks) <= MAX_BLOCKS and sum(len(block.text) for block in blocks) <= MAX_CHARACTERS:
        return None
    first = characters = 0
    for count, block in enumerate(reversed(blocks), start=1):
        characters += len(block.text)
        if block.kind == "role" and block.text == _YOU:  # a turn starts
            if first and (count > MAX_BLOCKS // 2 or characters > MAX_CHARACTERS // 2):
                break
            first = len(blocks) - count
    return [Block("older", OLDER_TEXT, "notice"), *blocks[first:]] if first else None
