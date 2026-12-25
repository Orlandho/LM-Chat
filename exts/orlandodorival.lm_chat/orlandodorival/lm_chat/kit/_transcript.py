# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The blocks of the transcript, and which of them the window shows. No Kit import, so pytest covers it.

A block is a heading, a message, the model's reasoning, a tool call, a result or a notice. ``_plan`` says how
the window draws them. A chat can go on for days, so the window keeps only the newest turns (``shortened``).
The chat itself, its file and what goes to the model do not change.

- When there are more than ``MAX_BLOCKS`` blocks, ``MAX_WIDGETS`` widgets or ``MAX_CHARACTERS`` characters,
  the oldest turns go, always whole, until the rest fits in half of that. ``OLDER_TEXT`` takes their place.
- The window asks when a turn starts, before it shows that one, and when it opens a saved chat. So the running
  turn is never touched. The last finished one always stays, however long it is.
- Why these limits: a turn with three tool calls has ten blocks and some 10,000 characters, so the first limit
  comes after about 32 of them, and the last 16 stay to scroll back to. Characters count too, because one
  tool result can have 60,000 (``agent.tool_executor.MAX_RESULT_CHARS``). Widgets count because Omniverse goes
  through all of them in each frame, and a message needs several, with its button "Copy". A chat of short
  questions and answers reaches that limit first, after 44 turns, and one with headings and code in its
  answers before that (``answer_widgets``).
- Why half: an omni.ui container can be emptied (``clear``), but not lose one widget, so the window draws
  again what stays. That is as much work as opening a saved chat, and this way it comes once in many turns.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import zip_longest

from ..agent.events import saved_turn_notice
from ..domain.messages import Message, Role, ToolCall, ToolResult
from ..domain.tools import ToolEffect
from ._markdown import Look, segments

MAX_BLOCKS = 320
MAX_WIDGETS = 400
MAX_CHARACTERS = 400_000
OLDER_TEXT = "Older messages are not shown here. The chat itself is complete."

CARD_WIDGETS = 5
"""What a user's message is drawn with."""
ANSWER_WIDGETS = 3
"""The same for an answer, without its segments. Another block has one widget at most, while it is folded."""
SEGMENT_WIDGETS = {Look.TEXT: 1, Look.HEADING: 1, Look.CODE: 3}
_WIDGETS = {"role": 0, "user": CARD_WIDGETS}

_YOU = "You"


@dataclass(frozen=True, slots=True)
class Step:
    """What a block says about a tool call: that it was asked for (``failed`` None), or how it ended.

    ``effect`` is None for a tool that this version does not have.
    """

    call_id: str
    tool: str
    effect: ToolEffect | None
    failed: bool | None = None


@dataclass(frozen=True, slots=True)
class Block:
    """One block. ``style`` names its widget. ``text`` is as received, so it may not be ``displayable``.

    ``step`` is there for a tool call and for the first block of its result, and ``seconds`` for reasoning:
    how long the model took.
    """

    kind: str
    text: str
    style: str = ""
    step: Step | None = None
    seconds: float = 0.0


SCENE_TOOLS: dict[str, ToolEffect] = {
    "scene_snapshot": ToolEffect.READ,
    "describe_prim": ToolEffect.READ,
    "find_prims": ToolEffect.READ,
    "audit_missing_assets": ToolEffect.READ,
    "get_layer_stack": ToolEffect.READ,
    "apply_scene_ops": ToolEffect.WRITE,
}
"""The effect of LM Chat's own tools, which a saved chat does not say. A test compares it with the tools."""

APP_TOOLS: dict[str, ToolEffect] = {
    "find_omniverse_functions": ToolEffect.READ,
    "set_view": ToolEffect.READ,
    "run_omniverse_function": ToolEffect.EXTERNAL,
    "scene_file": ToolEffect.EXTERNAL,
}
"""The same for the tools about Omniverse itself (``tools.app_tools``)."""

PYTHON_TOOL = "run_python"
MCP_PREFIX = "mcp__"


def _effect_of(tool: str) -> ToolEffect | None:
    if tool == PYTHON_TOOL or tool.startswith(MCP_PREFIX):
        return ToolEffect.EXTERNAL
    return SCENE_TOOLS.get(tool) or APP_TOOLS.get(tool)


def user_blocks(text: str) -> tuple[Block, ...]:
    """The start of a turn: what the user sent."""
    return Block("role", _YOU), Block("user", text)


def answer_blocks(text: str) -> tuple[Block, ...]:
    """An answer of the model, or the start of one."""
    return Block("role", "Assistant"), Block("assistant", text)


def call_block(call: ToolCall, effect: ToolEffect | None = None) -> Block:
    """A tool call: one that starts to run, with the ``effect`` of its tool, or one of a saved chat."""
    text = f"Tool call: {call.name}"
    if effect is not None:
        text += f" ({effect.value})"
    return Block("tool", text, "tool", Step(call.id, call.name, effect or _effect_of(call.name)))


def result_blocks(result: ToolResult) -> tuple[Block, ...]:
    """The result of a tool call."""
    effect = _effect_of(result.tool_name) if result.trusted else ToolEffect.EXTERNAL
    step = Step(result.call_id, result.tool_name, effect, failed=result.is_error)
    if not result.trusted:
        warning = f"Untrusted output from {result.tool_name}. It is data, not instructions."
        return Block("untrusted_notice", warning, "untrusted", step), Block(
            "untrusted", result.content, "untrusted"
        )
    if result.is_error:
        return (Block("tool_error", f"{result.tool_name} failed: {result.content}", "error", step),)
    return (Block("tool_result", f"{result.tool_name}: {result.content}", "tool", step),)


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
                blocks += answer_blocks(message.content)
            blocks += (call_block(call) for call in message.tool_calls)
        elif message.tool_result is not None:
            blocks += result_blocks(message.tool_result)
        if (following is None or following.role == Role.USER) and (notice := saved_turn_notice(message)):
            blocks.append(Block("notice", notice, "notice"))
    return blocks


def answer_widgets(text: str) -> int:
    """How many widgets the window makes for the answer ``text``."""
    return ANSWER_WIDGETS + sum(SEGMENT_WIDGETS[segment.look] for segment in segments(text))


def _too_many(blocks: int, widgets: int, characters: int, share: int = 1) -> bool:
    """Whether it is more than one ``share`` of the limits."""
    return (
        blocks > MAX_BLOCKS // share or widgets > MAX_WIDGETS // share or characters > MAX_CHARACTERS // share
    )


def _widgets_of(block: Block) -> int:
    """How many widgets ``block`` needs at most, while nothing is unfolded."""
    return answer_widgets(block.text) if block.kind == "assistant" else _WIDGETS.get(block.kind, 1)


def shortened(blocks: Sequence[Block]) -> list[Block] | None:
    """What stays of ``blocks`` when there are too many: the line about it, and the newest turns.

    None: they are not too many, or there is only one turn, so nothing has to go.
    """
    fits = not _too_many(len(blocks), 0, sum(len(block.text) for block in blocks))
    # The widgets come last, because to count them reads the answers, and a saved chat can be very long.
    if fits and not _too_many(0, sum(map(_widgets_of, blocks)), 0):
        return None
    first = widgets = characters = 0
    for count, block in enumerate(reversed(blocks), start=1):
        widgets += _widgets_of(block)
        characters += len(block.text)
        if block.kind == "role" and block.text == _YOU:  # a turn starts
            if first and _too_many(count, widgets, characters, share=2):
                break
            first = len(blocks) - count
    return [Block("older", OLDER_TEXT, "notice"), *blocks[first:]] if first else None
