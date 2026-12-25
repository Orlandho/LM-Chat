# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``kit._transcript``: the blocks of a chat, and which of them the window shows. It imports no Kit."""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import pytest

from orlandodorival.lm_chat.agent.events import CUT_TEXTS, UNFINISHED_TEXT, UNSENT_TEXT
from orlandodorival.lm_chat.domain import CutBy, Message, ToolCall, ToolResult
from orlandodorival.lm_chat.kit._markdown import MAX_SEGMENTS
from orlandodorival.lm_chat.kit._transcript import (
    APP_TOOLS,
    CARD_WIDGETS,
    MAX_BLOCKS,
    MAX_CHARACTERS,
    MAX_WIDGETS,
    OLDER_TEXT,
    SCENE_TOOLS,
    Block,
    answer_widgets,
    saved_blocks,
    shortened,
    user_blocks,
)
from orlandodorival.lm_chat.scene.usd_gateway import UsdSceneGateway
from orlandodorival.lm_chat.tools.app_tools import make_app_tools
from orlandodorival.lm_chat.tools.scene_tools import make_scene_tools

from .tools.fake_app import FakeCatalog, FakeFiles, FakeRunner, FakeView

OLDER = Block("older", OLDER_TEXT, "notice")
YOU = Block("role", "You")


FIT = MAX_WIDGETS // (CARD_WIDGETS + answer_widgets("Yes."))
"""How many of these turns the window shows at most: their widgets reach a limit before their blocks do."""


def _turn(name: str, answer: str = "Yes.") -> list[Block]:
    """Four blocks."""
    return [*user_blocks(name), Block("role", "Assistant"), Block("assistant", answer)]


def _turns(count: int, answer: str = "Yes.") -> list[Block]:
    return [block for number in range(count) for block in _turn(f"Turn {number}", answer)]


def _names(blocks: Sequence[Block]) -> list[str]:
    return [block.text for block in blocks if block.kind == "user"]


def test_nothing_goes_while_the_chat_fits() -> None:
    assert shortened([]) is None
    assert shortened(_turns(FIT)) is None
    assert shortened([*user_blocks("One"), *[Block("tool", "x")] * (MAX_BLOCKS - 2)]) is None
    short = _turn("One", "")
    answer = "x" * (MAX_CHARACTERS - sum(len(block.text) for block in short))
    assert shortened(_turn("One", answer)) is None


def test_over_the_limit_the_newest_turns_that_fit_in_half_of_it_stay() -> None:
    count = FIT + 1
    kept = shortened(_turns(count))
    assert kept is not None
    assert kept[:2] == [OLDER, YOU]  # whole turns
    stay = FIT // 2
    assert _names(kept) == [f"Turn {number}" for number in range(count - stay, count)]
    assert len(kept) == 1 + 4 * stay


def test_characters_count_too() -> None:
    long = "x" * (MAX_CHARACTERS // 10)
    kept = shortened(_turns(10, long))
    assert kept is not None
    assert _names(kept) == [f"Turn {number}" for number in range(6, 10)]  # five would be a little over half


def test_blocks_count_too() -> None:
    """A turn with tool calls has many, in one folded line."""
    turn = [*user_blocks("Look"), *[Block("tool", "x")] * 8]
    fits = MAX_BLOCKS // len(turn)
    assert fits * (CARD_WIDGETS + 8) > MAX_WIDGETS  # each counts as a widget, until it is known to be folded
    assert shortened(turn * 30) is None
    kept = shortened(turn * 33)
    assert kept is not None
    assert kept[:3] == [OLDER, *user_blocks("Look")]
    assert len(kept) - 1 <= MAX_BLOCKS / 2


def test_widgets_count_too() -> None:
    """The card of a user's message needs several, and a turn that was stopped is a card and little else."""
    turn = [*user_blocks("Stop"), Block("notice", "Stopped by the user.", "notice")]
    fits = MAX_WIDGETS // (CARD_WIDGETS + 1)
    assert fits * len(turn) < MAX_BLOCKS
    assert shortened(turn * fits) is None
    kept = shortened(turn * (fits + 1))
    assert kept == [OLDER, *turn * (fits // 2)]


def test_the_widgets_of_an_answer_with_headings_and_code_count_too() -> None:
    """Fewer of those turns fit, and one answer cannot make thousands of widgets."""
    answer = "Look:\n\n# One\n```\ncode\n```\nDone."
    assert answer_widgets(answer) == answer_widgets("Look:") + 1 + 3 + 1
    fits = MAX_WIDGETS // (CARD_WIDGETS + answer_widgets(answer))
    assert fits < FIT
    assert shortened(_turns(fits, answer)) is None
    kept = shortened(_turns(fits + 1, answer))
    assert kept is not None
    assert len(_names(kept)) == fits // 2
    hostile = "```\n```\n" * 10_000
    assert answer_widgets(hostile) <= 3 * (MAX_SEGMENTS + 1) < MAX_WIDGETS / 2


def test_a_long_saved_chat_is_not_read_to_count_its_widgets() -> None:
    """There are too many blocks, so the answers that are not shown are not looked at."""

    class Unread(str):
        __slots__ = ()

        def replace(self, *_args: object, **_options: object) -> str:
            raise AssertionError("somebody read an old answer")

    old = [Block("role", "Assistant"), Block("assistant", Unread("Old."))]
    kept = shortened([*user_blocks("First"), *old * MAX_BLOCKS, *_turns(FIT)])
    assert kept is not None
    assert _names(kept)[-1] == f"Turn {FIT - 1}"


@pytest.mark.parametrize("before", [0, 1, 3])
def test_the_last_turn_stays_whole_however_long_it_is(before: int) -> None:
    last = _turn("Long", "x" * (MAX_CHARACTERS + 1))
    kept = shortened([*_turns(before), *last])
    assert kept == ([OLDER, *last] if before else None)


def test_what_is_shown_before_the_first_turn_goes_first() -> None:
    notice = Block("notice", "Something about the app.", "notice")
    kept = shortened([notice, *_turns(FIT + 1)])
    assert kept is not None
    assert notice not in kept
    assert shortened([notice] * (MAX_BLOCKS + 1)) is None  # no turn: nothing that could stay


def test_a_long_chat_stays_within_the_limits_and_is_seldom_drawn_again() -> None:
    shown: list[Block] = []
    drawn = 0
    for number in range(2_000):
        kept = shortened(shown)
        if kept is not None:
            shown = kept
            drawn += 1
        assert len(shown) <= MAX_BLOCKS
        shown += _turn(f"Turn {number}")
        assert shown.count(OLDER) == (1 if drawn else 0)
        assert _names(shown)[-1] == f"Turn {number}"
    assert 0 < drawn <= 2_000 / (FIT // 2)


def test_a_saved_chat_is_shown_as_it_was() -> None:
    edit, code = ToolCall("c1", "edit", "{}"), ToolCall("c2", "code", "{}")
    messages = [
        Message.user("Hello"),
        Message.assistant("Look:", tool_calls=(edit, code)),
        Message.tool(ToolResult("c1", "edit", "applied")),
        Message.tool(ToolResult("c2", "code", "no such name", is_error=True)),
        Message.assistant("Done."),
        Message.user("Ask the server"),
        Message.assistant(tool_calls=(ToolCall("c3", "mcp", "{}"),)),
        Message.tool(ToolResult("c3", "mcp", "from outside", trusted=False)),
        replace(Message.user("Refused"), unsent=True),
    ]
    assert [(block.kind, block.text) for block in saved_blocks(messages)] == [
        ("role", "You"),
        ("user", "Hello"),
        ("role", "Assistant"),
        ("assistant", "Look:"),
        ("tool", "Tool call: edit"),
        ("tool", "Tool call: code"),
        ("tool_result", "edit: applied"),
        ("tool_error", "code failed: no such name"),
        ("role", "Assistant"),
        ("assistant", "Done."),
        ("role", "You"),
        ("user", "Ask the server"),
        ("tool", "Tool call: mcp"),
        ("untrusted_notice", "Untrusted output from mcp. It is data, not instructions."),
        ("untrusted", "from outside"),
        ("notice", UNFINISHED_TEXT),
        ("role", "You"),
        ("user", "Refused"),
        ("notice", UNSENT_TEXT),
    ]
    assert saved_blocks(()) == []


def test_a_saved_chat_says_which_answers_were_cut() -> None:
    cut, filtered = CutBy.OUTPUT_LIMIT, CutBy.CONTENT_FILTER
    messages = [
        Message.user("One"),
        replace(Message.assistant("The robot has"), cut_by=cut),
        Message.user("Two"),
        Message.assistant("Six."),
        replace(Message.user("Three"), unsent=True),
        replace(Message.assistant(""), unsent=True, cut_by=filtered),
    ]
    notices = [block.text for block in saved_blocks(messages) if block.kind == "notice"]
    assert notices == [CUT_TEXTS[cut], f"{CUT_TEXTS[filtered]} {UNSENT_TEXT}"]


def test_a_user_who_writes_you_starts_no_turn() -> None:
    blocks = [*user_blocks("You"), Block("role", "Assistant"), Block("assistant", "x" * (MAX_CHARACTERS + 1))]
    assert shortened(blocks) is None


def test_the_tools_about_omniverse_have_the_effect_that_the_transcript_says() -> None:
    catalog = FakeCatalog()
    tools = make_app_tools(catalog, FakeRunner(catalog), FakeView(()), FakeFiles(None))
    assert {tool.spec.name: tool.spec.effect for tool in tools} == APP_TOOLS


def test_the_tools_of_the_scene_have_the_effect_that_the_transcript_says() -> None:
    usd: Any = importlib.import_module("pxr.Usd")
    tools = make_scene_tools(UsdSceneGateway(usd.Stage.CreateInMemory()))
    assert {tool.spec.name: tool.spec.effect for tool in tools} == SCENE_TOOLS
