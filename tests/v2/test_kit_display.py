# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``kit._display``: it has no Kit import, so pytest can run it."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from orlandodorival.lm_chat.kit import _display
from orlandodorival.lm_chat.kit._display import (
    CHARACTER_PX,
    copyable,
    displayable,
    fitted,
    text_width,
    wrapped_lines,
)


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        ("", ""),
        ("plain, café, \U0001f600", "plain, café, \U0001f600"),
        ("half \ud83d!", "half \\ud83d!"),
        ("\ude00\ud83d", "\\ude00\\ud83d"),
        ("a pair in two parts: \ud83d" + "\ude00", "a pair in two parts: \U0001f600"),
    ],
)
def test_displayable_text_is_always_valid_utf8(text: str, shown: str) -> None:
    assert displayable(text) == shown
    displayable(text).encode("utf-8")


@pytest.mark.parametrize(
    ("text", "copied"),
    [
        ("", ""),
        ("  two\n\nlines\r\n\tand a tab ", "  two\n\nlines\r\n\tand a tab "),
        (
            "caf\u00e9 \u200b\u202e \\ud83d ##x",
            "caf\u00e9 \u200b\u202e \\ud83d ##x",
        ),  # as in the message
        ("a pair in two parts: \ud83d" + "\ude00", "a pair in two parts: \U0001f600"),
        ("half \ud83d!", "half \ufffd!"),
        ("before\0after", "before\ufffdafter"),
        # What a terminal obeys: the end of a paste, one more key, and Enter where the window shows no line.
        ("ls\x1b[201~\x03\x9b# all\rrm -r x", "ls\ufffd[201~\ufffd\ufffd# all\ufffdrm -r x"),
    ],
)
def test_what_is_copied_is_the_message_and_not_how_the_window_shows_it(text: str, copied: str) -> None:
    assert copyable(text) == copied
    copyable(text).encode("utf-8")


def _shows_outside_text(label: ast.Call) -> bool:
    """Whether the text goes through ``displayable``, or is empty, to be filled later."""
    text = label.args[0]
    if isinstance(text, ast.Constant):
        return text.value == ""
    return any(isinstance(node, ast.Name) and node.id == displayable.__name__ for node in ast.walk(text))


@pytest.mark.parametrize("name", ["approval", "live", "problems", "settings", "window"])
def test_no_label_with_text_from_outside_hides_what_comes_after_two_hashes(name: str) -> None:
    """omni.ui can: "##" in the first operation of a batch would hide the others from who approves them."""
    source = Path(_display.__file__).with_name(f"{name}.py").read_text(encoding="utf-8")
    calls = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)]
    labels = [call for call in calls if ast.unparse(call.func) == "ui.Label" and _shows_outside_text(call)]
    assert labels
    for label in labels:
        options = {option.arg: ast.unparse(option.value) for option in label.keywords}
        assert options.get("hide_text_after_hash") == "False", f"{name}.py, line {label.lineno}"


@pytest.mark.parametrize("name", ["live", "window"])
def test_a_window_that_asks_cannot_be_folded_into_its_title_bar(name: str) -> None:
    """omni.ui says that it is visible all the same, so the question would wait where nobody sees it."""
    source = Path(_display.__file__).with_name(f"{name}.py").read_text(encoding="utf-8")
    calls = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)]
    windows = [call for call in calls if ast.unparse(call.func) == "ui.Window"]
    assert windows
    for window in windows:
        options = {option.arg: ast.unparse(option.value) for option in window.keywords}
        assert "ui.WINDOW_FLAGS_NO_COLLAPSE" in options.get("flags", ""), f"{name}.py, line {window.lineno}"


def test_whatever_scrolls_in_a_question_says_that_there_is_more() -> None:
    """``wrapped_lines`` is an estimate. A box with a height of its own could hide the end without a word."""
    source = Path(_display.__file__).with_name("approval.py").read_text(encoding="utf-8")
    scrolling: list[str] = []
    for function in ast.walk(ast.parse(source)):
        if not isinstance(function, ast.FunctionDef):
            continue
        calls = [ast.unparse(node) for node in ast.walk(function) if isinstance(node, ast.Call)]
        if any(call.startswith("ui.ScrollingFrame(") for call in calls):
            scrolling.append(function.name)
            assert "_text(SCROLLS_TEXT, 'ask_warning')" in calls, function.name
    assert scrolling == ["_box"]


def test_what_a_call_says_is_always_in_the_box_of_the_card() -> None:
    """There, no line of it can pass for one of LM Chat."""
    source = Path(_display.__file__).with_name("approval.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    boxes = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.With) and ast.unparse(node.items[0].context_expr).startswith("_box(")
    ]
    inside = [ast.unparse(node) for box in boxes for node in ast.walk(box) if isinstance(node, ast.Call)]
    everywhere = [ast.unparse(node) for node in ast.walk(tree) if isinstance(node, ast.Call)]
    for call in ("_change_rows(changes, identifier)", "_text(text, 'ask_detail', identifier)"):
        assert inside.count(call) == everywhere.count(call) == 1, call


@pytest.mark.parametrize(
    ("text", "characters", "start", "middle"),
    [
        ("gemma-4-12b", 11, "gemma-4-12b", "gemma-4-12b"),
        ("LM Studio: gemma-4-12b", 16, "LM Studio: ge...", "LM Stud...-4-12b"),
        ("Move the table", 11, "Move the...", "Move...able"),  # no space before the dots
        ("two\nlines\t here", 20, "two lines here", "two lines here"),
        ("机器人手臂和桌子", 16, "机器人手臂和桌子", "机器人手臂和桌子"),  # each takes the room of two
        ("机器人手臂和桌子", 12, "机器人手...", "机器...桌子"),
        ("a long text", 0, "a l...", "a...t"),  # however narrow, there is something to read
        ("", 5, "", ""),
    ],
)
def test_what_does_not_fit_on_one_line_is_shortened(
    text: str, characters: int, start: str, middle: str
) -> None:
    width = characters * CHARACTER_PX
    assert fitted(text, width) == start
    assert fitted(text, width, keep_end=True) == middle


def test_the_width_of_a_text_counts_the_wide_characters_twice() -> None:
    assert [text_width(text) for text in ("", "lamp", "机器")] == [0, 4 * CHARACTER_PX, 4 * CHARACTER_PX]


@pytest.mark.parametrize("keep_end", [False, True])
def test_a_shortened_text_is_never_wider_than_asked(keep_end: bool) -> None:
    text = "Make 机器 the lamp 手臂 warmer, and the table 10 cm higher"
    for characters in range(6, 60):
        shown = fitted(text, characters * CHARACTER_PX + 1, keep_end=keep_end)
        wide = sum(2 if character in "机器手臂" else 1 for character in shown)
        assert wide <= characters
        assert shown == text or "..." in shown


@pytest.mark.parametrize(
    ("text", "characters", "lines"),
    [
        ("", 10, 1),
        ("ten letter", 10, 1),
        ("eleven here", 10, 2),
        ("one\n\nthree", 10, 3),
        ("机器人手臂和桌子", 10, 2),  # each takes the room of two
        ("anything", 0, 8),
    ],
)
def test_a_text_that_wraps_takes_at_least_the_lines_that_its_width_needs(
    text: str, characters: int, lines: int
) -> None:
    assert wrapped_lines(text, characters * CHARACTER_PX) == lines
