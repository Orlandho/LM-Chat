# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``kit._display``: a ``kit`` module without a Kit import, so pytest can run it."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from orlandodorival.lm_chat.kit import _display
from orlandodorival.lm_chat.kit._display import displayable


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


def _shows_outside_text(label: ast.Call) -> bool:
    """Whether the text goes through ``displayable``, or is empty, to be filled later."""
    text = label.args[0]
    if isinstance(text, ast.Constant):
        return text.value == ""
    return any(isinstance(node, ast.Name) and node.id == displayable.__name__ for node in ast.walk(text))


@pytest.mark.parametrize("name", ["approval", "live", "window"])
def test_no_label_with_text_from_outside_hides_what_comes_after_two_hashes(name: str) -> None:
    """omni.ui can: "##" in the first operation of a batch would hide the others from who approves them."""
    source = Path(_display.__file__).with_name(f"{name}.py").read_text(encoding="utf-8")
    calls = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)]
    labels = [call for call in calls if ast.unparse(call.func) == "ui.Label" and _shows_outside_text(call)]
    assert labels
    for label in labels:
        options = {option.arg: ast.unparse(option.value) for option in label.keywords}
        assert options.get("hide_text_after_hash") == "False", f"{name}.py, line {label.lineno}"
