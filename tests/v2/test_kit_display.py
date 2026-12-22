# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``kit._display``: the only ``kit`` module without a Kit import, so pytest can run it."""

from __future__ import annotations

import pytest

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
