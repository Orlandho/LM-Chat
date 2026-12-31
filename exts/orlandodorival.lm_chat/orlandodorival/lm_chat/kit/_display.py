# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Text for omni.ui widgets, and for the clipboard. No Kit import, so pytest covers it.

A ``ui.Label`` can wrap its text. A button and the header of a ``ui.CollapsableFrame`` cannot, and what does
not fit in them would be cut without a word, so theirs goes through ``fitted``.

A ``ui.Label`` can hide what comes after "##", which omni.ui uses for ids. NVIDIA documents the option,
``hide_text_after_hash``, but not what it is by default. Every label with text from outside turns it off: in a
prompt, "##" in the first operation of a batch would hide the others from the user who approves them
(LMCHAT-81). ``tests/v2/test_kit_display.py`` checks it.
"""

from __future__ import annotations

import re
import unicodedata

from ..tools._text import replace_lone_surrogates

CHARACTER_PX = 7.0
"""How wide a character is, in omni.ui's points, at its usual font size of 14. Most are narrower."""

_SURROGATE = re.compile("[\ud800-\udfff]")
_CONTROL = re.compile("[\0-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]|\r(?!\n)")  # all but the tab and the line breaks
_CUT = "..."


def displayable(text: str) -> str:
    r"""``text`` as omni.ui accepts it; every widget that shows outside text needs this.

    omni.ui converts strings to UTF-8 and raises ``TypeError`` for a lone surrogate (half
    of a UTF-16 pair), which models, MCP servers and saved chats can hold. The two halves
    of a pair, as two streamed deltas can bring them, become their character; a lone one
    is shown as its ``\uXXXX`` escape. Other text is returned unchanged.
    """
    if not _SURROGATE.search(text):
        return text
    joined = text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "surrogatepass")
    return _SURROGATE.sub(lambda match: f"\\u{ord(match.group()):04x}", joined)


def copyable(text: str) -> str:
    """``text`` for the clipboard: that of the message, and not how the window shows it.

    So nothing is added, the line breaks stay, and a character that cannot be seen is still itself: emoji and
    some languages need them. Two things become U+FFFD, the sign for a character that is lost: a lone
    surrogate, which has no UTF-8 form, and a control character. No message needs one, the window does not
    show it, and a zero ends the text there. In a terminal, an escape can end the paste, so that what follows
    it runs, and so does what follows a carriage return without a line feed.
    """
    return _CONTROL.sub("\ufffd", replace_lone_surrogates(text))


def _characters(text: str) -> int:
    """How many characters ``text`` is as wide as. Those of Chinese, Japanese and Korean take two."""
    return sum(2 if unicodedata.east_asian_width(character) in "WF" else 1 for character in text)


def text_width(text: str) -> float:
    """How wide ``text`` is on one line, in points. A high estimate."""
    return _characters(text) * CHARACTER_PX


def fitted(text: str, width: float, *, keep_end: bool = False) -> str:
    """``text`` on one line that fits in ``width`` points: what is too much becomes "...".

    It goes from the end, or from the middle with ``keep_end``. The width is an estimate, on the safe side:
    omni.ui tells the size of a text only once it is drawn. There is always something left to read, however
    narrow it is.
    """
    text = " ".join(text.split())
    room = max(int(width / CHARACTER_PX), 2 * len(_CUT))
    if _characters(text) <= room:
        return text
    room -= len(_CUT)
    tail = room // 2 if keep_end else 0
    end = _start_of(text[::-1], tail)[::-1]
    return f"{_start_of(text, room - tail).rstrip(' ,')}{_CUT}{end.lstrip()}"


def wrapped_lines(text: str, width: float) -> int:
    """An estimate of how many lines ``text`` takes in a label that wraps, ``width`` points wide.

    It is high for most texts, but capitals and long words can take two or three times as many. So nothing may
    be cut to it.
    """
    room = max(int(width / CHARACTER_PX), 1)
    return sum(max(1, -(-_characters(line) // room)) for line in text.split("\n"))


def _start_of(text: str, room: int) -> str:
    """The first characters of ``text``, as many as fit in ``room``."""
    taken = 0
    for index, character in enumerate(text):
        taken += _characters(character)
        if taken > room:
            return text[:index]
    return text
