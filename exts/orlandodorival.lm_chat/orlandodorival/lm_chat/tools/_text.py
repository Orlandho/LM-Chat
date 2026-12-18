# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
r"""Make hidden characters visible in approval previews (LMCHAT-20).

A preview is what the user approves, so it must show every character that is sent or
run. Format characters (zero-width spaces, bidirectional overrides as in "Trojan
Source", CVE-2021-42574), Unicode tag characters, variation selectors, and control
and line-separator characters other than tab and newline either render as nothing or
change how the surrounding text is drawn. ``reveal_hidden`` writes each of them as a
``\uXXXX`` or ``\UXXXXXXXX`` escape.
"""

from __future__ import annotations

import unicodedata

_HIDDEN_CATEGORIES = frozenset({"Cc", "Cf", "Co", "Cs", "Zl", "Zp"})
_VISIBLE_CONTROLS = frozenset("\t\n\r")
_VARIATION_SELECTORS = ((0xFE00, 0xFE0F), (0xE0100, 0xE01EF))
_BMP_MAX = 0xFFFF


def _is_hidden(char: str) -> bool:
    """True when ``char`` renders as nothing or changes how the text around it is drawn."""
    if char in _VISIBLE_CONTROLS:
        return False
    if unicodedata.category(char) in _HIDDEN_CATEGORIES:
        return True
    code = ord(char)
    return any(low <= code <= high for low, high in _VARIATION_SELECTORS)


def _escape(char: str) -> str:
    code = ord(char)
    return f"\\u{code:04x}" if code <= _BMP_MAX else f"\\U{code:08x}"


def reveal_hidden(text: str) -> str:
    """``text`` with every hidden character written as an escape."""
    if not any(_is_hidden(char) for char in text):
        return text
    return "".join(_escape(char) if _is_hidden(char) else char for char in text)


def hidden_chars(text: str) -> tuple[str, ...]:
    """The distinct hidden characters of ``text`` as escapes, in order of appearance."""
    return tuple(dict.fromkeys(_escape(char) for char in text if _is_hidden(char)))
