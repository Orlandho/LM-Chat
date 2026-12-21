# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Test oracle for invisible characters, written apart from the code under test.

``DEFAULT_IGNORABLE`` is copied by hand from the Unicode 17 Character Database
(DerivedCoreProperties.txt, property Default_Ignorable_Code_Point), not from
``tools/_text.py``; the categories come from ``unicodedata``. A test that checks the
code against this oracle therefore fails if the code's own table misses a character.
"""

from __future__ import annotations

import re
import unicodedata

DEFAULT_IGNORABLE: tuple[tuple[int, int], ...] = (
    (0x00AD, 0x00AD),
    (0x034F, 0x034F),
    (0x061C, 0x061C),
    (0x115F, 0x1160),
    (0x17B4, 0x17B5),
    (0x180B, 0x180F),
    (0x200B, 0x200F),
    (0x202A, 0x202E),
    (0x2060, 0x206F),
    (0x3164, 0x3164),
    (0xFE00, 0xFE0F),
    (0xFEFF, 0xFEFF),
    (0xFFA0, 0xFFA0),
    (0xFFF0, 0xFFF8),
    (0x1BCA0, 0x1BCA3),
    (0x1D173, 0x1D17A),
    (0xE0000, 0xE0FFF),
)
BRAILLE_PATTERN_BLANK = 0x2800
# Categories whose characters draw nothing or change how the text around them is drawn.
INVISIBLE_CATEGORIES = frozenset({"Cc", "Cf", "Co", "Cs", "Zl", "Zp"})
# A lenient reader's closing tag: any case, any whitespace between the parts.
LENIENT_CLOSING = re.compile(r"<\s*/\s*untrusted-data", re.IGNORECASE)


def default_ignorable(code: int) -> bool:
    return any(first <= code <= last for first, last in DEFAULT_IGNORABLE)


def invisible(char: str) -> bool:
    """True for a character a reader may not see: what a preview must escape.

    Tab, line feed and carriage return lay out lines and are not counted here.
    """
    code = ord(char)
    if char in "\t\n\r":
        return False
    return (
        unicodedata.category(char) in INVISIBLE_CATEGORIES
        or default_ignorable(code)
        or code == BRAILLE_PATTERN_BLANK
    )


def lenient_view(text: str) -> str:
    """``text`` as a lenient reader may take it: NFKC, with invisible characters dropped."""
    folded = unicodedata.normalize("NFKC", text)
    return folded.translate({ord(char): None for char in set(folded) if invisible(char)})
