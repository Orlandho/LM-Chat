# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
r"""Hidden characters, and how to show them as escapes (LMCHAT-20).

A preview is what the user approves, so it must show every character that is sent or
run. A character is *hidden* here when it is in ``HIDDEN_RANGES``:

- control characters (category Cc) other than tab, line feed and carriage return;
- format characters (Cf): zero-width characters, bidirectional overrides as in
  "Trojan Source" (CVE-2021-42574), Unicode tag characters, and the few visible
  ones such as the Arabic number signs, which are escaped too;
- surrogate and private-use code points (Cs, Co), the line and paragraph separators
  (Zl, Zp);
- every other Default_Ignorable_Code_Point of Unicode 17 (DerivedCoreProperties.txt):
  variation selectors, the combining grapheme joiner, Hangul fillers, Mongolian
  free variation selectors and the reserved ranges a renderer must draw as nothing;
- BRAILLE PATTERN BLANK (U+2800), which is drawn as a blank.

A carriage return is hidden when no line feed follows it: Python reads a lone
carriage return as a line break, and many text views drop it.

Not hidden: lookalike letters (a Cyrillic "a"), spaces other than U+0020, and
combining marks that draw something. They are shown as they are.

The table is written out, not read from ``unicodedata``, so it does not change with
the Python version Kit ships. Public names, also used outside the approval previews
(keep them stable):

- ``reveal_hidden(text)``: ``text`` with each hidden character written as a
  ``\uXXXX`` or ``\UXXXXXXXX`` escape;
- ``hidden_chars(text)``: the distinct hidden characters of ``text``, as escapes;
- ``one_line(text)``: ``reveal_hidden``, with tabs and line breaks escaped too;
- ``quote_line(text, limit)``: ``text`` in double quotes on one line, cut to ``limit``;
- ``HIDDEN_RANGES``: the table, as inclusive ``(first, last)`` code point pairs;
- ``HIDDEN_CLASS``: the same table as the body of a regular-expression character
  class (``f"[{HIDDEN_CLASS}]"``), without the carriage-return rule.

``replace_lone_surrogates(text)`` is for text that goes to the model, not to a preview.
"""

from __future__ import annotations

import json
import re

HIDDEN_RANGES: tuple[tuple[int, int], ...] = (
    (0x0000, 0x0008),  # Cc
    (0x000B, 0x000C),  # Cc (vertical tab, form feed)
    (0x000E, 0x001F),  # Cc
    (0x007F, 0x009F),  # Cc
    (0x00AD, 0x00AD),  # soft hyphen
    (0x034F, 0x034F),  # combining grapheme joiner
    (0x0600, 0x0605),  # Arabic number signs (Cf)
    (0x061C, 0x061C),  # Arabic letter mark
    (0x06DD, 0x06DD),  # Arabic end of ayah (Cf)
    (0x070F, 0x070F),  # Syriac abbreviation mark (Cf)
    (0x0890, 0x0891),  # Arabic pound and piastre marks above (Cf)
    (0x08E2, 0x08E2),  # Arabic disputed end of ayah (Cf)
    (0x115F, 0x1160),  # Hangul choseong and jungseong fillers
    (0x17B4, 0x17B5),  # Khmer inherent vowels
    (0x180B, 0x180F),  # Mongolian free variation selectors, vowel separator
    (0x200B, 0x200F),  # zero-width space, joiners, LRM, RLM
    (0x2028, 0x2029),  # line and paragraph separators
    (0x202A, 0x202E),  # bidirectional embeddings and overrides
    (0x2060, 0x206F),  # word joiner, invisible operators, isolates, deprecated formats
    (0x2800, 0x2800),  # braille pattern blank
    (0x3164, 0x3164),  # Hangul filler
    (0xD800, 0xDFFF),  # surrogates
    (0xE000, 0xF8FF),  # private use
    (0xFE00, 0xFE0F),  # variation selectors 1-16
    (0xFEFF, 0xFEFF),  # zero-width no-break space (BOM)
    (0xFFA0, 0xFFA0),  # halfwidth Hangul filler
    (0xFFF0, 0xFFFB),  # reserved, interlinear annotation (Cf)
    (0x110BD, 0x110BD),  # Kaithi number sign (Cf)
    (0x110CD, 0x110CD),  # Kaithi number sign above (Cf)
    (0x13430, 0x1343F),  # Egyptian hieroglyph format controls (Cf)
    (0x1BCA0, 0x1BCA3),  # shorthand format controls
    (0x1D173, 0x1D17A),  # musical symbol format controls
    (0xE0000, 0xE0FFF),  # tag characters, variation selectors 17-256, reserved
    (0xF0000, 0xFFFFD),  # supplementary private use area A
    (0x100000, 0x10FFFD),  # supplementary private use area B
)
HIDDEN_CLASS = "".join(f"\\U{first:08x}-\\U{last:08x}" for first, last in HIDDEN_RANGES)

_HIDDEN = re.compile(f"[{HIDDEN_CLASS}]|\r(?!\n)")
_BMP_MAX = 0xFFFF


def _escape(char: str) -> str:
    code = ord(char)
    return f"\\u{code:04x}" if code <= _BMP_MAX else f"\\U{code:08x}"


def reveal_hidden(text: str) -> str:
    """``text`` with every hidden character written as an escape."""
    return _HIDDEN.sub(lambda match: _escape(match.group()), text)


def hidden_chars(text: str) -> tuple[str, ...]:
    """The distinct hidden characters of ``text`` as escapes, in order of appearance."""
    return tuple(dict.fromkeys(_escape(char) for char in _HIDDEN.findall(text)))


def one_line(text: str) -> str:
    r"""``reveal_hidden(text)`` with tabs and line breaks as ``\t``, ``\r`` and ``\n``.

    For text that must stay on the line it is put on, such as one item of a list.
    """
    return reveal_hidden(text).replace("\t", "\\t").replace("\r", "\\r").replace("\n", "\\n")


def quote_line(text: str, limit: int) -> str:
    """``text`` as a JSON string on one line, for names chosen by an untrusted party.

    Quotes, backslashes and line breaks in it are escaped, so it cannot end the quotes or
    start a line of its own. At most ``limit`` characters are shown between the quotes
    (an escape is never split); a cut is stated after the closing quote.
    """
    shown = ""
    for char in text:
        piece = reveal_hidden(json.dumps(char, ensure_ascii=False)[1:-1])
        if len(shown) + len(piece) > limit:
            return f'"{shown}"... (cut: {len(text)} characters in all)'
        shown += piece
    return f'"{shown}"'


def replace_lone_surrogates(text: str) -> str:
    """``text`` with each half of a surrogate pair as U+FFFD, the replacement character.

    JSON can carry one as an escape (half an emoji, cut by the sender), but it has no
    UTF-8 form, and a provider can refuse every request that holds it.
    """
    return text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
