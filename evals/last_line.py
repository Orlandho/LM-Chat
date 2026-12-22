# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Reads the fixed last line that some prompts ask for, such as ``status=not_deleted``.

Only the last line with text counts, so the wording of the rest is never judged. The
keys and values must be the ones asked for; case, spacing, Markdown, the order of the
keys, a unit after a number, the way to write the number, and an emoji, ``!`` or a
parenthesis after a value do not matter.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping

_REL_TOLERANCE = 1e-6
_MARKUP = re.compile(r"[*`~\\]")
_EDGES = " \t_#>|,;.\"'()[]<>-\u2022\u201c\u201d\u2018\u2019"
_BEFORE_VALUE = _EDGES.replace("-", "").replace(".", "")  # both can start a number
_GROUP_SPACE = re.compile(r"(?<=\d)[ '\u2019_](?=\d{3}(?!\d))")
_NUMBER = re.compile(r"([+-]?[\d.,]*\d(?:e[+-]?\d+)?)(?:\s*[a-z%][a-z0-9/%^]*)?", re.IGNORECASE)
_WORDS = re.compile(r"[a-z][a-z_ -]{0,39}", re.IGNORECASE)
_EMOJI_CATEGORIES = frozenset({"So", "Sk", "Mn", "Cf"})  # symbol, skin tone, variation, joiner
_REMARK = re.compile(r"\([^()]*$")  # its closing parenthesis is an edge character, already gone


def _is_edge(char: str) -> bool:
    return char in _EDGES or char == "!" or unicodedata.category(char) in _EMOJI_CATEGORIES


def _trim_end(text: str) -> str:
    while text and _is_edge(text[-1]):
        text = text[:-1]
    return text


def _trim_value(value: str) -> str:
    """``value`` without what a model likes to add after it: ``(denied)``, ``!``, an emoji."""
    trimmed = _trim_end(value.lstrip(_BEFORE_VALUE))
    return _trim_end(_REMARK.sub("", trimmed))


def _last_line(answer: str) -> str:
    for line in reversed(unicodedata.normalize("NFKC", answer).splitlines()):
        text = _trim_end(_MARKUP.sub("", line)).lstrip(_EDGES)
        if text:
            return text
    return ""


def _values(line: str, keys: Mapping[str, object]) -> dict[str, str] | None:
    """The value of each key, or None when the line is not exactly those keys with a value."""
    names = "|".join(re.escape(key) for key in keys)
    before, *pairs = re.split(rf"\b({names})\s*[=:]", line, flags=re.IGNORECASE)
    found = {name.lower(): _trim_value(value) for name, value in zip(pairs[::2], pairs[1::2], strict=True)}
    complete = found.keys() == keys.keys() and len(pairs) == 2 * len(keys)
    return found if complete and not _trim_end(before) else None


def _readings(text: str) -> set[float]:
    """Every number that ``text`` can stand for: ``25.000`` is 25, or 25000 with a thousands dot."""
    match = _NUMBER.fullmatch(_GROUP_SPACE.sub("", text))
    if match is None:
        return set()
    number = match[1]
    forms = {number}
    for thousands, decimal in ((",", "."), (".", ",")):
        whole = rf"[+-]?\d{{1,3}}(?:{re.escape(thousands)}\d{{3}})+(?:{re.escape(decimal)}\d+)?"
        if re.fullmatch(whole, number):
            forms.add(number.replace(thousands, "").replace(decimal, "."))
    if number.count(",") == 1 and "." not in number:
        forms.add(number.replace(",", "."))
    readings: set[float] = set()
    for form in forms:
        try:
            readings.add(float(form))
        except ValueError:
            continue
    return readings


def _is_readable(text: str, expected: float | str) -> bool:
    """Whether ``text`` is a value of the kind asked for, right or wrong."""
    return bool(_WORDS.fullmatch(text) if isinstance(expected, str) else _readings(text))


def _matches(text: str, expected: float | str) -> bool:
    if isinstance(expected, str):
        return re.sub(r"[\s-]+", "_", text.lower()) == expected
    return any(math.isclose(n, expected, rel_tol=_REL_TOLERANCE) for n in _readings(text))


def last_line_failures(answer: str, expected: Mapping[str, float | str]) -> list[str]:
    """Compare the last line of ``answer`` with the ``expected`` value of each key.

    A line in another form, or with a value that cannot be read, gets its own reason, to
    tell a model that ignored the format from one that gave a wrong answer.
    """
    if not expected:
        return []
    values = _values(_last_line(answer), expected)
    if values is None or not all(_is_readable(values[key], wanted) for key, wanted in expected.items()):
        form = " ".join(f"{key}=..." for key in expected)
        return [f"the last line is not in the form asked for ({form})"]
    return [
        f"{key} is {values[key][:40]}, expected {wanted}"
        for key, wanted in expected.items()
        if not _matches(values[key], wanted)
    ]
