# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Find the functions of Omniverse that some words are about (LMCHAT-149).

It is a plain search by words, with no model and no network. Names such as ``SetRendererRtxRealtime`` or
``/rtx/post/tonemap/filmIso`` are read as their words. A word counts more if few functions have it, and more
in the name or the title than in the description. A word also finds those that start like it or hold it.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterable, Sequence
from functools import lru_cache

from ..domain.app_functions import AppFunction, FunctionKind

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_WORD = re.compile(r"[^\W\d_]+|\d+")
_SMALL_WORDS = frozenset(
    re.findall(
        r"\w+",
        "a an and at by for from in into of on or the this to with "
        "con de del el en la las los para por un una y",
    )
)
_MIN_STEM = 4  # letters that two words must share at their start to be about the same
_PREFIX = 0.6  # what such a word counts, next to the same word
_INSIDE = 0.5  # and one that is a part of the other, as in "rendermode" or "tonemap"
_IN_DESCRIPTION = 0.4
_IN_CONTAINER = 0.3  # the extension of an action, and the groups of a setting
_FIRST = (FunctionKind.COMMAND, FunctionKind.ACTION, FunctionKind.SETTING, FunctionKind.EXTENSION)
"""Which goes first if two are as close: a command, because the user can undo it."""


def words_of(text: str) -> tuple[str, ...]:
    """The words of ``text`` in lower case and without accents."""
    spaced = _CAMEL.sub(" ", unicodedata.normalize("NFKD", text))
    plain = "".join(char for char in spaced if not unicodedata.combining(char))
    return tuple(word.casefold() for word in _WORD.findall(plain))


_cached_words = lru_cache(maxsize=20_000)(words_of)


def query_words(query: str) -> tuple[str, ...]:
    """The words of ``query`` to look for, once each. The small ones only if there are no others."""
    words = tuple(dict.fromkeys(words_of(query)))
    return tuple(word for word in words if word not in _SMALL_WORDS) or words


def _alike(wanted: str, word: str) -> float:
    if wanted == word:
        return 1.0
    shorter, longer = sorted((wanted, word), key=len)
    if len(shorter) < _MIN_STEM or shorter not in longer:
        return 0.0
    return _PREFIX if longer.startswith(shorter) else _INSIDE


def _best(wanted: str, words: Sequence[str]) -> float:
    return max((_alike(wanted, word) for word in words), default=0.0)


def _parts(function: AppFunction) -> tuple[str, str]:
    """What holds ``function``, and its own name."""
    if function.kind is FunctionKind.ACTION:
        container, _, name = function.name.partition("/")
        return container, name
    if function.kind is FunctionKind.SETTING:
        container, _, name = function.name.rpartition("/")
        return container, name
    return "", function.name


def _matches(function: AppFunction, wanted: Sequence[str]) -> list[float]:
    """How well ``function`` answers each word of ``wanted``, from 0 to 1."""
    container, name = _parts(function)
    own = (*_cached_words(name), *_cached_words(function.title))
    return [
        max(
            _best(word, own),
            _best(word, _cached_words(function.description)) * _IN_DESCRIPTION,
            _best(word, _cached_words(container)) * _IN_CONTAINER,
        )
        for word in wanted
    ]


def _may_match(function: AppFunction, stems: Sequence[str]) -> bool:
    """A quick look that leaves most functions out: their words are read only if this says yes."""
    text = f"{function.name} {function.title} {function.description}".casefold()
    return any(stem in text for stem in stems)


def search(functions: Iterable[AppFunction], query: str) -> list[AppFunction]:
    """The ``functions`` that ``query`` is about, the best first."""
    wanted = query_words(query)
    stems = [word[:_MIN_STEM] for word in wanted]
    found = [
        (function, matches)
        for function in functions
        if _may_match(function, stems) and any(matches := _matches(function, wanted))
    ]
    # A word that most of them have says little about which one is meant.
    rarity = [
        math.log(1 + len(found) / (1 + sum(matches[index] > 0 for _, matches in found)))
        for index in range(len(wanted))
    ]

    def score(matches: Sequence[float]) -> float:
        answered = sum(match > 0 for match in matches) / len(matches)
        return (
            answered * answered * sum(match * weight for match, weight in zip(matches, rarity, strict=True))
        )

    ranked = sorted(
        ((score(matches), function) for function, matches in found),
        key=lambda item: (
            -item[0],
            _FIRST.index(item[1].kind),
            len(_cached_words(_parts(item[1])[1])),
            item[1].name,
        ),
    )
    return [function for _, function in ranked]
