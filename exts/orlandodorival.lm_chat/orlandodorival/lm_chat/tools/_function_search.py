# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Find the functions of Omniverse that some words are about (LMCHAT-149).

It is a plain search by words, with no model and no network. Names such as ``SetRendererRtxRealtime`` or
``/rtx/post/tonemap/filmIso`` are read as their words. A word counts more if few functions have it, and more
in the name or the title than in the description. It also finds the other forms of the word (create,
creating), those that hold it (map, tonemap), and a few short names of the renderer (``_SHORT_NAMES``).
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache

from ..domain.app_functions import AppFunction, FunctionKind

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_WORD = re.compile(r"[^\W\d_]+|\d+")
_SMALL_WORDS = frozenset(
    re.findall(
        r"\w+",
        "a an and at by can do for from how i in into it me my of on or please the this to what with you "
        "con de del el en la las los para por un una y",
    )
)
_WEAK_WORDS = frozenset(
    re.findall(
        r"\w+", "activate change disable disabled enable enabled number off set setting settings turn use"
    )
)
"""Half of all functions could be about them. They only decide between functions that are as close."""

_SHORT_NAMES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("depth field", ("dof",)),
    ("anti aliasing", ("aa", "antialiasing", "dlss", "taa")),
    ("antialiasing", ("aa", "dlss", "taa")),
    ("samples pixel", ("spp",)),
    ("global illumination", ("gi", "indirect")),
    ("ambient occlusion", ("ao",)),
    ("exposure", ("tonemap", "iso")),
    ("speed", ("velocity",)),
    ("theme", ("style",)),
)
"""What people call something, and what the settings of the renderer call it."""

_ENDINGS = ("ility", "ings", "ions", "ing", "ion", "ers", "er", "ed", "es", "s", "e")
_MIN_ROOT = 3  # letters that are left of a word without its ending
_MIN_SHARED = 4  # letters that two words must share to be about the same
_MAX_REST = 2  # and what the shorter one may have after them
_ROOT, _PREFIX, _INSIDE = 0.8, 0.6, 0.5  # what a word like that counts, next to the same word
_IN_DESCRIPTION = 0.4
_IN_CONTAINER = 0.3  # the extension of an action, and the groups of a setting
_WEAK = 0.2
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


@lru_cache(maxsize=20_000)
def _root(word: str) -> str:
    ending = next((end for end in _ENDINGS if word.endswith(end) and len(word) - len(end) >= _MIN_ROOT), "")
    return word.removesuffix(ending)


@dataclass(frozen=True, slots=True)
class _Term:
    """What to look for: all of ``words``, or one of ``short``. ``weight`` is how much it counts."""

    words: tuple[str, ...]
    short: tuple[str, ...] = ()
    weight: float = 1.0

    @property
    def stems(self) -> tuple[str, ...]:
        """How the words begin that can match. Shorter than what ``_alike`` asks for, so none is missed."""
        return tuple({_root(word)[:_MIN_SHARED] for word in (*self.words, *self.short)})


def _terms(query: str) -> list[_Term]:
    left = list(query_words(query))
    terms: list[_Term] = []
    for name, short in _SHORT_NAMES:
        words = tuple(name.split())
        if all(word in left for word in words):
            terms.append(_Term(words, short))
            left = [word for word in left if word not in words]
    strong = [word for word in left if word not in _WEAK_WORDS]
    if not terms and not strong:
        return [_Term((word,)) for word in left]
    return [*terms, *(_Term((word,), weight=1.0 if word in strong else _WEAK) for word in left)]


def _alike(wanted: str, word: str) -> float:
    if wanted == word:
        return 1.0
    if _root(wanted) == _root(word):
        return _ROOT
    shorter, longer = sorted((wanted, word), key=len)
    if len(shorter) < _MIN_SHARED:
        return 0.0
    shared = next(
        (n for n, pair in enumerate(zip(shorter, longer, strict=False)) if pair[0] != pair[1]), len(shorter)
    )
    if shared >= max(_MIN_SHARED, len(shorter) - _MAX_REST):
        return _PREFIX
    return _INSIDE if shorter in longer else 0.0


def _best(term: _Term, words: Sequence[str]) -> float:
    if not words:
        return 0.0
    whole = min(max(_alike(wanted, word) for word in words) for wanted in term.words)
    return max(whole, float(any(short in words for short in term.short)))


def _parts(function: AppFunction) -> tuple[str, str]:
    """What holds ``function``, and its own name."""
    if function.kind is FunctionKind.ACTION:
        container, _, name = function.name.partition("/")
        return container, name
    if function.kind is FunctionKind.SETTING:
        container, _, name = function.name.rpartition("/")
        return container, name
    return "", function.name


def _matches(function: AppFunction, terms: Sequence[_Term]) -> list[float]:
    """How well ``function`` answers each of ``terms``, from 0 to 1."""
    container, name = _parts(function)
    own = (*_cached_words(name), *_cached_words(function.title))
    return [
        max(
            _best(term, own),
            _best(term, _cached_words(function.description)) * _IN_DESCRIPTION,
            _best(term, _cached_words(container)) * _IN_CONTAINER,
        )
        for term in terms
    ]


def _may_match(function: AppFunction, stems: Sequence[str]) -> bool:
    """A quick look that leaves most functions out: their words are read only if this says yes."""
    text = f"{function.name} {function.title} {function.description}".casefold()
    return any(stem in text for stem in stems)


def search(functions: Iterable[AppFunction], query: str) -> list[AppFunction]:
    """The ``functions`` that ``query`` is about, the best first."""
    terms = _terms(query)
    asked = [index for index, term in enumerate(terms) if term.weight > _WEAK]
    stems = sorted({stem for index in asked for stem in terms[index].stems})
    found: list[tuple[AppFunction, list[float]]] = []
    for function in functions:
        if _may_match(function, stems):
            matches = _matches(function, terms)
            if any(matches[index] for index in asked):
                found.append((function, matches))
    # A word that most of them have says little about which one is meant.
    rarity = [
        term.weight * math.log(1 + len(found) / (1 + sum(matches[index] > 0 for _, matches in found)))
        for index, term in enumerate(terms)
    ]

    def score(matches: Sequence[float]) -> float:
        answered = sum(matches[index] > 0 for index in asked) / len(asked)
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
