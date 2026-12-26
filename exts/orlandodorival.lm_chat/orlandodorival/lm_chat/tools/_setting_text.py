# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What a setting of Omniverse has now, as text: for the model, which can be on another computer, or the user.

Any extension can keep a key in a setting, and Omniverse keeps the folders of the user there. So a text is
hidden if the path of the setting has a word that names a secret, in any of its parts, or if the text looks
like a key. The model gets no path of a file either.
"""

from __future__ import annotations

import json
import re

from ..domain.redaction import REDACTED, argument_secrets, redact
from ..domain.values import JsonValue
from ._function_search import words_of
from ._text import one_line

MAX_VALUE = 120
FILE_PATH = "[a path]"

_SECRET_WORDS = frozenset(
    {"key", "keys", "pass", "pwd", "pin", "auth", "authorization", "authentication", "bearer", "cookie"}
)
_SECRET_PARTS = re.compile(r"api_?key|access_?key|secret|passw|passphrase|passcode|token|credential", re.I)
_A_PATH = re.compile(
    r"""(?:^|[\s"'(=,;])(?:[A-Za-z]:[\\/]|[\\/]{2}[^\\/]|~[\\/]|file:|/(?:home|Users|root|mnt|media|Volumes)/)"""
)


def names_a_secret(path: str) -> bool:
    """Whether a part of the ``path`` of a setting says that it is a key, a password or the like."""
    return _SECRET_PARTS.search(path) is not None or not _SECRET_WORDS.isdisjoint(words_of(path))


def _masked(value: JsonValue, *, secret: bool, for_model: bool) -> JsonValue:
    if isinstance(value, list):
        return [_masked(inner, secret=secret, for_model=for_model) for inner in value]
    if isinstance(value, dict):
        return {
            name: _masked(inner, secret=secret or names_a_secret(name), for_model=for_model)
            for name, inner in value.items()
        }
    if value is None or isinstance(value, bool) or value == "":
        return value
    if secret:
        return REDACTED
    return _masked_text(value, for_model=for_model) if isinstance(value, str) else value


def _masked_text(value: str, *, for_model: bool) -> str:
    if for_model and _A_PATH.search(value):
        return FILE_PATH
    return redact(value, argument_secrets([value]))


def value_text(path: str, value_json: str, *, for_model: bool = True) -> str:
    """What the setting ``path`` has, on one line and cut."""
    value = _masked(json.loads(value_json), secret=names_a_secret(path), for_model=for_model)
    text = one_line(json.dumps(value, ensure_ascii=False))
    return text if len(text) <= MAX_VALUE else f"{text[: MAX_VALUE - 1]}…"
