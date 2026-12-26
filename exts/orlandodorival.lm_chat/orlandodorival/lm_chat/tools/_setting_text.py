# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What a setting of Omniverse has, and what a function of it returned, as text for the model or the user.

The model can be on another computer. Any extension can keep a key in a setting, and Omniverse keeps the
folders of the user there. So a value is hidden if the path of the setting has a word that names a secret, in
any of its parts. In any text, what looks like a key is hidden, and for the model the paths of files are too.
That goes by names and forms, so it cannot find everything.
"""

from __future__ import annotations

import json
import re

from ..domain.redaction import REDACTED, argument_secrets, inner_secrets, redact
from ..domain.values import JsonValue
from ._function_search import words_of
from ._text import one_line

MAX_VALUE = 120
FILE_PATH = "[a path]"

_SECRET_WORD = re.compile(
    r"(?!hotkeys?$)\w*keys?|\w*pwd|pass|pin|bearer|cookies?|jwt|o?auth2?|authorization|authentication"
)
_SECRET_PARTS = re.compile(r"api_?key|access_?key|secret|passw|passphrase|passcode|token|credential", re.I)

_KEYS = re.compile(
    r"""\beyJ[\w-]{8,}(?:\.[\w-]+)*"""
    r"""|\b(?:sk|gh[a-z]|github_pat|glpat|nvapi|hf|xox[a-z])[-_][\w-]{16,}"""
    r"""|\b(?:AKIA|ASIA|AIza)[\w-]{12,}"""
    # a long run of letters and at least three digits, which is not a part of a path
    r"""|(?<![\w./+~-])(?=(?:[A-Za-z_+=~-]*[0-9]){3})(?=[0-9_+=~-]*[A-Za-z])[\w+=~-]{20,}(?![\w/.])"""
    # base64 can have a slash
    r"""|(?<![\w./+])(?=[\w+/]*[0-9])(?=[\w+/]*[A-Z])(?=[\w+/]*[a-z])[A-Za-z0-9+][A-Za-z0-9+/]{31,}(?![\w/.])"""
)
_REST = r"""[^\s"'<>|]*(?:(?:[ ][^\s"'<>|\\/]+){1,4}[\\/][^\s"'<>|]*)*"""  # a folder can have spaces
_A_PATH = re.compile(
    r"""(?:(?<![A-Za-z])[A-Za-z]:[\\/]"""
    r"""|(?<![\w:\\/])[\\/]{2}(?=[^\s\\/])"""
    r"""|(?<![\w.])~[\\/]"""
    r"""|\bfile:/"""
    r"""|\b[A-Za-z][\w+.-]*://[^\s"'<>|]*/(?:home|Users)/"""
    r"""|(?<![\w:./])/(?:home|Users|mnt|media|Volumes|opt|tmp|var|usr|etc|srv|run|private)/)"""
    + _REST
    # Another folder is told from a prim by the file in it.
    + r"""|(?<![\w:./])/[^\s"'<>|]+\.(?:usd[acz]?|mdl|kit|py|toml|json|txt|log|csv"""
    r"""|png|jpe?g|exr|hdr|obj|fbx|gl[bt]f?|zip)\b"""
)


def names_a_secret(path: str) -> bool:
    """Whether a part of the ``path`` of a setting says that it is a key, a password or the like."""
    return _SECRET_PARTS.search(path) is not None or any(map(_SECRET_WORD.fullmatch, words_of(path)))


def without_secrets(text: str) -> str:
    """``text`` for the model, with a mark in place of each path of a file and of what looks like a key."""
    return _A_PATH.sub(FILE_PATH, _without_keys(text))


def _without_keys(text: str) -> str:
    return _KEYS.sub(REDACTED, redact(text, inner_secrets(text)))


def _masked(value: JsonValue, *, secret: bool, for_model: bool) -> JsonValue:
    if isinstance(value, list):
        return [_masked(inner, secret=secret, for_model=for_model) for inner in value]
    if isinstance(value, dict):
        return {
            _masked_text(name, for_model=for_model): _masked(
                inner, secret=secret or names_a_secret(name), for_model=for_model
            )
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
    return _without_keys(redact(value, argument_secrets([value])))


def value_text(path: str, value_json: str, *, for_model: bool = True) -> str:
    """What the setting ``path`` has, on one line and cut."""
    value = _masked(json.loads(value_json), secret=names_a_secret(path), for_model=for_model)
    text = one_line(json.dumps(value, ensure_ascii=False))
    return text if len(text) <= MAX_VALUE else f"{text[: MAX_VALUE - 1]}…"
