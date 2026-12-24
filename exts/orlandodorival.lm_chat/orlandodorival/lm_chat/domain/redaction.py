# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Hide what can be a key in a text from outside: the error of a server can quote what it got.

The same rules serve the messages of the model's server, the log of an MCP server and the record of
what the agent did (LMCHAT-106). Redact a text before it is cut: the start of a key that the cut went
through could not be found any more.
"""

from __future__ import annotations

import base64
import re
from collections.abc import Iterable
from urllib.parse import unquote, unquote_plus, urlsplit

REDACTED = "[redacted]"
MIN_LENGTH = 8
"""A value that nobody called a key counts as one from this length. A shorter one, such as ``1`` or
``debug``, is a version or a switch, and hiding it would spoil the text."""

_NAMES_A_SECRET = re.compile(r"key|token|secret|pass|pwd|auth|credential", re.IGNORECASE)


def redact(text: str, secrets: Iterable[str]) -> str:
    """``text`` with a placeholder for every secret in it. The longest goes first: it can hold another."""
    for secret in sorted(filter(None, secrets), key=len, reverse=True):
        text = text.replace(secret, REDACTED)
    return text


def url_secrets(url: str) -> tuple[str, ...]:
    """What can be a key in ``url``: its password, or a long user without one, and the values of its query.

    Also as they go over the wire: in base64 for the ``Authorization`` header, and with escapes.
    """
    try:
        parts = urlsplit(url)
        user, password = parts.username or "", parts.password or ""
    except ValueError:
        return ()
    found: list[str] = []
    if password or len(user) >= MIN_LENGTH:
        found += [password or user, unquote(password or user)]
        pair = f"{unquote(user)}:{unquote(password)}"
        found.append(base64.b64encode(pair.encode(errors="surrogateescape")).decode())
    for field in parts.query.split("&"):
        value = field.partition("=")[2]
        found += [form for form in (value, unquote_plus(value)) if len(form) >= MIN_LENGTH]
    return tuple(dict.fromkeys(found))


def named_secret(name: str, value: str) -> tuple[str, ...]:
    """What can be a key in ``value``, of a variable or an option called ``name``: all of it, or a part."""
    is_one = len(value) >= MIN_LENGTH or (value and _NAMES_A_SECRET.search(name))
    return (*((value,) if is_one else ()), *url_secrets(value))
