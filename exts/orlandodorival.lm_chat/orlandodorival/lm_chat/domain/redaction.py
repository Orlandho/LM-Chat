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
from collections.abc import Iterable, Iterator
from urllib.parse import quote, unquote, unquote_plus, urlsplit

REDACTED = "[redacted]"
SHORTEST = 4
"""No shorter value counts as a key. Some give a local server the key ``x``: hiding every x of a text would
protect nothing."""
MIN_LENGTH = 8
"""A value that nobody called a key counts as one from this length. A shorter one, such as ``1`` or
``debug``, is a version or a switch, and hiding it would spoil the text."""

_LOOKS_LIKE_A_KEY = re.compile(r"(?=.*[0-9])[A-Za-z0-9_+=~-]{16,}")
_NAMES_A_SECRET = re.compile(r"key|token|secret|pass|pwd|auth|credential", re.IGNORECASE)
_KEY_IN_A_PATH = re.compile(r"(?=.*[0-9])(?=.*[A-Za-z0-9]{12})[A-Za-z0-9_+=~-]{16,}")
"""Some addresses of MCP servers have their key as a part of the path. The name of a model with a date, which
an address can have too, has no such long run of letters and digits."""
_KEY_INSIDE = re.compile(
    r"""(?:(?:key|token|secret|pass(?:word|wd)?|pwd|auth(?:orization)?|credentials?)["']?\s*[=:]\s*["']?"""
    r"""(?:(?:bearer|basic)\s+)?|\b(?:bearer|basic)\s+)([^\s"',;&]+)""",
    re.IGNORECASE,
)
"""A key inside a longer value: a header (``Authorization: Bearer ...``), also in JSON, or ``password=...``. A
server quotes the key alone."""


def redact(text: str, secrets: Iterable[str]) -> str:
    """``text`` with a placeholder for every secret in it. The longest goes first: it can hold another."""
    for secret in sorted(filter(None, secrets), key=len, reverse=True):
        text = text.replace(secret, REDACTED)
    return text


def url_secrets(url: str) -> tuple[str, ...]:
    """What can be a key in ``url``: in its user and password, its query and its path.

    That is the password, or a long user without one, the values of the query, and a part of the path that
    looks like a key.
    Also as they go over the wire: in base64 for the ``Authorization`` header, and with escapes.
    """
    try:
        parts = urlsplit(url)
        user, password = parts.username or "", parts.password or ""
    except ValueError:
        return ()
    found: list[str] = []
    if len(password) >= SHORTEST or (not password and len(user) >= MIN_LENGTH):
        found += [password or user, unquote(password or user)]
        pair = f"{unquote(user)}:{unquote(password)}"
        found.append(base64.b64encode(pair.encode(errors="surrogateescape")).decode())
    if parts.netloc:
        found += _path_secrets(parts.path)
    for field in parts.query.split("&"):
        name, _, value = field.partition("=")
        shortest = SHORTEST if _NAMES_A_SECRET.search(name) else MIN_LENGTH
        found += [form for form in (value, unquote_plus(value)) if len(form) >= shortest]
    return tuple(dict.fromkeys(found))


def _path_secrets(path: str) -> Iterator[str]:
    """The parts of ``path`` that hold what looks like a key.

    The key can have a ``/`` with an escape, and be next to a name, as in ``bot123:KEY`` or ``v1;key=KEY``.
    A JWT has points, which the name of a file has too. A server can quote the whole part or only the key.
    """
    for part in path.split("/"):
        plain = unquote(part)
        between = "[.:;,]" if "eyJ" in plain else "[:;,]"
        keys = [key for key in re.split(between, plain) if _KEY_IN_A_PATH.fullmatch(key.replace("/", ""))]
        if keys:
            for text in (part, plain, *keys):  # some servers escape the escapes too
                yield from _with_escapes(text)


def _with_escapes(text: str) -> Iterator[str]:
    """``text`` as it is, and as programs write it in an address: they escape more or less, in either case."""
    yield text
    for safe in ("", "/", "=+:;,@", "/=+:;,@"):
        escaped = quote(text, safe=safe, errors="replace")
        yield from (escaped, re.sub("%..", lambda escape: escape[0].lower(), escaped))


def named_secrets(pairs: Iterable[tuple[str, str]]) -> tuple[str, ...]:
    """What can be a key in the values of ``pairs``, each with the name of its header or variable."""
    found: list[str] = []
    for name, value in pairs:
        if len(value) >= (SHORTEST if _NAMES_A_SECRET.search(name) else MIN_LENGTH):
            found.append(value)
        found += (*inner_secrets(value), *url_secrets(value))
    return tuple(dict.fromkeys(found))


def inner_secrets(value: str) -> list[str]:
    """What ``value`` itself calls a key, as in ``password=...`` or ``Authorization: Bearer ...``."""
    return [key for key in _KEY_INSIDE.findall(value) if len(key) >= SHORTEST]


def argument_secrets(args: Iterable[str]) -> tuple[str, ...]:
    """What can be a key in ``args``, those of a program.

    Most are paths and switches, which a message has to show. So only the value of an option or a header
    whose name says it, what looks like a key by itself, and the parts of an address.
    """
    found: list[str] = []
    option = ""
    for arg in args:
        name, equals, value = arg.partition("=")
        if not equals:
            name, value = option, "" if arg.startswith("-") else arg
        if (len(value) >= SHORTEST and _NAMES_A_SECRET.search(name)) or _LOOKS_LIKE_A_KEY.fullmatch(value):
            found.append(value)
        found += (*inner_secrets(arg), *url_secrets(arg), *url_secrets(value))
        option = arg if arg.startswith("-") and not equals else ""
    return tuple(dict.fromkeys(found))
