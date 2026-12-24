# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Who may talk to the server. Decided from the headers alone, before anything else of a request.

See "Security" in the package docstring for what each check is against.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass, field

from multidict import CIMultiDictProxy

from .port import LiveServerError

LOOPBACK = "127.0.0.1"
# A browser does not let a web page decide where "localhost" goes, so it is as safe as the address.
_LOOPBACK_NAMES = (LOOPBACK, "localhost")
MIN_TOKEN_CHARS = 32
_TOKEN = re.compile(r"[A-Za-z0-9._~+/=-]+")  # what RFC 6750 allows in a bearer token


def new_token() -> str:
    """A new random token, of 256 bits. The host stores it and shows it to the user."""
    return secrets.token_urlsafe(32)


@dataclass(frozen=True, slots=True)
class Refusal:
    """The HTTP answer to a request that may not come in."""

    status: int
    message: str
    headers: dict[str, str] = field(default_factory=dict[str, str])


FROM_A_WEB_PAGE = Refusal(403, "Requests that come from a web page (Origin header) are refused.")
WRONG_HOST = Refusal(421, "The Host header must be 127.0.0.1 and the port of this server.")
NO_TOKEN = Refusal(
    401,
    "Send the token that LM Chat shows, in the header Authorization: Bearer TOKEN.",
    {"WWW-Authenticate": "Bearer"},
)


class Gatekeeper:
    """Checks requests against the token, of which it keeps only a digest."""

    def __init__(self, token: str) -> None:
        """Raise LiveServerError for a token that is too short, or that a header cannot carry.

        An empty one would be the worst: Claude Code sends ``Bearer`` and nothing else when the
        variable of its configuration is not set.
        """
        if len(token) < MIN_TOKEN_CHARS or not _TOKEN.fullmatch(token):
            raise LiveServerError(
                f"The token of the MCP server must have {MIN_TOKEN_CHARS} characters or more, only letters, "
                "digits and . _ ~ + / = -. Make a new one."
            )
        self._digest = _digest(token)

    def refusal(self, headers: CIMultiDictProxy[str], port: int) -> Refusal | None:
        """Why the request with ``headers`` may not come in, or None. ``port`` is the server's own."""
        if "Origin" in headers:
            return FROM_A_WEB_PAGE
        hosts = headers.getall("Host", [])
        if len(hosts) != 1 or hosts[0].lower() not in {f"{name}:{port}" for name in _LOOPBACK_NAMES}:
            return WRONG_HOST
        if not self._has_token(headers.getall("Authorization", [])):
            return NO_TOKEN
        return None

    def _has_token(self, values: list[str]) -> bool:
        scheme, _, token = values[0].partition(" ") if len(values) == 1 else ("", "", "")
        # The digests have the same length, so the time tells nothing about the token, not even its length.
        is_right = hmac.compare_digest(_digest(token.strip()), self._digest)
        return is_right and scheme.lower() == "bearer"


def _digest(token: str) -> bytes:
    return hashlib.sha256(token.encode("utf-8", "surrogateescape")).digest()
