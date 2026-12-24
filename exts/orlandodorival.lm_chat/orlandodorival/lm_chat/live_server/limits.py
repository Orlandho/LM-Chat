# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The limits of the server, in one place."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Limits:
    """The defaults are the limits of the product. Only the tests use others.

    Times are in seconds.
    """

    call_seconds: float = 50.0
    """How long a call can wait. Codex gives up after 60 seconds (``tool_timeout_sec``,
    https://learn.chatgpt.com/docs/extend/mcp)."""
    calls: int = 8
    """Calls that wait or run at the same time, of all clients together."""
    message_bytes: int = 256 * 1024
    """A full batch of ``apply_scene_ops`` with 4 KB for each operation. Reading the worst message of this
    size holds the loop for about as long as one frame, and only a client with the token can send it."""
    head_bytes: int = 64 * 1024
    """The request line and the headers."""
    connections: int = 32
    sessions: int = 32
    """Sessions of the older protocol versions. A new one takes the place of the one used longest ago."""
    request_seconds: float = 10.0
    """How long a client can take to send a whole request, from its first byte or from connecting."""
    idle_seconds: float = 120.0
    """How long a connection stays open between two requests. Longer than HTTP clients keep an idle
    connection (Codex's, 90 seconds), so that the client is the one that closes it, and no request
    meets a connection that is being closed."""
    close_seconds: float = 0.4
    """``aclose`` takes four times this at most: twice for the answers, and twice for the calls."""
