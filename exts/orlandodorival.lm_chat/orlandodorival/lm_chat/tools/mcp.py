# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""MCP client: exposes tools of configured MCP servers as EXTERNAL tools.

Server tool descriptions and outputs are untrusted data. Owner: work piece (c),
agent and tools.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from .base import Tool


@dataclass(frozen=True, slots=True)
class McpServerConfig:
    """A stdio MCP server launched as a subprocess. ``env`` is excluded from ``repr``."""

    name: str
    command: str
    args: tuple[str, ...] = ()
    env: tuple[tuple[str, str], ...] = field(default=(), repr=False)
    enabled: bool = True


class McpHub:
    """Owns the MCP server subprocesses and their tools."""

    def __init__(self, servers: Sequence[McpServerConfig]) -> None:
        self._servers = tuple(servers)

    async def start(self) -> tuple[Tool, ...]:
        """Start enabled servers and return their tools, named ``mcp__<server>__<tool>``.

        A server that fails to start is skipped and logged; it does not fail the others.
        """
        raise NotImplementedError("work piece (c)")

    async def aclose(self) -> None:
        """Stop every server process. Idempotent."""
        raise NotImplementedError("work piece (c)")
