# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""How the agent is doing, for whoever asks: a person, or a program that watches a server (LMCHAT-106).

``StatusProbe`` finds out when it is asked, and never in the background. For the model it asks its server
for the list of models, which costs nothing, and waits ``STATUS_TIMEOUT_S`` at most. A server that answers
but gives no such list may still work: that is ``ModelState.UNKNOWN``, and not connected.

The host adds what only it knows: whether a turn runs, and whether there are changes that are not saved.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import StrEnum
from http import HTTPStatus

from ..domain.errors import ProviderError, ProviderErrorKind
from ..domain.values import JsonObject
from ..providers.base import ChatProvider
from ..tools.mcp import McpHub, McpServerState
from .activity import short_line

STATUS_TIMEOUT_S = 5.0

# The server is there, and what it said is no list of models.
_NO_LIST = frozenset(
    {
        ProviderErrorKind.NOT_FOUND,
        ProviderErrorKind.BAD_REQUEST,
        ProviderErrorKind.PROTOCOL,
        ProviderErrorKind.UNKNOWN,
    }
)


def has_no_list(error: ProviderError) -> bool:
    """Whether ``error``, of ``ChatProvider.list_models``, says that the server is there without a list."""
    return error.kind in _NO_LIST or error.status == HTTPStatus.NOT_IMPLEMENTED


class ModelState(StrEnum):
    """Whether the server of the model answers."""

    CONNECTED = "connected"
    NOT_CONNECTED = "not_connected"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class AgentStatus:
    """The state of the agent at one moment.

    ``why`` says what is wrong, unless the connection is CONNECTED. It comes from the server in part, is
    one line and has no keys. ``mcp_servers`` has the name of each MCP server that is turned on, and
    whether it runs. ``unsaved_changes`` None means that nobody knows, or that no stage is open.
    """

    connection: ModelState
    why: str = ""
    model: str = ""
    mcp_servers: tuple[tuple[str, bool], ...] = ()
    turn_running: bool = False
    unsaved_changes: bool | None = None

    def to_json(self) -> JsonObject:
        """The same as a JSON object, with the names of the fields. ``mcp_servers`` is an object too."""
        return {
            "connection": self.connection.value,
            "why": self.why,
            "model": self.model,
            "mcp_servers": dict(self.mcp_servers),
            "turn_running": self.turn_running,
            "unsaved_changes": self.unsaved_changes,
        }


class StatusProbe:
    """Finds the state of one agent graph (``app.compose.Services``)."""

    def __init__(
        self, provider: ChatProvider, model: str, hub: McpHub | None, *, timeout_s: float = STATUS_TIMEOUT_S
    ) -> None:
        self._provider = provider
        self._model = model
        self._hub = hub
        self._timeout_s = timeout_s

    @property
    def mcp_servers(self) -> tuple[McpServerState, ...]:
        """The MCP servers that are turned on, in the order of the settings. It asks nobody."""
        return () if self._hub is None else self._hub.states

    async def ask(self, *, turn_running: bool, unsaved_changes: bool | None) -> AgentStatus:
        """The state now, with what the host knows. It raises nothing for a server that is down."""
        connection, why = await self._connection()
        servers = () if self._hub is None else self._hub.servers
        return AgentStatus(connection, why, self._model, servers, turn_running, unsaved_changes)

    async def _connection(self) -> tuple[ModelState, str]:
        try:
            async with asyncio.timeout(self._timeout_s):
                await self._provider.list_models()
        except TimeoutError:
            return ModelState.NOT_CONNECTED, f"no answer in {self._timeout_s:g} s"
        except ProviderError as exc:
            state = ModelState.UNKNOWN if has_no_list(exc) else ModelState.NOT_CONNECTED
            return state, short_line(exc.message)
        return ModelState.CONNECTED, ""
