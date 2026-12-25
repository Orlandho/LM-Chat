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
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from http import HTTPStatus

from ..domain.errors import ProviderError, ProviderErrorKind
from ..domain.events import StreamError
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


def is_unreachable(error: ProviderError | StreamError) -> bool:
    """Whether ``error`` says that nobody answered: the server is off, or it is not at that address.

    Any answer, also a refusal or an error of the server, says that it is there.
    """
    if error.kind is ProviderErrorKind.TIMEOUT:
        return error.status is None  # else a server that is there waited in vain for another one
    return error.kind is ProviderErrorKind.NETWORK


def never_got_there(error: ProviderError | StreamError) -> bool:
    """Whether a request may not have left at all, for an address or a key that cannot be sent.

    Of ``ChatProvider.list_models`` it is sure. In a stream, a server can say an unknown error too.
    """
    return error.kind is ProviderErrorKind.UNKNOWN and error.status is None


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
    whether it runs. ``mcp_servers_starting`` names those that do not run yet and have not failed.
    ``unsaved_changes`` None means that nobody knows, or that no stage is open.
    """

    connection: ModelState
    why: str = ""
    model: str = ""
    mcp_servers: tuple[tuple[str, bool], ...] = ()
    turn_running: bool = False
    unsaved_changes: bool | None = None
    mcp_servers_starting: tuple[str, ...] = ()

    def to_json(self) -> JsonObject:
        """The same as a JSON object, with the names of the fields. ``mcp_servers`` is an object too.

        ``mcp_servers_starting`` is there only while a server is starting.
        """
        starting = self.mcp_servers_starting
        return {
            "connection": self.connection.value,
            "why": self.why,
            "model": self.model,
            "mcp_servers": dict(self.mcp_servers),
            "turn_running": self.turn_running,
            "unsaved_changes": self.unsaved_changes,
            **({"mcp_servers_starting": list(starting)} if starting else {}),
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

    def on_late_start(self, tell: Callable[[bool], None]) -> None:
        """Have ``tell`` called when an MCP server that was not ready runs, or fails (``McpHub``)."""
        if self._hub is not None:
            self._hub.on_late_start = tell

    async def ask(self, *, turn_running: bool, unsaved_changes: bool | None) -> AgentStatus:
        """The state now, with what the host knows. It raises nothing for a server that is down."""
        connection, why = await self._connection()
        servers = () if self._hub is None else self._hub.servers
        starting = tuple(server.name for server in self.mcp_servers if server.starting)
        return AgentStatus(connection, why, self._model, servers, turn_running, unsaved_changes, starting)

    async def unreachable(self) -> ProviderError | None:
        """Why nobody can reach the server of the model, or None if it answers, whatever it says.

        For a host that is about to say that the user can send a message.
        """
        error = await self._error()
        return error if error is not None and (is_unreachable(error) or never_got_there(error)) else None

    async def _connection(self) -> tuple[ModelState, str]:
        error = await self._error()
        if error is None:
            return ModelState.CONNECTED, ""
        state = ModelState.UNKNOWN if has_no_list(error) else ModelState.NOT_CONNECTED
        return state, short_line(error.message)

    async def _error(self) -> ProviderError | None:
        """What is wrong when the server is asked for its models."""
        try:
            async with asyncio.timeout(self._timeout_s):
                await self._provider.list_models()
        except TimeoutError:
            text = f"no answer in {self._timeout_s:g} s"
            return ProviderError(ProviderErrorKind.TIMEOUT, text, retryable=True)
        except ProviderError as exc:
            return exc
        return None
