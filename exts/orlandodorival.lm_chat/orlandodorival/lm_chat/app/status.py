# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""How the agent is doing, for whoever asks: a person, or a program that watches a server (LMCHAT-106).

``StatusProbe`` finds out when it is asked, and never in the background. For the model it asks its server
for the list of models, which costs nothing, and waits ``STATUS_TIMEOUT_S`` at most.

What the list says about the model (LMCHAT-167)
    A server that is there can still have no answer to give: the model was deleted, or none is loaded. So
    the list itself counts, and not only that there is one. How much it says depends on the server
    (``why_not_listed``, looked up on 2026-12-25):

    - LM Studio lists what it can answer with: all that was downloaded, or only what is loaded if its user
      turned loading on demand off. Ollama lists all its models, but not always those of its cloud.
    - vLLM, LiteLLM, OpenRouter, OpenAI, Anthropic and Gemini can answer to a name that they do not list: an
      alias, another page of the list, a route. llama.cpp answers to any name. There, a name that is missing
      is only a reason to look (``Doubt.NOT_LISTED``).
    - A server that answers and gives no list may work too (``Doubt.NO_LIST``).
    - Some of the internet give their list to everybody, and want a key for a message. So without a key the
      list says nothing (``Doubt.NO_KEY``). That a key is wrong, such a server says only to a message.

    No message is held back for any of this: the user can send, and the answer is the better witness.

The host adds what only it knows: whether a turn runs, and whether there are changes that are not saved.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from http import HTTPStatus

from ..domain.errors import ConfigError, LMChatError, ProviderError, ProviderErrorCause, ProviderErrorKind
from ..domain.events import StreamError
from ..domain.values import JsonObject
from ..providers.base import ChatProvider, ModelInfo, is_listed, was_cut_off
from ..tools._text import quote_line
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
_MAX_NAME = 80
_NO_KEY = "there is no key for its server, and most of them want one for a message"
_NO_CHAT = ("embed", "rerank", "minilm", "bge-", "whisper", "tts", "moderation")
"""In the name of a model that cannot chat. LM Studio and Ollama list those that they have too."""


class NoModelsError(ConfigError):
    """The server answers and lists no model that can chat. One can appear later."""


class ModelMissingError(NoModelsError):
    """The server lists its models, and the one that LM Chat uses is not there. It can come back."""


class Doubt(StrEnum):
    """Why nobody knows whether the server of the model has it."""

    NO_LIST = "no list"
    NOT_LISTED = "not listed"
    NO_KEY = "no key"
    """It gives its list to everybody, and LM Chat has no key for it. Most servers want one for a message."""


def has_no_list(error: ProviderError) -> bool:
    """Whether ``error``, of ``ChatProvider.list_models``, says that the server is there without a list."""
    return error.kind in _NO_LIST or error.status == HTTPStatus.NOT_IMPLEMENTED


def is_no_word_on_the_model(error: ProviderError) -> bool:
    """Whether ``error``, of ``ChatProvider.list_models``, says nothing about a message to the model.

    Some servers have no list, and some keys may chat and not see it: HTTP 403, or 401 with a cause.
    """
    if never_got_there(error):
        return False
    return has_no_list(error) or is_not_allowed(error)


def is_not_allowed(error: ProviderError | StreamError) -> bool:
    """Whether ``error`` says that the server knows the key, which may not do this."""
    return error.status == HTTPStatus.FORBIDDEN or error.cause is ProviderErrorCause.NOT_ALLOWED


def is_unreachable(error: ProviderError | StreamError) -> bool:
    """Whether ``error`` says that nobody answered: the server is off, or it is not at that address.

    Any answer, also a refusal or an error of the server, says that it is there. So does half an answer: then
    nobody knows whether it still is.
    """
    if was_cut_off(error):
        return False
    if error.kind is ProviderErrorKind.TIMEOUT:
        return error.status is None  # else a server that is there waited in vain for another one
    return error.kind is ProviderErrorKind.NETWORK


def can_chat(model: str) -> bool:
    """Whether ``model`` can, as far as its name says. Some servers list those for search and speech too."""
    return not any(word in model.casefold() for word in _NO_CHAT)


def why_not_listed(
    models: Sequence[ModelInfo], model: str, *, own_server: bool
) -> NoModelsError | Doubt | None:
    """What the list of a server says against ``model``, or None if it is there (see the module docstring).

    ``own_server``: it is one of the user or of their network, where an empty list means what it says.
    """
    if is_listed(models, model):
        return None
    if not models:
        return NoModelsError("the server lists no models") if own_server else Doubt.NOT_LISTED
    of_ollama = any(entry.in_ollama for entry in models) and not model.endswith(("cloud", ":cloud"))
    if of_ollama or any(entry.in_lm_studio for entry in models):
        return ModelMissingError(f"the model {quote_line(model, _MAX_NAME)} is not in the list of the server")
    return Doubt.NOT_LISTED


def never_got_there(error: ProviderError | StreamError) -> bool:
    """Whether a request may not have left at all, for an address or a key that cannot be sent.

    Of ``ChatProvider.list_models`` it is sure. In a stream, a server can say an unknown error too.
    """
    return error.kind is ProviderErrorKind.UNKNOWN and error.status is None


class ModelState(StrEnum):
    """Whether the server of the model answers, and has the model."""

    CONNECTED = "connected"
    NOT_CONNECTED = "not_connected"
    NO_MODEL = "no_model"
    """The server answers, and does not have the model."""
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class Look:
    """What one question to the server of the model found.

    ``error`` is why a message would get no answer now, and ``doubt`` why nobody can tell. Without both, the
    server has the model.
    """

    error: LMChatError | None = None
    doubt: Doubt | None = None
    why: str = ""
    """Some words about either, on one line. The server can have said them."""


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
        self,
        provider: ChatProvider,
        model: str,
        hub: McpHub | None,
        *,
        own_server: bool = True,
        has_key: bool = True,
        timeout_s: float = STATUS_TIMEOUT_S,
    ) -> None:
        self._provider = provider
        self._model = model
        self._hub = hub
        self._own_server = own_server
        self.has_no_key = not own_server and not has_key
        """Whether a server of the internet gets no key, so that its list says nothing about a message."""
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

    async def look(self, timeout_s: float | None = None) -> Look:
        """Ask the server whether it has the model. It raises nothing for a server that is down.

        For a host that is about to say that the user can send a message. ``timeout_s`` None is that of the
        constructor.
        """
        look = await self._ask_for_the_list(self._timeout_s if timeout_s is None else timeout_s)
        if look.error is None and self.has_no_key:
            return Look(doubt=Doubt.NO_KEY, why=_NO_KEY)
        return look

    async def _ask_for_the_list(self, wait_s: float) -> Look:
        try:
            async with asyncio.timeout(wait_s):
                models = await self._provider.list_models()
        except TimeoutError:
            text = f"no answer in {wait_s:g} s"
            return Look(ProviderError(ProviderErrorKind.TIMEOUT, text, retryable=True), why=text)
        except ProviderError as exc:
            why = short_line(exc.message)
            if is_no_word_on_the_model(exc):
                return Look(doubt=Doubt.NO_LIST, why=f"its server gives no list of models: {why}")
            return Look(exc, why=why)
        found = why_not_listed(models, self._model, own_server=self._own_server)
        if isinstance(found, Doubt):
            return Look(doubt=found, why="the list of its server does not have it")
        return Look(found, why="" if found is None else short_line(str(found)))

    async def _connection(self) -> tuple[ModelState, str]:
        look = await self.look()
        if look.doubt is not None:
            return ModelState.UNKNOWN, look.why
        if look.error is None:
            return ModelState.CONNECTED, ""
        state = ModelState.NO_MODEL if isinstance(look.error, NoModelsError) else ModelState.NOT_CONNECTED
        return state, look.why
