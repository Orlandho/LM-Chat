# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Provider port: one streaming chat call and a model catalog."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from ipaddress import ip_address
from typing import Protocol
from urllib.parse import urlsplit

from ..domain.errors import ProviderError
from ..domain.events import StreamError, StreamEvent
from ..domain.messages import Message, Role
from ..domain.tools import ToolChoice, ToolChoiceMode, ToolSpec

ASSUMED_WINDOW = 32_000
"""Tokens. A model with less refuses what is too long for it, and the request then goes shorter."""
CUT_OFF = "the answer was cut off"
"""How the text of a ``StreamError`` starts that ended an answer which had begun (``was_cut_off``)."""
_LM_STUDIO_VARIANT = re.compile(r"@[^/@]*$|:\d+$")
"""How LM Studio marks one of several files of a model, or one of several times that it is loaded."""
_USUAL_PORTS = {"http": 80, "https": 443}
_OWN_NAMES = (".localhost", ".local", ".lan", ".internal", ".home.arpa")


class ProviderKind(StrEnum):
    """Wire protocol spoken by a provider."""

    OPENAI_COMPAT = "openai_compat"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"


def redact_url(url: str) -> str:
    """Return ``url`` without userinfo, query or fragment, for ``repr`` and logs.

    Credentials can hide in each of those parts (``https://user:key@host``,
    ``?key=...``). A URL that cannot be parsed is replaced by a placeholder.
    """
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        port = parts.port
    except ValueError:
        return "<invalid url>"
    if ":" in host:
        host = f"[{host}]"  # IPv6 literal
    netloc = f"{host}:{port}" if port else host
    return f"{parts.scheme}://{netloc}{parts.path}"


def server_origin(url: str) -> str:
    """The server of an http(s) ``url`` as ``scheme://host[:port]``, without the usual port; "" if not valid.

    Two addresses with the same origin reach the same server, which is what a saved key is bound to. So a host
    with a character that another reader of the address could take for its end counts as not valid.
    """
    try:
        parts = urlsplit(url)
        host, port = parts.hostname or "", parts.port
    except ValueError:
        return ""
    if parts.scheme not in _USUAL_PORTS or not host or not all(c.isalnum() or c in "-._:" for c in host):
        return ""
    if ":" in host:
        host = f"[{host}]"  # IPv6 literal
    return f"{parts.scheme}://{host}" + ("" if port in (None, _USUAL_PORTS[parts.scheme]) else f":{port}")


def was_cut_off(error: ProviderError | StreamError) -> bool:
    """Whether ``error`` ended an answer that had begun, so its server was there and has the model."""
    return error.message.startswith(CUT_OFF)


def is_own_server(url: str) -> bool:
    """Whether ``url`` is a server of the user or of their network, and not one of the internet.

    By its name only, so that nobody is asked: this computer, a private address, or a name that no public
    server has, as ``gpu`` or ``gpu.local``.
    """
    try:
        host = (urlsplit(url).hostname or "").rstrip(".").lower()
    except ValueError:
        return False
    try:
        address = ip_address(host.partition("%")[0])
    except ValueError:
        return bool(host) and ("." not in host or host.endswith(_OWN_NAMES))
    return address.is_loopback or address.is_private or address.is_link_local


@dataclass(frozen=True, slots=True, repr=False)
class ProviderConfig:
    """Connection settings for one provider endpoint.

    ``base_url`` includes the API version prefix, e.g. "http://localhost:1234/v1".
    An empty key means no auth header is sent.

    ``repr`` shows no credentials: ``api_key`` and ``extra_headers`` are left out, and
    ``base_url`` is shown without its userinfo, query and fragment (``redact_url``).
    """

    kind: ProviderKind
    base_url: str
    api_key: str = field(default="", repr=False)
    request_timeout_s: float = 120.0
    connect_timeout_s: float = 10.0
    extra_headers: tuple[tuple[str, str], ...] = field(default=(), repr=False)

    def __post_init__(self) -> None:
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError("base_url must be an http(s) URL")
        if self.request_timeout_s <= 0 or self.connect_timeout_s <= 0:
            raise ValueError("timeouts must be positive")

    def __repr__(self) -> str:
        return (
            f"ProviderConfig(kind={self.kind.value!r}, base_url={redact_url(self.base_url)!r}, "
            f"has_api_key={bool(self.api_key)}, request_timeout_s={self.request_timeout_s!r}, "
            f"connect_timeout_s={self.connect_timeout_s!r}, extra_headers={len(self.extra_headers)})"
        )


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """One entry of the provider model catalog.

    ``in_lm_studio`` and ``in_ollama``: it says that the server is that program.
    """

    id: str
    display_name: str | None = None
    context_length: int | None = None
    in_lm_studio: bool = False
    in_ollama: bool = False


def is_listed(models: Sequence[ModelInfo], model: str) -> bool:
    """Whether ``model`` is one of ``models``, by any of the names that its server takes for it."""
    name = model.casefold()
    names = {entry.id.casefold() for entry in models}
    if name in names or f"{name}:latest" in names:  # Ollama adds that tag to a name without one
        return True
    if not any(entry.in_lm_studio for entry in models):
        return False
    return _short_name(name) in {_short_name(other) for other in names}


def _short_name(name: str) -> str:
    """``name`` in LM Studio without its author, and without what tells one copy from another."""
    return _LM_STUDIO_VARIANT.sub("", name).rpartition("/")[2]


def is_another_model(answered: str, asked: str) -> bool:
    """Whether LM Studio answered with another model than the one that was asked for, for certain.

    It answers any name with the model that it has loaded, if that is the only one, and says its name. That
    can be longer or shorter than the one asked for, as that of a file is.
    """
    one, other = _short_name(answered.casefold()), _short_name(asked.casefold())
    return not (one.startswith(other) or other.startswith(one))


@dataclass(frozen=True, slots=True)
class ChatRequest:
    """Provider-neutral chat request.

    A SYSTEM message, if any, must be first. ``temperature`` and
    ``max_output_tokens`` are omitted from the wire request when None (the Anthropic
    adapter still sends its own default ``max_tokens``, which that API requires).

    ``tool_choice`` None leaves the provider default (the model decides). REQUIRED and
    TOOL need ``tools``, and TOOL must name one of them. Adapters send it only with a
    non-empty tool list.

    ``closed_tools``: with an empty ``tools``, the tools that the earlier requests of this
    turn offered and that the model can no longer call. An adapter whose API needs the same
    tool list in every request of a turn declares them as not callable; the others ignore it.

    ``closing_note`` is a text of the app itself about this request, which must end with tool
    results. Each adapter puts it where its API takes the app's words (after the results for
    Anthropic, at the end of the system prompt for the others), never inside a tool result,
    which a model must not take instructions from.
    """

    model: str
    messages: tuple[Message, ...]
    tools: tuple[ToolSpec, ...] = ()
    temperature: float | None = None
    max_output_tokens: int | None = None
    tool_choice: ToolChoice | None = None
    closed_tools: tuple[ToolSpec, ...] = ()
    closing_note: str = ""

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError("model is required")
        if not self.messages:
            raise ValueError("at least one message is required")
        if any(m.role == Role.SYSTEM for m in self.messages[1:]):
            raise ValueError("a SYSTEM message may only be the first message")
        if self.tools and self.closed_tools:
            raise ValueError("closed_tools needs an empty tools")
        if self.closing_note and self.messages[-1].role != Role.TOOL:
            raise ValueError("closing_note needs a tool result as the last message")
        choice = self.tool_choice
        if choice is not None and choice.mode in (ToolChoiceMode.REQUIRED, ToolChoiceMode.TOOL):
            if not self.tools:
                raise ValueError(f"tool_choice {choice.mode.value!r} needs at least one tool")
            if choice.mode == ToolChoiceMode.TOOL and all(t.name != choice.tool_name for t in self.tools):
                raise ValueError(f"tool_choice names a tool that is not offered: {choice.tool_name!r}")


class ChatProvider(Protocol):
    """A chat backend.

    ``stream`` contract:
        1. Yields TextDelta, ReasoningDelta and ToolCallDelta events, then exactly one
           Done or StreamError, then stops.
        2. Never raises for HTTP, network, timeout or protocol failures: they become a
           StreamError. Only ``asyncio.CancelledError`` propagates.
        3. Closing the iterator early (``aclose()``, ``break``, task cancellation)
           releases the HTTP connection.
        4. Message content and tool results are sent verbatim. Secrets never appear in
           events.
    """

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        """Stream one assistant response for ``request``."""
        ...

    async def list_models(self) -> tuple[ModelInfo, ...]:
        """Return the provider model catalog.

        Raises:
            ProviderError: the catalog could not be fetched.
        """
        ...

    async def context_window(self, model: str) -> int | None:
        """How many tokens the request and the answer can have together with ``model`` right now.

        None when the server does not say, or cannot be asked. Never raises, and answers within a few
        seconds. This is about the model as it is loaded, which can be less than it was trained for.
        """
        return None

    def assumed_window(self) -> int:
        """The context window to count on while ``context_window`` gives none: a prudent size."""
        return ASSUMED_WINDOW

    async def aclose(self) -> None:
        """Release the HTTP session. Idempotent."""
        ...
