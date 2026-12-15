# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Provider port: one streaming chat call and a model catalog."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

from ..domain.events import StreamEvent
from ..domain.messages import Message, Role
from ..domain.tools import ToolSpec


class ProviderKind(StrEnum):
    """Wire protocol spoken by a provider."""

    OPENAI_COMPAT = "openai_compat"
    ANTHROPIC = "anthropic"


@dataclass(frozen=True, slots=True)
class ProviderConfig:
    """Connection settings for one provider endpoint.

    ``base_url`` includes the API version prefix, e.g. "http://localhost:1234/v1".
    ``api_key`` and ``extra_headers`` are excluded from ``repr``. An empty key means
    no auth header is sent.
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


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """One entry of the provider model catalog."""

    id: str
    display_name: str | None = None
    context_length: int | None = None


@dataclass(frozen=True, slots=True)
class ChatRequest:
    """Provider-neutral chat request.

    A SYSTEM message, if any, must be first. ``temperature`` and
    ``max_output_tokens`` are omitted from the wire request when None (the Anthropic
    adapter still sends its own default ``max_tokens``, which that API requires).
    """

    model: str
    messages: tuple[Message, ...]
    tools: tuple[ToolSpec, ...] = ()
    temperature: float | None = None
    max_output_tokens: int | None = None

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError("model is required")
        if not self.messages:
            raise ValueError("at least one message is required")
        if any(m.role == Role.SYSTEM for m in self.messages[1:]):
            raise ValueError("a SYSTEM message may only be the first message")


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

    async def aclose(self) -> None:
        """Release the HTTP session. Idempotent."""
        ...
