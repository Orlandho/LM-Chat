# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Adapter for the Anthropic Messages API.

Owner: work piece (a), providers.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from ..domain.events import StreamEvent
from .base import ChatProvider, ChatRequest, ModelInfo, ProviderConfig


class AnthropicProvider(ChatProvider):
    """``POST {base_url}/messages`` with ``stream: true``; ``GET {base_url}/models``.

    Maps the first SYSTEM message to the top-level ``system`` field, TOOL messages to
    ``tool_result`` blocks in a user turn, and keeps reasoning signatures unchanged.
    """

    def __init__(self, config: ProviderConfig) -> None:
        self._config = config

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        """See ``ChatProvider.stream``."""
        raise NotImplementedError("work piece (a)")

    async def list_models(self) -> tuple[ModelInfo, ...]:
        """See ``ChatProvider.list_models``."""
        raise NotImplementedError("work piece (a)")

    async def aclose(self) -> None:
        """See ``ChatProvider.aclose``."""
        raise NotImplementedError("work piece (a)")
