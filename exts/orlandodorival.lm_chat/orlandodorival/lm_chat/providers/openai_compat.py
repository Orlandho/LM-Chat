# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Adapter for OpenAI-compatible Chat Completions endpoints.

Covers LM Studio and Ollama (``/v1``), OpenAI, and Gemini through its OpenAI
compatibility endpoint. Owner: work piece (a), providers.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from ..domain.events import StreamEvent
from .base import ChatProvider, ChatRequest, ModelInfo, ProviderConfig


class OpenAICompatProvider(ChatProvider):
    """``POST {base_url}/chat/completions`` with ``stream: true``; ``GET {base_url}/models``."""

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
