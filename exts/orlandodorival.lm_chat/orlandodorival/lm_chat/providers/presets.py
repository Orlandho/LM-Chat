# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Default endpoints of the supported providers. Owner: work piece (a).

``PRESETS`` holds configs without credentials; build the final config with
``dataclasses.replace(PRESETS["openai"], api_key=...)``.

Sources:
    LM Studio      http://localhost:1234/v1   https://lmstudio.ai/docs/developer/openai-compat/models
    Ollama         http://localhost:11434/v1  https://ollama.com/blog/openai-compatibility
    OpenAI         https://api.openai.com/v1  https://platform.openai.com/docs/api-reference/chat
    Gemini         https://generativelanguage.googleapis.com/v1beta
                   https://aistudio.google.com/api-reference/generate-content/stream-generate-content
    Gemini (OpenAI-compatible endpoint)
                   https://generativelanguage.googleapis.com/v1beta/openai  https://aistudio.google.com/docs/openai
    Anthropic      https://api.anthropic.com/v1  https://platform.claude.com/docs/en/api/models/list
"""

from __future__ import annotations

from types import MappingProxyType

from .anthropic import AnthropicProvider
from .base import ChatProvider, ProviderConfig, ProviderKind
from .gemini import GeminiProvider
from .openai_compat import OpenAICompatProvider

PRESETS: MappingProxyType[str, ProviderConfig] = MappingProxyType(
    {
        "lm_studio": ProviderConfig(ProviderKind.OPENAI_COMPAT, "http://localhost:1234/v1"),
        "ollama": ProviderConfig(ProviderKind.OPENAI_COMPAT, "http://localhost:11434/v1"),
        "openai": ProviderConfig(ProviderKind.OPENAI_COMPAT, "https://api.openai.com/v1"),
        "gemini": ProviderConfig(ProviderKind.GEMINI, "https://generativelanguage.googleapis.com/v1beta"),
        "gemini_openai": ProviderConfig(
            ProviderKind.OPENAI_COMPAT, "https://generativelanguage.googleapis.com/v1beta/openai"
        ),
        "anthropic": ProviderConfig(ProviderKind.ANTHROPIC, "https://api.anthropic.com/v1"),
    }
)


def create_provider(config: ProviderConfig) -> ChatProvider:
    """Build the adapter that speaks ``config.kind``."""
    if config.kind is ProviderKind.ANTHROPIC:
        return AnthropicProvider(config)
    if config.kind is ProviderKind.GEMINI:
        return GeminiProvider(config)
    return OpenAICompatProvider(config)
