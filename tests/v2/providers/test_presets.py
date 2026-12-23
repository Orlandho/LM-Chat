# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Provider presets and the adapter factory."""

from __future__ import annotations

import dataclasses

from orlandodorival.lm_chat.providers import ProviderKind
from orlandodorival.lm_chat.providers.anthropic import AnthropicProvider
from orlandodorival.lm_chat.providers.gemini import GeminiProvider
from orlandodorival.lm_chat.providers.openai_compat import OpenAICompatProvider
from orlandodorival.lm_chat.providers.presets import PRESETS, create_provider

from .fake_server import track


def test_presets_match_the_specified_endpoints() -> None:
    assert {name: (c.kind, c.base_url) for name, c in PRESETS.items()} == {
        "lm_studio": (ProviderKind.OPENAI_COMPAT, "http://localhost:1234/v1"),
        "ollama": (ProviderKind.OPENAI_COMPAT, "http://localhost:11434/v1"),
        "openai": (ProviderKind.OPENAI_COMPAT, "https://api.openai.com/v1"),
        "gemini": (ProviderKind.GEMINI, "https://generativelanguage.googleapis.com/v1beta"),
        "gemini_openai": (
            ProviderKind.OPENAI_COMPAT,
            "https://generativelanguage.googleapis.com/v1beta/openai",
        ),
        "anthropic": (ProviderKind.ANTHROPIC, "https://api.anthropic.com/v1"),
    }
    assert all(c.api_key == "" for c in PRESETS.values())


async def test_create_provider_picks_the_adapter_by_kind() -> None:
    assert isinstance(track(create_provider(PRESETS["anthropic"])), AnthropicProvider)
    assert isinstance(track(create_provider(PRESETS["gemini"])), GeminiProvider)
    for name in ("lm_studio", "ollama", "openai", "gemini_openai"):
        assert isinstance(track(create_provider(PRESETS[name])), OpenAICompatProvider)


def test_presets_are_read_only_and_copyable() -> None:
    config = dataclasses.replace(PRESETS["openai"], api_key="k")
    assert config.api_key == "k"
    assert PRESETS["openai"].api_key == ""
