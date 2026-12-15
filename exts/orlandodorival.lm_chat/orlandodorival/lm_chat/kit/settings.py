# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Persistent app settings. Pure Python: no omni imports; the path is injected.

Owner: work piece (e), migration (port of v1 ``logic/settings_manager.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..agent.loop import AgentBudgets
from ..providers.base import ProviderConfig
from ..tools.mcp import McpServerConfig


@dataclass(frozen=True, slots=True)
class ProviderProfile:
    """A named provider endpoint and its preferred model."""

    name: str
    config: ProviderConfig
    default_model: str = ""


@dataclass(frozen=True, slots=True)
class AppSettings:
    """Everything the composition root needs to build the object graph."""

    profiles: tuple[ProviderProfile, ...]
    active_profile: str
    mcp_servers: tuple[McpServerConfig, ...] = ()
    budgets: AgentBudgets = field(default_factory=AgentBudgets)


class SettingsStore:
    """Reads and writes ``AppSettings`` as JSON at ``path``."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def load(self) -> AppSettings:
        """Load settings, reading the v1 format too. A missing file gives defaults.

        Raises:
            ConfigError: the file exists but cannot be read or parsed.
        """
        raise NotImplementedError("work piece (e)")

    def save(self, settings: AppSettings) -> None:
        """Write settings atomically (temp file, then replace) in the v2 format."""
        raise NotImplementedError("work piece (e)")
