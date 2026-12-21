# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Persistent app settings, Kit-free (port of v1 ``logic/settings_manager.py``).

File: ``~/.omni_lm_chat/settings.json`` (``default_settings_path``), the same file as
v1. ``SettingsStore.load`` reads the v1 format and the v2 format; ``save`` always
writes v2 (``SCHEMA_VERSION``), atomically and owner-only (``_files``).

v2 format::

    {"schema_version": 2,
     "active_profile": "LM Studio",
     "profiles": [{"name", "kind", "base_url", "api_key", "api_key_env": [...],
                   "default_model", "request_timeout_s", "connect_timeout_s"}],
     "mcp_servers": [{"name", "command", "args": [...], "env": {...}, "enabled"}],
     "budgets": {"max_tool_rounds", "max_repairs", "max_calls_per_round", "tool_timeout_s"}}

Tolerant load: unknown fields are ignored; a profile, server or budget entry that is
not valid is skipped with a warning that names the entry, never a value; a file from a
newer schema is read for the fields this version knows. A missing file gives
``default_settings()``. A file that is not a JSON object raises ``ConfigError``.

API keys: ``ProviderProfile.resolved_config`` takes the first non-empty environment
variable named in ``api_key_env``, then the key stored in the file. ``save`` writes
only the stored key, never a value read from the environment. No key is logged, and
``repr`` of a profile shows no key (``ProviderConfig.__repr__``).

From v1 the loader keeps each provider's name, URL, stored key, environment variable
(plus the ``GOOGLE_API_KEY`` fallback v1 used for Gemini), timeout and model, and the
MCP servers. It drops the "Local Cluster" pseudo-provider (v2 has no cluster router)
and v1's factory-default model names, which were placeholders rather than real
model ids; such a profile picks the first model the provider lists. ``extra_headers``
are not persisted.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

from ..agent.loop import AgentBudgets
from ..domain.errors import ConfigError
from ..domain.values import JsonObject, JsonValue
from ..providers.base import ProviderConfig, ProviderKind
from ..tools.mcp import McpServerConfig
from ._files import read_json_object, write_json_atomic

_LOG = logging.getLogger(__name__)

SCHEMA_VERSION = 2
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"

# v1 shipped these as factory defaults; none is a real model id.
_V1_PLACEHOLDER_MODELS = frozenset(
    {
        "deepseek-v4",
        "gpt-6-astra",
        "claude-opus-5-5-latest",
        "nvidia/nemotron-3.5-lightning",
        "gemini-3.8-flash",
        "local-model",
    }
)
_V1_CLUSTER_KEYS = frozenset({"cluster", "clusters", "local cluster", "local_cluster"})
_V1_ALIASES = {
    "lmstudio": "LM Studio",
    "lm_studio": "LM Studio",
    "muse": "LM Studio",
    "vllm": "LM Studio",
    "openai": "OpenAI API",
    "open_ai": "OpenAI API",
    "cloud": "OpenAI API",
    "claude": "Claude API",
    "anthropic": "Claude API",
    "nvidia": "NVIDIA Spark",
    "spark": "NVIDIA Spark",
    "nvidia_spark": "NVIDIA Spark",
    "nemotron": "NVIDIA Spark",
    "gemini": "Google Gemini API",
    "google": "Google Gemini API",
    "google_gemini": "Google Gemini API",
}


def default_settings_path() -> Path:
    """``~/.omni_lm_chat/settings.json``, the file v1 used too."""
    return Path.home() / ".omni_lm_chat" / "settings.json"


@dataclass(frozen=True, slots=True)
class ProviderProfile:
    """A named provider endpoint and its preferred model.

    ``config.api_key`` is the key stored in the settings file. ``api_key_env`` names
    environment variables checked first, in order, by ``resolved_config``.
    """

    name: str
    config: ProviderConfig
    default_model: str = ""
    api_key_env: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("a profile needs a name")

    def resolved_config(self, environ: Mapping[str, str] | None = None) -> ProviderConfig:
        """The config to connect with: the first non-empty ``api_key_env`` variable, else the stored key."""
        env = os.environ if environ is None else environ
        for variable in self.api_key_env:
            value = env.get(variable, "").strip()
            if value:
                return replace(self.config, api_key=value)
        return self.config

    def key_source(self, environ: Mapping[str, str] | None = None) -> str:
        """Where the key comes from, for display: ``env:<NAME>``, ``file`` or ``none``. Never the key."""
        env = os.environ if environ is None else environ
        for variable in self.api_key_env:
            if env.get(variable, "").strip():
                return f"env:{variable}"
        return "file" if self.config.api_key else "none"


@dataclass(frozen=True, slots=True)
class AppSettings:
    """Everything the composition root needs to build the object graph."""

    profiles: tuple[ProviderProfile, ...]
    active_profile: str
    mcp_servers: tuple[McpServerConfig, ...] = ()
    budgets: AgentBudgets = field(default_factory=AgentBudgets)

    def profile(self, name: str | None = None) -> ProviderProfile:
        """The profile ``name`` (default: the active one).

        Raises:
            ConfigError: no profile has that name.
        """
        wanted = self.active_profile if name is None else name
        for profile in self.profiles:
            if profile.name == wanted:
                return profile
        raise ConfigError(f"provider profile {wanted!r} is not defined")


def default_settings() -> AppSettings:
    """Settings used when no file exists: local servers first, cloud APIs keyed by env vars."""
    compat, anthropic, gemini = ProviderKind.OPENAI_COMPAT, ProviderKind.ANTHROPIC, ProviderKind.GEMINI
    gemini_keys = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
    profiles = (
        ProviderProfile("LM Studio", ProviderConfig(compat, "http://localhost:1234/v1")),
        ProviderProfile("Ollama", ProviderConfig(compat, "http://localhost:11434/v1")),
        ProviderProfile(
            "OpenAI", ProviderConfig(compat, "https://api.openai.com/v1"), api_key_env=("OPENAI_API_KEY",)
        ),
        ProviderProfile(
            "Anthropic",
            ProviderConfig(anthropic, "https://api.anthropic.com/v1"),
            api_key_env=("ANTHROPIC_API_KEY",),
        ),
        ProviderProfile(
            "Gemini",
            ProviderConfig(gemini, "https://generativelanguage.googleapis.com/v1beta"),
            api_key_env=gemini_keys,
        ),
        ProviderProfile(
            "Gemini (OpenAI-compatible)",
            ProviderConfig(compat, "https://generativelanguage.googleapis.com/v1beta/openai"),
            api_key_env=gemini_keys,
        ),
        ProviderProfile("NVIDIA", ProviderConfig(compat, NVIDIA_BASE_URL), api_key_env=("NVIDIA_API_KEY",)),
    )
    return AppSettings(profiles, active_profile="LM Studio")


class SettingsStore:
    """Reads and writes ``AppSettings`` as JSON at ``path``."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = default_settings_path() if path is None else path

    @property
    def path(self) -> Path:
        """The settings file."""
        return self._path

    def load(self) -> AppSettings:
        """Load settings, reading the v1 format too. A missing file gives defaults.

        Raises:
            ConfigError: the file exists but cannot be read or is not a JSON object.
        """
        data = read_json_object(self._path)
        if data is None:
            return default_settings()
        version = data.get("schema_version")
        if version is None and ("providers" in data or "default_provider" in data):
            return _from_v1(data)
        if not isinstance(version, int) or isinstance(version, bool):
            _LOG.warning("settings: no valid schema_version; reading as version %d", SCHEMA_VERSION)
        elif version > SCHEMA_VERSION:
            _LOG.warning(
                "settings: schema_version %d is newer than %d; unknown fields are ignored",
                version,
                SCHEMA_VERSION,
            )
        return _from_v2(data)

    def save(self, settings: AppSettings) -> None:
        """Write settings atomically (temp file, then replace) in the v2 format.

        Raises:
            ConfigError: the file could not be written; the previous file is unchanged.
        """
        write_json_atomic(self._path, to_json(settings))


def to_json(settings: AppSettings) -> JsonObject:
    """The v2 JSON object of ``settings``. Keys are the stored ones, never env values."""
    budgets = settings.budgets
    return {
        "schema_version": SCHEMA_VERSION,
        "active_profile": settings.active_profile,
        "profiles": [
            {
                "name": p.name,
                "kind": p.config.kind.value,
                "base_url": p.config.base_url,
                "api_key": p.config.api_key,
                "api_key_env": list(p.api_key_env),
                "default_model": p.default_model,
                "request_timeout_s": p.config.request_timeout_s,
                "connect_timeout_s": p.config.connect_timeout_s,
            }
            for p in settings.profiles
        ],
        "mcp_servers": [
            {
                "name": s.name,
                "command": s.command,
                "args": list(s.args),
                "env": dict(s.env),
                "enabled": s.enabled,
            }
            for s in settings.mcp_servers
        ],
        "budgets": {
            "max_tool_rounds": budgets.max_tool_rounds,
            "max_repairs": budgets.max_repairs,
            "max_calls_per_round": budgets.max_calls_per_round,
            "tool_timeout_s": budgets.tool_timeout_s,
        },
    }


# --- parsing helpers -------------------------------------------------------------


def _str(value: JsonValue, default: str = "") -> str:
    return value.strip() if isinstance(value, str) else default


def _positive(value: JsonValue, default: float) -> float:
    if isinstance(value, int | float) and not isinstance(value, bool) and value > 0:
        return float(value)
    return default


def _objects(value: JsonValue) -> list[JsonObject]:
    if not isinstance(value, list):
        return []
    return [cast("JsonObject", item) for item in value if isinstance(item, dict)]


def _str_tuple(value: JsonValue) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,) if value.strip() else ()
    if not isinstance(value, list):
        return ()
    return tuple(item.strip() for item in value if isinstance(item, str) and item.strip())


def _kind(value: JsonValue) -> ProviderKind:
    try:
        return ProviderKind(_str(value, ProviderKind.OPENAI_COMPAT.value))
    except ValueError:
        raise ValueError("unknown provider kind") from None


def _profile_v2(raw: JsonObject) -> ProviderProfile:
    config = ProviderConfig(
        _kind(raw.get("kind")),
        _str(raw.get("base_url")),
        api_key=_str(raw.get("api_key")),
        request_timeout_s=_positive(raw.get("request_timeout_s"), 120.0),
        connect_timeout_s=_positive(raw.get("connect_timeout_s"), 10.0),
    )
    return ProviderProfile(
        _str(raw.get("name")),
        config,
        default_model=_str(raw.get("default_model")),
        api_key_env=_str_tuple(raw.get("api_key_env")),
    )


def _mcp_server(raw: JsonObject) -> McpServerConfig:
    name, command = _str(raw.get("name")), _str(raw.get("command"))
    if not name or not command:
        raise ValueError("an MCP server needs a name and a command")
    raw_args = raw.get("args")
    args = tuple(a for a in raw_args if isinstance(a, str)) if isinstance(raw_args, list) else ()
    raw_env = raw.get("env")
    env = tuple((k, v) for k, v in raw_env.items() if isinstance(v, str)) if isinstance(raw_env, dict) else ()
    enabled = raw.get("enabled")
    return McpServerConfig(name, command, args, env, enabled if isinstance(enabled, bool) else True)


def _budgets(value: JsonValue) -> AgentBudgets:
    if value is None:
        return AgentBudgets()
    if not isinstance(value, dict):
        _LOG.warning("settings: 'budgets' is not an object; using the defaults")
        return AgentBudgets()
    defaults = AgentBudgets()
    ints = {
        key: value.get(key, getattr(defaults, key))
        for key in ("max_tool_rounds", "max_repairs", "max_calls_per_round")
    }
    timeout = value.get("tool_timeout_s", defaults.tool_timeout_s)
    if any(not isinstance(v, int) or isinstance(v, bool) for v in ints.values()) or not isinstance(
        timeout, int | float
    ):
        _LOG.warning("settings: 'budgets' has a value of the wrong type; using the defaults")
        return defaults
    try:
        return AgentBudgets(
            max_tool_rounds=cast("int", ints["max_tool_rounds"]),
            max_repairs=cast("int", ints["max_repairs"]),
            max_calls_per_round=cast("int", ints["max_calls_per_round"]),
            tool_timeout_s=float(timeout),
        )
    except ValueError as exc:
        _LOG.warning("settings: 'budgets' is not valid (%s); using the defaults", exc)
        return defaults


def _collect_profiles(entries: list[tuple[str, ProviderProfile | Exception]]) -> tuple[ProviderProfile, ...]:
    profiles: list[ProviderProfile] = []
    names: set[str] = set()
    for label, result in entries:
        if isinstance(result, Exception):
            _LOG.warning("settings: provider profile %s skipped: %s", label, result)
        elif result.name in names:
            _LOG.warning("settings: duplicate provider profile %r skipped", result.name)
        else:
            names.add(result.name)
            profiles.append(result)
    return tuple(profiles)


def _collect_servers(raw: JsonValue) -> tuple[McpServerConfig, ...]:
    servers: list[McpServerConfig] = []
    for number, entry in enumerate(_objects(raw), start=1):
        try:
            servers.append(_mcp_server(entry))
        except ValueError as exc:
            _LOG.warning("settings: MCP server #%d skipped: %s", number, exc)
    return tuple(servers)


def _finish(
    profiles: tuple[ProviderProfile, ...],
    active: str,
    servers: tuple[McpServerConfig, ...],
    budgets: AgentBudgets,
) -> AppSettings:
    if not profiles:
        _LOG.warning("settings: no valid provider profile; using the default profiles")
        defaults = default_settings()
        profiles, fallback = defaults.profiles, defaults.active_profile
    else:
        fallback = profiles[0].name
    if active not in {p.name for p in profiles}:
        if active:
            _LOG.warning("settings: active profile %r is not defined; using %r", active, fallback)
        active = fallback
    return AppSettings(profiles, active, servers, budgets)


def _from_v2(data: JsonObject) -> AppSettings:
    entries: list[tuple[str, ProviderProfile | Exception]] = []
    for number, raw in enumerate(_objects(data.get("profiles")), start=1):
        try:
            entries.append((f"#{number}", _profile_v2(raw)))
        except ValueError as exc:
            entries.append((f"#{number}", exc))
    return _finish(
        _collect_profiles(entries),
        _str(data.get("active_profile")),
        _collect_servers(data.get("mcp_servers")),
        _budgets(data.get("budgets")),
    )


# --- v1 ----------------------------------------------------------------------------


def _v1_kind(name: str, raw: JsonObject) -> ProviderKind:
    provider_key = _str(raw.get("provider_key")).lower()
    host = (urlsplit(_str(raw.get("base_url"))).hostname or "").lower()
    if provider_key in ("claude", "anthropic") or host == "api.anthropic.com" or name == "Claude API":
        return ProviderKind.ANTHROPIC
    return ProviderKind.OPENAI_COMPAT


def _v1_profile(name: str, raw: JsonObject) -> ProviderProfile:
    env_key = _str(raw.get("env_key"))
    api_key_env = (env_key,) if env_key else ()
    if env_key == "GEMINI_API_KEY":
        api_key_env = ("GEMINI_API_KEY", "GOOGLE_API_KEY")  # v1's fallback
    model = _str(raw.get("default_model"))
    config = ProviderConfig(
        _v1_kind(name, raw),
        _str(raw.get("base_url")),
        api_key=_str(raw.get("api_key")),
        request_timeout_s=_positive(raw.get("timeout"), 120.0),
    )
    return ProviderProfile(
        name,
        config,
        default_model="" if model in _V1_PLACEHOLDER_MODELS else model,
        api_key_env=api_key_env,
    )


def _v1_is_cluster(name: str, raw: JsonObject) -> bool:
    return name.lower() in _V1_CLUSTER_KEYS or _str(raw.get("provider_key")).lower() in _V1_CLUSTER_KEYS


def _v1_active(value: str, names: set[str]) -> str:
    if value in names:
        return value
    clean = value.lower().strip()
    alias = _V1_ALIASES.get(clean) or _V1_ALIASES.get(clean.replace(" ", "_"))
    return alias if alias is not None else value


def _from_v1(data: JsonObject) -> AppSettings:
    _LOG.info("settings: reading the v1 format; it is saved as version %d on the next save", SCHEMA_VERSION)
    providers = data.get("providers")
    entries: list[tuple[str, ProviderProfile | Exception]] = []
    if isinstance(providers, dict):
        for name, raw in providers.items():
            if not isinstance(raw, dict) or _v1_is_cluster(name, cast("JsonObject", raw)):
                continue
            try:
                entries.append((repr(name), _v1_profile(name, cast("JsonObject", raw))))
            except ValueError as exc:
                entries.append((repr(name), exc))
    profiles = _collect_profiles(entries)
    active = _v1_active(_str(data.get("default_provider")), {p.name for p in profiles})
    return _finish(profiles, active, _collect_servers(data.get("mcp_servers")), AgentBudgets())
