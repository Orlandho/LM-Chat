# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Persistent app settings, Kit-free (port of v1 ``logic/settings_manager.py``).

File: ``$LM_CHAT_SETTINGS_PATH`` when set, else ``~/.omni_lm_chat/settings.json``, the same
file as v1 (``default_settings_path``). ``SettingsStore.load`` reads the v1 format and the
v2 format; ``save`` always writes v2 (``SCHEMA_VERSION``), atomically and owner-only
(``_files``). A host gets its settings from ``app.environment``, which puts the environment
variables for provider, address and model over the file.

v2 format::

    {"schema_version": 2,
     "active_profile": "LM Studio",
     "profiles": [{"name", "kind", "base_url", "api_key", "api_key_env": [...],
                   "default_model", "request_timeout_s", "connect_timeout_s",
                   "context_window", "temperature", "max_output_tokens"}],
     "live_server": {"enabled": false, "port": 28411},
     "mcp_servers": [{"name", "command", "args": [...], "env": {...}, "enabled"}],
     "use_mcp_servers": true,
     "mcp_start_timeout_s": 60,
     "budgets": {"max_tool_rounds", "max_repairs", "max_calls_per_round", "tool_timeout_s",
                 "approval_timeout_s"},
     "stage_changes": "ask",
     "approval_without_window": "deny-all",
     "allow_python": false,
     "allow_python_in_kit": false,
     "file_server": {"allow_writes": false, "save_on_exit": false},
     "save_history": true,
     "activity_log": null,
     "activity_detail": false}

Tolerant load: unknown fields are ignored; a profile, server or budget entry that is
not valid is skipped with a warning that names the entry, never a value; a file from a
newer schema is read for the fields this version knows. A missing file gives
``default_settings()``. A file that is not a JSON object raises ``ConfigError``. ``save``
writes a skipped server back as it was.

``profile_changes`` changes the built-in profiles without a copy of them (LMCHAT-122). It counts while the
file has no ``profiles`` that can be used, and is an object with one field for each profile, by name::

    "profile_changes": {"LM Studio": {"default_model": "qwen"},
                        "My server": {"kind": "openai_compat", "base_url": "http://gpu:8000/v1"},
                        "Ollama": null}

A built-in profile gets the fields that are there and keeps the others, as this version of LM Chat has
them. Another name is one more profile, with the fields that ``profiles`` has. Null takes a profile out. A
version before 2.2 does not know the field, and uses the built-in profiles as they are.

``context_window`` is how many tokens a request and its answer can have together with the model
of the profile, for a server that does not tell it, or tells it wrong. It wins over what the
server says. It is optional and written only if it is set. A value that is not a whole number above
0 is left out with a warning, and the profile stays. ``temperature``, from 0 to 2, and ``max_output_tokens``
are for the requests to the model, and follow the same rule: without them, nothing is sent.

``allow_python_in_kit`` offers ``run_python`` in Kit. Only the JSON value ``true`` turns it
on. It is off when it is missing, so also with a file written before 2.0.1, with any other
value, and when the file has it more than once. It is read from a v1 file too, because the
model tells the user to add it to the file they have. The CLI ignores it: its own switch is
``--enable-run-python``. Models often leave out the comma that goes with it, and the file is then
not valid JSON. ``load`` reads such a file as if the comma were right, next to this field only.

``approval_without_window`` is what a host with nobody to ask answers: ``deny-all`` or ``approve-writes``
(``agent.approval.ApprovalRule``). Anything else is ``deny-all``, with a warning, and so is the field more
than once in the file, unless every one of them says ``approve-writes``. A variable goes over it
(``app.environment``). The CLI ignores it: its own switches are ``--approve-writes`` and ``--deny-all``.

``stage_changes`` is what happens with a change of the stage where there is somebody to ask
(``StageChanges``). ``allow_python`` offers ``run_python`` everywhere, and ``file_server.allow_writes`` lets
the MCP server for a file change it. These three can take protection away, so they follow the rule above:
anything that is not exactly a valid value is the protective one (``ask``, or off), with a warning, and so
is a field that is in the file more than once, unless all of them say the same permissive value.
``use_mcp_servers``, ``mcp_start_timeout_s``, ``save_history`` and ``file_server.save_on_exit`` take their
default, with a warning.

``activity_log`` is how the log tells what the agent did (``app.activity``): ``text``, ``json`` or ``off``.
Null, or no field, is the default of the host: ``text`` in Kit and ``off`` in the CLI. So is any other value,
with a warning. ``activity_detail`` adds the texts of errors to it, and is on only for ``true``, as
``allow_python_in_kit``. Variables go over both.

API keys: ``ProviderProfile.resolved_config`` takes the first non-empty environment
variable named in ``api_key_env``, then the key stored in the file. ``save`` writes
only the stored key, never a value read from the environment. No key is logged, and
``repr`` of a profile shows no key (``ProviderConfig.__repr__``).

``live_server`` is the MCP server for the stage that is open in Omniverse (``app.live``): whether it starts
with the extension, and its port. It is off unless ``enabled`` is the JSON value ``true``. The switch in the
window writes it with ``SettingsStore.switch_live_server``, which changes nothing else of the file. The
token of that server is not here: it has a file of its own (``app.live_token``).

From v1 the loader keeps each provider's name, URL, stored key, environment variable
(plus the ``GOOGLE_API_KEY`` fallback v1 used for Gemini), timeout and model, and the
MCP servers. It drops the "Local Cluster" pseudo-provider (v2 has no cluster router)
and v1's factory-default model names, which were placeholders rather than real
model ids; such a profile picks the first model the provider lists. ``extra_headers``
are not persisted.
v1 wrote no ``budgets``, but they count if the user adds them to the file they have: a limit
must not be ignored in silence.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

from ..agent.approval import ApprovalRule
from ..agent.loop import AgentBudgets
from ..domain.errors import ConfigError
from ..domain.values import JsonObject, JsonValue
from ..providers.base import ProviderConfig, ProviderKind
from ..tools.mcp import McpServerConfig
from ._files import (
    FileEnd,
    NotReplaced,
    decode_json_object,
    encode_json,
    read_content,
    read_json_object,
    replace_if_unchanged,
    user_path,
    write_json_atomic,
)

_LOG = logging.getLogger(__name__)

SCHEMA_VERSION = 2
SETTINGS_PATH_VARIABLE = "LM_CHAT_SETTINGS_PATH"
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
# Free on a usual computer, and below the ports that Windows, Linux and macOS give out by themselves.
LIVE_SERVER_PORT = 28411
MCP_START_TIMEOUT_S = 60.0
MAX_TEMPERATURE = 2.0
PROFILE_CHANGES = "profile_changes"
_OPTIONAL_PROFILE_FIELDS = ("context_window", "temperature", "max_output_tokens")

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
# A file with nothing else has no profile on purpose. One more field can be ``profiles`` with a typo.
_NOT_ABOUT_PROFILES = frozenset(
    {
        "schema_version",
        "active_profile",
        PROFILE_CHANGES,
        "live_server",
        "mcp_servers",
        "use_mcp_servers",
        "mcp_start_timeout_s",
        "budgets",
        "stage_changes",
        "approval_without_window",
        "allow_python",
        "allow_python_in_kit",
        "file_server",
        "save_history",
        "activity_log",
        "activity_detail",
    }
)
_PYTHON_FIELD = r'"allow_python_in_kit"\s*:\s*(?:true|false)'
_PYTHON_THEN_FIELD = re.compile(rf'({_PYTHON_FIELD})(?=\s*")')
_VALUE_THEN_PYTHON = re.compile(rf'(?<=[\w"\]}}])(?=\s*{_PYTHON_FIELD})')
_PYTHON_THEN_EXTRA = re.compile(rf"({_PYTHON_FIELD})\s*,(?=\s*[,}}])")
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
    """``$LM_CHAT_SETTINGS_PATH`` when set, else ``~/.omni_lm_chat/settings.json``, the file v1 used too.

    Raises: as ``user_path``.
    """
    return user_path(SETTINGS_PATH_VARIABLE, ".omni_lm_chat", "settings.json")


class ActivityLog(StrEnum):
    """How the log tells what the agent did (``app.activity``)."""

    OFF = "off"
    TEXT = "text"
    JSON = "json"


class StageChanges(StrEnum):
    """What happens with a change of the stage where there is somebody to ask."""

    ASK = "ask"
    """Each change waits for the user."""
    APPROVE_WRITES = "approve-writes"
    """What "for this session" covers in the window runs without a question. The rest still asks."""
    DENY_ALL = "deny-all"
    """Every change is refused: the agent only reads."""


@dataclass(frozen=True, slots=True)
class ProviderProfile:
    """A named provider endpoint and its preferred model.

    ``config.api_key`` is the key stored in the settings file. ``api_key_env`` names
    environment variables checked first, in order, by ``resolved_config``. ``context_window``
    None: the provider is asked (see the module docstring). ``temperature`` and ``max_output_tokens``
    None: the request does not have them.
    """

    name: str
    config: ProviderConfig
    default_model: str = ""
    api_key_env: tuple[str, ...] = ()
    context_window: int | None = None
    temperature: float | None = None
    max_output_tokens: int | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("a profile needs a name")
        if self.context_window is not None and self.context_window <= 0:
            raise ValueError("context_window must be above 0")
        if self.temperature is not None and not 0 <= self.temperature <= MAX_TEMPERATURE:
            raise ValueError(f"temperature must be from 0 to {MAX_TEMPERATURE:g}")
        if self.max_output_tokens is not None and self.max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be above 0")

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
class LiveServerSettings:
    """The MCP server for the stage that is open in Omniverse: whether it is on, and its TCP port."""

    enabled: bool = False
    port: int = LIVE_SERVER_PORT


@dataclass(frozen=True, slots=True)
class FileServerSettings:
    """The MCP server for a USD file: whether an AI can change it, and whether it is saved at the end.

    ``save_on_exit`` counts only for a server that was given a file to save to.
    """

    allow_writes: bool = False
    save_on_exit: bool = False


@dataclass(frozen=True, slots=True)
class AppSettings:
    """Everything the composition root needs to build the object graph.

    ``skipped_mcp_servers`` is what ``load`` could not use of ``mcp_servers``, as it was in
    the file, so that ``save`` does not lose it. It is not in ``repr``: an ``env`` in it may
    hold a secret. ``allow_python_in_kit`` is off unless the user turned it on.
    ``approval_without_window`` decides where there is nobody to ask (``agent.approval.RuleApproval``):
    it refuses every change unless the user chose otherwise. ``stage_changes`` decides where there is
    somebody. ``allow_python`` offers ``run_python`` in every host, ``allow_python_in_kit`` only in Kit.
    ``activity_log`` None is the default of the host.
    """

    profiles: tuple[ProviderProfile, ...]
    active_profile: str
    mcp_servers: tuple[McpServerConfig, ...] = ()
    live_server: LiveServerSettings = field(default_factory=LiveServerSettings, kw_only=True)
    budgets: AgentBudgets = field(default_factory=AgentBudgets)
    skipped_mcp_servers: JsonValue = field(default=None, repr=False, hash=False)
    allow_python_in_kit: bool = False
    approval_without_window: ApprovalRule = ApprovalRule.DENY_ALL
    activity_log: ActivityLog | None = None
    activity_detail: bool = False
    stage_changes: StageChanges = StageChanges.ASK
    allow_python: bool = False
    use_mcp_servers: bool = True
    mcp_start_timeout_s: float = MCP_START_TIMEOUT_S
    file_server: FileServerSettings = field(default_factory=FileServerSettings)
    save_history: bool = True

    def __post_init__(self) -> None:
        if not 0 < self.mcp_start_timeout_s < math.inf:
            raise ValueError("mcp_start_timeout_s must be a number of seconds above 0")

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
        data = read_json_object(self._path, object_pairs_hook=_permissions_once, repair=_fix_python_commas)
        return default_settings() if data is None else _read(data)

    def live_server(self) -> LiveServerSettings:
        """Only the field ``live_server`` of the file. Raises as ``load``."""
        return _live_server(read_json_object(self._path, repair=_fix_python_commas) or {})

    def switch_live_server(self, *, on: bool) -> LiveServerSettings:
        """Write ``live_server.enabled`` into the file and return the field. The rest of the file stays.

        The content stays, also what this version does not know: only the layout of the text can change. A
        file that another program changes meanwhile is left alone. If the path is a link, the file that it
        leads to is written, and the link stays.

        Raises:
            ConfigError: the file is not one that ``load`` can read, or it could not be written.
        """
        path = _without_link(self._path)
        before = read_content(path)  # once: a second read could meet another file, or none
        data: JsonObject = {"schema_version": SCHEMA_VERSION}
        if before is not None:
            data = decode_json_object(path, before, _permissions_once, _fix_python_commas)
        live = replace(_live_server(data), enabled=on)
        old = data.get("live_server")
        kept = old if isinstance(old, dict) else {}
        data["live_server"] = {**kept, "enabled": live.enabled, "port": live.port}
        # All of the file, not only its end: another program can change any part, and keep the size.
        end = None if before is None else FileEnd(len(before), before)
        if isinstance(replace_if_unchanged(path, encode_json(data, indent=2), end), NotReplaced):
            raise ConfigError(f"{path.name} is in use or was changed by another program; try again")
        return live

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
        "profiles": [_profile_json(profile) for profile in settings.profiles],
        "live_server": {"enabled": settings.live_server.enabled, "port": settings.live_server.port},
        "mcp_servers": _servers_json(settings),
        "use_mcp_servers": settings.use_mcp_servers,
        "mcp_start_timeout_s": settings.mcp_start_timeout_s,
        "budgets": {
            "max_tool_rounds": budgets.max_tool_rounds,
            "max_repairs": budgets.max_repairs,
            "max_calls_per_round": budgets.max_calls_per_round,
            "tool_timeout_s": budgets.tool_timeout_s,
            "approval_timeout_s": budgets.approval_timeout_s,
        },
        "stage_changes": settings.stage_changes.value,
        "approval_without_window": settings.approval_without_window.value,
        "allow_python": settings.allow_python,
        "allow_python_in_kit": settings.allow_python_in_kit,
        "file_server": {
            "allow_writes": settings.file_server.allow_writes,
            "save_on_exit": settings.file_server.save_on_exit,
        },
        "save_history": settings.save_history,
        "activity_log": None if settings.activity_log is None else settings.activity_log.value,
        "activity_detail": settings.activity_detail,
    }


def _profile_json(profile: ProviderProfile) -> JsonObject:
    config = profile.config
    data: JsonObject = {
        "name": profile.name,
        "kind": config.kind.value,
        "base_url": config.base_url,
        "api_key": config.api_key,
        "api_key_env": list(profile.api_key_env),
        "default_model": profile.default_model,
        "request_timeout_s": config.request_timeout_s,
        "connect_timeout_s": config.connect_timeout_s,
    }
    for name in _OPTIONAL_PROFILE_FIELDS:
        value: float | None = getattr(profile, name)
        if value is not None:
            data[name] = value
    return data


def _servers_json(settings: AppSettings) -> JsonValue:
    """The servers, then what ``load`` skipped, unchanged."""
    servers: list[JsonValue] = [
        {
            "name": s.name,
            "command": s.command,
            "args": list(s.args),
            "env": dict(s.env),
            "enabled": s.enabled,
        }
        for s in settings.mcp_servers
    ]
    skipped = settings.skipped_mcp_servers
    if skipped is None:
        return servers
    if isinstance(skipped, list):
        return servers + skipped
    return [*servers, skipped] if servers else skipped


def _without_link(path: Path) -> Path:
    """``path``, or the file that it leads to if it is a link: some people keep their settings elsewhere.

    Raises:
        ConfigError: the folder of that file is not there, as when its disk is not connected.
    """
    try:
        if not path.is_symlink():
            return path
        target = path.resolve()
        if target.parent.is_dir():
            return target
    except OSError:  # reading the file says what is wrong
        return path
    except RuntimeError:  # a link that leads to itself
        pass
    raise ConfigError(f"{path.name} is a link to a folder that is not there")


# --- parsing helpers -------------------------------------------------------------


def _is_v1(data: JsonObject) -> bool:
    return data.get("schema_version") is None and ("providers" in data or "default_provider" in data)


def _read(data: JsonObject) -> AppSettings:
    """The settings that the object of the file says, in either format."""
    if _is_v1(data):
        return _from_v1(data)
    version = data.get("schema_version")
    if version is None:
        pass  # a small file by hand, such as the one that the model tells the user to make
    elif not isinstance(version, int) or isinstance(version, bool):
        _LOG.warning("settings: no valid schema_version; reading as version %d", SCHEMA_VERSION)
    elif version > SCHEMA_VERSION:
        _LOG.warning(
            "settings: schema_version %d is newer than %d; unknown fields are ignored",
            version,
            SCHEMA_VERSION,
        )
    return _from_v2(data)


def _str(value: JsonValue, default: str = "") -> str:
    return value.strip() if isinstance(value, str) else default


def _seconds(profile: JsonObject, field: str, default: float) -> float:
    """``field`` of ``profile``, a time in seconds; ``default`` if it is missing or not valid."""
    value = profile.get(field)
    if value is None:
        return default
    if isinstance(value, int | float) and not isinstance(value, bool) and value > 0:
        with contextlib.suppress(OverflowError):  # an integer can be too large for a float
            return float(value)
    _LOG.warning(
        "settings: '%s' of a provider profile must be a number above 0, without quotes; %g is used",
        field,
        default,
    )
    return default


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


def _profile_v2(raw: JsonValue) -> ProviderProfile:
    """One entry of ``profiles``. Raises ValueError, whose message has no value of the file."""
    if not isinstance(raw, dict):
        raise ValueError("a provider profile must be an object")
    config = ProviderConfig(
        _kind(raw.get("kind")),
        _str(raw.get("base_url")),
        api_key=_str(raw.get("api_key")),
        request_timeout_s=_seconds(raw, "request_timeout_s", 120.0),
        connect_timeout_s=_seconds(raw, "connect_timeout_s", 10.0),
    )
    return ProviderProfile(
        _str(raw.get("name")),
        config,
        default_model=_str(raw.get("default_model")),
        api_key_env=_str_tuple(raw.get("api_key_env")),
        context_window=_whole_number(raw, "context_window"),
        temperature=_temperature(raw),
        max_output_tokens=_whole_number(raw, "max_output_tokens"),
    )


def _whole_number(profile: JsonObject, field: str) -> int | None:
    """``field`` of ``profile``, a number of tokens, if it is there and valid."""
    value = profile.get(field)
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    _LOG.warning(
        "settings: '%s' of profile %r skipped: it must be a whole number above 0, without quotes",
        field,
        _str(profile.get("name")),
    )
    return None


def _temperature(profile: JsonObject) -> float | None:
    """``temperature`` of ``profile``, if it is there and valid."""
    value = profile.get("temperature")
    if value is None:
        return None
    if isinstance(value, int | float) and not isinstance(value, bool) and 0 <= value <= MAX_TEMPERATURE:
        return float(value)
    _LOG.warning(
        "settings: 'temperature' of profile %r skipped: it must be a number from 0 to %g, without quotes",
        _str(profile.get("name")),
        MAX_TEMPERATURE,
    )
    return None


def _changed_builtin_profiles(data: JsonObject) -> tuple[ProviderProfile, ...]:
    """The built-in profiles with ``profile_changes`` of the file (see the module docstring)."""
    usual = default_settings().profiles
    changes = data.get(PROFILE_CHANGES)
    if changes is None:
        return usual
    if not isinstance(changes, dict):
        _LOG.warning(
            "settings: '%s' skipped: it must be an object with a field for each profile", PROFILE_CHANGES
        )
        return usual
    todo: JsonObject = {profile.name: {} for profile in usual}
    todo.update({name.strip(): change for name, change in changes.items()})
    builtin = {profile.name: _profile_json(profile) for profile in usual}
    entries: list[tuple[str, ProviderProfile | Exception]] = []
    for name, change in todo.items():
        if change is None:
            continue
        try:
            if not isinstance(change, dict):
                raise ValueError("a provider profile must be an object")
            entries.append((repr(name), _profile_v2({**builtin.get(name, {}), **change, "name": name})))
        except ValueError as exc:
            entries.append((repr(name), exc))
    profiles = _collect_profiles(entries)
    if not profiles:
        _LOG.warning("settings: '%s' leaves no provider profile; using the default profiles", PROFILE_CHANGES)
    return profiles or usual


def _mcp_server(raw: JsonValue) -> McpServerConfig:
    """One entry of ``mcp_servers``. ``args`` and ``env`` may be missing or null.

    Nothing is guessed from a field of the wrong type: the server could run with other
    arguments than the user wrote, or run although the user turned it off.

    Raises:
        ValueError: the entry is not valid. The message names the field, never its value.
    """
    if not isinstance(raw, dict):
        raise ValueError("an MCP server must be an object")
    name, command = _str(raw.get("name")), _str(raw.get("command"))
    if not name or not command:
        raise ValueError("an MCP server needs a name and a command")
    args: JsonValue = [] if raw.get("args") is None else raw["args"]
    if not isinstance(args, list) or not all(isinstance(value, str) for value in args):
        raise ValueError("'args' must be a list of strings (write a number in quotes)")
    env: JsonValue = {} if raw.get("env") is None else raw["env"]
    if not isinstance(env, dict) or not all(isinstance(value, str) for value in env.values()):
        raise ValueError("'env' must be an object with string values (write a number in quotes)")
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError("'enabled' must be true or false, without quotes")
    pairs = cast("dict[str, str]", env).items()
    return McpServerConfig(name, command, tuple(cast("list[str]", args)), tuple(pairs), enabled)


def _start_timeout(data: JsonObject) -> float:
    """``mcp_start_timeout_s``: how long an MCP server has to start."""
    value = data.get("mcp_start_timeout_s", MCP_START_TIMEOUT_S)
    if isinstance(value, int | float) and not isinstance(value, bool) and 0 < value < math.inf:
        with contextlib.suppress(OverflowError):  # an integer can be too large for a float
            return float(value)
    _LOG.warning(
        "settings: 'mcp_start_timeout_s' must be a number of seconds above 0, without quotes; %g is used",
        MCP_START_TIMEOUT_S,
    )
    return MCP_START_TIMEOUT_S


def _file_server(data: JsonObject) -> FileServerSettings:
    """``file_server``. What is not right is off."""
    value = data.get("file_server")
    if value is None:
        return FileServerSettings()
    if not isinstance(value, dict):
        _LOG.warning("settings: 'file_server' is not an object; the MCP server for a file only reads it")
        return FileServerSettings()
    return FileServerSettings(_is_on(value, "allow_writes"), _is_on(value, "save_on_exit"))


def _live_server(data: JsonObject) -> LiveServerSettings:
    """``live_server``. What is not right is off, or the usual port: nothing is guessed.

    Which numbers can be a port is for the server to say, where the user sees it.
    """
    value = data.get("live_server")
    if value is None:
        return LiveServerSettings()
    if not isinstance(value, dict):
        _LOG.warning("settings: 'live_server' is not an object; the MCP server for the open stage stays off")
        return LiveServerSettings()
    enabled, port = value.get("enabled", False), value.get("port", LIVE_SERVER_PORT)
    if not isinstance(enabled, bool):
        _LOG.warning("settings: 'enabled' of 'live_server' must be true or false, without quotes; it is off")
        enabled = False
    if isinstance(port, bool) or not isinstance(port, int):
        _LOG.warning("settings: 'port' of 'live_server' must be a whole number; %d is used", LIVE_SERVER_PORT)
        port = LIVE_SERVER_PORT
    return LiveServerSettings(enabled, port)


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
    to_answer = value.get("approval_timeout_s")
    if (
        any(not isinstance(v, int) or isinstance(v, bool) for v in ints.values())
        or not isinstance(timeout, int | float)
        or not isinstance(to_answer, int | float | None)
        or isinstance(timeout, bool)
        or isinstance(to_answer, bool)
    ):
        _LOG.warning("settings: 'budgets' has a value of the wrong type; using the defaults")
        return defaults
    try:
        return AgentBudgets(
            max_tool_rounds=cast("int", ints["max_tool_rounds"]),
            max_repairs=cast("int", ints["max_repairs"]),
            max_calls_per_round=cast("int", ints["max_calls_per_round"]),
            tool_timeout_s=float(timeout),
            approval_timeout_s=None if to_answer is None else float(to_answer),
        )
    except (ValueError, OverflowError) as exc:  # an integer can be too large for a float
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


def _collect_servers(raw: JsonValue) -> tuple[tuple[McpServerConfig, ...], JsonValue]:
    """The valid entries of ``mcp_servers``, and the rest as it was (``skipped_mcp_servers``)."""
    if raw is None:
        return (), None
    if not isinstance(raw, list):
        _LOG.warning("settings: 'mcp_servers' skipped: it must be a list of servers, each with its 'name'")
        return (), raw
    servers: list[McpServerConfig] = []
    skipped: list[JsonValue] = []
    for number, entry in enumerate(raw, start=1):
        try:
            servers.append(_mcp_server(entry))
        except ValueError as exc:
            name = _str(entry.get("name")) if isinstance(entry, dict) else ""
            label = f"#{number} {name!r}" if name else f"#{number}"
            _LOG.warning("settings: MCP server %s skipped: %s", label, exc)
            skipped.append(entry)
    return tuple(servers), skipped or None


def _permissions_once(pairs: list[tuple[str, JsonValue]]) -> JsonObject:
    """An object of the file, in which a repeated field allows nothing: JSON would silently take the last.

    ``allow_python_in_kit`` and ``activity_detail`` are off, and ``approval_without_window`` is DENY_ALL
    unless all of them approve.
    """
    data = dict(pairs)
    for name in ("allow_python_in_kit", "activity_detail"):
        if [key for key, _value in pairs].count(name) > 1:
            _LOG.warning("settings: '%s' is in the file more than once; it stays off", name)
            data[name] = False
    rules = [value for key, value in pairs if key == "approval_without_window"]
    if len(rules) > 1 and any(rule != ApprovalRule.APPROVE_WRITES for rule in rules):
        _LOG.warning(
            "settings: 'approval_without_window' is in the file more than once; "
            "without a window, 'deny-all' is used"
        )
        data["approval_without_window"] = ApprovalRule.DENY_ALL.value
    _new_permissions_once(pairs, data)
    return data


def _new_permissions_once(pairs: list[tuple[str, JsonValue]], data: JsonObject) -> None:
    """The same for the permissions of 2.2, which count when all the repeated fields allow the same."""

    def said(field: str) -> list[JsonValue]:
        """The values of ``field`` if it is repeated, else nothing."""
        values = [value for key, value in pairs if key == field]
        return values if len(values) > 1 else []

    for name in ("allow_python", "allow_writes"):
        if any(value is not True for value in said(name)):
            _LOG.warning("settings: '%s' is in the file more than once; it stays off", name)
            data[name] = False
    rules = said("stage_changes")
    if any(rule != StageChanges.APPROVE_WRITES for rule in rules):
        rule = StageChanges.DENY_ALL if StageChanges.DENY_ALL in rules else StageChanges.ASK
        _LOG.warning("settings: 'stage_changes' is in the file more than once; '%s' is used", rule.value)
        data["stage_changes"] = rule.value
    servers = said("file_server")
    if any(not isinstance(server, dict) or server.get("allow_writes") is not True for server in servers):
        _LOG.warning("settings: 'file_server' is in the file more than once; its 'allow_writes' stays off")
        last = data["file_server"]
        data["file_server"] = {**(last if isinstance(last, dict) else {}), "allow_writes": False}


def _fix_python_commas(text: str) -> str:
    """Put in the comma missing before or after ``allow_python_in_kit``, or take out one too many after it.

    Called only with a file that is not valid JSON. No match can be inside a JSON string: the quotes
    of the field would be escaped there.
    """
    fixed = _PYTHON_THEN_FIELD.sub(r"\1,", text)
    fixed = _VALUE_THEN_PYTHON.sub(",", fixed)
    fixed = _PYTHON_THEN_EXTRA.sub(r"\1", fixed)
    if fixed != text:
        _LOG.warning("settings: the comma next to 'allow_python_in_kit' is missing or not needed; correct it")
    return fixed


def _is_on(data: JsonObject, name: str, *, default: bool = False) -> bool:
    """The field ``name``, true or false. Nothing is guessed from another type: that is ``default``."""
    value = data.get(name, default)
    if not isinstance(value, bool):
        usual = "on" if default else "off"
        _LOG.warning("settings: '%s' must be true or false, without quotes; it stays %s", name, usual)
        return default
    return value


def _stage_changes(data: JsonObject) -> StageChanges:
    """``stage_changes``. As in ``approval_rule``, nothing is guessed: what is not valid asks."""
    value = data.get("stage_changes", StageChanges.ASK.value)
    if isinstance(value, str) and value in {rule.value for rule in StageChanges}:
        return StageChanges(value)
    _LOG.warning("settings: 'stage_changes' must be 'ask', 'approve-writes' or 'deny-all'; 'ask' is used")
    return StageChanges.ASK


def approval_rule(value: JsonValue, name: str) -> ApprovalRule:
    """``value`` of the field or variable ``name`` as a rule. Nothing is guessed towards allowing a change.

    What is not exactly one of the rules is DENY_ALL, with a warning that names them and not the value.
    """
    if isinstance(value, str) and value in {rule.value for rule in ApprovalRule}:
        return ApprovalRule(value)
    _LOG.warning(
        "settings: %s must be 'deny-all' or 'approve-writes'; without a window, 'deny-all' is used", name
    )
    return ApprovalRule.DENY_ALL


def activity_log(value: JsonValue, name: str) -> ActivityLog | None:
    """The style that the field or variable ``name`` asks for. None, the default of the host, if not valid."""
    if value is None:
        return None
    if isinstance(value, str) and value in {style.value for style in ActivityLog}:
        return ActivityLog(value)
    _LOG.warning("settings: %s must be 'text', 'json' or 'off'; the default is used", name)
    return None


def _finish(
    profiles: tuple[ProviderProfile, ...], active: str, data: JsonObject, budgets: AgentBudgets
) -> AppSettings:
    if not profiles:
        if data.keys() - _NOT_ABOUT_PROFILES:  # else the user did not try to add one
            _LOG.warning("settings: no valid provider profile; using the default profiles")
        profiles = _changed_builtin_profiles(data)
    elif data.get(PROFILE_CHANGES) is not None:
        _LOG.warning("settings: '%s' is not used, because the file has its own profiles", PROFILE_CHANGES)
    fallback = profiles[0].name
    if active not in {p.name for p in profiles}:
        if active:
            _LOG.warning("settings: active profile %r is not defined; using %r", active, fallback)
        active = fallback
    servers, skipped = _collect_servers(data.get("mcp_servers"))
    rule = approval_rule(
        data.get("approval_without_window", ApprovalRule.DENY_ALL.value), "'approval_without_window'"
    )
    return AppSettings(
        profiles,
        active,
        servers,
        budgets,
        skipped,
        allow_python_in_kit=_is_on(data, "allow_python_in_kit"),
        approval_without_window=rule,
        activity_log=activity_log(data.get("activity_log"), "'activity_log'"),
        activity_detail=_is_on(data, "activity_detail"),
        live_server=_live_server(data),
        stage_changes=_stage_changes(data),
        allow_python=_is_on(data, "allow_python"),
        use_mcp_servers=_is_on(data, "use_mcp_servers", default=True),
        mcp_start_timeout_s=_start_timeout(data),
        file_server=_file_server(data),
        save_history=_is_on(data, "save_history", default=True),
    )


def _from_v2(data: JsonObject) -> AppSettings:
    entries: list[tuple[str, ProviderProfile | Exception]] = []
    raw_profiles = data.get("profiles")
    for number, raw in enumerate(raw_profiles if isinstance(raw_profiles, list) else [], start=1):
        try:
            entries.append((f"#{number}", _profile_v2(raw)))
        except ValueError as exc:
            entries.append((f"#{number}", exc))
    return _finish(
        _collect_profiles(entries),
        _str(data.get("active_profile")),
        data,
        _budgets(data.get("budgets")),
    )


# --- v1 ----------------------------------------------------------------------------


def _v1_kind(name: str, raw: JsonObject) -> ProviderKind:
    provider_key = _str(raw.get("provider_key")).lower()
    try:
        host = (urlsplit(_str(raw.get("base_url"))).hostname or "").lower()
    except ValueError:  # its text can quote the URL, which may hold a password; this one is logged
        raise ValueError("base_url is not a valid URL") from None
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
        request_timeout_s=_seconds(raw, "timeout", 120.0),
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


def _v1_profiles(data: JsonObject) -> tuple[ProviderProfile, ...]:
    providers = data.get("providers")
    entries: list[tuple[str, ProviderProfile | Exception]] = []
    if isinstance(providers, dict):
        for name, raw in providers.items():
            if not isinstance(raw, dict):
                entries.append((repr(name), ValueError("a provider profile must be an object")))
                continue
            if _v1_is_cluster(name, cast("JsonObject", raw)):
                continue
            try:
                entries.append((repr(name), _v1_profile(name, cast("JsonObject", raw))))
            except ValueError as exc:
                entries.append((repr(name), exc))
    return _collect_profiles(entries)


def _from_v1(data: JsonObject) -> AppSettings:
    _LOG.info("settings: reading the v1 format")
    profiles = _v1_profiles(data)
    active = _v1_active(_str(data.get("default_provider")), {p.name for p in profiles})
    return _finish(profiles, active, data, _budgets(data.get("budgets")))
