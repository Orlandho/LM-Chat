# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Persistent app settings, Kit-free (port of v1 ``logic/settings_manager.py``).

File: ``$LM_CHAT_SETTINGS_PATH`` when set, else ``~/.omni_lm_chat/settings.json``, the same
file as v1 (``default_settings_path``). ``SettingsStore.load`` reads the v1 format and the
v2 format, and ``SettingsStore.change`` writes one change into the file. A host gets its settings
from ``app.environment``, which puts the environment variables for provider, address and model over
the file.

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
     "allow_python": true,
     "file_server": {"allow_writes": false, "save_on_exit": false},
     "save_history": true,
     "activity_log": null,
     "activity_detail": false}

Tolerant load: unknown fields are ignored; a profile, server or budget entry that is
not valid is skipped with a warning that names the entry, never a value; a file from a
newer schema is read for the fields this version knows. A missing file gives
``default_settings()``. A file that is not a JSON object raises ``ConfigError``.

The active profile is the exception (LMCHAT-167). If it is skipped, or the file does not have it, no other
one takes its place: ``AppSettings.profile`` raises ``NoProfileError``, and nothing is sent until the user
corrects it or chooses another one. The next profile of the file can be a server of the internet, and the
user did not choose to write to it. Without ``active_profile``, the first profile is the active one.

``profile_changes`` changes the built-in profiles without a copy of them (LMCHAT-122). It counts while the
file has no ``profiles`` that can be used, and is an object with one field for each profile, by name::

    "profile_changes": {"LM Studio": {"default_model": "qwen"},
                        "My server": {"kind": "openai_compat", "base_url": "http://gpu:8000/v1"},
                        "Ollama": null}

A built-in profile gets the fields that are there and keeps the others, as this version of LM Chat has
them. Another name is one more profile, with the fields that ``profiles`` has. Null takes a profile out. A
version before 2.2 does not know the field, and uses the built-in profiles as they are.

Changes. ``SettingsStore.change`` gets a function from the settings to the settings, and writes only the
fields that are different then (``_settings_merge``). The rest of the file stays as it is, also what LM Chat
does not know or could not read. A v1 file stays one until a profile or the active profile changes: then it
gets the fields of v2 for all profiles, and keeps those of v1 for the programs that read them.

``context_window`` is how many tokens a request and its answer can have together with the model
of the profile, for a server that does not tell it, or tells it wrong. It wins over what the
server says. It is optional and written only if it is set. A value that is not a whole number above
0 is left out with a warning, and the profile stays. ``temperature``, from 0 to 2, and ``max_output_tokens``
are for the requests to the model, and follow the same rule: without them, nothing is sent.

``allow_python`` offers ``run_python`` in every host with somebody to ask. It is on without the field, since
2.2 (LMCHAT-138): each run still asks. ``allow_python_in_kit`` is the field for the same up to 2.1, which was
off without it. It counts in a file without ``allow_python``, for every host, and only ``true`` is on: no
version of LM Chat wrote it by itself, so a ``false`` there is what the user wanted. It is read from a v1 file
too, because the model told the user to add it to the file they have. Models often left out the comma that
goes with it, and the file is then not valid JSON. ``load`` reads such a file as if the comma were right, next
to this field only.

``approval_without_window`` is what a host with nobody to ask answers: ``deny-all`` or ``approve-writes``
(``agent.approval.ApprovalRule``). Anything else is ``deny-all``, with a warning, and so is the field more
than once in the file, unless every one of them says ``approve-writes``. A variable goes over it
(``app.environment``). The CLI ignores it: ``stage_changes`` and its options decide there.

``stage_changes`` is what happens with a change of the stage where there is somebody to ask
(``agent.approval.StageChanges``). ``file_server.allow_writes`` lets the MCP server for a file change it; that
server reads only this group (``settings_file``). These two and ``allow_python`` can take protection away, so
they follow the rule above: anything that is not exactly a valid value is the protective one (``ask``, or
off), with a warning, and so is a field that is in the file more than once, unless all of them say the same
permissive value. ``use_mcp_servers`` is on without the field, as ``allow_python``, and follows that rule too,
because an MCP server is a program that starts: a value that is not valid is off. ``mcp_start_timeout_s``,
``save_history`` and ``file_server.save_on_exit`` take their default, with a warning.

A program that is open looks before each message whether the files changed, and ``app.settings_in_use`` says
what it uses of the change then, and what only when it starts again.

``activity_log`` is how the log tells what the agent did (``app.activity``): ``text``, ``json`` or ``off``.
Null, or no field, is the default of the host: ``text`` in Kit and ``off`` in the CLI. So is any other value,
with a warning. ``activity_detail`` adds the texts of errors to it, and is on only for ``true``. Variables go
over both.

API keys: ``ProviderProfile.resolved_config`` takes the first non-empty environment
variable named in ``api_key_env``, then the key that the user saved in the window, then ``api_key`` of this
file. The saved keys are in a file of their own (``app.provider_keys``). ``SettingsStore`` does not read it,
``app.environment`` does, and nothing here writes them or a value of the environment. A saved key is only for
the server that it was saved for. No key is logged, and ``repr`` of a profile shows no key
(``ProviderConfig.__repr__``, ``SavedKey``).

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
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields, replace
from difflib import get_close_matches
from enum import StrEnum
from pathlib import Path
from typing import TypeVar, cast
from urllib.parse import urlsplit

from ..agent.approval import ApprovalRule, StageChanges
from ..agent.loop import AgentBudgets
from ..domain.errors import ConfigError
from ..domain.values import JsonObject, JsonValue
from ..providers.base import ProviderConfig, ProviderKind, server_origin
from ..tools.mcp import McpServerConfig
from ._files import (
    FileEnd,
    NotReplaced,
    content_digest,
    decode_json_object,
    encode_json,
    ensure_private_dir,
    file_digest,
    home_path,
    read_content,
    read_json_object,
    remove_stale_temp_files,
    replace_if_unchanged,
)
from ._lock import lock_file
from ._settings_merge import OPTIONAL_PROFILE_FIELDS, PROFILE_CHANGES, blank_key, merge
from .settings_file import SETTINGS_PATH_VARIABLE as SETTINGS_PATH_VARIABLE  # noqa: PLC0414 - for the hosts
from .settings_file import (
    FileServerSettings,
    default_settings_path,
    file_server_once,
    off_unless_all_allow,
    repeated,
)
from .settings_file import file_server as _file_server
from .settings_file import is_on as _is_on
from .settings_file import problems as _problems
from .settings_file import warn as _warn

_LOG = logging.getLogger(__name__)
_T = TypeVar("_T")

SCHEMA_VERSION = 2
KEYS_FILE = "provider_keys.json"
"""The file of the saved keys, next to the settings file (``app.provider_keys``)."""
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
# Free on a usual computer, and below the ports that Windows, Linux and macOS give out by themselves.
LIVE_SERVER_PORT = 28411
MCP_START_TIMEOUT_S = 60.0
MAX_TEMPERATURE = 2.0
_ATTEMPTS = 5  # to change a file that programs without our lock change at the same time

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
# ``_permissions_once`` says what counts if one of these is in the file more than once.
_PERMISSIONS = frozenset(
    {
        "allow_python_in_kit",
        "activity_detail",
        "approval_without_window",
        "allow_python",
        "allow_writes",
        "stage_changes",
        "use_mcp_servers",
    }
)
_OLD_PYTHON = "allow_python_in_kit"
_PYTHON_FIELD = rf'"{_OLD_PYTHON}"\s*:\s*(?:true|false)'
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


class ActivityLog(StrEnum):
    """How the log tells what the agent did (``app.activity``)."""

    OFF = "off"
    TEXT = "text"
    JSON = "json"


@dataclass(frozen=True, slots=True)
class SavedKey:
    """What the file of the saved keys has for a profile (``app.provider_keys``). ``repr`` hides the key.

    ``server`` is the origin of the only server that gets it (``server_origin``). ``problem`` is a text for
    the user: why there is no ``key``, although there is the file or an entry for the profile.
    """

    key: str = field(default="", repr=False)
    server: str = ""
    problem: str = ""


class KeySource(StrEnum):
    """Where the key that a profile uses comes from. The first one that has a key wins."""

    VARIABLE = "variable"
    """A variable of the environment. Saving or removing a key changes nothing while it is set."""
    SAVED = "saved"
    """The file of the saved keys (``app.provider_keys``)."""
    SETTINGS_FILE = "settings file"
    """``api_key`` in the settings file."""
    NONE = "none"


@dataclass(frozen=True, slots=True)
class KeyStatus:
    """What the user can be told about the key of a profile. It never has the key, nor a part of it."""

    source: KeySource
    text: str
    """Where the key comes from, in a few words to show, such as "From the variable OPENAI_API_KEY"."""
    stored: bool
    """One of the two files has a key for the profile, used or not, so there is one to remove. It is also true
    if the file of the saved keys cannot be read: nobody knows then."""
    problem: str = ""
    """Why no key is sent although one was saved, and what to do. Empty if there is nothing to say."""


class NoProfileError(ConfigError):
    """The settings name a provider that they do not have."""


@dataclass(frozen=True, slots=True)
class ProviderProfile:
    """A named provider endpoint and its preferred model.

    ``config.api_key`` is the key stored in the settings file. ``api_key_env`` names
    environment variables checked first, in order, by ``resolved_config``. ``saved_key`` is the one of the
    other file, which only the settings of a host have (``app.environment``). ``context_window``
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
    saved_key: SavedKey | None = None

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
        """The config to connect with: the key is the first of ``KeySource`` that there is.

        A saved key counts only if ``config.base_url`` is still at the server that it was saved for.
        """
        _source, key, _variable = self._key(environ)
        return replace(self.config, api_key=key)

    def key_source(self, environ: Mapping[str, str] | None = None) -> str:
        """Where the key comes from, in one word: ``env:<NAME>``, ``saved``, ``file`` or ``none``."""
        source, _key, variable = self._key(environ)
        return {
            KeySource.VARIABLE: f"env:{variable}",
            KeySource.SAVED: "saved",
            KeySource.SETTINGS_FILE: "file",
            KeySource.NONE: "none",
        }[source]

    def key_status(self, environ: Mapping[str, str] | None = None) -> KeyStatus:
        """What the user can be told about the key. Never the key."""
        source, _key, variable = self._key(environ)
        saved = self.saved_key
        text = {
            KeySource.VARIABLE: f"From the variable {variable}",
            KeySource.SAVED: f"Saved for {shown_server(saved.server) if saved else ''}",
            KeySource.SETTINGS_FILE: "From the settings file",
            KeySource.NONE: "No key",
        }[source]
        problem = ""
        if source is KeySource.NONE and saved is not None:
            # Only the server: the rest of the address can hold a key.
            server = shown_server(server_origin(self.config.base_url)) or "an address that is not valid"
            problem = saved.problem or (
                f"The saved key of {self.name!r} is for {shown_server(saved.server)}, so it is not sent to "
                f"{server}; save the key again if it is for this server."
            )
        return KeyStatus(source, text, saved is not None or bool(self.config.api_key), problem)

    def _key(self, environ: Mapping[str, str] | None) -> tuple[KeySource, str, str]:
        """Where the key comes from, the key, and the name of its variable if it comes from one."""
        env = os.environ if environ is None else environ
        for variable in self.api_key_env:
            if value := env.get(variable, "").strip():
                return KeySource.VARIABLE, value, variable
        saved = self.saved_key
        if saved is not None and saved.key and saved.server == server_origin(self.config.base_url):
            return KeySource.SAVED, saved.key, ""
        if self.config.api_key:
            return KeySource.SETTINGS_FILE, self.config.api_key, ""
        return KeySource.NONE, "", ""


def shown_server(server: str) -> str:
    """``server``, an origin, to show it: what is not ASCII in it is as browsers write it, ``xn--...``.

    Two letters can look the same, and the user has to see that a server is not the one of the key.
    """
    return re.sub(
        r"[^./:]+",
        lambda name: name[0] if name[0].isascii() else f"xn--{name[0].encode('punycode').decode()}",
        server,
    )


@dataclass(frozen=True, slots=True)
class LiveServerSettings:
    """The MCP server for the stage that is open in Omniverse: whether it is on, and its TCP port."""

    enabled: bool = False
    port: int = LIVE_SERVER_PORT


@dataclass(frozen=True, slots=True)
class AppSettings:
    """Everything the composition root needs to build the object graph.

    ``skipped_mcp_servers`` is what ``load`` could not use of ``mcp_servers``, as it was in
    the file. It is not in ``repr``: an ``env`` in it may hold a secret.
    ``skipped_profiles`` has the name of each profile that ``load`` could not use, and why. ``active_profile``
    can be one of them, or one that the file does not have: no other one takes its place, because the messages
    would go to a server that the user did not choose. ``profile`` then says why.
    ``approval_without_window`` decides where there is nobody to ask (``agent.approval.RuleApproval``):
    it refuses every change unless the user chose otherwise. ``stage_changes`` decides where there is
    somebody. ``allow_python`` offers ``run_python``, only where somebody can be asked (``app.compose``).
    ``activity_log`` None is the default of the host.

    ``with_profile`` and the methods after it give changed settings, as ``dataclasses.replace`` does. They
    write nothing: ``SettingsStore.change`` does.
    """

    profiles: tuple[ProviderProfile, ...]
    active_profile: str
    mcp_servers: tuple[McpServerConfig, ...] = ()
    live_server: LiveServerSettings = field(default_factory=LiveServerSettings, kw_only=True)
    budgets: AgentBudgets = field(default_factory=AgentBudgets)
    skipped_mcp_servers: JsonValue = field(default=None, repr=False, hash=False)
    approval_without_window: ApprovalRule = ApprovalRule.DENY_ALL
    activity_log: ActivityLog | None = None
    activity_detail: bool = False
    stage_changes: StageChanges = StageChanges.ASK
    allow_python: bool = True
    use_mcp_servers: bool = True
    mcp_start_timeout_s: float = MCP_START_TIMEOUT_S
    file_server: FileServerSettings = field(default_factory=FileServerSettings)
    save_history: bool = True
    skipped_profiles: tuple[tuple[str, str], ...] = field(default=(), compare=False)

    def __post_init__(self) -> None:
        if not 0 < self.mcp_start_timeout_s < math.inf:
            raise ValueError("mcp_start_timeout_s must be a number of seconds above 0")

    def profile(self, name: str | None = None) -> ProviderProfile:
        """The profile ``name`` (default: the active one).

        Raises:
            NoProfileError: no profile has that name, or the one that has it cannot be used.
        """
        wanted = self.active_profile if name is None else name
        for profile in self.profiles:
            if profile.name == wanted:
                return profile
        if (why := dict(self.skipped_profiles).get(wanted)) is not None:
            label = repr(wanted) if wanted else "#1"  # without a name, the first one is the active one
            raise NoProfileError(
                f"provider profile {label} cannot be used: {why}; correct it in the settings, or choose "
                "another provider"
            )
        raise NoProfileError(f"provider profile {wanted!r} is not defined")

    @property
    def has_profile(self) -> bool:
        """Whether the active profile can be used."""
        return any(profile.name == self.active_profile for profile in self.profiles)

    def with_profile(self, profile: ProviderProfile) -> AppSettings:
        """These settings with ``profile`` in the place of the one with its name, or as one more."""
        profiles = tuple(profile if old.name == profile.name else old for old in self.profiles)
        return replace(self, profiles=profiles if profile in profiles else (*profiles, profile))

    def without_profile(self, name: str) -> AppSettings:
        """These settings without the profile ``name``.

        Raises:
            ConfigError: no profile has that name, or it is the active one: another has to be active first.
        """
        gone = self.profile(name)
        if name == self.active_profile:
            raise ConfigError(f"provider profile {name!r} is in use; choose another one first")
        return replace(self, profiles=tuple(profile for profile in self.profiles if profile is not gone))

    def with_mcp_server(self, server: McpServerConfig) -> AppSettings:
        """These settings with ``server`` in the place of the first one with its name, or as one more."""
        servers = list(self.mcp_servers)
        place = next((at for at, old in enumerate(servers) if old.name == server.name), len(servers))
        servers[place : place + 1] = [server]
        return replace(self, mcp_servers=tuple(servers))

    def without_mcp_server(self, name: str) -> AppSettings:
        """These settings without the MCP servers called ``name``.

        Raises:
            ConfigError: none has that name.
        """
        servers = tuple(server for server in self.mcp_servers if server.name != name)
        if servers == self.mcp_servers:
            raise ConfigError(f"MCP server {name!r} is not defined")
        return replace(self, mcp_servers=servers)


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


SettingsEdit = Callable[[AppSettings], AppSettings]
"""From the settings of the file to the changed ones (``SettingsStore.change``)."""


@dataclass(frozen=True, slots=True)
class SettingsLoad:
    """The settings of the file at one moment, and what tells that content from any other.

    ``digest`` is of the bytes of the file. None: there was no file. ``keys_digest`` is the same for the file
    of the saved keys next to it, which is not read here.
    """

    settings: AppSettings
    digest: str | None
    keys_digest: str | None = None


class SettingsStore:
    """Reads and changes the settings file at ``path``. It keeps nothing: each call reads the file."""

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
        return self.read().settings

    def read(self) -> SettingsLoad:
        """As ``load``, for who asks later with ``changed_since`` whether the files are others."""
        keys = self._keys_digest()  # first: who reads the keys after this gets these, or newer ones
        try:
            content = read_content(self._path, wait_for_lock=True)
            if content is None:
                return SettingsLoad(default_settings(), None, keys)
            return SettingsLoad(_read(_decode(self._path, content)), content_digest(content), keys)
        except ConfigError as error:  # the user has to find the file, to correct it
            error.args = (f"{error}; the file is {home_path(self._path)}",)
            raise

    def changed_since(self, load: SettingsLoad) -> bool:
        """Whether the file, or that of the saved keys, has another content than when ``load`` was given.

        ``load`` is of ``read`` or ``change``. A file that cannot be read now counts as changed, and ``read``
        says what is wrong with it.
        """
        return self.digests() != (load.digest, load.keys_digest)

    def digests(self) -> tuple[str | None, str | None]:
        """What tells the settings file, and the one of the saved keys next to it, from any other content.

        It reads both files, a few kilobytes, and all of them: a time or a size can stay the same. So it is
        cheap enough for each message, and too much for each frame. See ``_files.file_digest``.
        """
        return file_digest(self._path), self._keys_digest()

    def _keys_digest(self) -> str | None:
        return file_digest(self._path.with_name(KEYS_FILE))

    def change(self, edit: SettingsEdit) -> SettingsLoad:
        """Write what ``edit`` changes of the settings into the file, and return them as they are then.

        For example, one field, the model of a profile, one limit, and one MCP server less::

            store.change(lambda s: replace(s, stage_changes=StageChanges.ASK))
            store.change(lambda s: s.with_profile(replace(s.profile("Ollama"), default_model="qwen")))
            store.change(lambda s: replace(s, budgets=replace(s.budgets, max_tool_rounds=12)))
            store.change(lambda s: s.without_mcp_server("files"))

        ``edit`` gets the settings that the file has at that moment, and must build on them: settings that the
        host keeps can be old, and have the environment variables in them (``app.environment``), which would
        then be written. It can run more than once, so it does nothing else. An error that it raises goes on
        to the caller, a ValueError as a ConfigError with its text, and nothing is written.

        Only the fields that are different are written; everything else of the file stays (see the module
        docstring). If nothing is different, the file is not touched. With no file, one is made with only the
        change. A file that has a field more than once is left to the user (``_nothing_twice``). The order of
        the profiles, and ``skipped_mcp_servers``, cannot be changed.

        Other programs of LM Chat wait for each other (``_lock``). If another program changes the file
        meanwhile, it is read again and ``edit`` runs again, a few times. If the path is a link, the file that
        it leads to is written, and the link stays. This can take half a second in the worst case.

        Only what the user does in the settings may call this with less protection, never a tool or a message
        of a model or of an MCP client.

        Raises:
            ConfigError: the settings would not be valid, the file is not one that ``load`` can read, or it
                could not be written. The file is as it was, and the message is for the user.
        """
        return self._change(edit, _ATTEMPTS)

    def _change(self, edit: SettingsEdit, attempts: int) -> SettingsLoad:
        load = change_file(self._path, lambda path, before: _edited(path, before, edit), attempts)
        return replace(load, keys_digest=self._keys_digest())

    def old_key(self, name: str, *, blank: bool) -> bool:
        """Whether the file has an ``api_key`` for the profile ``name``, which is taken out if ``blank``.

        Also where ``load`` does not look (``_settings_merge.blank_key``). Raises as ``change``.
        """

        def blanked(path: Path, before: bytes | None) -> tuple[bool, bytes | None]:
            with _problems():  # the log has them since the settings were loaded
                once = _nothing_twice if blank else _permissions_once
                data = {} if before is None else decode_json_object(path, before, once, _fix_python_commas)
            found = blank_key(data, name)
            return found, encode_json(data, indent=2) if found else None

        if blank:
            return change_file(self._path, blanked)
        return blanked(self._path, read_content(self._path, wait_for_lock=True))[0]

    def live_server(self) -> LiveServerSettings:
        """Only the field ``live_server`` of the file. Raises as ``load``."""
        return _live_server(read_json_object(self._path, repair=_fix_python_commas) or {})

    def save_history(self) -> bool:
        """Only the field ``save_history`` of the file. Raises as ``load``.

        The window needs it before it connects. ``load`` puts in the log what is wrong with the file.
        """
        content = read_content(self._path, wait_for_lock=True)
        with _problems():
            data = {} if content is None else _decode(self._path, content)
            return _is_on(data, "save_history", default=True)

    def switch_live_server(self, *, on: bool) -> LiveServerSettings:
        """Write ``live_server.enabled`` into the file and return the field. The rest of the file stays.

        As ``change``, but it does not try again if another program changes the file meanwhile: that is an
        error, and the window says that the choice was not saved.

        Raises:
            ConfigError: the file is not one that ``load`` can read, or it could not be written.
        """

        def switched(settings: AppSettings) -> AppSettings:
            return replace(settings, live_server=replace(settings.live_server, enabled=on))

        return self._change(switched, 1).settings.live_server


def change_file(
    path: Path, edited: Callable[[Path, bytes | None], tuple[_T, bytes | None]], attempts: int = _ATTEMPTS
) -> _T:
    """Change the file at ``path`` as ``SettingsStore.change`` says, and return the first value of ``edited``.

    ``edited`` gets the file that is written, which is another one if ``path`` is a link, and its content now,
    None if there is no file. The second value that it gives is the new content, or None to write nothing.

    Raises:
        ConfigError: the file could not be written, and is as it was. Or what ``edited`` raises.
    """
    path = _without_link(path)
    ensure_private_dir(path.parent)
    had_file = False
    with lock_file(path):
        remove_stale_temp_files(path.parent)  # who died in the middle of a write left a copy, keys included
        for _attempt in range(attempts):
            before = read_content(path, wait_for_lock=True)
            if before is None and had_file:
                break  # moved away, maybe to write a new one: ours would have only this change
            had_file = before is not None
            result, content = edited(path, before)
            if content is None:
                return result
            # All of the file, not only its end: another program can change any part, and keep the size.
            end = None if before is None else FileEnd(len(before), before)
            if not isinstance(replace_if_unchanged(path, content, end), NotReplaced):
                return result
    raise ConfigError(f"{path.name} is in use or was changed by another program; try again")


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
    for name in OPTIONAL_PROFILE_FIELDS:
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


# --- changing ----------------------------------------------------------------------


def _edited(path: Path, before: bytes | None, edit: SettingsEdit) -> tuple[SettingsLoad, bytes | None]:
    """What ``edit`` makes of the settings file with the content ``before``, and its new content.

    The new content is None if nothing is different. It is read back before anybody writes it, so what the
    file could not say, or ``load`` would not take, is an error here.

    Raises:
        ConfigError: see ``SettingsStore.change``.
    """
    with _problems() as known:  # the log has them since the settings were loaded
        data: JsonObject = {"schema_version": SCHEMA_VERSION}
        if before is not None:
            data = decode_json_object(path, before, _nothing_twice, _fix_python_commas)
        old = _read(data)
    try:
        new = edit(old)
        if old.has_profile or new.active_profile != old.active_profile:  # else that is not what changes
            new.profile()
        if _comparable(new) == _comparable(old):
            return SettingsLoad(old, None if before is None else content_digest(before)), None
        _merge_change(data, old, new)
        content = encode_json(data, indent=2)
    except ValueError as error:
        raise ConfigError(f"{path.name} was not changed: {error}") from None
    with _problems() as found:
        written = _read(_decode(path, content))
    wanted, got = _comparable(new), _comparable(written)
    if wanted != got:
        new_problems = [problem.removeprefix("settings: ") for problem in found if problem not in known]
        names = [f"'{f.name}'" for f in fields(wanted) if getattr(wanted, f.name) != getattr(got, f.name)]
        reason = "; ".join(new_problems) or (
            f"it cannot keep {', '.join(names)} as given; look for a space at the start or the end of a text"
        )
        raise ConfigError(f"{path.name} was not changed: {reason}")
    return SettingsLoad(written, content_digest(content)), content


def _comparable(settings: AppSettings) -> AppSettings:
    """``settings`` without what a change does not write.

    That is the order of the profiles, the keys of the other file, and what was skipped.
    """
    without_keys = (replace(profile, saved_key=None) for profile in settings.profiles)
    profiles = tuple(sorted(without_keys, key=lambda profile: profile.name))
    return replace(settings, profiles=profiles, skipped_mcp_servers=None)


def _merge_change(data: JsonObject, old: AppSettings, new: AppSettings) -> None:
    """Make ``data``, the object of the file, say ``new`` where ``new`` differs from ``old``."""
    if _is_v1(data) and (new.profiles, new.active_profile) != (old.profiles, old.active_profile):
        _add_v2(data, old)
    before, after, builtin = (
        to_json(replace(settings, skipped_mcp_servers=None)) for settings in (old, new, default_settings())
    )
    merge(data, before, after, builtin=builtin, profile_name=_profile_name, server_name=_server_name)
    if _OLD_PYTHON in data and new.allow_python is not old.allow_python:
        data[_OLD_PYTHON] = new.allow_python  # it says nothing here any more, but it does in 2.1
    with _problems():  # a file can name a profile that it does not have: one that is added must not take over
        if _read(data).active_profile != new.active_profile:
            data["active_profile"] = new.active_profile


def _add_v2(data: JsonObject, settings: AppSettings) -> None:
    """Make a v2 file of a v1 one that says ``settings``. The fields of v1 stay for who reads them."""
    if data.get("profiles"):  # never read until now, and they would be from now on
        raise ValueError(
            "it has 'profiles' next to the 'providers' of version 1, and only those are used; "
            "take one of the two out"
        )
    data["schema_version"] = SCHEMA_VERSION
    data["active_profile"] = settings.active_profile
    with _problems():
        if _v1_profiles(data).usable:  # else the built-in ones are in use, and stay so
            data["profiles"] = to_json(settings)["profiles"]


def _profile_name(entry: JsonValue) -> str | None:
    """The name of an entry of ``profiles``, or None if ``load`` skips it."""
    with _problems():
        try:
            return _profile_v2(entry).name
        except ValueError:
            return None


def _server_name(entry: JsonValue) -> str | None:
    """The name of an entry of ``mcp_servers``, or None if ``load`` skips it."""
    try:
        return _mcp_server(entry).name
    except ValueError:
        return None


# --- parsing helpers -------------------------------------------------------------


def _decode(path: Path, content: bytes) -> JsonObject:
    """The JSON object of the settings file. Raises as ``decode_json_object``."""
    return decode_json_object(path, content, _permissions_once, _fix_python_commas)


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
        _warn("settings: no valid schema_version; reading as version %d", SCHEMA_VERSION)
    elif version > SCHEMA_VERSION:
        _warn(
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
    _warn(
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
    _warn(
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
    _warn(
        "settings: 'temperature' of profile %r skipped: it must be a number from 0 to %g, without quotes",
        _str(profile.get("name")),
        MAX_TEMPERATURE,
    )
    return None


def _changed_builtin_profiles(data: JsonObject) -> _Profiles:
    """The built-in profiles with ``profile_changes`` of the file (see the module docstring)."""
    usual = _Profiles(default_settings().profiles)
    changes = data.get(PROFILE_CHANGES)
    if changes is None:
        return usual
    if not isinstance(changes, dict):
        _warn("settings: '%s' skipped: it must be an object with a field for each profile", PROFILE_CHANGES)
        return usual
    todo: JsonObject = {profile.name: {} for profile in usual.usable}
    todo.update({name.strip(): change for name, change in changes.items()})
    builtin = {profile.name: _profile_json(profile) for profile in usual.usable}
    entries: list[_Entry] = []
    for name, change in todo.items():
        if change is None:
            continue
        try:
            if not isinstance(change, dict):
                raise ValueError("a provider profile must be an object")
            profile = _profile_v2({**builtin.get(name, {}), **change, "name": name})
            entries.append((repr(name), name, profile))
        except ValueError as exc:
            entries.append((repr(name), name, exc))
    profiles = _collect_profiles(entries)
    if not profiles.usable:
        _warn("settings: '%s' leaves no provider profile; using the default profiles", PROFILE_CHANGES)
    return profiles if profiles.usable else replace(profiles, usable=usual.usable)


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
    _warn(
        "settings: 'mcp_start_timeout_s' must be a number of seconds above 0, without quotes; %g is used",
        MCP_START_TIMEOUT_S,
    )
    return MCP_START_TIMEOUT_S


def _live_server(data: JsonObject) -> LiveServerSettings:
    """``live_server``. What is not right is off, or the usual port: nothing is guessed.

    Which numbers can be a port is for the server to say, where the user sees it.
    """
    value = data.get("live_server")
    if value is None:
        return LiveServerSettings()
    if not isinstance(value, dict):
        _warn("settings: 'live_server' is not an object; the MCP server for the open stage stays off")
        return LiveServerSettings()
    enabled, port = value.get("enabled", False), value.get("port", LIVE_SERVER_PORT)
    if not isinstance(enabled, bool):
        _warn("settings: 'enabled' of 'live_server' must be true or false, without quotes; it is off")
        enabled = False
    if isinstance(port, bool) or not isinstance(port, int):
        _warn("settings: 'port' of 'live_server' must be a whole number; %d is used", LIVE_SERVER_PORT)
        port = LIVE_SERVER_PORT
    return LiveServerSettings(enabled, port)


def _budgets(value: JsonValue) -> AgentBudgets:
    if value is None:
        return AgentBudgets()
    if not isinstance(value, dict):
        _warn("settings: 'budgets' is not an object; using the defaults")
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
        _warn("settings: 'budgets' has a value of the wrong type; using the defaults")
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
        _warn("settings: 'budgets' is not valid (%s); using the defaults", exc)
        return defaults


_Entry = tuple[str, str, ProviderProfile | Exception]
"""A profile of the file: what the log calls it, its name, and what became of it."""


@dataclass(frozen=True, slots=True)
class _Profiles:
    """``usable``, and the name of each one that is not, with why. ``first`` is the first of all of them."""

    usable: tuple[ProviderProfile, ...]
    skipped: tuple[tuple[str, str], ...] = ()
    first: str = ""


def _collect_profiles(entries: list[_Entry]) -> _Profiles:
    profiles: dict[str, ProviderProfile] = {}
    skipped: dict[str, str] = {}
    for label, name, result in entries:
        if isinstance(result, Exception):
            _warn("settings: provider profile %s skipped: %s", label, result)
            skipped.setdefault(name, str(result))
        elif result.name in profiles:
            _warn("settings: duplicate provider profile %r skipped", result.name)
        else:
            profiles[result.name] = result
    unusable = tuple((name, why) for name, why in skipped.items() if name not in profiles)
    return _Profiles(tuple(profiles.values()), unusable, entries[0][1] if entries else "")


def _collect_servers(raw: JsonValue) -> tuple[tuple[McpServerConfig, ...], JsonValue]:
    """The valid entries of ``mcp_servers``, and the rest as it was (``skipped_mcp_servers``)."""
    if raw is None:
        return (), None
    if not isinstance(raw, list):
        _warn("settings: 'mcp_servers' skipped: it must be a list of servers, each with its 'name'")
        return (), raw
    servers: list[McpServerConfig] = []
    skipped: list[JsonValue] = []
    for number, entry in enumerate(raw, start=1):
        try:
            servers.append(_mcp_server(entry))
        except ValueError as exc:
            name = _str(entry.get("name")) if isinstance(entry, dict) else ""
            label = f"#{number} {name!r}" if name else f"#{number}"
            _warn("settings: MCP server %s skipped: %s", label, exc)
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
            _warn("settings: '%s' is in the file more than once; it stays off", name)
            data[name] = False
    rules = [value for key, value in pairs if key == "approval_without_window"]
    if len(rules) > 1 and any(rule != ApprovalRule.APPROVE_WRITES for rule in rules):
        _warn(
            "settings: 'approval_without_window' is in the file more than once; "
            "without a window, 'deny-all' is used"
        )
        data["approval_without_window"] = ApprovalRule.DENY_ALL.value
    _new_permissions_once(pairs, data)
    return data


def _nothing_twice(pairs: list[tuple[str, JsonValue]]) -> JsonObject:
    """As ``_permissions_once``, for a file that will be written again.

    An object has each field once. So all but the last of a field that is in the file more than once, such as
    a second ``mcp_servers`` that somebody pasted, would go, with the keys in it. Only the user can say what
    to do with them. A permission has nothing to lose, and what ``_permissions_once`` makes of it is written.

    Raises:
        ConfigError: there is such a field. The message names it, without a value.
    """
    last = dict(pairs)
    for name, value in pairs:
        if value is not last[name] and value != last[name] and name not in _PERMISSIONS:
            raise ConfigError(
                f"the settings were not changed: {name!r} is in the file more than once, and only the last "
                "one counts; put them together, or take one out"
            )
    return _permissions_once(pairs)


def _new_permissions_once(pairs: list[tuple[str, JsonValue]], data: JsonObject) -> None:
    """The same for the permissions of 2.2, which count when all the repeated fields allow the same."""
    off_unless_all_allow(pairs, data, "allow_python")
    off_unless_all_allow(pairs, data, "use_mcp_servers")
    file_server_once(pairs, data)
    rules = repeated(pairs, "stage_changes")
    if any(rule != StageChanges.APPROVE_WRITES for rule in rules):
        rule = StageChanges.DENY_ALL if StageChanges.DENY_ALL in rules else StageChanges.ASK
        _warn("settings: 'stage_changes' is in the file more than once; '%s' is used", rule.value)
        data["stage_changes"] = rule.value


def _fix_python_commas(text: str) -> str:
    """Put in the comma missing before or after ``allow_python_in_kit``, or take out one too many after it.

    Called only with a file that is not valid JSON. No match can be inside a JSON string: the quotes
    of the field would be escaped there.
    """
    fixed = _PYTHON_THEN_FIELD.sub(r"\1,", text)
    fixed = _VALUE_THEN_PYTHON.sub(",", fixed)
    fixed = _PYTHON_THEN_EXTRA.sub(r"\1", fixed)
    if fixed != text:
        _warn("settings: the comma next to 'allow_python_in_kit' is missing or not needed; correct it")
    return fixed


def _is_no_to_python(name: str, value: JsonValue) -> bool:
    """Whether a field that LM Chat does not have can be a no to Python: ``Allow-Python: false``."""
    letters = re.sub(r"[\W_]+", "", name).lower()
    if "python" not in letters and not get_close_matches(letters, ("allowpython",), cutoff=0.8):
        return False
    yes = not letters.startswith(("block", "deny", "disable", "forbid", "no", "without"))
    return value is not yes


def _python(data: JsonObject) -> bool:
    """``allow_python``, or the field of 2.1 for the same in a file without it. On without both.

    Who writes a no with a mistake in the name, such as ``Allow-Python``, still means no.
    """
    if "allow_python" in data:
        return _is_on(data, "allow_python", not_valid=False)
    for name, value in data.items():
        if name != _OLD_PYTHON and _is_no_to_python(name, value):
            _warn(
                "settings: there is no field %r; it is read as a no to 'allow_python', so Python is off", name
            )
            return False
    return _is_on(data, _OLD_PYTHON, default=True, not_valid=False)


def _stage_changes(data: JsonObject) -> StageChanges:
    """``stage_changes``. As in ``approval_rule``, nothing is guessed: what is not valid asks."""
    value = data.get("stage_changes", StageChanges.ASK.value)
    if isinstance(value, str) and value in {rule.value for rule in StageChanges}:
        return StageChanges(value)
    _warn("settings: 'stage_changes' must be 'ask', 'approve-writes' or 'deny-all'; 'ask' is used")
    return StageChanges.ASK


def approval_rule(value: JsonValue, name: str) -> ApprovalRule:
    """``value`` of the field or variable ``name`` as a rule. Nothing is guessed towards allowing a change.

    What is not exactly one of the rules is DENY_ALL, with a warning that names them and not the value.
    """
    if isinstance(value, str) and value in {rule.value for rule in ApprovalRule}:
        return ApprovalRule(value)
    _warn("settings: %s must be 'deny-all' or 'approve-writes'; without a window, 'deny-all' is used", name)
    return ApprovalRule.DENY_ALL


def activity_log(value: JsonValue, name: str) -> ActivityLog | None:
    """The style that the field or variable ``name`` asks for. None, the default of the host, if not valid."""
    if value is None:
        return None
    if isinstance(value, str) and value in {style.value for style in ActivityLog}:
        return ActivityLog(value)
    _warn("settings: %s must be 'text', 'json' or 'off'; the default is used", name)
    return None


def _finish(own: _Profiles, active: str, data: JsonObject, budgets: AgentBudgets) -> AppSettings:
    profiles, skipped_profiles = own.usable, dict(own.skipped)
    if not profiles:
        if data.keys() - _NOT_ABOUT_PROFILES:  # else the user did not try to add one
            _warn("settings: no valid provider profile; using the default profiles")
        builtin = _changed_builtin_profiles(data)
        # Not the built-in one with the name of one that has a mistake: it can be another server.
        others = tuple(profile for profile in builtin.usable if profile.name not in skipped_profiles)
        profiles, skipped_profiles = others or builtin.usable, {**dict(builtin.skipped), **skipped_profiles}
        own = own if own.skipped else builtin
    elif data.get(PROFILE_CHANGES) is not None:
        _warn("settings: '%s' is not used, because the file has its own profiles", PROFILE_CHANGES)
    if not active:
        active = own.first if own.first in skipped_profiles else profiles[0].name
    elif active not in {p.name for p in profiles} and active not in skipped_profiles:
        _warn("settings: active profile %r is not defined", active)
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
        approval_without_window=rule,
        activity_log=activity_log(data.get("activity_log"), "'activity_log'"),
        activity_detail=_is_on(data, "activity_detail"),
        live_server=_live_server(data),
        stage_changes=_stage_changes(data),
        allow_python=_python(data),
        use_mcp_servers=_is_on(data, "use_mcp_servers", default=True, not_valid=False),
        mcp_start_timeout_s=_start_timeout(data),
        file_server=_file_server(data),
        save_history=_is_on(data, "save_history", default=True),
        skipped_profiles=tuple(skipped_profiles.items()),
    )


def _from_v2(data: JsonObject) -> AppSettings:
    entries: list[_Entry] = []
    raw_profiles = data.get("profiles")
    for number, raw in enumerate(raw_profiles if isinstance(raw_profiles, list) else [], start=1):
        name = _str(raw.get("name")).strip() if isinstance(raw, dict) else ""
        try:
            entries.append((f"#{number}", name, _profile_v2(raw)))
        except ValueError as exc:
            entries.append((f"#{number}", name, exc))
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
    if clean in _V1_CLUSTER_KEYS:  # the loader takes it out, so it is no choice of the user any more
        return ""
    alias = _V1_ALIASES.get(clean) or _V1_ALIASES.get(clean.replace(" ", "_"))
    return alias if alias is not None else value


def _v1_profiles(data: JsonObject) -> _Profiles:
    providers = data.get("providers")
    entries: list[_Entry] = []
    if isinstance(providers, dict):
        for name, raw in providers.items():
            if not isinstance(raw, dict):
                entries.append((repr(name), name, ValueError("a provider profile must be an object")))
                continue
            if _v1_is_cluster(name, cast("JsonObject", raw)):
                continue
            try:
                entries.append((repr(name), name, _v1_profile(name, cast("JsonObject", raw))))
            except ValueError as exc:
                entries.append((repr(name), name, exc))
    return _collect_profiles(entries)


def _from_v1(data: JsonObject) -> AppSettings:
    _LOG.info("settings: reading the v1 format")
    profiles = _v1_profiles(data)
    active = _v1_active(_str(data.get("default_provider")), {p.name for p in profiles.usable})
    return _finish(profiles, active, data, _budgets(data.get("budgets")))
