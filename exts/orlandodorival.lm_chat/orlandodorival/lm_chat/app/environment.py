# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The settings a host starts with: the settings file, and the environment variables over it. Kit-free.

The Kit extension and the CLI both call ``load_settings``, so the same variables do the same in
both, and a server or a container needs no file:

    LM_CHAT_SETTINGS_PATH   the settings file (``app.settings.default_settings_path``)
    LM_CHAT_PROVIDER        the profile to use: a name or an alias, as in ``--provider``
    LM_CHAT_BASE_URL        the address of that profile's server
    LM_CHAT_MODEL           the model of that profile
    LM_CHAT_APPROVAL_WITHOUT_WINDOW
                            what a host with nobody to ask answers: deny-all or approve-writes. The
                            CLI has its own options for that, and ignores it
    LM_CHAT_ACTIVITY_LOG    how the log tells what the agent did: text, json or off
    LM_CHAT_ACTIVITY_DETAIL true adds the texts of errors to that

Order: a command-line option, then the variable, then the file, then the built-in default. An empty
or blank variable counts as not set. API keys have their own variables (``app.settings``), then come the keys
saved in the window (``app.provider_keys``), which ``load_settings`` adds, then those of the settings file.

``LM_CHAT_BASE_URL`` and ``LM_CHAT_MODEL`` belong to the profile that the environment and the file
choose. When ``--provider`` chooses another one they are left out, with a warning: the address would
send the key of one provider to the server of another, and the model is not one of its models.

``LM_CHAT_APPROVAL_WITHOUT_WINDOW`` with any other value is ``deny-all``, with a warning, also over a file
that says ``approve-writes``. The other variables raise an error when they are not valid. This one does
not: the chat can still read the stage, and the CLI must not fail for a variable that it ignores. Nor do
those of the activity log: with a value that is not valid, the first is the default of the host and the
second is off, with a warning, whatever the file says.

``LM_CHAT_BASE_URL`` also takes the key of its profile to that address. That is what a gateway needs,
and it is the user's decision; the CLI shows the address at the start. A key saved in the window does not
go along: it is only for the server that it was saved for. No message shows a value that can hold a password.

The result builds the agent and is never written: what holds only for this process has no place in the
user's file. ``SettingsStore.change`` starts from the file for that reason.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

from ..domain.errors import ConfigError
from ._files import NoHomeError
from .provider_keys import ProviderKeys
from .settings import (
    SETTINGS_PATH_VARIABLE,
    AppSettings,
    ProviderProfile,
    SettingsStore,
    activity_log,
    approval_rule,
    default_settings,
)
from .settings_file import warn

__all__ = [
    "ACTIVITY_DETAIL_VARIABLE",
    "ACTIVITY_LOG_VARIABLE",
    "APPROVAL_VARIABLE",
    "BASE_URL_VARIABLE",
    "MODEL_VARIABLE",
    "PROVIDER_VARIABLE",
    "NoHomeError",
    "apply_environment",
    "checked_address",
    "load_settings",
    "profile_key",
    "variable",
]

_LOG = logging.getLogger(__name__)

PROVIDER_VARIABLE = "LM_CHAT_PROVIDER"
BASE_URL_VARIABLE = "LM_CHAT_BASE_URL"
MODEL_VARIABLE = "LM_CHAT_MODEL"
APPROVAL_VARIABLE = "LM_CHAT_APPROVAL_WITHOUT_WINDOW"
ACTIVITY_LOG_VARIABLE = "LM_CHAT_ACTIVITY_LOG"
ACTIVITY_DETAIL_VARIABLE = "LM_CHAT_ACTIVITY_DETAIL"

# Normalized name -> canonical key. Covers v1 profile names ("Claude API", ...).
_ALIASES = {
    "claude": "anthropic",
    "claudeapi": "anthropic",
    "anthropicapi": "anthropic",
    "google": "gemini",
    "googlegemini": "gemini",
    "googlegeminiapi": "gemini",
    "geminiapi": "gemini",
    "geminiopenai": "geminiopenaicompatible",
    "openaiapi": "openai",
    "nvidiaspark": "nvidia",
    "nemotron": "nvidia",
}
_NON_ALNUM = re.compile(r"[^a-z0-9]")


def profile_key(name: str) -> str:
    """``name`` normalized for matching: lower case, letters and digits only, aliases applied."""
    key = _NON_ALNUM.sub("", name.lower())
    return _ALIASES.get(key, key)


def _has(profiles: Sequence[ProviderProfile], name: str) -> bool:
    return any(profile_key(profile.name) == profile_key(name) for profile in profiles)


def _find_profile(profiles: Sequence[ProviderProfile], name: str) -> ProviderProfile | None:
    wanted = profile_key(name)
    return next((p for p in (*profiles, *default_settings().profiles) if profile_key(p.name) == wanted), None)


def _select(settings: AppSettings, name: str, source: str = "") -> AppSettings:
    """``settings`` with the profile called ``name`` active: one of its own, else the built-in one.

    Raises:
        ConfigError: there is no such profile, or it has a mistake. The first message starts with ``source``.
    """
    for skipped, _why in settings.skipped_profiles:
        if profile_key(skipped) == profile_key(name) and not _has(settings.profiles, name):
            settings.profile(skipped)  # says why. The built-in one with that name can be another server
    found = _find_profile(settings.profiles, name)
    if found is None:
        names = sorted({p.name for p in (*settings.profiles, *default_settings().profiles)})
        raise ConfigError(f"{source}unknown provider {name!r}; choose one of: {', '.join(names)}")
    known = settings.profiles
    profiles = known if any(p is found for p in known) else (*known, found)
    return replace(settings, profiles=profiles, active_profile=found.name)


def variable(name: str, environ: Mapping[str, str]) -> str:
    """The value of a variable without the spaces around it; "" when it is not set."""
    return environ.get(name, "").strip()


def checked_address(value: str, name: str) -> str:
    """``value``, if it is an address with a host. The error does not show it: it can hold a password.

    An ``@`` after the host is refused: in ``http://bob:12/pw@gw/v1`` the ``/`` of the password ends the host,
    so ``bob`` would get the request and the rest of the password would pass for a path.

    Raises:
        ConfigError: it is not one. The message starts with ``name``, what the user calls it.
    """
    late_at = False
    try:
        parts = urlsplit(value)
        late_at = bool(parts.netloc) and "@" in f"{parts.path}{parts.query}{parts.fragment}"
        valid = value.startswith(("http://", "https://")) and bool(parts.hostname) and parts.port != 0
    except ValueError:  # such as a port that is not a number
        valid = False
    if late_at:
        raise ConfigError(
            f"{name} has an @ after its host: in a user or a password, write the characters "
            "@, /, ? and # as %40, %2F, %3F and %23, and after the host, write @ as %40"
        )
    if not valid:
        raise ConfigError(
            f"{name} must be an http:// or https:// address with a host, such as http://localhost:1234/v1"
        )
    return value


def _with_activity(settings: AppSettings, environ: Mapping[str, str]) -> AppSettings:
    """``settings`` with the variables of the activity log applied."""
    if style := variable(ACTIVITY_LOG_VARIABLE, environ):
        settings = replace(settings, activity_log=activity_log(style, ACTIVITY_LOG_VARIABLE))
    if detail := variable(ACTIVITY_DETAIL_VARIABLE, environ):
        if detail not in ("true", "false"):
            warn("settings: %s must be 'true' or 'false'; it stays off", ACTIVITY_DETAIL_VARIABLE)
        settings = replace(settings, activity_detail=detail == "true")
    return settings


def apply_environment(
    settings: AppSettings, environ: Mapping[str, str] | None = None, *, provider: str | None = None
) -> AppSettings:
    """``settings`` with the variables applied (see the module docstring).

    ``provider`` is the one that a command line names. It wins over ``LM_CHAT_PROVIDER``.

    Raises:
        ConfigError: no profile has the name, or ``LM_CHAT_BASE_URL`` is not a valid address.
    """
    env = os.environ if environ is None else environ
    named, base_url, model = (
        variable(name, env) for name in (PROVIDER_VARIABLE, BASE_URL_VARIABLE, MODEL_VARIABLE)
    )
    if rule := variable(APPROVAL_VARIABLE, env):
        settings = replace(settings, approval_without_window=approval_rule(rule, APPROVAL_VARIABLE))
    settings = _with_activity(settings, env)
    chosen = settings
    if provider is not None:
        chosen = _select(settings, provider)
    elif named:
        chosen = _select(settings, named, f"{PROVIDER_VARIABLE}: ")
    if not (base_url or model):
        return chosen
    profile = chosen.profile()
    if provider is not None:
        active = settings.profile() if settings.has_profile else None
        owner = _find_profile(settings.profiles, named) if named else active
        if owner is None or owner.name != profile.name:
            unused = " and ".join(
                name for name, value in ((BASE_URL_VARIABLE, base_url), (MODEL_VARIABLE, model)) if value
            )
            warn(
                "settings: %s not used, because the provider asked for, %r, is another one",
                unused,
                profile.name,
            )
            return chosen
    config = profile.config
    if base_url:
        config = replace(config, base_url=checked_address(base_url, BASE_URL_VARIABLE))
    changed = replace(profile, config=config, default_model=model or profile.default_model)
    return replace(chosen, profiles=tuple(changed if p is profile else p for p in chosen.profiles))


def load_settings(
    path: Path | None = None, environ: Mapping[str, str] | None = None, *, provider: str | None = None
) -> AppSettings:
    """The settings file with the environment over it, and the saved keys. Nothing is written.

    What is wrong with the file, and does not keep it from being used, is a warning in the log, or goes to who
    asks with ``settings_file.problems``. The log says so too when the key that was saved for the active
    profile cannot be used, and no other one is there (``KeyStatus.problem``).

    ``path``: the file that the host was given, else ``default_settings_path``. A user with no
    home folder has no such file: the built-in settings are used, with a warning. So it is when the variable
    names a file that does not exist.
    ``provider``: see ``apply_environment``.

    Raises:
        ConfigError: the file cannot be read, a variable or ``provider`` is not valid, or the profile that
            they choose has a mistake.
    """
    try:
        store = SettingsStore(path)
    except NoHomeError as error:
        warn("settings: %s: no settings file was looked for, and the built-in settings are used", error)
        return apply_environment(default_settings(), environ, provider=provider)
    loaded = store.load()
    if path is None and variable(SETTINGS_PATH_VARIABLE, os.environ) and not store.path.is_file():
        warn(
            "settings: %s names a file that does not exist, and the built-in settings are used: %s",
            SETTINGS_PATH_VARIABLE,
            store.path,
        )
    # Last, because ``provider`` can bring a built-in profile that the file does not have.
    settings = ProviderKeys(store).add_to(apply_environment(loaded, environ, provider=provider))
    if problem := settings.profile().key_status(environ).problem:
        _LOG.warning("settings: %s", problem)
    return settings
