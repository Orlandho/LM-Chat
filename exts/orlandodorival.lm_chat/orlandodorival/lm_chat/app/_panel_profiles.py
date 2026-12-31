# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What the settings panel does with provider profiles, as functions of the settings (LMCHAT-128, LMCHAT-130).

Another server in the address of a built-in cloud service makes a new profile, and the built-in one stays as
it was (``planned``). A version before 2.2 with the same file does not know ``profile_changes``, and would
send the chat to the usual address (docs/CONFIGURATION.md). A key does not follow either: neither the one of
the settings file nor the variable of the service goes to a server that the user typed in its place.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace

from ..providers.base import ProviderConfig, ProviderKind, server_origin
from .environment import profile_key
from .model_check import host_of
from .settings import AppSettings, ProviderProfile, default_settings

BUILT_IN = {profile.name: profile for profile in default_settings().profiles}
_CLOUD = {name: profile for name, profile in BUILT_IN.items() if profile.api_key_env}
_OTHER = ProviderProfile("My server", ProviderConfig(ProviderKind.OPENAI_COMPAT, "http://localhost:8000/v1"))
PRESETS = {**BUILT_IN, _OTHER.name: _OTHER}
"""What a new profile can start from: the ready addresses, and one to change."""


def server_of(profile: ProviderProfile) -> str:
    """The only server that a key saved for ``profile`` goes to."""
    return server_origin(profile.config.base_url)


def _service_at(profile: ProviderProfile) -> ProviderProfile | None:
    return next((service for service in _CLOUD.values() if server_of(service) == server_of(profile)), None)


def is_cloud(profile: ProviderProfile) -> bool:
    """Whether ``profile`` is at one of the cloud services, which all want a key."""
    return _service_at(profile) is not None


def is_usual_lm_studio(profile: ProviderProfile) -> bool:
    """Whether ``profile`` is at the address that LM Studio has when nobody changed it."""
    usual = BUILT_IN["LM Studio"]
    return (server_of(profile), profile.config.kind) == (server_of(usual), usual.config.kind)


def free_name(name: str, profiles: Iterable[ProviderProfile]) -> str:
    """``name``, or with a number if one of ``profiles`` has it already."""
    taken = {profile_key(profile.name) for profile in profiles}
    names = (name, *(f"{name} {number}" for number in range(2, len(taken) + 3)))
    return next(free for free in names if profile_key(free) not in taken)


def checked_name(text: str, others: Iterable[str]) -> str:
    """``text`` as the name of a profile next to ``others``. Raises ValueError with what is wrong."""
    name = text.strip()
    if not name:
        raise ValueError("It needs a name.")
    # The command line does not look at capital letters and signs.
    same = next((other for other in others if profile_key(other) == profile_key(name)), None)
    if same is not None:
        raise ValueError(f"It is too close to {same!r}: --provider could not tell them apart.")
    return name


def new_at_address(before: ProviderProfile, after: ProviderProfile) -> ProviderProfile:
    """``after``, a new profile with another address. It has the variable of a service only while there."""
    left, reached = _service_at(before), _service_at(after)
    if left is reached:  # what the user says about the variable there stays
        return after
    names = after.api_key_env
    if left is not None and names == left.api_key_env:
        names = ()
    if reached is not None and not names:
        names = reached.api_key_env
    return replace(after, api_key_env=names)


def planned(base: AppSettings, draft: AppSettings, origins: Mapping[str, str]) -> AppSettings:
    """What Apply writes for ``draft``: see the module docstring.

    ``base`` is what the file has. ``origins`` has the name there of each profile that got another one.
    """
    profiles: list[ProviderProfile] = []
    active = draft.active_profile
    for profile in draft.profiles:
        origin = origins.get(profile.name, profile.name)
        before = next((p for p in base.profiles if p.name == origin), None)
        service = _CLOUD.get(origin)
        if before and service and server_of(before) == server_of(service) != server_of(profile):
            name = profile.name
            if name == origin:
                name = free_name(f"{name} ({host_of(profile.config.base_url)})", draft.profiles)
            names = () if profile.api_key_env == before.api_key_env else profile.api_key_env
            config = replace(profile.config, api_key="")
            profiles += [before, replace(profile, name=name, config=config, api_key_env=names)]
            active = name if active == profile.name else active
        else:
            profiles.append(profile)
    return replace(draft, profiles=tuple(profiles), active_profile=active)


def as_it_comes(profile: ProviderProfile) -> ProviderProfile:
    """A built-in profile without the changes of the user, but with its key. Another one as it is."""
    usual = BUILT_IN.get(profile.name)
    key = profile.config.api_key
    if usual is None or (key and server_of(profile) != server_of(usual)):  # the key is for the other server
        return profile
    return replace(usual, config=replace(usual.config, api_key=key))
