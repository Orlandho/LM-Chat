# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Bring what somebody changed of some settings onto the settings that the file has now (LMCHAT-128).

The settings panel is open for minutes, and another program can change the file meanwhile. ``rebase`` compares
three settings, field by field: those that the panel started from, those that the user made of them, and those
of the file now. A field that only one side changed is as that side says. A field that both changed, each in
its own way, is a conflict: it is as the file says, and the panel tells the user.

A field is named by its ``Path``: ``("budgets", "max_tool_rounds")``. Profiles and MCP servers are compared by
name, a profile field by field, ``("profiles", "OpenAI", "default_model")``, and a server as a whole,
``("mcp_servers", "files")``: its command, arguments and variables make sense only together.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import fields, replace
from typing import Any, cast

from ..agent.loop import AgentBudgets
from ..providers.base import ProviderConfig
from ..tools.mcp import McpServerConfig
from .settings import AppSettings, FileServerSettings, LiveServerSettings, ProviderProfile

Path = tuple[str, ...]
_Named = ProviderProfile | McpServerConfig

_GROUPS = (
    AppSettings,
    ProviderProfile,
    ProviderConfig,
    LiveServerSettings,
    AgentBudgets,
    FileServerSettings,
)
_LISTS: tuple[Path, ...] = (("profiles",), ("mcp_servers",))


def rebase(
    before: AppSettings, mine: AppSettings, theirs: AppSettings
) -> tuple[AppSettings, tuple[Path, ...]]:
    """``theirs`` with what is different between ``before`` and ``mine``, and the conflicts.

    Where there is a conflict, the settings are as in ``theirs``.
    """
    conflicts: list[Path] = []
    merged = cast("AppSettings", _merged(before, mine, theirs, (), conflicts))
    names = {profile.name for profile in merged.profiles}
    if merged.active_profile not in names:  # one side chose a profile that the other one took out
        merged = replace(merged, active_profile=theirs.active_profile)
        if theirs.active_profile not in names:
            merged = merged.with_profile(theirs.profile())
        conflicts.append(("active_profile",))
    if _has_python(mine) not in (_has_python(before), _has_python(merged)):  # each side wrote another field
        merged = replace(
            merged, allow_python=theirs.allow_python, allow_python_in_kit=theirs.allow_python_in_kit
        )
        conflicts.append(("allow_python",))
    return merged, tuple(conflicts)


def _has_python(settings: AppSettings) -> bool:
    """One permission with two fields, and one switch in the panel."""
    return settings.allow_python or settings.allow_python_in_kit


def changed(before: object, after: object, path: Path = ()) -> Iterator[Path]:
    """The fields that are different."""
    if before == after:
        return
    if path in _LISTS:
        old, new = _by_name(before), _by_name(after)
        for key in {**old, **new}:
            yield from changed(old.get(key), new.get(key), (*path, key[0]))
    elif isinstance(after, _GROUPS) and type(before) is type(after):
        for field in fields(after):
            yield from changed(getattr(before, field.name), getattr(after, field.name), (*path, field.name))
    else:
        yield path


def _merged(before: object, mine: object, theirs: object, path: Path, conflicts: list[Path]) -> object:
    if mine in (before, theirs):
        return theirs
    if path in _LISTS:  # in the order of the file, and new ones last: a change of the order is not written
        old, ours, now = _by_name(before), _by_name(mine), _by_name(theirs)
        items = (
            _merged(old.get(key), ours.get(key), now.get(key), (*path, key[0]), conflicts)
            for key in {**now, **ours}
        )
        return tuple(item for item in items if item is not None)
    if isinstance(theirs, _GROUPS) and type(before) is type(mine) is type(theirs):
        values: dict[str, Any] = {
            field.name: _merged(
                getattr(before, field.name),
                getattr(mine, field.name),
                getattr(theirs, field.name),
                (*path, field.name),
                conflicts,
            )
            for field in fields(theirs)
        }
        return replace(theirs, **values)
    if theirs == before:
        return mine
    conflicts.append(path)
    return theirs


def _by_name(items: object) -> dict[tuple[str, int], _Named]:
    """The profiles or servers by name, and by how many of that name come before: a file can have two."""
    found: dict[tuple[str, int], _Named] = {}
    for item in cast("Iterable[_Named]", items):
        found[item.name, sum(1 for name, _number in found if name == item.name)] = item
    return found
