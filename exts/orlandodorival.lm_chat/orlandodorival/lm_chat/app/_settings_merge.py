# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Put a change of the settings into the JSON object of the settings file, and touch nothing else of it.

``merge`` gets the settings twice, as ``settings.to_json`` gives them: as the file says them now, and as they
have to be. It writes only the fields that differ. So what LM Chat does not know, or could not read, stays as
it is and where it is: other fields at every level, entries of ``profiles`` and ``mcp_servers`` that are not
valid, the order, and the fields of version 1.

Profiles go to one of two places:

- The file has its own ``profiles``: the entry of that name changes there.
- The file uses the built-in profiles: ``profile_changes`` gets what is different from them. A copy of the
  whole list would keep the addresses of today for ever; a list with only the changed profile would lose the
  others.

An entry of ``profiles`` or ``mcp_servers`` is found by its name. ``mcp_servers`` can have a name twice: then
the first of the settings is the first of the file, and so on.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import cast

from ..domain.values import JsonObject, JsonValue

PROFILE_CHANGES = "profile_changes"
OPTIONAL_PROFILE_FIELDS = ("context_window", "temperature", "max_output_tokens")
"""They are not in the JSON of a profile that does not set them."""

ReadName = Callable[[JsonValue], str | None]
"""The name of an entry of the file, or None if LM Chat cannot use the entry."""
_Key = tuple[str, int]  # a name, and which one of those with that name

# These do not follow the rule "a field that is different is written".
_BY_THEMSELVES = frozenset({"schema_version", "active_profile", "profiles", "mcp_servers"})
# Written with all its fields: users give the port to other programs, so it must not depend on a default.
_WHOLE = frozenset({"live_server"})


def merge(
    data: JsonObject,
    before: JsonObject,
    after: JsonObject,
    *,
    builtin: JsonObject,
    profile_name: ReadName,
    server_name: ReadName,
) -> None:
    """Change ``data``, the object of the file, from ``before`` to ``after``.

    ``builtin`` has the settings without a file. ``active_profile`` is for the caller: which one is active
    depends on how the rest of the file is read.

    Raises:
        ValueError: the change has no place in the file. The message says why, without a value.
    """
    for field, value in after.items():
        if field in _BY_THEMSELVES or value == before[field]:
            continue
        if isinstance(value, dict):
            _put_group(data, field, value, cast("JsonObject", builtin[field]))
        else:
            _put(data, field, value)
    if after["mcp_servers"] != before["mcp_servers"]:
        found = data.get("mcp_servers")
        servers: list[JsonValue] = []
        if found is not None:  # what is not a list stays, as an entry that cannot be used
            servers = found if isinstance(found, list) else [found]
        data["mcp_servers"] = _merge_list(
            servers, _objects(before["mcp_servers"]), _objects(after["mcp_servers"]), server_name
        )
    if after["profiles"] != before["profiles"]:
        old, new = _objects(before["profiles"]), _objects(after["profiles"])
        listed = data.get("profiles")
        if isinstance(listed, list) and any(profile_name(entry) is not None for entry in listed):
            data["profiles"] = _merge_list(listed, old, new, profile_name)
        else:
            _merge_changes(data, old, new, _objects(builtin["profiles"]))
        with_key, had_key = ({cast("str", p["name"]) for p in side if p["api_key"]} for side in (new, old))
        for name in had_key - with_key:  # the user took it out, so it goes from every place
            blank_key(data, name)


def _put(target: JsonObject, field: str, value: JsonValue) -> None:
    if isinstance(value, float) and not math.isfinite(value):  # it has no form in JSON
        raise ValueError(f"{field} must be a finite number")
    target[field] = value


def _put_group(data: JsonObject, field: str, value: JsonObject, default: JsonObject) -> None:
    """Write the fields of ``value`` that ``data[field]`` does not say yet.

    They are compared with the file, not with the settings before: a field that is not valid can make LM Chat
    leave out the whole group (``budgets``), and has to go then.
    """
    found = data.get(field)
    group: JsonObject = found if isinstance(found, dict) else {}
    for name, item in value.items():
        said = _same(group[name], item) if name in group else item == default[name] and field not in _WHOLE
        if not said:
            _put(group, name, item)
    data[field] = group


def _same(one: JsonValue, other: JsonValue) -> bool:
    return isinstance(one, bool) == isinstance(other, bool) and one == other  # in Python, True == 1


def _objects(entries: JsonValue) -> list[JsonObject]:
    return cast("list[JsonObject]", entries)


def _by_name(entries: Iterable[tuple[str | None, JsonObject]]) -> dict[_Key, JsonObject]:
    """The entries that have a name, by it and by how many with the same name come before."""
    found: dict[_Key, JsonObject] = {}
    for name, entry in entries:
        if name is not None:
            found[name, sum(1 for other, _number in found if other == name)] = entry
    return found


def _named(entries: list[JsonObject]) -> dict[_Key, JsonObject]:
    return _by_name((cast("str", entry["name"]), entry) for entry in entries)


def _merge_list(
    entries: list[JsonValue], before: list[JsonObject], after: list[JsonObject], name_of: ReadName
) -> list[JsonValue]:
    """The list of the file with the change in it: the same objects in the same order, and new ones last."""
    old, new = _named(before), _named(after)
    names = {name for name, _number in new}
    places = _by_name((name_of(entry), entry) for entry in entries if isinstance(entry, dict))
    gone: list[JsonObject] = []
    for key, entry in places.items():
        if key in new and key in old:
            _put_fields(entry, old[key], new[key])
        elif key in old or key[0] not in names:  # a second profile of a name that is taken out goes too
            gone.append(entry)
    kept = [entry for entry in entries if not any(entry is other for other in gone)]
    for key, item in new.items():
        if key not in old:
            added: JsonObject = {}
            _put_fields(added, {}, item)
            kept.append(added)
    return kept


def _put_fields(entry: JsonObject, old: JsonObject, new: JsonObject) -> None:
    """Write what is different. A field that is optional, and not set any more, goes."""
    for field in (*new, *(name for name in old if name not in new)):
        if field not in new:
            entry.pop(field, None)
        elif field not in old or old[field] != new[field]:
            _put(entry, field, new[field])


def _merge_changes(
    data: JsonObject, before: list[JsonObject], after: list[JsonObject], builtin: list[JsonObject]
) -> None:
    """Write ``profile_changes``: by name, what is not as in the built-in profile, or null if it is out."""
    changes = data.get(PROFILE_CHANGES)
    if changes is None:
        changes = {}
    if not isinstance(changes, dict):
        raise ValueError(f"'{PROFILE_CHANGES}' must be an object with a field for each profile; correct it")
    old, new, usual = (
        {name: entry for (name, _number), entry in _named(entries).items()}
        for entries in (before, after, builtin)
    )
    for name in {**old, **new}:
        if old.get(name) == new.get(name):
            continue
        # Who wrote it by hand can have left a space, and even have the name twice: then the last one counts.
        *unused, key = [said for said in changes if said.strip() == name] or [name]
        for other in unused:
            del changes[other]
        change: JsonValue = None
        if name in new:
            change = _change_of(changes.get(key), old.get(name), new[name], usual.get(name, {}))
        if change or (change is None and name in usual):
            changes[key] = change
        else:
            changes.pop(key, None)
    if changes:
        data[PROFILE_CHANGES] = changes
    else:
        data.pop(PROFILE_CHANGES, None)


def _change_of(found: JsonValue, old: JsonObject | None, new: JsonObject, usual: JsonObject) -> JsonObject:
    """``found``, the entry of a profile in ``profile_changes``, once it says ``new``.

    ``old`` None: the profile was not there, or its entry could not be used, so all its fields count.
    """
    entry: JsonObject = found if isinstance(found, dict) else {}
    for field in (*new, *(name for name in OPTIONAL_PROFILE_FIELDS if name not in new)):
        value = new.get(field)
        if field == "name" or (old is not None and old.get(field) == value):
            continue
        if value == usual.get(field):
            entry.pop(field, None)
        else:
            _put(entry, field, value)
    return entry


def blank_key(data: JsonObject, name: str) -> bool:
    """Take ``api_key`` out of the profile ``name`` in ``data``, and say whether there was one.

    Everywhere, also in what LM Chat does not use: a second profile of that name, ``profile_changes`` next to
    ``profiles``, and ``providers`` of version 1. Else a key that the user removed is still in the file.
    """
    profiles, changes, providers = (data.get(field) for field in ("profiles", PROFILE_CHANGES, "providers"))
    entries: list[JsonValue] = [providers.get(name)] if isinstance(providers, dict) else []
    if isinstance(profiles, list):
        entries += [entry for entry in profiles if isinstance(entry, dict) and _is_called(entry, name)]
    found = False
    for entry in entries:
        if isinstance(entry, dict) and entry.get("api_key"):
            entry["api_key"], found = "", True
    if isinstance(changes, dict):
        for said, change in list(changes.items()):
            if said.strip() == name and isinstance(change, dict) and change.get("api_key"):
                found = True
                del change["api_key"]  # that is how the built-in profile is
                if not change:
                    del changes[said]
        if found and not changes:
            del data[PROFILE_CHANGES]
    return found


def _is_called(entry: JsonObject, name: str) -> bool:
    said = entry.get("name")
    return isinstance(said, str) and said.strip() == name
