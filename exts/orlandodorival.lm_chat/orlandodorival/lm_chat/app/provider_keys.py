# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The API keys that the user saves in the window, in a file of their own. Kit-free.

The file is ``provider_keys.json``, next to the settings file in use, readable by the owner only. The keys are
not in the settings file, because people show that one to others when they ask for help, and a model with a
file tool can be asked to read it. A program of the same user can read this file too::

    {"keys": {"OpenAI": {"key": "...", "server": "https://api.openai.com"}}}

Each key belongs to a profile, by its name, and to the server that it was saved for: scheme, host and port. It
is sent to no other one. Otherwise somebody who pastes the settings of a guide, or a program that changes only
``base_url``, would make LM Chat give the key to another server. ``ProviderProfile`` checks that each time it
gives a key, with the address of that moment, so ``LM_CHAT_BASE_URL`` does not take a saved key along either.

A host gets the keys from ``app.environment.load_settings``, which uses ``add_to``. A settings panel does::

    settings = load_settings(path)                        # as every host
    status = settings.profile("OpenAI").key_status()      # what to show: text, problem, stored
    keys = ProviderKeys(SettingsStore(path))
    keys.save(settings.profile("OpenAI"), typed)          # Replace
    keys.remove("OpenAI")                                 # Remove, and after a profile was taken out
    keys.rename("OpenAI", "Work")                         # after a profile got another name

and then loads the settings again, also after an error: a message can say that one of two steps was done.

A key can also be in ``api_key`` of the settings file, where it was before 2.2 and still works. ``save`` and
``remove`` blank that one, so that a key that was removed is gone. Two files cannot change in one step, so the
order is the one in which a failure between the steps loses no key and brings no old one back:

- ``save`` writes the new key first. If the old one stays, the new one still goes before it.
- ``remove`` blanks the old one first. The other way round, it would be in use again.

The file is changed as the settings file (``settings.change_file``): what LM Chat does not know in it stays,
and a file that it cannot read is never overwritten. The program then goes on without those keys. Nor is one
overwritten that has a field twice (``_nothing_twice``): there, the last one counts.

No error, log line or ``repr`` of this module has a key.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Generator
from dataclasses import replace
from pathlib import Path

from ..domain.errors import ConfigError
from ..domain.values import JsonObject, JsonValue
from ..providers.base import server_origin
from ._files import ObjectPairsHook, corrupt_file, decode_json_object, encode_json, read_content
from .settings import KEYS_FILE as KEYS_FILE  # noqa: PLC0414 - this module is about that file
from .settings import AppSettings, ProviderProfile, SavedKey, SettingsStore, change_file

_KEYS, _KEY, _SERVER = "keys", "key", "server"


class ProviderKeys:
    """Reads and changes the keys saved next to one settings file. It keeps none: each call reads the file.

    The methods that write take as long as ``SettingsStore.change``, or twice that. Only what the user does in
    the settings may call them, never a tool or a message of a model or of an MCP client.
    """

    def __init__(self, settings: SettingsStore | None = None) -> None:
        """Take the settings file that the host uses, by default the usual one. Raises as ``user_path``."""
        self._settings = SettingsStore() if settings is None else settings
        self._path = self._settings.path.with_name(KEYS_FILE)

    @property
    def path(self) -> Path:
        """The file of the keys. It may not exist."""
        return self._path

    def add_to(self, settings: AppSettings) -> AppSettings:
        """``settings`` with ``saved_key`` in each profile that has one, for a host. The file is only read.

        It raises nothing. If the file cannot be read, the log says so, and ``KeyStatus.problem`` of each
        profile that has no other key tells the user what to do.
        """
        try:
            keys = _keys_of(self._path, self._read())
        except ConfigError as error:
            problem = (
                f"{error}. The saved keys are not used until that is corrected. You can also delete the file "
                "and save the keys again."
            )
            saved = {profile.name: SavedKey(problem=problem) for profile in settings.profiles}
        else:
            saved = {name: _saved_key(name, entry) for name, entry in keys.items()}
        profiles = tuple(replace(p, saved_key=saved.get(p.name)) for p in settings.profiles)
        return replace(settings, profiles=profiles)

    def save(self, profile: ProviderProfile, key: str) -> None:
        """Save ``key`` for ``profile`` and the server of its ``base_url``, in the place of its old key.

        ``profile`` is the one that the host uses, with the environment over the file: if ``LM_CHAT_BASE_URL``
        is set, the key is for that server. The spaces around the key are taken off.

        Raises:
            ConfigError: the key is not saved and everything is as it was, or it is saved and the old one is
                still in the settings file. The message is for the user and says which.
        """
        key, name, server = key.strip(), profile.name, server_origin(profile.config.base_url)

        def with_the_key(keys: JsonObject) -> JsonObject:
            entry = keys.get(name)
            return {**keys, name: {**(entry if isinstance(entry, dict) else {}), _KEY: key, _SERVER: server}}

        with _told(f"the key of {name!r} was not saved"):
            if not key or not key.isprintable():
                raise ConfigError("it is empty, or has a line break or a hidden character; copy it again")
            if not server:
                raise ConfigError("the address of its server is not valid")
            has_old_key = self._is_in_the_settings(name)
            self._change(with_the_key)
        if has_old_key:
            with _told(f"the new key of {name!r} is saved, but the old one is still in the settings file"):
                self._blank_in_the_settings(name)

    def remove(self, name: str) -> None:
        """Take the key of the profile ``name`` out of both files. The profile may be gone already.

        Raises:
            ConfigError: nothing was removed, or the key is out of the settings file and still in the other
                one. The message is for the user and says which.
        """
        nothing_done = f"the key of {name!r} was not removed"
        with _told(nothing_done):
            is_saved = name in _keys_of(self._path, self._read(_nothing_twice))
            has_old_key = self._is_in_the_settings(name)
            if has_old_key:
                self._blank_in_the_settings(name)
        if is_saved:
            half_done = f"the key of {name!r} is out of the settings file, but one is still in {KEYS_FILE}"
            with _told(half_done if has_old_key else nothing_done):
                self._change(lambda keys: {other: keys[other] for other in keys if other != name})

    def rename(self, old: str, new: str) -> None:
        """Give the saved key of the profile ``old`` to ``new``, once the settings file has the new name.

        ``new`` then has the key that ``old`` had, or none: not one that a profile of that name had before. A
        key in ``api_key`` needs nothing, because it is a part of the profile.

        Raises:
            ConfigError: the key is still saved under the old name. The message is for the user.
        """
        if old == new:
            return

        def renamed(keys: JsonObject) -> JsonObject:
            others = {name: entry for name, entry in keys.items() if name not in (old, new)}
            return {**others, new: keys[old]} if old in keys else others

        with _told(f"the saved key of {old!r} did not go to its new name, {new!r}; save it again there"):
            self._change(renamed)

    def _read(self, make_object: ObjectPairsHook | None = None) -> JsonObject:
        """The object of the file, or an empty one if there is no file. Raises ConfigError."""
        content = read_content(self._path, wait_for_lock=True)
        return {} if content is None else decode_json_object(self._path, content, make_object, None)

    def _change(self, edit: Callable[[JsonObject], JsonObject]) -> None:
        """Write what ``edit`` makes of the entries by name. The rest of the file stays."""

        def edited(path: Path, before: bytes | None) -> tuple[None, bytes | None]:
            data = {} if before is None else decode_json_object(path, before, _nothing_twice, None)
            keys = _keys_of(path, data)
            changed = edit(keys)
            if changed == keys:
                return None, None
            return None, encode_json({**data, _KEYS: changed}, indent=2)

        change_file(self._path, edited)

    def _is_in_the_settings(self, name: str) -> bool:
        """Whether the settings file has a key for the profile ``name``. Raises ConfigError."""
        return any(p.name == name and p.config.api_key for p in self._settings.load().profiles)

    def _blank_in_the_settings(self, name: str) -> None:
        """Take ``api_key`` out of the profile ``name`` there, also from the fields of version 1."""

        def blanked(settings: AppSettings) -> AppSettings:
            profiles = (
                replace(p, config=replace(p.config, api_key="")) if p.name == name else p
                for p in settings.profiles
            )
            return replace(settings, profiles=tuple(profiles))

        self._settings.change(blanked)


@contextlib.contextmanager
def _told(what: str) -> Generator[None, None, None]:
    """Say in an error what was done and what was not, before its reason."""
    try:
        yield
    except ConfigError as error:
        raise ConfigError(f"{what}: {error}") from None


def _nothing_twice(pairs: list[tuple[str, JsonValue]]) -> JsonObject:
    """An object of the file that will be written again. As in ``settings``, a field that it has twice stays.

    All but the last of them would go, with the keys in them, such as a second ``keys`` that somebody pasted.

    Raises:
        ConfigError: there is such a field. The message names it, without a value.
    """
    last = dict(pairs)
    for name, value in pairs:
        if value is not last[name] and value != last[name]:
            raise ConfigError(
                f"{name!r} is in {KEYS_FILE} more than once, and only the last one counts; "
                "put them together, or take one out"
            )
    return last


def _keys_of(path: Path, data: JsonObject) -> JsonObject:
    """The entries in ``data``, the object of the file. Raises ConfigError if they are not an object."""
    keys = data.get(_KEYS, {})
    if not isinstance(keys, dict):
        raise corrupt_file(path, f"has a '{_KEYS}' that is not an object")
    return keys


def _saved_key(name: str, entry: JsonValue) -> SavedKey:
    """What the entry of the profile ``name`` says. One without a server is not used: nobody knows its own."""
    fields = entry if isinstance(entry, dict) else {}
    key, server = fields.get(_KEY), fields.get(_SERVER)
    if isinstance(key, str) and isinstance(server, str) and key.strip() and server_origin(server):
        return SavedKey(key.strip(), server_origin(server))
    return SavedKey(
        problem=f"{KEYS_FILE} does not say the key of {name!r} and the server that it is for, so it is not "
        "used; save the key again."
    )
