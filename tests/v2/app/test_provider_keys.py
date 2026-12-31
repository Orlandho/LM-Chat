# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``app.provider_keys``: the keys saved in the window, their file, their order and the server they are for.

Keys in these tests are placeholders, never real credentials.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import re
import stat
import subprocess
import sys
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path

import pytest
import pytest_asyncio

from orlandodorival.lm_chat.agent import ApprovalGate
from orlandodorival.lm_chat.app.chat import ChatController
from orlandodorival.lm_chat.app.compose import Services, build_services
from orlandodorival.lm_chat.app.connection import Connection, ServiceFactory
from orlandodorival.lm_chat.app.environment import load_settings
from orlandodorival.lm_chat.app.provider_keys import KEYS_FILE, ProviderKeys
from orlandodorival.lm_chat.app.settings import (
    KeySource,
    KeyStatus,
    ProviderProfile,
    SavedKey,
    SettingsStore,
    default_settings,
    to_json,
)
from orlandodorival.lm_chat.domain import ConfigError, JsonObject, JsonValue
from orlandodorival.lm_chat.providers import ProviderConfig, ProviderKind
from orlandodorival.lm_chat.providers.base import server_origin

from ..agent.fakes import FakeGate
from ..package_scan import EXT_ROOT
from ..providers.fake_server import FakeServer, Script
from .test_chat import RecordingView

SAVED = "placeholder-saved-0001"
STORED = "placeholder-stored-0002"
VARIABLE = "placeholder-variable-0003"
NEW = "placeholder-new-0004"
SERVER = "https://models.example"


def _v2(**fields: JsonValue) -> JsonObject:
    """A settings file with the profile ``Mine``, which gets ``fields``."""
    mine: JsonObject = {"name": "Mine", "base_url": f"{SERVER}/v1", "api_key_env": ["MY_KEY"], "later": 1}
    other: JsonObject = {"name": "Other", "base_url": "https://o.example/v1", "api_key": "placeholder-other"}
    return {
        "schema_version": 2,
        "active_profile": "Mine",
        "profiles": [{**mine, **fields}, other],
        "later": 2,
    }


V1: JsonObject = {
    "default_provider": "Mine",
    "providers": {"Mine": {"base_url": f"{SERVER}/v1", "api_key": STORED, "env_key": "MY_KEY", "later": 1}},
}
CHANGES: JsonObject = {
    "active_profile": "Mine",
    "profile_changes": {"Mine": {"base_url": f"{SERVER}/v1", "api_key": STORED}},
}


@pytest.fixture
def store(tmp_path: Path) -> SettingsStore:
    return SettingsStore(tmp_path / "settings.json")


@pytest.fixture
def keys(store: SettingsStore) -> ProviderKeys:
    return ProviderKeys(store)


def _write(path: Path, data: object) -> None:
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")


def _written(path: Path) -> JsonObject:
    data: JsonObject = json.loads(path.read_text(encoding="utf-8"))
    return data


def _entry(key: str = SAVED, server: str = SERVER) -> JsonObject:
    return {"key": key, "server": server}


def _mine(store: SettingsStore, **environ: str) -> ProviderProfile:
    """The profile ``Mine`` as a host gets it."""
    return load_settings(store.path, environ).profile("Mine")


def _key_of(store: SettingsStore, **environ: str) -> str:
    """The key that a host would send for ``Mine``."""
    return _mine(store, **environ).resolved_config(environ).api_key


def _fails(monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
    """The disk is full for the files called ``names``."""
    replace_file, link_file = os.replace, os.link

    def full(target: Path) -> None:
        if Path(target).name in names:
            raise OSError(errno.ENOSPC, "No space left on device")

    def replacing(source: Path, target: Path) -> None:
        full(target)
        replace_file(source, target)

    def linking(source: Path, target: Path) -> None:
        full(target)
        link_file(source, target)

    monkeypatch.setattr(os, "replace", replacing)
    monkeypatch.setattr(os, "link", linking)
    monkeypatch.setattr(os, "rename", replacing)  # Windows gives a new file its name so


# Which key is used


@pytest.mark.parametrize(
    ("found", "key", "word", "shown"),
    [
        ((VARIABLE, SAVED, STORED), VARIABLE, "env:MY_KEY", (KeySource.VARIABLE, "From the variable MY_KEY")),
        (("  ", SAVED, STORED), SAVED, "saved", (KeySource.SAVED, f"Saved for {SERVER}")),
        (("", "", STORED), STORED, "file", (KeySource.SETTINGS_FILE, "From the settings file")),
        (("", "", ""), "", "none", (KeySource.NONE, "No key")),
    ],
    ids=["variable", "saved", "settings file", "none"],
)
def test_the_order_and_where_the_key_comes_from(
    store: SettingsStore, found: tuple[str, str, str], key: str, word: str, shown: tuple[KeySource, str]
) -> None:
    variable, saved, stored = found
    _write(store.path, _v2(api_key=stored))
    if saved:
        _write(store.path.with_name(KEYS_FILE), {"keys": {"Mine": _entry(saved)}})
    environ = {"MY_KEY": variable}
    mine = _mine(store, **environ)
    assert mine.resolved_config(environ).api_key == key
    assert mine.key_source(environ) == word
    assert mine.key_status(environ) == KeyStatus(*shown, stored=bool(saved or stored))


@pytest.mark.parametrize(
    "file", [_v2(api_key=STORED), V1, CHANGES, None], ids=["v2", "v1", "changes", "none"]
)
def test_who_saved_no_key_has_what_there_was_before(store: SettingsStore, file: JsonObject | None) -> None:
    if file is not None:
        _write(store.path, file)
    before = sorted(store.path.parent.iterdir())
    assert load_settings(store.path, {}) == store.load()
    assert sorted(store.path.parent.iterdir()) == before
    if file is not None:
        assert _key_of(store) == STORED


@pytest.mark.parametrize(
    ("url", "origin"),
    [
        ("https://api.example/v1", "https://api.example"),
        ("https://API.example:443", "https://api.example"),
        ("http://bob:pw@gpu_1:80/v1?key=x#y", "http://gpu_1"),
        ("http://gpu:8000/v1", "http://gpu:8000"),
        ("https://gpu:80/v1", "https://gpu:80"),
        ("http://[::1]:1234/v1", "http://[::1]:1234"),
        ("https://api.example@evil.example/v1", "https://evil.example"),
        ("https://evil.example#@api.example/v1", "https://evil.example"),
        ("https://evil.example\\@api.example/v1", "https://api.example"),  # as aiohttp reads it
        ("https://api.example\\.evil.example/v1", ""),
        ("https://api.example%2F.evil.example/v1", ""),
        ("https://api.example:x/v1", ""),
        ("https://[::1/v1", ""),
        ("https:///v1", ""),
        ("ftp://api.example/v1", ""),
        ("", ""),
    ],
)
def test_server_origin(url: str, origin: str) -> None:
    assert server_origin(url) == origin


@pytest.mark.parametrize(
    "url", ["https://models.example", "https://MODELS.example:443/v2/", "https://bob:pw@models.example/v1"]
)
def test_a_saved_key_is_for_every_address_of_its_server(
    store: SettingsStore, keys: ProviderKeys, url: str
) -> None:
    _write(keys.path, {"keys": {"Mine": _entry()}})
    _write(store.path, _v2(base_url=url))
    assert _key_of(store) == SAVED


@pytest.mark.parametrize(
    "url",
    [
        "https://evil.example/v1",
        "https://models.example.evil.example/v1",
        "https://models.example@evil.example/v1",
        "https://models.example:8443/v1",
        "http://models.example/v1",
    ],
)
def test_a_saved_key_goes_to_no_other_server(
    store: SettingsStore, keys: ProviderKeys, caplog: pytest.LogCaptureFixture, url: str
) -> None:
    """Such as the one in the settings of a guide, pasted over the user's own."""
    _write(store.path, _v2())
    keys.save(_mine(store), SAVED)
    _write(store.path, _v2(base_url=url))
    mine = _mine(store)
    assert mine.resolved_config({}).api_key == ""
    status = mine.key_status({})
    problem = (
        f"The saved key of 'Mine' is for {SERVER}, so it is not sent to {server_origin(url)}; "
        "save the key again if it is for this server."
    )
    assert status == KeyStatus(KeySource.NONE, "No key", stored=True, problem=problem)
    assert caplog.messages == [f"settings: {problem}"]

    caplog.clear()
    assert mine.key_status({"MY_KEY": VARIABLE}).problem == ""
    _write(store.path, _v2(base_url=url, api_key=STORED))  # as it always worked
    assert _key_of(store) == STORED
    assert caplog.messages == []

    _write(store.path, _v2(base_url=url))
    keys.save(_mine(store), SAVED)
    assert _key_of(store) == SAVED


def test_the_rest_of_an_address_is_not_shown(store: SettingsStore, keys: ProviderKeys) -> None:
    """It can hold a key too, and an address that is not valid has no server to name."""
    _write(keys.path, {"keys": {"Mine": _entry()}})
    for url, shown in (
        (f"https://me:{STORED}@gw.example/{STORED}/v1?key={STORED}", "https://gw.example"),
        (f"https://g w/{STORED}/v1", "an address that is not valid"),
    ):
        _write(store.path, _v2(base_url=url))
        assert f"so it is not sent to {shown}; save" in _mine(store).key_status({}).problem


def test_a_server_that_looks_like_the_one_of_the_key_does_not_when_it_is_shown(
    store: SettingsStore, keys: ProviderKeys
) -> None:
    """Else the notice says that the key of an address is not sent to that address, and to save it again."""
    other = "https://m\u043edels.example"  # a Cyrillic letter
    _write(keys.path, {"keys": {"Mine": _entry()}})
    _write(store.path, _v2(base_url=f"{other}/v1"))
    assert f"is for {SERVER}, so it is not sent to https://xn--mdels-jye.example; save" in (
        _mine(store).key_status({}).problem
    )
    keys.save(_mine(store), SAVED)
    assert _mine(store).key_status({}).text == "Saved for https://xn--mdels-jye.example"
    _write(store.path, _v2())
    assert f"is for https://xn--mdels-jye.example, so it is not sent to {SERVER}; save" in (
        _mine(store).key_status({}).problem
    )


def test_the_address_of_the_environment_takes_no_saved_key_along(
    store: SettingsStore, keys: ProviderKeys
) -> None:
    """The keys of the variables and of the settings file go there, as before."""
    gateway = {"LM_CHAT_BASE_URL": "https://gw.example/v1"}
    _write(store.path, _v2(api_key=STORED))
    assert _key_of(store, **gateway) == STORED
    assert _key_of(store, **gateway, MY_KEY=VARIABLE) == VARIABLE
    keys.save(_mine(store), SAVED)
    assert _key_of(store, **gateway) == ""
    assert "is not sent to https://gw.example;" in _mine(store, **gateway).key_status({}).problem
    keys.save(_mine(store, **gateway), NEW)  # typed by who sees that address in use
    assert _key_of(store, **gateway) == NEW
    assert _key_of(store) == ""


def test_a_built_in_profile_that_the_file_does_not_have_gets_its_key(
    store: SettingsStore, keys: ProviderKeys
) -> None:
    _write(store.path, _v2())
    keys.save(default_settings().profile("OpenAI"), SAVED)
    chosen = load_settings(store.path, {}, provider="openai").profile()
    assert (chosen.name, chosen.resolved_config({}).api_key) == ("OpenAI", SAVED)


# The file


def test_the_file_is_next_to_the_settings_and_only_for_its_user(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / "new" / "mine.json")
    keys = ProviderKeys(store)
    keys.save(default_settings().profile("OpenAI"), f"  {SAVED}\n")
    file = tmp_path / "new" / KEYS_FILE
    assert keys.path == file
    assert _written(file) == {"keys": {"OpenAI": _entry(server="https://api.openai.com")}}
    assert not store.path.exists()
    if sys.platform != "win32":
        assert [path.name for path in file.parent.iterdir()] == [KEYS_FILE]
        assert stat.S_IMODE(file.stat().st_mode) == 0o600
        assert stat.S_IMODE(file.parent.stat().st_mode) == 0o700


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no such permissions")
def test_a_file_that_others_can_read_is_closed_to_them_when_it_is_read(
    store: SettingsStore, keys: ProviderKeys, caplog: pytest.LogCaptureFixture
) -> None:
    """Such as one that was copied back from somewhere."""
    _write(store.path, _v2())
    _write(keys.path, {"keys": {"Mine": _entry()}})
    keys.path.chmod(0o644)
    assert _key_of(store) == _key_of(store) == SAVED
    assert stat.S_IMODE(keys.path.stat().st_mode) == 0o600
    assert caplog.text.count("other users of this computer could read") == 1
    assert SAVED not in caplog.text


def test_the_usual_file_and_the_one_of_the_variable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert ProviderKeys().path == Path.home() / ".omni_lm_chat" / KEYS_FILE
    monkeypatch.setenv("LM_CHAT_SETTINGS_PATH", str(tmp_path / "other" / "s.json"))
    ProviderKeys().save(default_settings().profile(), SAVED)
    assert (tmp_path / "other" / KEYS_FILE).is_file()
    assert load_settings().profile().resolved_config().api_key == SAVED


def test_what_is_not_known_stays(store: SettingsStore, keys: ProviderKeys) -> None:
    file: JsonObject = {
        "later": {"a": 1},
        "keys": {"Gone": 7, "Mine": {**_entry(), "note": "x"}, "Other": _entry(STORED)},
        "end": None,
    }
    _write(store.path, _v2())
    _write(keys.path, file)
    keys.path.chmod(0o644)
    keys.save(_mine(store), NEW)
    expected = json.loads(json.dumps(file))
    expected["keys"]["Mine"]["key"] = NEW
    assert json.dumps(_written(keys.path)) == json.dumps(expected)  # the order too
    if sys.platform != "win32":
        assert stat.S_IMODE(keys.path.stat().st_mode) == 0o600
    keys.remove("Mine")
    del expected["keys"]["Mine"]
    assert _written(keys.path) == expected


@pytest.mark.skipif(sys.platform == "win32", reason="Windows makes links only for an administrator")
def test_a_link_stays_a_link(store: SettingsStore, keys: ProviderKeys) -> None:
    real = store.path.parent / "vault" / "keys.json"
    real.parent.mkdir()
    keys.path.symlink_to(real)
    _write(store.path, _v2())
    keys.save(_mine(store), SAVED)
    assert keys.path.is_symlink()
    assert _written(real) == {"keys": {"Mine": _entry()}}
    assert _key_of(store) == SAVED


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (f'{{"keys": {{"Mine": "{SAVED}"', "is not valid JSON (line 1, column 43)"),
        (f'["{SAVED}"]', "does not hold a JSON object"),
        (f'{{"keys": ["{SAVED}"]}}', "has a 'keys' that is not an object"),
    ],
    ids=["cut", "list", "keys"],
)
def test_a_broken_file_stays_and_the_program_goes_on(
    store: SettingsStore, keys: ProviderKeys, caplog: pytest.LogCaptureFixture, text: str, reason: str
) -> None:
    _write(store.path, _v2())
    _write(keys.path, text)
    before = store.path.read_bytes()
    mine = _mine(store)
    assert mine.resolved_config({}).api_key == ""
    assert mine.key_status({}).problem == (
        f"{KEYS_FILE} {reason}. The saved keys are not used until that is corrected. You can also delete the "
        "file and save the keys again."
    )
    assert f"settings: {mine.key_status({}).problem}" in caplog.messages
    assert _key_of(store, MY_KEY=VARIABLE) == VARIABLE

    failures = {
        "the key of 'Mine' was not saved": lambda: keys.save(mine, NEW),
        "the key of 'Mine' was not removed": lambda: keys.remove("Mine"),
        "the saved key of 'Mine' did not go to its new name, 'New'; save it again there": lambda: keys.rename(
            "Mine", "New"
        ),
    }
    for what, act in failures.items():
        with pytest.raises(ConfigError) as error:
            act()
        assert str(error.value) == f"{what}: {KEYS_FILE} {reason}"
    assert keys.path.read_text(encoding="utf-8") == text
    assert store.path.read_bytes() == before
    assert SAVED not in caplog.text


@pytest.mark.parametrize(
    ("twice", "text"),
    [
        ("keys", '{"keys": {"Other": %s}, "keys": {"Mine": %s}}'),
        ("Other", '{"keys": {"Other": %s, "Other": %s}}'),
    ],
)
def test_what_the_file_has_twice_is_not_deleted_by_a_change(
    store: SettingsStore, keys: ProviderKeys, twice: str, text: str
) -> None:
    """Such as a second ``keys`` that somebody pasted: a change would write only the last one."""
    text = text.replace("%s", json.dumps(_entry(STORED)), 1).replace("%s", json.dumps(_entry()))
    _write(store.path, _v2())
    _write(keys.path, text)
    for act in (
        lambda: keys.save(_mine(store), NEW),
        lambda: keys.remove("Other"),
        lambda: keys.rename("Mine", "New"),
    ):
        with pytest.raises(ConfigError, match=rf": '{twice}' is in {KEYS_FILE} more than once, and only"):
            act()
    assert keys.path.read_text(encoding="utf-8") == text


def test_a_file_that_cannot_be_read_does_not_stop_the_program(
    store: SettingsStore, keys: ProviderKeys
) -> None:
    _write(store.path, _v2())
    keys.path.mkdir()
    assert _key_of(store) == ""
    assert f"cannot read {KEYS_FILE}" in _mine(store).key_status({}).problem


@pytest.mark.parametrize(
    "entry",
    [
        SAVED,
        7,
        None,
        {"key": SAVED},
        {"key": SAVED, "server": "models.example"},
        {"key": 1, "server": SERVER},
    ],
)
def test_an_entry_without_its_key_or_server_is_not_used(
    store: SettingsStore, keys: ProviderKeys, entry: JsonValue
) -> None:
    _write(store.path, _v2())
    _write(keys.path, {"keys": {"Mine": entry}})
    status = _mine(store).key_status({})
    assert status.source is KeySource.NONE
    assert status.stored
    assert status.problem == (
        f"{KEYS_FILE} does not say the key of 'Mine' and the server that it is for, so it is not used; "
        "save the key again."
    )
    keys.save(_mine(store), NEW)
    assert _key_of(store) == NEW


@pytest.mark.parametrize("key", ["", " \n", "sk-1\nsk-2", "sk\u200b-1", "sk-1\x00"])
def test_what_cannot_be_a_key_is_not_saved(store: SettingsStore, keys: ProviderKeys, key: str) -> None:
    _write(store.path, _v2(api_key=STORED))
    with pytest.raises(
        ConfigError, match=r"^the key of 'Mine' was not saved: it is empty, or has a line break"
    ):
        keys.save(_mine(store), key)
    assert not keys.path.exists()
    assert _key_of(store) == STORED


def test_a_key_needs_a_server(store: SettingsStore, keys: ProviderKeys) -> None:
    profile = ProviderProfile("Mine", ProviderConfig(ProviderKind.OPENAI_COMPAT, "http://a b/v1"))
    with pytest.raises(
        ConfigError, match=r"^the key of 'Mine' was not saved: the address of its server is not"
    ):
        keys.save(profile, SAVED)
    assert not keys.path.exists()


# The key in the settings file


@pytest.mark.parametrize("file", [_v2(api_key=STORED), V1, CHANGES], ids=["v2", "v1", "changes"])
@pytest.mark.parametrize("act", ["save", "remove"])
def test_the_old_key_leaves_the_settings_file(
    store: SettingsStore, keys: ProviderKeys, file: JsonObject, act: str
) -> None:
    _write(store.path, file)
    before = store.load()
    if act == "save":
        keys.save(_mine(store), SAVED)
        assert _key_of(store) == SAVED
    else:
        _write(keys.path, {"keys": {"Mine": _entry()}})
        keys.remove("Mine")
        assert SAVED not in keys.path.read_text(encoding="utf-8")
        assert _mine(store).key_status({}) == KeyStatus(KeySource.NONE, "No key", stored=False)
    assert STORED not in store.path.read_text(encoding="utf-8")
    mine = before.profile("Mine")
    blanked = before.with_profile(replace(mine, config=replace(mine.config, api_key="")))
    assert store.load() == blanked


@pytest.mark.parametrize(
    ("act", "used"),
    [("save", STORED), ("save", ""), ("remove", STORED), ("remove", ""), ("change", STORED)],
    ids=["save", "save, none in use", "remove", "remove, none in use", "change of the profile"],
)
def test_a_key_is_not_left_in_what_lm_chat_does_not_use(
    store: SettingsStore, keys: ProviderKeys, act: str, used: str
) -> None:
    def file(key: str, unused: str) -> JsonObject:
        """``unused`` is the key where ``load`` does not look for it."""
        entry: JsonObject = {"base_url": f"{SERVER}/v1", "api_key": unused, "later": 3}
        data = _v2(api_key=key)
        assert isinstance(data["profiles"], list)
        data["profiles"] += [{**entry, "name": " Mine"}, {**entry, "name": "Mine", "base_url": "ftp://x"}, 7]
        others: JsonObject = {"Other": {"api_key": "placeholder-of-other"}, "Gone": None}
        changes: JsonObject = {"Mine ": {**entry}, "Mine": {"api_key": unused}, **others}
        if not unused:  # there, a field that is as usual goes, and a profile without a change too
            changes = {"Mine ": {name: entry[name] for name in entry if name != "api_key"}, **others}
        return {**data, "profile_changes": changes, "providers": {"Mine": entry, **others}}

    _write(store.path, file(used, "placeholder-old-0005"))
    if act == "save":
        keys.save(_mine(store), SAVED)
    elif act == "remove":
        keys.remove("Mine")
    else:
        mine = store.load().profile("Mine")
        store.change(lambda s: s.with_profile(replace(mine, config=replace(mine.config, api_key=""))))
    assert _written(store.path) == file("", "")


def test_a_built_in_profile_is_as_usual_again_without_its_key(
    store: SettingsStore, keys: ProviderKeys
) -> None:
    _write(store.path, {"later": 1, "profile_changes": {"OpenAI": {"api_key": STORED}}})
    keys.remove("OpenAI")
    assert _written(store.path) == {"later": 1}


@pytest.mark.parametrize("name", [KEYS_FILE, "settings.json"])
def test_a_removed_key_is_not_left_in_the_file_of_a_write_that_was_cut(
    store: SettingsStore, keys: ProviderKeys, name: str
) -> None:
    """A program that was killed in the middle of a write leaves its temporary file."""
    _write(store.path, _v2(api_key=STORED))
    _write(keys.path, {"keys": {"Mine": _entry()}})
    old, new = (store.path.with_name(f".{name}.{number}.{'0' * 32}.tmp") for number in (1, 2))
    for file in (old, new):
        _write(file, {"keys": {"Mine": _entry()}})
    os.utime(old, (1, 1))
    keys.remove("Mine")
    assert not old.exists()
    assert new.exists()  # it can be a write of a program that is alive


def test_a_key_that_is_only_in_the_settings_file_is_removed(store: SettingsStore, keys: ProviderKeys) -> None:
    _write(store.path, _v2(api_key=STORED))
    keys.remove("Mine")
    assert _written(store.path) == _v2(api_key="")
    assert not keys.path.exists()


def test_the_settings_file_is_not_touched_without_a_key_in_it(
    store: SettingsStore, keys: ProviderKeys
) -> None:
    _write(store.path, _v2())
    before = store.path.read_bytes()
    keys.save(_mine(store), SAVED)
    keys.remove("Mine")
    keys.remove("Mine")
    keys.remove("No such profile")
    assert store.path.read_bytes() == before


def test_a_saved_key_never_gets_into_the_settings_file(store: SettingsStore, keys: ProviderKeys) -> None:
    """Not even when a host gives ``change`` its own settings, which have the saved keys."""
    _write(store.path, _v2())
    keys.save(_mine(store), SAVED)
    host = load_settings(store.path, {})
    mine = host.profile("Mine")
    assert mine.saved_key == SavedKey(SAVED, SERVER)
    assert SAVED not in json.dumps(to_json(host))

    load = store.change(lambda _settings: host.with_profile(replace(mine, default_model="m-2")))
    assert _written(store.path) == _v2(default_model="m-2")
    assert load.settings.profile("Mine").saved_key is None
    store.change(lambda settings: settings.with_profile(replace(mine, name="Copy")))
    assert SAVED not in store.path.read_text(encoding="utf-8")
    assert _key_of(store) == SAVED


# When only one of the two files can be written


@pytest.mark.parametrize("file", [_v2(api_key=STORED), V1], ids=["v2", "v1"])
def test_a_key_that_cannot_be_saved_changes_nothing(
    store: SettingsStore, keys: ProviderKeys, monkeypatch: pytest.MonkeyPatch, file: JsonObject
) -> None:
    _write(store.path, file)
    mine = _mine(store)
    _fails(monkeypatch, KEYS_FILE)
    with pytest.raises(ConfigError) as error:
        keys.save(mine, NEW)
    assert str(error.value) == (
        f"the key of 'Mine' was not saved: cannot write {KEYS_FILE}: No space left on device"
    )
    assert _written(store.path) == file
    assert _key_of(store) == STORED


def test_a_new_key_is_used_also_when_the_old_one_stays(
    store: SettingsStore, keys: ProviderKeys, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(store.path, _v2(api_key=STORED))
    mine = _mine(store)
    with monkeypatch.context() as patch:
        _fails(patch, store.path.name)
        with pytest.raises(ConfigError) as error:
            keys.save(mine, NEW)
    assert str(error.value) == (
        "the new key of 'Mine' is saved, but the old one is still in the settings file: "
        "cannot write settings.json: No space left on device"
    )
    assert _written(store.path) == _v2(api_key=STORED)
    assert _key_of(store) == NEW
    keys.save(mine, NEW)  # the same again finishes it
    assert _written(store.path) == _v2(api_key="")


def test_a_removal_that_stops_half_way_brings_no_old_key_back(
    store: SettingsStore, keys: ProviderKeys, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(store.path, _v2(api_key=STORED))
    _write(keys.path, {"keys": {"Mine": _entry()}})
    with monkeypatch.context() as patch:
        _fails(patch, store.path.name)
        with pytest.raises(
            ConfigError, match=r"^the key of 'Mine' was not removed: cannot write settings\.json"
        ):
            keys.remove("Mine")
    assert _written(store.path) == _v2(api_key=STORED)
    assert _key_of(store) == SAVED
    with monkeypatch.context() as patch:
        _fails(patch, KEYS_FILE)
        with pytest.raises(ConfigError) as error:
            keys.remove("Mine")
    assert str(error.value) == (
        f"the key of 'Mine' is out of the settings file, but one is still in {KEYS_FILE}: "
        f"cannot write {KEYS_FILE}: No space left on device"
    )
    assert _key_of(store) == SAVED
    keys.remove("Mine")
    assert _mine(store).key_status({}).stored is False


def test_settings_that_cannot_be_read_stop_a_change_of_a_key(
    store: SettingsStore, keys: ProviderKeys
) -> None:
    """Else nobody could say whether an old key is left there."""
    _write(store.path, "{")
    profile = default_settings().profile("OpenAI")
    for act in (lambda: keys.save(profile, SAVED), lambda: keys.remove("OpenAI")):
        with pytest.raises(
            ConfigError, match=r"was not \w+: settings\.json is not valid JSON \(line 1, column 2\)$"
        ):
            act()
    assert not keys.path.exists()


# Another name


def test_a_key_follows_its_profile_to_another_name(store: SettingsStore, keys: ProviderKeys) -> None:
    _write(store.path, {**_v2(name="Work"), "active_profile": "Work"})
    stale = _entry(STORED)
    _write(keys.path, {"keys": {"Mine": _entry(), "Work": stale, "Other": _entry(NEW)}})
    keys.rename("Mine", "Work")
    assert _written(keys.path) == {"keys": {"Other": _entry(NEW), "Work": _entry()}}
    assert load_settings(store.path, {}).profile("Work").resolved_config({}).api_key == SAVED
    keys.rename("Work", "Work")
    keys.rename("No key", "Other")  # its new name must not give it the key of a profile that is gone
    assert _written(keys.path) == {"keys": {"Work": _entry()}}


# Several programs


SAVES = """
import sys, time
from pathlib import Path
from orlandodorival.lm_chat.app.provider_keys import ProviderKeys
from orlandodorival.lm_chat.app.settings import ProviderProfile, SettingsStore
from orlandodorival.lm_chat.domain import ConfigError
from orlandodorival.lm_chat.providers import ProviderConfig, ProviderKind

keys, name, count = ProviderKeys(SettingsStore(Path(sys.argv[1]))), sys.argv[2], int(sys.argv[3])
print("ready", flush=True)
sys.stdin.readline()
end = time.monotonic() + 60
for number in range(count):
    config = ProviderConfig(ProviderKind.OPENAI_COMPAT, f"https://{name}{number}.example/v1")
    while True:
        try:
            keys.save(ProviderProfile(f"{name}{number}", config), f"placeholder-{name}{number}")
            break
        except ConfigError:  # the other one, or a virus scanner, had the file for too long
            if time.monotonic() > end:
                raise
print("done", flush=True)
"""


def test_two_processes_that_save_keys_at_once_lose_none(store: SettingsStore, keys: ProviderKeys) -> None:
    names, count = ("a", "b"), 40
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", SAVES, str(store.path), name, str(count)],
            env={**os.environ, "PYTHONPATH": os.pathsep.join([str(EXT_ROOT), *filter(None, sys.path)])},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        for name in names
    ]
    try:
        for process in processes:
            assert process.stdout is not None
            assert process.stdout.readline() == "ready\n"
        for process in processes:
            assert process.stdin is not None
            process.stdin.write("go\n")
            process.stdin.flush()
        assert [process.communicate(timeout=90)[0] for process in processes] == ["done\n"] * 2
    finally:
        for process in processes:
            process.kill()
            process.communicate()
    expected = {f"{name}{number}" for name in names for number in range(count)}
    assert _written(keys.path) == {
        "keys": {name: _entry(f"placeholder-{name}", f"https://{name}.example") for name in expected}
    }


# The window


class Factory(ServiceFactory):
    """As the one in ``kit/extension.py``, without the pieces of Kit: the real HTTP adapter."""

    def __init__(self, path: Path) -> None:
        self._path = path

    async def build(self, approval: ApprovalGate | None) -> Services:
        return await build_services(load_settings(self._path), approval=approval, scene=None)


@pytest_asyncio.fixture
async def model() -> AsyncIterator[FakeServer]:
    """A server that lists a model to who has a key, and refuses the others."""
    server = FakeServer()
    await server.start()
    server.script("GET", "/v1/models", Script(body='{"data": [{"id": "m-1"}]}'))
    try:
        yield server
    finally:
        await server.stop()


async def _connected(path: Path) -> RecordingView:
    """What the window shows once it has tried to connect."""
    view, controller = RecordingView(), ChatController()
    controller.bind_view(view)
    connection = Connection(controller, FakeGate())
    await connection.connect(Factory(path))
    await connection.close()
    return view


async def test_the_window_uses_the_saved_key(
    store: SettingsStore, keys: ProviderKeys, model: FakeServer
) -> None:
    _write(store.path, _v2(base_url=model.base_url))
    keys.save(_mine(store), SAVED)
    view = await _connected(store.path)
    assert view.statuses[-1] == "Ready. Mine: m-1"
    assert view.notices() == []
    assert [request.headers.get("Authorization") for request in model.requests] == [f"Bearer {SAVED}"]


async def test_the_window_says_that_the_saved_key_is_for_another_server(
    store: SettingsStore, keys: ProviderKeys, model: FakeServer
) -> None:
    _write(store.path, _v2())
    keys.save(_mine(store), SAVED)
    _write(store.path, _v2(base_url=model.base_url))
    problem = _mine(store).key_status({}).problem
    assert f"is for {SERVER}, so it is not sent to {model.base_url.removesuffix('/v1')};" in problem

    view = await _connected(store.path)  # a server that needs no key
    assert view.statuses[-1] == "Ready. Mine: m-1"
    assert view.notices() == [problem]

    model.script("GET", "/v1/models", Script(status=401, body='{"error": {"message": "No key."}}'))
    view = await _connected(store.path)
    assert re.fullmatch(rf"Not connected: .*No key\. {re.escape(problem)}", view.statuses[-1])
    assert view.notices() == []

    model.script("GET", "/v1/models", Script(status=404, body="{}"))
    view = await _connected(store.path)
    assert problem not in view.statuses[-1]  # the key is not the reason
    assert len(model.requests) == 3
    assert not any("Authorization" in request.headers for request in model.requests)


# Nobody sees it


def test_no_key_is_shown(
    store: SettingsStore,
    keys: ProviderKeys,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """In the ``repr`` of everything that holds it, in each error with its traceback, and in the log."""
    caplog.set_level(logging.DEBUG)
    _write(store.path, _v2(api_key=STORED))
    seen: list[str] = []

    def show(value: object) -> None:
        seen.extend((repr(value), str(value)))

    keys.save(_mine(store), SAVED)
    host = load_settings(store.path, {})
    mine = host.profile("Mine")
    for value in (
        keys,
        host,
        mine,
        mine.saved_key,
        mine.key_status({}),
        mine.resolved_config({}),
        store.read(),
    ):
        show(value)
    other = replace(mine, config=replace(mine.config, base_url="https://evil.example/v1"))
    for value in (other, other.key_status({}), other.resolved_config({})):
        show(value)
    _write(store.path, _v2(api_key=STORED))
    for broken in ((KEYS_FILE,), (store.path.name,)):
        with monkeypatch.context() as patch:
            _fails(patch, *broken)
            for act in (
                lambda: keys.save(mine, NEW),
                lambda: keys.remove("Mine"),
                lambda: keys.rename("Mine", "New"),
            ):
                try:
                    act()
                except ConfigError as error:
                    show(error)
                    logging.getLogger("orlandodorival.test").exception("shown")
        _write(keys.path, {"keys": {"Mine": _entry()}})
        _write(store.path, _v2(api_key=STORED))
    _write(keys.path, f'{{"keys": {{"Mine": {{"key": "{SAVED}"')
    show(load_settings(store.path, {}))
    with pytest.raises(ConfigError) as failure:
        keys.save(mine, f"{NEW}\n{NEW}")
    show(failure.value)

    assert len([text for text in seen if text.startswith("ConfigError")]) >= 5
    for text in (*seen, "\n".join(map(caplog.handler.format, caplog.records))):
        for key in (SAVED, STORED, NEW):
            assert key not in text
