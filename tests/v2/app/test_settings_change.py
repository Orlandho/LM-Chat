# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``SettingsStore.change``: one setting changes, and the rest of the settings file stays.

Keys in these tests are placeholders, never real credentials.
"""

from __future__ import annotations

import copy
import errno
import json
import logging
import os
import stat
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest

from orlandodorival.lm_chat.agent import AgentBudgets, ApprovalRule
from orlandodorival.lm_chat.app import _lock
from orlandodorival.lm_chat.app import settings as module
from orlandodorival.lm_chat.app._files import TAIL_BYTES
from orlandodorival.lm_chat.app.settings import (
    ActivityLog,
    AppSettings,
    FileServerSettings,
    ProviderProfile,
    SettingsStore,
    StageChanges,
    default_settings,
)
from orlandodorival.lm_chat.domain import ConfigError, JsonObject, JsonValue
from orlandodorival.lm_chat.providers import ProviderConfig, ProviderKind
from orlandodorival.lm_chat.tools.mcp import McpServerConfig

from ..package_scan import EXT_ROOT

Edit = Callable[[AppSettings], AppSettings]

KEY = "placeholder-key-0000"
NEW_KEY = "placeholder-key-1111"

# What a person, another version of LM Chat and mistakes can leave in the file.
MESSY: JsonObject = {
    "later": {"a": [1, None, "ñ"], "stage_changes": "x"},
    "active_profile": "Mine",
    "schema_version": 3,
    "profiles": [
        {"name": "Broken", "base_url": "file:///x", "api_key": KEY},
        {"later": 1, "default_model": "m", "base_url": "http://h/v1", "name": "Mine", "api_key": KEY},
        "not an object",
        {"name": "Mine", "base_url": "http://second/v1"},
        {"name": "Other", "base_url": "http://o/v1", "context_window": "8192", "temperature": 0.5},
    ],
    "mcp_servers": [
        {"name": "bad", "command": "c", "args": "--token x", "env": {"TOKEN": KEY}},
        {"name": "files", "command": "c", "args": ["a"], "env": {"TOKEN": KEY}, "note": "mine"},
        7,
        {"name": "files", "command": "second"},
        {"name": "docs", "command": "d", "args": None, "enabled": False},
    ],
    "budgets": {"max_repairs": 1, "later": 2},
    "live_server": {"port": 5000, "later": "x"},
    "file_server": {"later": True},
    "stage_changes": "yes",
    "use_mcp_servers": "no",
    "allow_python": False,
    "allow_python_in_kit": True,
    "default_provider": "claude",
    "providers": {"Claude API": {"base_url": "https://c/v1", "api_key": KEY}},
    "execution_mode": "safe",
}
V1: JsonObject = {
    "default_provider": "claude",
    "execution_mode": "safe",
    "providers": {
        "LM Studio": {"base_url": "http://192.168.1.20:1234/v1", "default_model": "qwen", "timeout": 300.0},
        "Claude API": {
            "provider_key": "claude",
            "base_url": "https://api.anthropic.com/v1",
            "api_key": KEY,
            "env_key": "ANTHROPIC_API_KEY",
            "later": 1,
        },
        "Broken": {"base_url": "ftp://nope"},
        "Local Cluster": {"provider_key": "cluster", "base_url": "http://localhost:1234/v1"},
    },
    "mcp_servers": [{"name": "fs", "command": "npx"}, {"name": "", "command": "no name"}],
}


@pytest.fixture
def store(tmp_path: Path) -> SettingsStore:
    return SettingsStore(tmp_path / "settings.json")


def _write(store: SettingsStore, data: object) -> None:
    store.path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")


def _written(store: SettingsStore) -> JsonObject:
    data: JsonObject = json.loads(store.path.read_text(encoding="utf-8"))
    return data


def _with(data: JsonObject, *path: str | int, to: JsonValue) -> JsonObject:
    """A copy of ``data`` with ``to`` at ``path``."""
    changed = copy.deepcopy(data)
    place = cast("dict[str | int, JsonValue]", changed)
    for step in path[:-1]:
        place = cast("dict[str | int, JsonValue]", place[step])
    place[path[-1]] = to
    return changed


def _profile(name: str, **fields: object) -> Edit:
    """Change these fields of the profile, those of its ``config`` included."""

    def edit(settings: AppSettings) -> AppSettings:
        profile = settings.profile(name)
        config = {key: value for key, value in fields.items() if hasattr(profile.config, key)}
        own = {key: value for key, value in fields.items() if key not in config}
        changed = replace(profile, config=replace(profile.config, **config), **own)  # pyright: ignore
        return settings.with_profile(changed)

    return edit


def _field(**values: object) -> Edit:
    return lambda settings: replace(settings, **values)  # pyright: ignore


def _budget(**values: object) -> Edit:
    return lambda settings: replace(settings, budgets=replace(settings.budgets, **values))  # pyright: ignore


def _server(name: str, **values: object) -> Edit:
    def edit(settings: AppSettings) -> AppSettings:
        first = next(server for server in settings.mcp_servers if server.name == name)
        return settings.with_mcp_server(replace(first, **values))  # pyright: ignore

    return edit


NEW_PROFILE = ProviderProfile("New", ProviderConfig(ProviderKind.OPENAI_COMPAT, "http://new/v1"))
NEW_PROFILE_JSON: JsonObject = {
    "name": "New",
    "kind": "openai_compat",
    "base_url": "http://new/v1",
    "api_key": "",
    "api_key_env": [],
    "default_model": "",
    "request_timeout_s": 120.0,
    "connect_timeout_s": 10.0,
}


# Only that field changes


@pytest.mark.parametrize(
    ("edit", "path", "value"),
    [
        (_field(stage_changes=StageChanges.APPROVE_WRITES), ("stage_changes",), "approve-writes"),
        (
            _field(approval_without_window=ApprovalRule.APPROVE_WRITES),
            ("approval_without_window",),
            "approve-writes",
        ),
        (_field(allow_python=True), ("allow_python",), True),  # the older field says so already
        (_field(use_mcp_servers=True), ("use_mcp_servers",), True),
        (_field(mcp_start_timeout_s=5.0), ("mcp_start_timeout_s",), 5.0),
        (_field(save_history=False), ("save_history",), False),
        (_field(activity_log=ActivityLog.JSON), ("activity_log",), "json"),
        (_field(activity_detail=True), ("activity_detail",), True),
        (_field(file_server=FileServerSettings(allow_writes=True)), ("file_server", "allow_writes"), True),
        (_field(active_profile="Other"), ("active_profile",), "Other"),
        (_budget(max_tool_rounds=12), ("budgets", "max_tool_rounds"), 12),
        (_budget(approval_timeout_s=50.0), ("budgets", "approval_timeout_s"), 50.0),
        (_profile("Mine", default_model="n"), ("profiles", 1, "default_model"), "n"),
        (_profile("Mine", temperature=0.0), ("profiles", 1, "temperature"), 0.0),
        (_profile("Mine", api_key=""), ("profiles", 1, "api_key"), ""),
        (_profile("Other", max_output_tokens=9), ("profiles", 4, "max_output_tokens"), 9),
        (_profile("Other", context_window=9), ("profiles", 4, "context_window"), 9),
        (_server("files", enabled=False), ("mcp_servers", 1, "enabled"), False),
        (_server("files", args=("a", "b")), ("mcp_servers", 1, "args"), ["a", "b"]),
        (_server("files", env=()), ("mcp_servers", 1, "env"), {}),
        (_server("docs", command="e"), ("mcp_servers", 4, "command"), "e"),
    ],
    ids=lambda value: ".".join(map(str, cast("tuple[object]", value))) if isinstance(value, tuple) else "",
)
def test_one_change_leaves_the_rest_of_the_file_as_it_was(
    store: SettingsStore,
    caplog: pytest.LogCaptureFixture,
    edit: Edit,
    path: tuple[str | int, ...],
    value: JsonValue,
) -> None:
    _write(store, MESSY)
    before = store.load()
    caplog.clear()
    load = store.change(edit)
    assert _written(store) == _with(MESSY, *path, to=value)
    assert list(_written(store))[: len(MESSY)] == list(MESSY)  # a new field is the last one
    assert load.settings == edit(before)
    assert not caplog.records  # what is wrong with the file is in the log since it was loaded
    assert store.load() == load.settings


@pytest.mark.parametrize("file", [{"schema_version": 2}, V1], ids=["v2", "v1"])
def test_a_no_to_python_of_2_1_stays_when_another_field_is_written(
    store: SettingsStore, file: JsonObject
) -> None:
    before: JsonObject = {**file, "allow_python_in_kit": False}
    _write(store, before)
    assert not store.load().allow_python
    load = store.change(_field(save_history=False))
    assert _written(store) == {**before, "save_history": False}
    assert not load.settings.allow_python
    store.switch_live_server(on=True)
    assert store.load().allow_python is False


@pytest.mark.parametrize("rest", [{"schema_version": 2}, V1], ids=["v2", "v1"])
@pytest.mark.parametrize(
    ("file", "on"),
    [
        ({"allow_python_in_kit": True}, False),
        *[({"allow_python_in_kit": old}, True) for old in (False, "yes", None)],
        *[({"allow_python": True, "allow_python_in_kit": old}, False) for old in (True, False, "yes")],
        *[({"allow_python": False, "allow_python_in_kit": old}, True) for old in (True, False, "yes")],
    ],
    ids=str,
)
def test_turning_python_on_or_off_writes_the_older_field_too_if_the_file_has_it(
    store: SettingsStore, file: JsonObject, on: bool, rest: JsonObject
) -> None:
    """LM Chat 2.1 reads only the older one, so it does the same if the user goes back."""
    before = {**rest, **file}
    _write(store, before)
    assert store.load().allow_python is not on
    assert store.change(_field(save_history=False)).settings.allow_python is not on
    assert _written(store) == {**before, "save_history": False}  # another change writes neither
    load = store.change(_field(allow_python=on))
    both: JsonObject = {"allow_python": on, "allow_python_in_kit": on}
    assert _written(store) == {**before, "save_history": False, **both}
    assert load.settings.allow_python is on
    assert store.load() == load.settings


@pytest.mark.parametrize("file", [{}, {"allow_python": True}], ids=str)
def test_the_older_field_of_python_does_not_come_to_a_file_without_it(
    store: SettingsStore, file: JsonObject
) -> None:
    _write(store, file)
    for on in (False, True):
        store.change(_field(allow_python=on))
        assert _written(store) == {"allow_python": on}


def test_python_that_nobody_turned_on_or_off_is_not_written(store: SettingsStore) -> None:
    """A later version could have another default, as 2.2 has another one than 2.1."""
    store.change(_field(save_history=False))
    assert _written(store) == {"schema_version": 2, "save_history": False}


def test_a_change_adds_and_takes_out_entries_and_leaves_the_others(store: SettingsStore) -> None:
    _write(store, MESSY)
    profiles, servers = (cast("list[JsonValue]", MESSY[name]) for name in ("profiles", "mcp_servers"))
    store.change(lambda s: s.with_profile(NEW_PROFILE).with_mcp_server(McpServerConfig("new", "c")))
    server: JsonObject = {"name": "new", "command": "c", "args": [], "env": {}, "enabled": True}
    more = _with(MESSY, "profiles", to=[*profiles, NEW_PROFILE_JSON])
    assert _written(store) == _with(more, "mcp_servers", to=[*servers, server])
    settings = store.change(lambda s: s.without_profile("New").without_mcp_server("new")).settings
    assert _written(store) == MESSY
    assert [profile.name for profile in settings.profiles] == ["Mine", "Other"]

    # Both with that name go: else the second one would take the place of the first.
    other = store.change(lambda s: replace(s, active_profile="Other"))
    assert other.settings.profile().config.base_url == "http://o/v1"
    settings = store.change(lambda s: s.without_profile("Mine").without_mcp_server("files")).settings
    assert [profile.name for profile in settings.profiles] == ["Other"]
    assert [server.name for server in settings.mcp_servers] == ["docs"]
    assert _written(store)["profiles"] == [profiles[0], profiles[2], profiles[4]]
    assert _written(store)["mcp_servers"] == [servers[0], servers[2], servers[4]]


def test_a_field_that_is_not_set_any_more_goes(store: SettingsStore) -> None:
    _write(store, MESSY)
    store.change(_profile("Other", temperature=None))
    profiles = cast("list[JsonObject]", _written(store)["profiles"])
    assert profiles[4] == {"name": "Other", "base_url": "http://o/v1", "context_window": "8192"}


def test_limits_that_were_not_valid_do_not_stop_the_change_of_one(store: SettingsStore) -> None:
    """One wrong value makes LM Chat use the defaults for all of them, and those are what the user changes."""
    _write(store, {"budgets": {"max_repairs": "2", "max_tool_rounds": 0, "later": 1, "tool_timeout_s": 9}})
    assert store.load().budgets == AgentBudgets()
    settings = store.change(_budget(max_calls_per_round=3)).settings
    assert settings.budgets == AgentBudgets(max_calls_per_round=3)
    assert _written(store) == {
        "budgets": {
            **{"max_repairs": 2, "max_tool_rounds": 8, "later": 1, "tool_timeout_s": 120.0},
            "max_calls_per_round": 3,
        }
    }
    _write(store, {"budgets": {"max_repairs": True}})  # not a 1, although Python says that they are equal
    assert store.change(_budget(max_repairs=1)).settings.budgets == AgentBudgets(max_repairs=1)


def test_a_permission_that_is_twice_in_the_file_stays_off(store: SettingsStore) -> None:
    """Writing back the last one, as JSON has it, would turn it on."""
    _write(store, '{"allow_python": false, "allow_python": true, "schema_version": 2}')
    store.change(_field(save_history=False))
    assert _written(store) == {"allow_python": False, "schema_version": 2, "save_history": False}
    _write(store, '{"allow_python_in_kit": false, "allow_python_in_kit": true}')
    assert not store.change(_field(save_history=False)).settings.allow_python
    assert _written(store) == {"allow_python_in_kit": False, "save_history": False}


@pytest.mark.parametrize(
    ("fields", "twice"),
    [
        (
            f'"mcp_servers": [{{"name": "a", "command": "c", "args": ["{KEY}"]}}], "mcp_servers": []',
            "mcp_servers",
        ),
        (
            f'"profiles": [{{"name": "a", "base_url": "http://a/v1", "api_key": "{KEY}", "api_key": ""}}]',
            "api_key",
        ),
    ],
)
def test_a_file_that_has_something_twice_is_left_to_the_user(
    store: SettingsStore, fields: str, twice: str
) -> None:
    """JSON gives the last one. Writing that back would delete the first one, with its key."""
    text = f'{{"schema_version": 2, {fields}}}'
    _write(store, text)
    store.load()
    for change in (
        lambda: store.change(_field(save_history=False)),
        lambda: store.switch_live_server(on=True),
    ):
        with pytest.raises(ConfigError, match=f"'{twice}' is in the file more than once") as error:
            change()
        assert KEY not in str(error.value)
    assert store.path.read_text(encoding="utf-8") == text


def test_a_field_that_is_twice_with_the_same_value_loses_nothing(store: SettingsStore) -> None:
    _write(store, '{"later": [1], "later": [1], "limit": NaN}')
    store.change(_field(save_history=False))
    assert list(_written(store)) == ["later", "limit", "save_history"]


def test_what_is_deep_in_a_field_that_is_not_known_stays(store: SettingsStore) -> None:
    deep: JsonValue = []
    for _level in range(500):
        deep = [deep]
    _write(store, {"later": deep})
    store.change(_field(save_history=False))
    assert _written(store) == {"later": deep, "save_history": False}


def test_a_change_of_nothing_does_not_touch_the_file(store: SettingsStore) -> None:
    text = json.dumps(MESSY, indent=7)
    _write(store, text)
    before = store.read()
    assert store.change(lambda settings: settings) == before
    assert store.change(_field(profiles=before.settings.profiles[::-1])) == before  # no order to change
    assert store.path.read_text(encoding="utf-8") == text
    store.path.unlink()
    assert store.change(_field(save_history=True)) == store.read()
    assert not store.path.exists()


def test_without_a_file_it_makes_one_with_only_the_change(store: SettingsStore) -> None:
    store = SettingsStore(store.path.parent / "new" / "settings.json")
    load = store.change(_budget(max_tool_rounds=3))
    assert _written(store) == {"schema_version": 2, "budgets": {"max_tool_rounds": 3}}
    assert load.settings == replace(default_settings(), budgets=AgentBudgets(max_tool_rounds=3))
    if sys.platform != "win32":
        assert stat.S_IMODE(store.path.stat().st_mode) == 0o600
        assert stat.S_IMODE(store.path.parent.stat().st_mode) == 0o700
        assert [path.name for path in store.path.parent.iterdir()] == ["settings.json"]  # and no lock


# The built-in profiles


def test_a_change_of_a_built_in_profile_neither_loses_nor_freezes_the_others(
    store: SettingsStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(store, {"schema_version": 2, "active_profile": "OpenAI"})
    settings = store.change(_profile("OpenAI", default_model="m")).settings
    assert _written(store) == {
        "schema_version": 2,
        "active_profile": "OpenAI",
        "profile_changes": {"OpenAI": {"default_model": "m"}},
    }
    usual = default_settings()
    openai = replace(usual.profile("OpenAI"), default_model="m")
    assert settings == replace(usual.with_profile(openai), active_profile="OpenAI")

    # A later version of LM Chat has other addresses.
    def later() -> AppSettings:
        moved = [replace(p, config=replace(p.config, base_url="https://new/v1")) for p in usual.profiles]
        return replace(usual, profiles=tuple(moved))

    monkeypatch.setattr(module, "default_settings", later)
    assert {profile.config.base_url for profile in store.load().profiles} == {"https://new/v1"}
    assert store.load().profile().default_model == "m"


def test_profiles_are_added_to_the_built_in_ones_and_taken_out(store: SettingsStore) -> None:
    usual = default_settings()
    settings = store.change(lambda s: s.with_profile(NEW_PROFILE).without_profile("Ollama")).settings
    without_name = {name: value for name, value in NEW_PROFILE_JSON.items() if name != "name"}
    assert _written(store) == {"schema_version": 2, "profile_changes": {"New": without_name, "Ollama": None}}
    assert settings.profiles == (*(p for p in usual.profiles if p.name != "Ollama"), NEW_PROFILE)

    settings = store.change(_profile("New", default_model="m", context_window=9)).settings
    changed = {**without_name, "default_model": "m", "context_window": 9}
    assert _written(store)["profile_changes"] == {"New": changed, "Ollama": None}
    assert settings.profile("New") == replace(NEW_PROFILE, default_model="m", context_window=9)

    settings = store.change(lambda s: s.with_profile(usual.profile("Ollama")).without_profile("New")).settings
    assert _written(store) == {"schema_version": 2}  # everything is as LM Chat has it again
    assert settings == usual


def test_profile_changes_keep_what_is_not_known_and_lose_what_is_back(store: SettingsStore) -> None:
    changes: JsonObject = {
        "OpenAI": {"later": 1, "default_model": "m", "temperature": 1},
        "Broken": {"base_url": "x", "temperature": 1},
        "Gemini": {"default_model": "never used"},
        "Gemini ": {"default_model": "g"},
    }
    _write(store, {"schema_version": 2, "profiles": ["not one"], "profile_changes": changes})
    store.change(_profile("OpenAI", default_model="", temperature=None))
    store.change(_profile("Gemini", default_model="h"))
    assert _written(store) == {
        "schema_version": 2,
        "profiles": ["not one"],
        "profile_changes": {
            "OpenAI": {"later": 1},
            "Broken": {"base_url": "x", "temperature": 1},
            "Gemini ": {"default_model": "h"},
        },
    }
    broken = replace(NEW_PROFILE, name="Broken")
    assert store.change(lambda s: s.with_profile(broken)).settings.profile("Broken") == broken


def test_an_added_profile_does_not_become_active_by_accident(store: SettingsStore) -> None:
    """The file names no active profile, or one that it does not have, so the first one is in use."""
    _write(store, {"schema_version": 2, "profile_changes": {"LM Studio": None}})
    assert store.load().active_profile == "Ollama"
    settings = store.change(lambda s: s.with_profile(default_settings().profile("LM Studio"))).settings
    assert settings == replace(default_settings(), active_profile="Ollama")
    assert _written(store) == {"schema_version": 2, "active_profile": "Ollama"}
    _write(store, {"schema_version": 2, "active_profile": "New"})
    assert store.load().active_profile == "LM Studio"
    assert store.change(lambda s: s.with_profile(NEW_PROFILE)).settings.active_profile == "LM Studio"
    both = store.change(lambda s: replace(s, active_profile="New")).settings
    assert both.profile() == NEW_PROFILE


# Version 1


def test_a_setting_that_is_not_about_profiles_leaves_a_v1_file_in_its_format(store: SettingsStore) -> None:
    _write(store, V1)
    before = store.load()
    settings = store.change(_field(stage_changes=StageChanges.DENY_ALL)).settings
    assert _written(store) == {**V1, "stage_changes": "deny-all"}
    assert settings == replace(before, stage_changes=StageChanges.DENY_ALL)


@pytest.mark.parametrize(
    "edit",
    [
        _field(active_profile="LM Studio"),
        _profile("LM Studio", default_model="m"),
        _profile("LM Studio", temperature=1),
    ],
    ids=["active", "model", "temperature"],
)
def test_the_first_change_of_a_profile_of_a_v1_file_keeps_it_for_version_1(
    store: SettingsStore, caplog: pytest.LogCaptureFixture, edit: Edit
) -> None:
    _write(store, V1)
    before = store.load()
    assert before.active_profile == "Claude API"
    settings = store.change(edit).settings
    assert settings == edit(before) != before
    after = _written(store)
    assert {name: after[name] for name in V1} == V1
    assert after.keys() - V1.keys() == {"schema_version", "active_profile", "profiles"}
    caplog.clear()
    assert store.load() == settings
    assert "provider profile" not in caplog.text  # the one that is broken is not read any more
    changed = store.change(_profile("Claude API", default_model="c")).settings
    assert changed == _profile("Claude API", default_model="c")(settings)
    assert {name: _written(store)[name] for name in V1} == V1


def test_a_v1_file_with_no_profile_of_its_own_gets_no_copy_of_the_built_in_ones(store: SettingsStore) -> None:
    v1: JsonObject = {"default_provider": "x", "providers": {"Broken": {"base_url": "ftp://nope"}}}
    _write(store, v1)
    before = store.load()
    settings = store.change(_profile("OpenAI", default_model="m")).settings
    assert settings == _profile("OpenAI", default_model="m")(before)
    assert _written(store) == {
        **v1,
        "schema_version": 2,
        "active_profile": "LM Studio",
        "profile_changes": {"OpenAI": {"default_model": "m"}},
    }


@pytest.mark.parametrize("take_out", ["key", "profile"])
def test_a_key_that_is_taken_out_is_not_in_the_fields_of_version_1_either(
    store: SettingsStore, take_out: str
) -> None:
    _write(store, V1)
    store.change(_field(active_profile="LM Studio"))
    assert store.path.read_text(encoding="utf-8").count(KEY) == 2
    if take_out == "key":
        store.change(_profile("Claude API", api_key=""))
    else:
        store.change(lambda s: s.without_profile("Claude API"))
    assert KEY not in store.path.read_text(encoding="utf-8")
    assert _written(store)["providers"] == cast(
        "JsonObject", _with(V1, "providers", "Claude API", "api_key", to="")["providers"]
    )


def test_fields_of_both_versions_that_contradict_each_other_are_left_to_the_user(
    store: SettingsStore,
) -> None:
    """The ``profiles`` of such a file have never been read. They would be from this change on."""
    file: JsonObject = {**V1, "profiles": [NEW_PROFILE_JSON]}
    _write(store, file)
    store.change(_field(save_history=False))
    with pytest.raises(ConfigError, match="'profiles' next to the 'providers' of version 1"):
        store.change(_field(active_profile="LM Studio"))
    assert _written(store) == {**file, "save_history": False}


# What is refused


REFUSED: list[tuple[Edit, str]] = [
    (_profile("Mine", temperature=3), "temperature must be from 0 to 2"),
    (_profile("Mine", max_output_tokens=0), "max_output_tokens must be above 0"),
    (_profile("Mine", base_url="gpu:8000"), "base_url must be an http(s) URL"),
    (_profile("Mine", request_timeout_s=0), "timeouts must be positive"),
    (_profile("Mine", request_timeout_s=float("inf")), "request_timeout_s must be a finite number"),
    (
        lambda s: s.with_profile(
            replace(NEW_PROFILE, config=replace(NEW_PROFILE.config, connect_timeout_s=float("inf")))
        ),
        "connect_timeout_s must be a finite number",
    ),
    (_budget(max_tool_rounds=0), "max_tool_rounds and max_calls_per_round must be"),
    (_field(mcp_start_timeout_s=0), "mcp_start_timeout_s must be a number of"),
    (_field(active_profile="No"), "provider profile 'No' is not defined"),
    (lambda s: s.without_profile("No"), "provider profile 'No' is not defined"),
    (lambda s: s.without_profile("Mine"), "provider profile 'Mine' is in use; choose another one first"),
    (lambda s: s.without_mcp_server("No"), "MCP server 'No' is not defined"),
    (
        lambda s: s.with_mcp_server(McpServerConfig("new", " ")),
        "MCP server #6 'new' skipped: an MCP server needs a name and a command",
    ),
    (_profile("Mine", api_key=f" {NEW_KEY}"), "it cannot keep 'profiles' as given; look for a space"),
    (
        _server("docs", env=(("A", NEW_KEY), ("A", "2"))),
        "it cannot keep 'mcp_servers' as given; look for a space",
    ),
]


@pytest.mark.parametrize(("edit", "message"), REFUSED)
def test_a_value_that_the_reader_would_refuse_is_not_written(
    store: SettingsStore, caplog: pytest.LogCaptureFixture, edit: Edit, message: str
) -> None:
    caplog.set_level(logging.DEBUG)
    _write(store, MESSY)
    before = store.path.read_bytes()
    with pytest.raises(ConfigError) as error:
        store.change(edit)
    assert str(error.value).removeprefix("settings.json was not changed: ").startswith(message)
    assert store.path.read_bytes() == before
    assert KEY not in str(error.value) + caplog.text
    assert NEW_KEY not in str(error.value) + caplog.text


def test_profile_changes_of_the_wrong_type_are_left_to_the_user(store: SettingsStore) -> None:
    _write(store, {"profile_changes": [1]})
    store.change(_field(save_history=False))
    with pytest.raises(ConfigError, match="'profile_changes' must be an object"):
        store.change(_profile("OpenAI", default_model="m"))
    assert _written(store) == {"profile_changes": [1], "save_history": False}


@pytest.mark.parametrize(
    ("text", "where"),
    [
        ('{\n  "schema_version": 2\n  "save_history": true\n}', "is not valid JSON (line 3, column 3)"),
        ("", "is not valid JSON (line 1, column 1)"),
        ("[]", "does not hold a JSON object"),
    ],
    ids=["comma", "empty", "list"],
)
def test_a_file_that_is_not_valid_json_is_not_overwritten(
    store: SettingsStore, text: str, where: str
) -> None:
    store.path.write_bytes(text.encode())
    with pytest.raises(ConfigError) as error:
        store.change(_field(save_history=False))
    assert str(error.value) == f"settings.json {where}"
    assert store.path.read_bytes() == text.encode()


def test_no_key_of_the_environment_is_written(store: SettingsStore, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    settings = store.change(_profile("OpenAI", default_model="m")).settings
    assert settings.profile("OpenAI").resolved_config().api_key == KEY
    assert KEY not in store.path.read_text(encoding="utf-8")


def test_a_write_that_fails_keeps_the_old_file(store: SettingsStore, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(store, MESSY)
    before = store.path.read_bytes()

    def failing_replace(_src: object, _dst: object) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "replace", failing_replace)
    with pytest.raises(ConfigError, match=r"cannot write settings\.json"):
        store.change(_field(save_history=False))
    assert store.path.read_bytes() == before
    assert not list(store.path.parent.glob("*.tmp"))


@pytest.mark.skipif(sys.platform == "win32", reason="Windows makes links only for an administrator")
def test_a_link_stays_a_link(store: SettingsStore) -> None:
    real = store.path.parent / "repository" / "lm_chat.json"
    real.parent.mkdir()
    real.write_text(json.dumps(MESSY), encoding="utf-8")
    store.path.symlink_to(Path("repository", "lm_chat.json"))
    load = store.change(_field(save_history=False))
    assert store.path.is_symlink()
    assert json.loads(real.read_text(encoding="utf-8")) == {**MESSY, "save_history": False}
    assert stat.S_IMODE(real.stat().st_mode) == 0o600
    assert not store.changed_since(load)
    assert [path.name for path in real.parent.iterdir()] == [real.name]


# Other programs


def _meanwhile(store: SettingsStore, monkeypatch: pytest.MonkeyPatch, *writes: object) -> list[int]:
    """Each time that the store is about to replace the file, another program has done the next of ``writes``.

    None deletes the file. Returns the list that counts them.
    """
    replace_if_unchanged = module.replace_if_unchanged
    done: list[int] = []

    def late(*args: object) -> object:
        if len(done) < len(writes):
            data = writes[len(done)]
            done.append(len(done))
            if data is None:
                store.path.unlink()
            else:
                _write(store, data)
        return replace_if_unchanged(*args)  # pyright: ignore

    monkeypatch.setattr(module, "replace_if_unchanged", late)
    return done


@pytest.mark.parametrize("file", [{"schema_version": 2}, None], ids=["file", "no file"])
def test_a_change_of_another_program_meanwhile_stays(
    store: SettingsStore, monkeypatch: pytest.MonkeyPatch, file: JsonObject | None
) -> None:
    if file is not None:
        _write(store, file)
    theirs: JsonObject = {"schema_version": 2, "budgets": {"max_repairs": 5}, "later": 1}
    done = _meanwhile(store, monkeypatch, theirs)
    settings = store.change(lambda s: replace(s, budgets=replace(s.budgets, max_tool_rounds=3))).settings
    assert len(done) == 1
    assert settings.budgets == AgentBudgets(max_tool_rounds=3, max_repairs=5)
    assert _written(store) == {**theirs, "budgets": {"max_repairs": 5, "max_tool_rounds": 3}}


def test_it_gives_up_on_a_file_that_changes_all_the_time(
    store: SettingsStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(store, {"n": -1})
    done = _meanwhile(store, monkeypatch, *({"n": number} for number in range(100)))
    with pytest.raises(
        ConfigError, match=r"^settings\.json is in use or was changed by another program; try again$"
    ):
        store.change(_field(save_history=False))
    assert 1 < len(done) < 10
    assert _written(store) == {"n": len(done) - 1}


def test_it_does_not_make_a_file_with_only_the_change_where_there_was_one(
    store: SettingsStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A program can move the old file away to write the new one. The settings must not go with it."""
    _write(store, MESSY)
    _meanwhile(store, monkeypatch, None)
    with pytest.raises(ConfigError, match="try again"):
        store.change(_field(save_history=False))
    assert not store.path.exists()


def test_changed_since_sees_every_other_content(store: SettingsStore) -> None:
    """Also one of the same size and with the same times, in a part of the file that is not its end."""

    def content(model: str) -> JsonObject:
        profile: JsonObject = {"name": "Mine", "base_url": "http://h/v1", "default_model": model}
        return {"schema_version": 2, "profiles": [profile], "later": "x" * 2 * TAIL_BYTES}

    nothing = store.read()
    assert (nothing.settings, nothing.digest) == (default_settings(), None)
    assert not store.changed_since(nothing)
    _write(store, content("a"))
    assert store.changed_since(nothing)
    first, found = store.read(), store.path.stat()
    assert not store.changed_since(first)
    _write(store, content("b"))
    os.utime(store.path, ns=(found.st_atime_ns, found.st_mtime_ns))
    assert (store.path.stat().st_size, store.path.stat().st_mtime_ns) == (found.st_size, found.st_mtime_ns)
    assert store.changed_since(first)
    _write(store, content("a"))
    assert not store.changed_since(first)
    own = store.change(_field(save_history=False))
    assert store.changed_since(first)
    assert not store.changed_since(own)
    assert store.read() == own
    store.path.unlink()
    assert store.changed_since(own)
    store.path.mkdir()  # a file that cannot be read
    assert store.changed_since(own)


def _python(code: str, *arguments: object) -> subprocess.Popen[str]:
    """Another process that can import LM Chat."""
    return subprocess.Popen(
        [sys.executable, "-c", code, *map(str, arguments)],
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(EXT_ROOT), *filter(None, sys.path)])},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )


CHANGES = """
import sys, time
from dataclasses import replace
from pathlib import Path
from orlandodorival.lm_chat.app.settings import SettingsStore
from orlandodorival.lm_chat.domain import ConfigError
from orlandodorival.lm_chat.tools.mcp import McpServerConfig

store, limit, count = SettingsStore(Path(sys.argv[1])), sys.argv[2], int(sys.argv[3])

def edit(settings, number):
    budgets = replace(settings.budgets, **{limit: number})
    return replace(settings, budgets=budgets).with_mcp_server(McpServerConfig(f"{limit} {number}", "c"))

print("ready", flush=True)
sys.stdin.readline()
end = time.monotonic() + 60
for number in range(1, count + 1):
    while True:
        try:
            store.change(lambda settings: edit(settings, number))
            break
        except ConfigError:  # the other one, or a virus scanner, had the file for too long
            if time.monotonic() > end:
                raise
print("done", flush=True)
"""


@pytest.mark.parametrize("file", [MESSY, V1, None], ids=["v2", "v1", "no file"])
def test_two_processes_that_change_settings_at_once_lose_nothing(
    store: SettingsStore, file: JsonObject | None
) -> None:
    """Each change of either one is a server of its own, so one that is lost would be missing at the end."""
    count = 60
    if file is not None:
        _write(store, file)
    before = store.load()
    limits = ("max_tool_rounds", "max_repairs")
    processes = [_python(CHANGES, store.path, limit, count) for limit in limits]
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
    settings = store.load()
    assert settings.budgets == replace(before.budgets, max_tool_rounds=count, max_repairs=count)
    names = [server.name for server in settings.mcp_servers]
    added = {f"{limit} {number}" for limit in limits for number in range(1, count + 1)}
    assert names[: len(before.mcp_servers)] == [server.name for server in before.mcp_servers]
    assert len(names) == len(before.mcp_servers) + 2 * count
    assert set(names) >= added
    after = _written(store)
    for name in (file or {}).keys() - {"budgets", "mcp_servers"}:
        assert after[name] == (file or {})[name]
    assert not list(store.path.parent.glob("*.tmp"))


HOLDS_THE_LOCK = """
import sys
from pathlib import Path
from orlandodorival.lm_chat.app._lock import lock_file

with lock_file(Path(sys.argv[1])):
    print("held", flush=True)
    sys.stdin.readline()
print("free", flush=True)
sys.stdin.readline()
"""


@pytest.mark.parametrize("ends", ["lets go", "is killed"])
def test_a_change_waits_for_another_program_that_is_alive_and_for_no_dead_one(
    store: SettingsStore, monkeypatch: pytest.MonkeyPatch, ends: str
) -> None:
    _write(store, MESSY)
    process = _python(HOLDS_THE_LOCK, store.path)
    lock = store.path.with_name(".settings.json.lock")
    try:
        assert process.stdin is not None
        assert process.stdout is not None
        assert process.stdout.readline() == "held\n"
        with monkeypatch.context() as patch:
            patch.setattr(_lock, "WAIT_S", 0.05)
            with pytest.raises(ConfigError, match="is being changed by another LM Chat; try again"):
                store.change(_field(save_history=False))
        assert _written(store) == MESSY
        if ends == "lets go":
            process.stdin.write("\n")
            process.stdin.flush()
            assert process.stdout.readline() == "free\n"
    finally:
        process.kill()
        process.communicate()
    assert lock.exists() is (ends == "is killed" or sys.platform == "win32")
    assert store.change(_field(save_history=False)).settings.save_history is False
    assert lock.exists() is (sys.platform == "win32")


@pytest.mark.skipif(sys.platform == "win32", reason="Windows does not delete a file that is open")
def test_the_lock_of_a_file_that_is_deleted_meanwhile_does_not_count(
    store: SettingsStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The next program would make a new file, and both of them would hold a lock."""
    lock = store.path.with_name(".settings.json.lock")
    take, tries = _lock._is_ours, list[int]()  # pyright: ignore[reportPrivateUsage]

    def late(fd: int) -> bool:
        if not tries:
            lock.unlink()  # the program before lets go when this one has the file open already
        tries.append(fd)
        return take(fd)

    monkeypatch.setattr(_lock, "_is_ours", late)
    with _lock.lock_file(store.path):
        assert len(tries) == 2
        assert lock.exists()


def test_a_folder_that_cannot_have_the_lock_gets_the_change_without_it(
    store: SettingsStore, caplog: pytest.LogCaptureFixture
) -> None:
    store.path.with_name(".settings.json.lock").mkdir()  # so the lock file cannot be opened
    assert store.change(_field(save_history=False)).settings.save_history is False
    (message,) = caplog.messages
    assert message.startswith(f"no lock for {store.path} (")


def test_a_disk_without_locks_gets_the_change_without_one(
    store: SettingsStore, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_locks(_fd: int) -> bool:
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(_lock, "_is_ours", no_locks)
    assert store.change(_field(save_history=False)).settings.save_history is False
    assert caplog.messages == [f"no lock for {store.path} (No locks available); it is changed without one"]


def test_changed_since_sees_the_file_of_the_keys_too(store: SettingsStore) -> None:
    """The key of a profile can be there, and a change of the settings says nothing of it (LMCHAT-126)."""
    _write(store, {"schema_version": 2})
    keys = store.path.with_name(module.KEYS_FILE)
    load = store.read()
    for content in ('{"keys": {}}', '{"keys": []}', "broken"):
        keys.write_text(content, encoding="utf-8")
        assert store.changed_since(load)
        load = store.read()
        assert not store.changed_since(load)
    assert not store.changed_since(store.change(_field(save_history=False)))
    keys.unlink()
    assert store.changed_since(load)
