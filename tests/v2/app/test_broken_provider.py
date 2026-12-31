# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""A provider with a mistake in the settings file: no other one gets the messages instead (LMCHAT-167)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from orlandodorival.lm_chat.app.environment import BASE_URL_VARIABLE, MODEL_VARIABLE, load_settings
from orlandodorival.lm_chat.app.panel_state import Tab
from orlandodorival.lm_chat.app.settings import (
    AppSettings,
    NoProfileError,
    SettingsStore,
    default_settings,
)
from orlandodorival.lm_chat.app.settings_in_use import SettingsInUse
from orlandodorival.lm_chat.domain import ConfigError, JsonObject

from .panel_support import Panel

KEY = "sk-test-SENTINEL-0123456789"
WHY = "base_url must be an http(s) URL"
CLOUD: JsonObject = {"name": "Cloud", "base_url": "https://api.example.com/v1", "api_key": KEY}
MINE: JsonObject = {"name": "Mine", "base_url": "http://gpu:8000/v1"}
BAD: JsonObject = {**MINE, "base_url": "gpu:8000/v1"}


def _load(tmp_path: Path, file: JsonObject) -> AppSettings:
    (tmp_path / "settings.json").write_text(json.dumps(file), encoding="utf-8")
    return SettingsStore(tmp_path / "settings.json").load()


@pytest.mark.parametrize(
    ("file", "name"),
    [
        ({"active_profile": "Mine", "profiles": [BAD, CLOUD]}, "'Mine'"),
        ({"profiles": [BAD, CLOUD]}, "'Mine'"),  # the first one is the active one
        ({"profiles": [{"base_url": "http://gpu:8000/v1"}, CLOUD]}, "#1"),
        ({"active_profile": "Ollama", "profile_changes": {"Ollama": {"base_url": "gpu"}}}, "'Ollama'"),
        ({"profile_changes": {"LM Studio": {"base_url": "gpu"}}}, "'LM Studio'"),
        # The built-in one with that name is at another address than the one that the user wrote.
        ({"active_profile": "LM Studio", "profiles": [{**BAD, "name": "LM Studio"}]}, "'LM Studio'"),
        (
            {"default_provider": "claude", "providers": {"Claude API": {"base_url": "x"}, "B": MINE}},
            "'Claude",
        ),
    ],
)
def test_no_other_provider_takes_the_place_of_one_with_a_mistake(
    tmp_path: Path, file: JsonObject, name: str
) -> None:
    settings = _load(tmp_path, file)
    with pytest.raises(NoProfileError) as raised:
        settings.profile()
    assert str(raised.value).startswith(f"provider profile {name}")
    assert "cannot be used: " in str(raised.value)
    assert KEY not in str(raised.value)
    with pytest.raises(NoProfileError):  # so no host gets settings that it could send something with
        load_settings(tmp_path / "settings.json", {})


def test_nor_of_one_that_the_file_does_not_have(tmp_path: Path) -> None:
    settings = _load(tmp_path, {"active_profile": "Mien", "profiles": [CLOUD, MINE]})
    with pytest.raises(NoProfileError, match="'Mien' is not defined"):
        settings.profile()


def test_a_mistake_in_another_provider_changes_nothing(tmp_path: Path) -> None:
    settings = _load(tmp_path, {"active_profile": "Cloud", "profiles": [BAD, CLOUD]})
    assert settings.profile().name == "Cloud"
    twice = _load(tmp_path, {"active_profile": "Mine", "profiles": [BAD, MINE]})
    assert twice.profile().config.base_url == "http://gpu:8000/v1"


def test_the_cluster_of_version_1_is_no_choice_any_more(tmp_path: Path) -> None:
    """The loader takes it out. So the first provider of such a file is in use, as since 2.0."""
    providers: JsonObject = {"Local Cluster": {"base_url": "http://c/v1"}, "LM Studio": MINE}
    settings = _load(tmp_path, {"default_provider": "Local Cluster", "providers": providers})
    assert settings.profile().name == "LM Studio"


# What goes over the file


def test_a_provider_that_is_asked_for_does_not_need_that_of_the_file(tmp_path: Path) -> None:
    _load(tmp_path, {"active_profile": "Mine", "profiles": [BAD, CLOUD]})
    path = tmp_path / "settings.json"
    assert load_settings(path, {}, provider="Cloud").profile().name == "Cloud"
    environ = {BASE_URL_VARIABLE: "http://other/v1", MODEL_VARIABLE: "m"}
    settings = load_settings(path, environ, provider="Cloud")  # the variables are for the other one
    assert settings.profile().config.base_url == "https://api.example.com/v1"


def test_the_built_in_provider_with_the_name_of_one_with_a_mistake_is_not_used(tmp_path: Path) -> None:
    file: JsonObject = {"active_profile": "Cloud", "profiles": [CLOUD, {**BAD, "name": "LM Studio"}]}
    _load(tmp_path, file)
    with pytest.raises(ConfigError, match=f"'LM Studio' cannot be used: {WHY[:20]}"):
        load_settings(tmp_path / "settings.json", {}, provider="lm-studio")


# Changing the file


def test_another_setting_can_be_changed_all_the_same(tmp_path: Path) -> None:
    file: JsonObject = {"schema_version": 2, "active_profile": "Mine", "profiles": [BAD, CLOUD]}
    before = _load(tmp_path, file)
    store = SettingsStore(tmp_path / "settings.json")
    after = store.change(lambda s: replace(s, save_history=False)).settings
    assert after == replace(before, save_history=False)
    assert json.loads(store.path.read_text(encoding="utf-8")) == {**file, "save_history": False}
    assert store.switch_live_server(on=True).enabled
    with pytest.raises(ConfigError, match="'No' is not defined"):
        store.change(lambda s: replace(s, active_profile="No"))
    assert store.change(lambda s: replace(s, active_profile="Cloud")).settings.profile().name == "Cloud"


# The window


def test_the_panel_says_it_and_the_user_chooses(tmp_path: Path) -> None:
    panel = Panel(tmp_path, {"active_profile": "Mine", "profiles": [BAD, CLOUD]})
    row = panel.row("provider")
    assert (row.value, row.options[0].label) == ("", "Choose one")
    assert row.problem.startswith(f"Nothing is sent: provider profile 'Mine' cannot be used: {WHY}")
    assert set(panel.rows) == {"provider", "restore"}  # nothing of another provider
    assert "provider.remove" not in panel.enabled
    assert "apply" not in panel.enabled

    panel.go(Tab.LIMITS).set("budgets.max_tool_rounds", "12")  # what has nothing to do with it
    panel.apply()
    assert panel.saved["active_profile"] == "Mine"
    assert panel.settings.budgets.max_tool_rounds == 12

    panel.go(Tab.MODEL).set("provider", "Cloud")
    assert panel.row("profile.base_url").value == "https://api.example.com/v1"
    panel.apply()
    assert panel.saved["active_profile"] == "Cloud"
    assert panel.settings.profile().name == "Cloud"
    assert panel.row("provider").problem == ""


def test_the_panel_can_make_the_provider_again(tmp_path: Path) -> None:
    panel = Panel(tmp_path, {"profile_changes": {"LM Studio": {"base_url": "gpu"}}})
    panel.press("provider.add")
    panel.set("provider.new", "LM Studio")
    panel.apply()
    assert panel.settings == default_settings()
    assert panel.row("provider").value == "LM Studio"


def test_the_panel_that_is_open_follows_a_mistake_of_the_file(tmp_path: Path) -> None:
    good: JsonObject = {"active_profile": "Mine", "profiles": [MINE, CLOUD]}
    bad: JsonObject = {"active_profile": "Mine", "profiles": [BAD, CLOUD]}
    panel = Panel(tmp_path, good)
    panel.set("profile.default_model", "typed")
    panel.set("key", "sk-typed")
    panel.write(bad)
    panel.controller.open()
    assert panel.row("provider").value == ""
    assert not panel.state.typed  # the key was for a provider that is gone
    panel.write(good)
    panel.controller.open()
    assert panel.row("provider").value == "Mine"


# A program that is open


def test_an_open_program_sends_nothing_until_it_is_right_again(tmp_path: Path) -> None:
    good: JsonObject = {"active_profile": "Mine", "profiles": [MINE, CLOUD]}
    _load(tmp_path, good)
    in_use = SettingsInUse(tmp_path / "settings.json", environ={})
    assert in_use.settings.profile().name == "Mine"
    _load(tmp_path, {"active_profile": "Mine", "profiles": [BAD, CLOUD]})
    change = in_use.look()
    assert change is not None
    assert change.reconnect
    with pytest.raises(NoProfileError, match="'Mine' cannot be used"):
        _ = in_use.settings
    _load(tmp_path, good)
    change = in_use.look()
    assert change is not None
    assert change.reconnect
    assert in_use.settings.profile().name == "Mine"


def test_the_click_that_corrects_it_is_used(tmp_path: Path) -> None:
    _load(tmp_path, {"active_profile": "Mine", "profiles": [BAD, CLOUD]})
    in_use = SettingsInUse(tmp_path / "settings.json", environ={})
    with pytest.raises(NoProfileError):
        _ = in_use.settings
    in_use.apply_click(lambda s: replace(s, active_profile="Cloud"))
    change = in_use.look()
    assert change is not None
    assert change.reconnect
    assert in_use.settings.profile().name == "Cloud"
