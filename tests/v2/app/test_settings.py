# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``app.settings``: v1 and v2 formats, tolerant load, env-first keys, private atomic writes.

Keys in these tests are placeholders, never real credentials.
"""

from __future__ import annotations

import json
import logging
import os
import stat
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from orlandodorival.lm_chat.agent import AgentBudgets
from orlandodorival.lm_chat.app.settings import (
    SCHEMA_VERSION,
    AppSettings,
    ProviderProfile,
    SettingsStore,
    default_settings,
    default_settings_path,
)
from orlandodorival.lm_chat.domain import ConfigError
from orlandodorival.lm_chat.providers import ProviderConfig, ProviderKind
from orlandodorival.lm_chat.tools.mcp import McpServerConfig

PLACEHOLDER = "placeholder-key-0000"
ENV_PLACEHOLDER = "placeholder-env-key-1111"

# The shape v1 ``SettingsManager`` wrote (keys are placeholders).
V1_FILE = {
    "default_provider": "claude",
    "default_model": "claude-opus-5-5-latest",
    "execution_mode": "safe",
    "turbo_mode": False,
    "providers": {
        "LM Studio": {
            "provider_key": "lm_studio",
            "base_url": "http://192.168.1.20:1234/v1",
            "api_key": "",
            "env_key": None,
            "default_model": "qwen2.5-coder-7b",
            "timeout": 300.0,
        },
        "Claude API": {
            "provider_key": "claude",
            "base_url": "https://api.anthropic.com/v1",
            "api_key": PLACEHOLDER,
            "env_key": "ANTHROPIC_API_KEY",
            "default_model": "claude-opus-5-5-latest",
            "timeout": 600.0,
        },
        "Google Gemini API": {
            "provider_key": "gemini",
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
            "api_key": "",
            "env_key": "GEMINI_API_KEY",
            "default_model": "gemini-3.8-flash",
        },
        "Local Cluster": {"provider_key": "cluster", "base_url": "http://localhost:1234/v1"},
        "Broken": {"base_url": "ftp://nope"},
    },
    "mcp_servers": [
        {"name": "fs", "command": "npx", "args": ["-y", "server-fs"], "env": {"TOKEN": "x"}, "enabled": True},
        {"name": "", "command": "missing-name"},
    ],
}


def _write(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_default_path_is_the_v1_file_under_home() -> None:
    assert default_settings_path() == Path.home() / ".omni_lm_chat" / "settings.json"


def test_missing_file_gives_defaults(tmp_path: Path) -> None:
    settings = SettingsStore(tmp_path / "none.json").load()
    assert settings == default_settings()
    assert settings.profile().name == "LM Studio"
    assert {p.config.kind for p in settings.profiles} == {
        ProviderKind.OPENAI_COMPAT,
        ProviderKind.ANTHROPIC,
        ProviderKind.GEMINI,
    }


def test_v1_file_is_read(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    path = tmp_path / "settings.json"
    _write(path, V1_FILE)
    with caplog.at_level(logging.WARNING):
        settings = SettingsStore(path).load()

    names = [p.name for p in settings.profiles]
    assert names == ["LM Studio", "Claude API", "Google Gemini API"]  # cluster and broken dropped
    assert settings.active_profile == "Claude API"  # alias "claude"
    claude = settings.profile("Claude API")
    assert claude.config.kind is ProviderKind.ANTHROPIC
    assert claude.default_model == ""  # v1 placeholder model dropped
    assert claude.api_key_env == ("ANTHROPIC_API_KEY",)
    assert bool(claude.config.api_key)
    lm_studio = settings.profile("LM Studio")
    assert lm_studio.default_model == "qwen2.5-coder-7b"
    assert lm_studio.config.base_url == "http://192.168.1.20:1234/v1"
    assert lm_studio.config.request_timeout_s == 300.0
    assert settings.profile("Google Gemini API").api_key_env == ("GEMINI_API_KEY", "GOOGLE_API_KEY")
    assert settings.mcp_servers == (
        McpServerConfig("fs", "npx", ("-y", "server-fs"), (("TOKEN", "x"),), enabled=True),
    )
    assert settings.budgets == AgentBudgets()
    assert PLACEHOLDER not in caplog.text
    assert "'Broken'" in caplog.text


@pytest.mark.parametrize(
    "url", [f"http://user:{PLACEHOLDER}@host\u2100.example/v1", f"http://[{PLACEHOLDER}]/v1"]
)
def test_v1_url_that_cannot_be_parsed_is_not_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, url: str
) -> None:
    path = tmp_path / "settings.json"
    good = {"base_url": "http://localhost:1234/v1"}
    _write(path, {"providers": {"Bad": {"base_url": url}, "Good": good}})
    with caplog.at_level(logging.DEBUG):
        settings = SettingsStore(path).load()
    assert [profile.name for profile in settings.profiles] == ["Good"]
    assert "provider profile 'Bad' skipped: base_url is not a valid URL" in caplog.text
    assert PLACEHOLDER not in caplog.text


def test_v1_file_is_rewritten_as_v2_on_save(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    _write(path, V1_FILE)
    store = SettingsStore(path)
    store.save(store.load())
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema_version"] == SCHEMA_VERSION
    assert "providers" not in data
    assert store.load() == SettingsStore(path).load()


def _sample() -> AppSettings:
    profile = ProviderProfile(
        "Cloud",
        ProviderConfig(ProviderKind.ANTHROPIC, "https://api.anthropic.com/v1", api_key=PLACEHOLDER),
        default_model="model-x",
        api_key_env=("LMCHAT_TEST_KEY",),
    )
    local = ProviderProfile("Local", ProviderConfig(ProviderKind.OPENAI_COMPAT, "http://localhost:1234/v1"))
    servers = (McpServerConfig("s", "cmd", ("a",), (("K", "v"),), enabled=False),)
    budgets = AgentBudgets(max_tool_rounds=3, tool_timeout_s=9.5)
    return AppSettings((profile, local), "Local", servers, budgets)


def test_v2_round_trip(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / "dir" / "settings.json")
    store.save(_sample())
    assert store.load() == _sample()


def test_default_settings_round_trip_every_provider_kind(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / "settings.json")
    store.save(default_settings())
    assert store.load() == default_settings()


@pytest.mark.parametrize(
    "file",
    [
        {"schema_version": SCHEMA_VERSION, "active_profile": "LM Studio"},
        V1_FILE,
        {},  # a file that the user creates only for this setting
    ],
    ids=["v2", "v1", "nothing else"],
)
def test_python_in_kit_is_off_until_the_file_says_true(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, file: dict[str, object]
) -> None:
    assert default_settings().allow_python_in_kit is False  # a new installation
    path = tmp_path / "settings.json"
    with caplog.at_level(logging.WARNING):
        _write(path, file)
        off = SettingsStore(path).load()
        _write(path, {**file, "allow_python_in_kit": False})
        assert SettingsStore(path).load() == off
        _write(path, {**file, "allow_python_in_kit": True})
        on = SettingsStore(path).load()
    assert off.allow_python_in_kit is False
    assert on == replace(off, allow_python_in_kit=True)
    assert "allow_python_in_kit" not in caplog.text


@pytest.mark.parametrize("file", [{"schema_version": SCHEMA_VERSION}, V1_FILE], ids=["v2", "v1"])
@pytest.mark.parametrize("value", ["true", 1, 1.0, None, ["true"], {"on": True}, PLACEHOLDER], ids=repr)
def test_python_in_kit_stays_off_with_a_value_that_is_not_true_or_false(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, file: dict[str, object], value: object
) -> None:
    path = tmp_path / "settings.json"
    _write(path, {**file, "allow_python_in_kit": value})
    with caplog.at_level(logging.WARNING):
        assert SettingsStore(path).load().allow_python_in_kit is False
    (warning,) = [r.getMessage() for r in caplog.records if "allow_python_in_kit" in r.getMessage()]
    assert warning == (
        "settings: 'allow_python_in_kit' must be true or false, without quotes; it stays off"
    )  # it names the field, not the value


@pytest.mark.parametrize("rest", ['"schema_version": 2', '"providers": {}'], ids=["v2", "v1"])
@pytest.mark.parametrize(("first", "last"), [("false", "true"), ("true", "false"), ("true", "true")])
def test_python_in_kit_stays_off_when_the_file_has_the_field_twice(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, first: str, last: str, rest: str
) -> None:
    """JSON takes the last one: a user who adds ``false`` at the top would not see the ``true`` at the end."""
    path = tmp_path / "settings.json"
    field = '"allow_python_in_kit": '
    path.write_text(f"{{{field}{first}, {rest}, {field}{last}}}", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        assert SettingsStore(path).load().allow_python_in_kit is False
    (warning,) = [r.getMessage() for r in caplog.records if "allow_python_in_kit" in r.getMessage()]
    assert warning == "settings: 'allow_python_in_kit' is in the file more than once; it stays off"


@pytest.mark.parametrize("allowed", [True, False])
def test_python_in_kit_round_trip(tmp_path: Path, allowed: bool) -> None:
    store = SettingsStore(tmp_path / "settings.json")
    settings = replace(_sample(), allow_python_in_kit=allowed)
    store.save(settings)
    assert json.loads(store.path.read_text(encoding="utf-8"))["allow_python_in_kit"] is allowed
    assert store.load() == settings


def test_env_var_wins_over_the_file_key(monkeypatch: pytest.MonkeyPatch) -> None:
    profile = _sample().profile("Cloud")
    monkeypatch.delenv("LMCHAT_TEST_KEY", raising=False)
    assert profile.resolved_config().api_key == PLACEHOLDER
    assert profile.key_source() == "file"
    monkeypatch.setenv("LMCHAT_TEST_KEY", ENV_PLACEHOLDER)
    assert profile.resolved_config().api_key == ENV_PLACEHOLDER
    assert profile.key_source() == "env:LMCHAT_TEST_KEY"
    assert profile.resolved_config({"LMCHAT_TEST_KEY": "  "}).api_key == PLACEHOLDER  # blank is unset


@pytest.mark.parametrize(
    ("name", "kind", "base_url"),
    [
        ("Gemini", ProviderKind.GEMINI, "https://generativelanguage.googleapis.com/v1beta"),
        (
            "Gemini (OpenAI-compatible)",
            ProviderKind.OPENAI_COMPAT,
            "https://generativelanguage.googleapis.com/v1beta/openai",
        ),
    ],
)
def test_gemini_profiles_fall_back_to_google_api_key(name: str, kind: ProviderKind, base_url: str) -> None:
    gemini = default_settings().profile(name)
    assert (gemini.config.kind, gemini.config.base_url) == (kind, base_url)
    config = gemini.resolved_config({"GOOGLE_API_KEY": ENV_PLACEHOLDER})
    assert config.api_key == ENV_PLACEHOLDER
    assert gemini.resolved_config({}).api_key == ""
    assert gemini.key_source({}) == "none"


def test_save_never_writes_the_env_value(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LMCHAT_TEST_KEY", ENV_PLACEHOLDER)
    path = tmp_path / "settings.json"
    SettingsStore(path).save(_sample())
    assert ENV_PLACEHOLDER not in path.read_text(encoding="utf-8")


def test_repr_shows_no_key() -> None:
    assert PLACEHOLDER not in repr(_sample())


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_file_and_directory_are_private(tmp_path: Path) -> None:
    path = tmp_path / "new" / "settings.json"
    SettingsStore(path).save(_sample())
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700


def test_failed_write_keeps_the_old_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "conf" / "settings.json"
    store = SettingsStore(path)
    store.save(_sample())
    before = path.read_bytes()

    def failing_replace(_src: object, _dst: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "replace", failing_replace)
    with pytest.raises(ConfigError, match="cannot write"):
        store.save(default_settings())
    assert path.read_bytes() == before
    assert [p.name for p in path.parent.iterdir()] == ["settings.json"]  # temp file removed


@pytest.mark.parametrize("content", ["{not json", "[1, 2]", '"text"'])
def test_unreadable_file_raises_config_error_without_content(tmp_path: Path, content: str) -> None:
    path = tmp_path / "settings.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ConfigError) as raised:
        SettingsStore(path).load()
    assert content not in str(raised.value)


def test_tolerant_v2_load(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    path = tmp_path / "settings.json"
    _write(
        path,
        {
            "schema_version": SCHEMA_VERSION + 1,
            "future_field": {"anything": 1},
            "active_profile": "Missing",
            "profiles": [
                {"name": "Good", "kind": "openai_compat", "base_url": "http://h/v1", "extra": True},
                {"name": "Good", "kind": "openai_compat", "base_url": "http://dup/v1"},
                {"name": "BadKind", "kind": "smoke-signals", "base_url": "http://h/v1"},
                {"name": "BadUrl", "base_url": "file:///etc", "api_key": PLACEHOLDER},
                "not an object",
            ],
            "mcp_servers": [{"name": "s", "command": "c", "extra": 1}, {"command": "c"}],
            "budgets": {"max_tool_rounds": 0},
        },
    )
    with caplog.at_level(logging.WARNING):
        settings = SettingsStore(path).load()
    assert [p.name for p in settings.profiles] == ["Good"]
    assert settings.profile("Good").config.base_url == "http://h/v1"
    assert settings.active_profile == "Good"
    assert settings.mcp_servers == (McpServerConfig("s", "c"),)
    assert settings.budgets == AgentBudgets()
    assert "newer" in caplog.text
    assert PLACEHOLDER not in caplog.text


SECRET_ENV = {"TOKEN": PLACEHOLDER}


@pytest.mark.parametrize("version", [{}, {"schema_version": SCHEMA_VERSION}])  # a v1 and a v2 file
@pytest.mark.parametrize(
    ("entry", "warning"),
    [
        ({"enabled": "false"}, "#2 'bad' skipped: 'enabled'"),
        ({"enabled": 0}, "#2 'bad' skipped: 'enabled'"),
        ({"enabled": None}, "#2 'bad' skipped: 'enabled'"),
        ({"args": ["--port", 8080]}, "#2 'bad' skipped: 'args'"),
        ({"args": f"--token {PLACEHOLDER}"}, "#2 'bad' skipped: 'args'"),
        ({"env": {"PORT": 8080, **SECRET_ENV}}, "#2 'bad' skipped: 'env'"),
        ({"env": [f"TOKEN={PLACEHOLDER}"]}, "#2 'bad' skipped: 'env'"),
        ({"command": [PLACEHOLDER]}, "#2 'bad' skipped: an MCP server needs a name and a command"),
        ({"name": ""}, "#2 skipped: an MCP server needs a name and a command"),
        (PLACEHOLDER, "#2 skipped: an MCP server must be an object"),
    ],
)
def test_malformed_mcp_server_is_skipped_and_kept(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    version: dict[str, int],
    entry: dict[str, object] | str,
    warning: str,
) -> None:
    bad: object = entry
    if isinstance(entry, dict):
        bad = {"name": "bad", "command": "c", "env": SECRET_ENV, "note": "mine", **entry}
    good = {"name": "good", "command": "c", "args": ["8080"], "env": {"PORT": "8080"}, "enabled": False}
    plain = {"name": "plain", "command": "c", "args": None, "env": None}
    path = tmp_path / "settings.json"
    _write(path, {**version, "mcp_servers": [good, bad, plain]})
    before = path.read_bytes()

    with caplog.at_level(logging.WARNING):
        settings = SettingsStore(path).load()
    assert settings.mcp_servers == (
        McpServerConfig("good", "c", ("8080",), (("PORT", "8080"),), enabled=False),
        McpServerConfig("plain", "c"),
    )
    assert f"MCP server {warning}" in caplog.text
    assert PLACEHOLDER not in caplog.text
    assert PLACEHOLDER not in repr(settings)
    assert path.read_bytes() == before

    SettingsStore(path).save(settings)
    saved = json.loads(path.read_text(encoding="utf-8"))["mcp_servers"]
    assert [server["name"] for server in saved[:2]] == ["good", "plain"]
    assert saved[2:] == [bad]  # not lost, and not changed
    assert SettingsStore(path).load() == settings


@pytest.mark.parametrize(
    "servers", [{"files": {"command": "c", "env": SECRET_ENV}}, PLACEHOLDER], ids=["object", "text"]
)
def test_mcp_servers_that_are_not_a_list_are_skipped_and_kept(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, servers: object
) -> None:
    path = tmp_path / "settings.json"
    _write(path, {"schema_version": SCHEMA_VERSION, "mcp_servers": servers})
    with caplog.at_level(logging.WARNING):
        settings = SettingsStore(path).load()
    assert settings.mcp_servers == ()
    assert "'mcp_servers' skipped: it must be a list" in caplog.text
    assert PLACEHOLDER not in caplog.text
    assert PLACEHOLDER not in repr(settings)

    SettingsStore(path).save(settings)
    assert json.loads(path.read_text(encoding="utf-8"))["mcp_servers"] == servers
    with_new = replace(settings, mcp_servers=(McpServerConfig("new", "c"),))
    SettingsStore(path).save(with_new)
    saved = json.loads(path.read_text(encoding="utf-8"))["mcp_servers"]
    assert (saved[0]["name"], saved[1]) == ("new", servers)


def test_no_valid_profile_falls_back_to_defaults(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    _write(path, {"schema_version": 2, "profiles": []})
    assert SettingsStore(path).load().profiles == default_settings().profiles


def test_unknown_profile_raises_config_error() -> None:
    with pytest.raises(ConfigError, match="not defined"):
        default_settings().profile("Nope")
