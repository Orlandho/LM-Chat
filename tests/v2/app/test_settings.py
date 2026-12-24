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

from orlandodorival.lm_chat.agent import AgentBudgets, ApprovalRule
from orlandodorival.lm_chat.app.settings import (
    SCHEMA_VERSION,
    ActivityLog,
    AppSettings,
    ProviderProfile,
    SettingsStore,
    default_settings,
    default_settings_path,
    to_json,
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


def test_the_context_window_of_a_profile_is_read_and_written_back(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    sample = _sample()
    first, second = sample.profiles
    with_window = replace(sample, profiles=(first, replace(second, context_window=8192)))
    SettingsStore(path).save(with_window)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert [profile.get("context_window", "not there") for profile in data["profiles"]] == ["not there", 8192]
    assert SettingsStore(path).load() == with_window


@pytest.mark.parametrize("value", [0, -1, 8192.5, "8192", True, [8192]], ids=repr)
def test_a_context_window_that_is_not_valid_is_left_out_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, value: object
) -> None:
    path = tmp_path / "settings.json"
    SettingsStore(path).save(_sample())
    data = json.loads(path.read_text(encoding="utf-8"))
    data["profiles"][1]["context_window"] = value
    _write(path, data)
    with caplog.at_level(logging.WARNING):
        assert SettingsStore(path).load() == _sample()  # the profile stays
    (warning,) = [r.getMessage() for r in caplog.records]
    assert warning == (
        "settings: 'context_window' of profile 'Local' skipped: it must be a whole number above 0, "
        "without quotes"
    )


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


PYTHON_ON = '"allow_python_in_kit": true'


@pytest.mark.parametrize("file", ["v2", "v1", "one line"])
@pytest.mark.parametrize("place", ["first", "last", "middle"])
def test_python_in_kit_goes_on_without_its_comma(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, file: str, place: str
) -> None:
    """In Kit, a local model did not mention the comma in two of four answers."""
    path = tmp_path / "settings.json"
    old: dict[str, object] = {**(V1_FILE if file == "v1" else to_json(_sample()))}
    old.pop("allow_python_in_kit", None)
    text = json.dumps(old, indent=None if file == "one line" else 2)
    path.write_text(text, encoding="utf-8")
    before = SettingsStore(path).load()

    if place == "first":
        text = text.replace("{", "{" + PYTHON_ON, 1)
    elif place == "last":
        text = text.removesuffix("}").rstrip() + "\n  " + PYTHON_ON + "\n}"
    else:  # neither the line above nor this one has its comma
        end = text.index(",")
        text = text[:end] + "\n  " + PYTHON_ON + "\n" + text[end + 1 :]
    with pytest.raises(json.JSONDecodeError):
        json.loads(text)
    path.write_text(text, encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        assert SettingsStore(path).load() == replace(before, allow_python_in_kit=True)
    warnings = [r.getMessage() for r in caplog.records if "allow_python_in_kit" in r.getMessage()]
    assert warnings == [
        "settings: the comma next to 'allow_python_in_kit' is missing or not needed; correct it"
    ]
    assert path.read_text(encoding="utf-8") == text  # reading does not change the file


@pytest.mark.parametrize(
    "text",
    [
        f"{{{PYTHON_ON},}}",
        f'{{"schema_version": 2, {PYTHON_ON} ,\n}}',
        f'{{{PYTHON_ON},, "schema_version": 2}}',
        '{"allow_python_in_kit" :true, }',
    ],
    ids=["new file", "last", "two commas", "other spaces"],
)
def test_python_in_kit_goes_on_with_a_comma_too_many(tmp_path: Path, text: str) -> None:
    """A user types the line that the prompt gives, comma included, where no comma is needed."""
    path = tmp_path / "settings.json"
    path.write_text(text, encoding="utf-8")
    assert SettingsStore(path).load().allow_python_in_kit is True


@pytest.mark.parametrize("value", ["false", "true, " + PYTHON_ON])
def test_a_missing_comma_does_not_turn_python_on_by_itself(tmp_path: Path, value: str) -> None:
    path = tmp_path / "settings.json"
    path.write_text(f'{{"allow_python_in_kit": {value} "schema_version": 2}}', encoding="utf-8")
    assert SettingsStore(path).load().allow_python_in_kit is False


@pytest.mark.parametrize(
    ("text", "where"),
    [
        (f'{{{PYTHON_ON}, "schema_version": 2 "profiles": []}}', "line 1, column 51"),
        (f'{{{PYTHON_ON} "schema_version": 2 "profiles": []}}', "line 1, column 30"),  # where the file breaks
        ('{"allow_python_in_kit": True "schema_version": 2}', "line 1, column 25"),
        (f'{{"schema_version": 2}} {{{PYTHON_ON}}}', "line 1, column 23"),
        (f'{{{PYTHON_ON} "x": {"9" * 5000}}}', "line 1, column 30"),
        (f'{{{PYTHON_ON} "x": {"[" * 100_000}', "line 1, column 30"),
    ],
    ids=["another comma", "both commas", "True", "two objects", "huge integer", "deep nesting"],
)
def test_only_the_commas_of_python_in_kit_may_be_wrong(tmp_path: Path, text: str, where: str) -> None:
    path = tmp_path / "settings.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError) as raised:
        SettingsStore(path).load()
    assert str(raised.value) == f"settings.json is not valid JSON ({where})"


def test_another_missing_comma_is_not_blamed_on_python_in_kit(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "settings.json"
    path.write_text(f'{{{PYTHON_ON}, "schema_version": 2 "profiles": []}}', encoding="utf-8")
    with caplog.at_level(logging.WARNING), pytest.raises(ConfigError):
        SettingsStore(path).load()
    assert "allow_python_in_kit" not in caplog.text


def test_a_comma_is_not_put_inside_a_text_that_quotes_the_field(tmp_path: Path) -> None:
    """The file needs the repair, and the name of a profile looks like what is repaired."""
    name = f'x {PYTHON_ON} "y" {{{PYTHON_ON},}}'
    settings = AppSettings((replace(_sample().profile("Cloud"), name=name),), name)
    path = tmp_path / "settings.json"
    text = json.dumps(to_json(settings)).replace('"allow_python_in_kit": false', PYTHON_ON + ",")
    path.write_text(text, encoding="utf-8")
    assert SettingsStore(path).load() == replace(settings, allow_python_in_kit=True)


@pytest.mark.parametrize("allowed", [True, False])
def test_python_in_kit_round_trip(tmp_path: Path, allowed: bool) -> None:
    store = SettingsStore(tmp_path / "settings.json")
    settings = replace(_sample(), allow_python_in_kit=allowed)
    store.save(settings)
    assert json.loads(store.path.read_text(encoding="utf-8"))["allow_python_in_kit"] is allowed
    assert store.load() == settings


# What a host with nobody to ask answers


DENIES = "without a window, 'deny-all' is used"  # the command line reads the file too, and its options decide
NOT_VALID = f"settings: 'approval_without_window' must be 'deny-all' or 'approve-writes'; {DENIES}"
TWICE = f"settings: 'approval_without_window' is in the file more than once; {DENIES}"


def _rule_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [m for m in caplog.messages if "approval_without_window" in m]


@pytest.mark.parametrize("file", [{"schema_version": SCHEMA_VERSION}, V1_FILE], ids=["v2", "v1"])
def test_changes_without_a_window_are_refused_until_the_file_approves_them(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, file: dict[str, object]
) -> None:
    assert default_settings().approval_without_window is ApprovalRule.DENY_ALL  # a new installation
    path = tmp_path / "settings.json"
    _write(path, file)  # as an older version wrote it
    denies = SettingsStore(path).load()
    assert denies.approval_without_window is ApprovalRule.DENY_ALL
    _write(path, {**file, "approval_without_window": "deny-all"})
    assert SettingsStore(path).load() == denies
    _write(path, {**file, "approval_without_window": "approve-writes"})
    assert SettingsStore(path).load() == replace(denies, approval_without_window=ApprovalRule.APPROVE_WRITES)
    assert _rule_warnings(caplog) == []


@pytest.mark.parametrize(
    "value",
    [
        "Approve-Writes",
        " approve-writes",
        "approve_writes",
        "APPROVE_WRITES",
        "approve-all",
        "ask",
        "",
        True,
        1,
        None,
        ["approve-writes"],
        {"approve-writes": True},
        PLACEHOLDER,
    ],
    ids=repr,
)
def test_a_rule_that_is_not_one_of_them_refuses_changes(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, value: object
) -> None:
    path = tmp_path / "settings.json"
    _write(path, {"schema_version": SCHEMA_VERSION, "approval_without_window": value})
    assert SettingsStore(path).load().approval_without_window is ApprovalRule.DENY_ALL
    assert _rule_warnings(caplog) == [NOT_VALID]  # it names the valid values, not the one of the file


@pytest.mark.parametrize(
    ("values", "rule", "warnings"),
    [
        (('"deny-all"', '"approve-writes"'), ApprovalRule.DENY_ALL, [TWICE]),
        (('"approve-writes"', '"deny-all"'), ApprovalRule.DENY_ALL, [TWICE]),
        (("null", '"approve-writes"', '"approve-writes"'), ApprovalRule.DENY_ALL, [TWICE]),
        (('"approve-writes"', '"approve-writes"'), ApprovalRule.APPROVE_WRITES, []),
    ],
)
def test_a_rule_that_the_file_has_twice_refuses_changes_unless_all_approve(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    values: tuple[str, ...],
    rule: ApprovalRule,
    warnings: list[str],
) -> None:
    path = tmp_path / "settings.json"
    fields = ", ".join(f'"approval_without_window": {value}' for value in values)
    path.write_text(f'{{"schema_version": 2, {fields}}}', encoding="utf-8")
    assert SettingsStore(path).load().approval_without_window is rule
    assert _rule_warnings(caplog) == warnings


# The record of what the agent did


def _activity_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [m for m in caplog.messages if "activity" in m]


@pytest.mark.parametrize("file", [{"schema_version": SCHEMA_VERSION}, V1_FILE], ids=["v2", "v1"])
def test_the_host_decides_about_the_activity_log_until_the_file_does(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, file: dict[str, object]
) -> None:
    path = tmp_path / "settings.json"
    _write(path, file)
    old = SettingsStore(path).load()
    assert (old.activity_log, old.activity_detail) == (None, False)
    for style in ActivityLog:
        _write(path, {**file, "activity_log": style.value, "activity_detail": True})
        assert SettingsStore(path).load() == replace(old, activity_log=style, activity_detail=True)
    assert _activity_warnings(caplog) == []


@pytest.mark.parametrize("value", ["JSON", " json", "on", "", True, 1, ["json"], PLACEHOLDER], ids=repr)
def test_an_activity_log_that_is_not_one_of_them_is_the_default_of_the_host(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, value: object
) -> None:
    path = tmp_path / "settings.json"
    _write(path, {"schema_version": SCHEMA_VERSION, "activity_log": value})
    assert SettingsStore(path).load().activity_log is None
    assert _activity_warnings(caplog) == [
        "settings: 'activity_log' must be 'text', 'json' or 'off'; the default is used"
    ]


@pytest.mark.parametrize("value", ['"true"', "1", "null", '"yes"', "false, " + '"activity_detail": true'])
def test_the_texts_of_errors_stay_out_unless_the_file_says_true_once(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, value: str
) -> None:
    path = tmp_path / "settings.json"
    path.write_text(f'{{"schema_version": 2, "activity_detail": {value}}}', encoding="utf-8")
    assert SettingsStore(path).load().activity_detail is False
    (warning,) = _activity_warnings(caplog)
    assert warning.startswith("settings: 'activity_detail' ")
    assert warning.endswith("; it stays off")


@pytest.mark.parametrize("style", [None, *ActivityLog])
@pytest.mark.parametrize("detail", [True, False])
def test_the_activity_log_round_trip(tmp_path: Path, style: ActivityLog | None, detail: bool) -> None:
    store = SettingsStore(tmp_path / "settings.json")
    settings = replace(_sample(), activity_log=style, activity_detail=detail)
    store.save(settings)
    assert store.load() == settings


@pytest.mark.parametrize("rule", ApprovalRule)
@pytest.mark.parametrize("limit", [None, 50.0])
def test_the_rule_and_the_limit_to_answer_round_trip(
    tmp_path: Path, rule: ApprovalRule, limit: float | None
) -> None:
    store = SettingsStore(tmp_path / "settings.json")
    settings = replace(
        _sample(), approval_without_window=rule, budgets=AgentBudgets(approval_timeout_s=limit)
    )
    store.save(settings)
    written = json.loads(store.path.read_text(encoding="utf-8"))
    assert written["approval_without_window"] == rule.value
    assert written["budgets"]["approval_timeout_s"] == limit
    assert store.load() == settings


@pytest.mark.parametrize(
    ("value", "limit"),
    [
        (50, 50.0),
        (0.5, 0.5),
        (None, None),
        (0, None),
        (-1, None),
        ("50", None),
        (True, None),
        (10**400, None),
    ],
    ids=lambda value: repr(value)[:20],
)
def test_the_limit_to_answer_comes_from_the_budgets(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, value: object, limit: float | None
) -> None:
    path = tmp_path / "settings.json"
    _write(path, {"schema_version": SCHEMA_VERSION, "budgets": {"approval_timeout_s": value}})
    assert SettingsStore(path).load().budgets == AgentBudgets(approval_timeout_s=limit)
    assert ("'budgets'" in caplog.text) is (limit is None and value is not None)


def test_a_limit_to_answer_added_to_a_v1_file_counts(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    _write(path, {**V1_FILE, "budgets": {"approval_timeout_s": 50}})
    assert SettingsStore(path).load().budgets == AgentBudgets(approval_timeout_s=50.0)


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


@pytest.mark.parametrize("profiles", [[], {}, "LM Studio", ["LM Studio"], [{"name": "Mine"}]])
def test_profiles_that_cannot_be_used_have_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, profiles: object
) -> None:
    path = tmp_path / "settings.json"
    _write(path, {"schema_version": 2, "profiles": profiles})
    assert SettingsStore(path).load().profiles == default_settings().profiles
    assert "no valid provider profile" in caplog.text
    assert ("provider profile #1 skipped" in caplog.text) is (isinstance(profiles, list) and profiles != [])


@pytest.mark.parametrize(
    "file",
    [
        {"profile": [{"name": "Mine", "base_url": "http://localhost:1/v1"}]},
        {"schema_version": 2, "base_url": "http://localhost:1/v1"},
        {"providers": {"Mine": "http://localhost:1/v1"}},
    ],
)
def test_a_profile_in_the_wrong_place_has_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, file: dict[str, object]
) -> None:
    path = tmp_path / "settings.json"
    _write(path, file)
    assert SettingsStore(path).load().profiles == default_settings().profiles
    assert "no valid provider profile" in caplog.text
    assert ("provider profile 'Mine' skipped" in caplog.text) is ("providers" in file)
    assert "localhost" not in caplog.text


def test_only_what_is_not_about_profiles_can_go_without_that_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A new field of the settings has to be added to the list too."""
    path = tmp_path / "settings.json"
    everything = to_json(default_settings())
    del everything["profiles"]
    _write(path, everything)
    assert SettingsStore(path).load() == default_settings()
    assert not caplog.records


@pytest.mark.parametrize("file", [{}, {"allow_python_in_kit": True}, {"budgets": {"max_tool_rounds": 3}}])
def test_a_file_with_only_what_the_user_changed_has_no_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, file: dict[str, object]
) -> None:
    """The prompt of Kit tells the user to make such a file."""
    path = tmp_path / "settings.json"
    _write(path, file)
    assert SettingsStore(path).load().profiles == default_settings().profiles
    assert not caplog.records


@pytest.mark.parametrize("value", [True, "30", 0, -1, [], pytest.param(10**400, id="huge")])
@pytest.mark.parametrize("field", ["request_timeout_s", "connect_timeout_s"])
def test_a_time_of_a_profile_that_is_not_valid_is_the_default_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, field: str, value: object
) -> None:
    path = tmp_path / "settings.json"
    profile = {"name": "Mine", "base_url": "http://localhost:1/v1"}
    _write(path, {"schema_version": 2, "profiles": [profile]})
    usual = SettingsStore(path).load()
    assert not caplog.records
    _write(path, {"schema_version": 2, "profiles": [{**profile, field: value}]})
    assert SettingsStore(path).load() == usual
    assert f"'{field}' of a provider profile must be a number above 0" in caplog.text


@pytest.mark.parametrize("field", ["tool_timeout_s", "approval_timeout_s"])
def test_true_is_not_a_limit_of_one_second(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, field: str
) -> None:
    path = tmp_path / "settings.json"
    _write(path, {"schema_version": 2, "budgets": {field: True}})
    assert SettingsStore(path).load().budgets == AgentBudgets()
    assert "'budgets' has a value of the wrong type" in caplog.text


def test_unknown_profile_raises_config_error() -> None:
    with pytest.raises(ConfigError, match="not defined"):
        default_settings().profile("Nope")
