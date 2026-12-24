# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``app.environment``: what the environment variables choose, their order, and no home folder."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from orlandodorival.lm_chat.agent import ApprovalRule
from orlandodorival.lm_chat.app.environment import load_settings
from orlandodorival.lm_chat.app.settings import (
    ActivityLog,
    AppSettings,
    default_settings,
    default_settings_path,
)
from orlandodorival.lm_chat.domain import ConfigError
from orlandodorival.lm_chat.providers import ProviderKind

SENTINEL_PW = "pw-SENTINEL-0123"
STORED_KEY = "sk-test-placeholder"


@pytest.fixture
def file(tmp_path: Path) -> Path:
    """A settings file with two profiles, ``Mine`` active, and options that must stay."""
    path = tmp_path / "settings.json"
    mine = {
        "name": "Mine",
        "kind": "openai_compat",
        "base_url": "http://mine.example/v1",
        "default_model": "mine-1",
        "api_key": STORED_KEY,
        "request_timeout_s": 7,
    }
    claude = {"name": "Claude", "kind": "anthropic", "base_url": "https://claude.example/v1"}
    data = {
        "schema_version": 2,
        "active_profile": "Mine",
        "profiles": [mine, claude],
        "mcp_servers": [{"name": "fs", "command": "server"}, {"name": "bad"}],
        "allow_python_in_kit": True,
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _active(settings: AppSettings) -> tuple[str, str, str]:
    profile = settings.profile()
    return profile.name, profile.config.base_url, profile.default_model


def test_the_variables_alone_choose_provider_address_and_model() -> None:
    environ = {
        "LM_CHAT_PROVIDER": "openai",
        "LM_CHAT_BASE_URL": "http://vllm:8000/v1",
        "LM_CHAT_MODEL": "qwen",
        "OPENAI_API_KEY": STORED_KEY,
    }
    settings = load_settings(environ=environ)

    assert _active(settings) == ("OpenAI", "http://vllm:8000/v1", "qwen")
    config = settings.profile().resolved_config(environ)
    assert (config.kind, config.api_key) == (ProviderKind.OPENAI_COMPAT, STORED_KEY)
    others = [p for p in settings.profiles if p.name != "OpenAI"]
    assert others == [p for p in default_settings().profiles if p.name != "OpenAI"]


def test_the_process_environment_is_used_by_default(file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LM_CHAT_SETTINGS_PATH", f" {file} ")
    monkeypatch.setenv("LM_CHAT_MODEL", "other")
    assert default_settings_path() == file
    assert _active(load_settings()) == ("Mine", "http://mine.example/v1", "other")


def test_a_missing_file_of_the_variable_is_told(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A folder that is not mounted, for example. Without the variable, no file is normal."""
    assert load_settings(environ={}) == load_settings(tmp_path / "none.json", {}) == default_settings()
    assert caplog.text == ""
    monkeypatch.setenv("LM_CHAT_SETTINGS_PATH", str(tmp_path / "none.json"))
    assert load_settings(environ={}) == default_settings()
    assert "LM_CHAT_SETTINGS_PATH names a file that does not exist" in caplog.text


@pytest.mark.parametrize(
    ("environ", "expected"),
    [
        ({}, ("Mine", "http://mine.example/v1", "mine-1")),
        ({"LM_CHAT_MODEL": "m"}, ("Mine", "http://mine.example/v1", "m")),
        ({"LM_CHAT_BASE_URL": "https://gw/v1"}, ("Mine", "https://gw/v1", "mine-1")),
        ({"LM_CHAT_PROVIDER": "claude"}, ("Claude", "https://claude.example/v1", "")),
        ({"LM_CHAT_PROVIDER": "Anthropic API"}, ("Claude", "https://claude.example/v1", "")),
        ({"LM_CHAT_PROVIDER": "lm_studio"}, ("LM Studio", "http://localhost:1234/v1", "")),
        ({"LM_CHAT_PROVIDER": "ollama", "LM_CHAT_MODEL": "m"}, ("Ollama", "http://localhost:11434/v1", "m")),
        (
            {"LM_CHAT_PROVIDER": "", "LM_CHAT_BASE_URL": "  ", "LM_CHAT_MODEL": "\t"},
            ("Mine", "http://mine.example/v1", "mine-1"),
        ),
    ],
    ids=["none", "model", "address", "alias", "v1 name", "built-in", "built-in and model", "blank"],
)
def test_a_variable_wins_over_the_file(
    file: Path, environ: dict[str, str], expected: tuple[str, str, str]
) -> None:
    assert _active(load_settings(file, environ)) == expected


def test_the_rest_of_the_file_stays_and_the_file_is_not_written(file: Path) -> None:
    before = file.read_bytes()
    plain = load_settings(file, {})
    changed = load_settings(file, {"LM_CHAT_PROVIDER": "mine", "LM_CHAT_BASE_URL": "https://gw/v1"})

    assert changed.profile().config.api_key == STORED_KEY
    assert changed.profile().config.request_timeout_s == 7
    assert changed.profiles[1:] == plain.profiles[1:]
    assert (changed.mcp_servers, changed.budgets) == (plain.mcp_servers, plain.budgets)
    assert changed.skipped_mcp_servers == plain.skipped_mcp_servers == [{"name": "bad"}]
    assert changed.allow_python_in_kit
    assert file.read_bytes() == before


def test_an_unknown_provider_lists_the_choices(file: Path) -> None:
    with pytest.raises(ConfigError) as caught:
        load_settings(file, {"LM_CHAT_PROVIDER": "nope"})
    assert str(caught.value) == (
        "LM_CHAT_PROVIDER: unknown provider 'nope'; choose one of: Anthropic, Claude, Gemini, "
        "Gemini (OpenAI-compatible), LM Studio, Mine, NVIDIA, Ollama, OpenAI"
    )


@pytest.mark.parametrize(
    "value",
    [
        "vllm:8000/v1",
        "ftp://vllm/v1",
        "http://",
        "http:///v1",
        "http://vllm:port/v1",
        "http://vllm:0/v1",
        "http://[::1/v1",
        "/v1",
    ],
)
def test_an_address_that_is_not_valid_is_an_error_that_does_not_show_it(
    value: str, caplog: pytest.LogCaptureFixture
) -> None:
    value = value.replace("vllm", f"user:{SENTINEL_PW}@vllm")
    with pytest.raises(ConfigError, match="LM_CHAT_BASE_URL must be an http:// or https://") as caught:
        load_settings(environ={"LM_CHAT_BASE_URL": value})
    assert SENTINEL_PW not in str(caught.value)
    assert SENTINEL_PW not in caplog.text


@pytest.mark.parametrize("start", ["12", "s3cr"])  # one is a port, the other is not
@pytest.mark.parametrize("mark", ["/", "?", "#"])
def test_a_password_that_ends_the_host_is_an_error_that_does_not_show_it(
    mark: str, start: str, caplog: pytest.LogCaptureFixture
) -> None:
    # As it stands, "bob" is the host, 12 its port, and the rest of the password a path.
    value = f"http://bob:{start}{mark}{SENTINEL_PW}@gw.example/v1"
    with pytest.raises(ConfigError, match="LM_CHAT_BASE_URL has an @ after its host") as caught:
        load_settings(environ={"LM_CHAT_BASE_URL": value})
    assert SENTINEL_PW not in str(caught.value)
    assert SENTINEL_PW not in caplog.text


def test_an_address_can_have_an_at_sign_with_an_escape() -> None:
    url = "https://gw.example/%40team/v1"
    assert load_settings(environ={"LM_CHAT_BASE_URL": url}).profile().config.base_url == url


# What a host with nobody to ask answers

APPROVE = {"approval_without_window": "approve-writes"}


@pytest.mark.parametrize(
    ("in_file", "value", "expected"),
    [
        ({}, "approve-writes", ApprovalRule.APPROVE_WRITES),
        (
            {},
            " approve-writes ",
            ApprovalRule.APPROVE_WRITES,
        ),  # the spaces around do not count, as in the others
        (APPROVE, "deny-all", ApprovalRule.DENY_ALL),
        (APPROVE, "", ApprovalRule.APPROVE_WRITES),  # blank is not set
        ({}, " ", ApprovalRule.DENY_ALL),
    ],
)
def test_the_rule_of_the_variable_wins_over_the_file(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    in_file: dict[str, str],
    value: str,
    expected: ApprovalRule,
) -> None:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"schema_version": 2, **in_file}), encoding="utf-8")
    settings = load_settings(path, {"LM_CHAT_APPROVAL_WITHOUT_WINDOW": value})
    assert settings.approval_without_window is expected
    assert "approval" not in caplog.text.casefold()


@pytest.mark.parametrize("value", ["Approve-Writes", "approve", "true", "1", "yes", SENTINEL_PW])
def test_a_rule_that_is_not_one_of_them_refuses_changes_in_spite_of_the_file(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, value: str
) -> None:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"schema_version": 2, **APPROVE}), encoding="utf-8")
    settings = load_settings(path, {"LM_CHAT_APPROVAL_WITHOUT_WINDOW": value})
    assert settings.approval_without_window is ApprovalRule.DENY_ALL
    assert caplog.messages[-1] == (
        "settings: LM_CHAT_APPROVAL_WITHOUT_WINDOW must be 'deny-all' or 'approve-writes'; "
        "without a window, 'deny-all' is used"
    )


def test_the_rule_applies_with_any_provider_and_address(file: Path) -> None:
    environ = {"LM_CHAT_APPROVAL_WITHOUT_WINDOW": "approve-writes", "LM_CHAT_MODEL": "m"}
    for provider in (None, "claude"):
        settings = load_settings(file, environ, provider=provider)
        assert settings.approval_without_window is ApprovalRule.APPROVE_WRITES
        assert settings.allow_python_in_kit  # the rest of the file stays


# The record of what the agent did

RECORD = {"activity_log": "text", "activity_detail": True}


@pytest.mark.parametrize(
    ("in_file", "variables", "expected"),
    [
        ({}, ("json", "true"), (ActivityLog.JSON, True)),
        (RECORD, (" off ", "false"), (ActivityLog.OFF, False)),
        (RECORD, ("", " "), (ActivityLog.TEXT, True)),  # blank is not set
        ({}, ("", ""), (None, False)),
    ],
)
def test_the_variables_of_the_activity_log_win_over_the_file(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    in_file: dict[str, object],
    variables: tuple[str, str],
    expected: tuple[ActivityLog | None, bool],
) -> None:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"schema_version": 2, **in_file}), encoding="utf-8")
    style, detail = variables
    environ = {"LM_CHAT_ACTIVITY_LOG": style, "LM_CHAT_ACTIVITY_DETAIL": detail}
    settings = load_settings(path, environ)
    assert (settings.activity_log, settings.activity_detail) == expected
    assert "ACTIVITY" not in caplog.text


def test_wrong_variables_of_the_activity_log_never_show_more_than_the_file_asks(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"schema_version": 2, **RECORD}), encoding="utf-8")
    environ = {"LM_CHAT_ACTIVITY_LOG": SENTINEL_PW, "LM_CHAT_ACTIVITY_DETAIL": "True"}
    settings = load_settings(path, environ)
    assert (settings.activity_log, settings.activity_detail) == (None, False)
    assert SENTINEL_PW not in caplog.text
    assert caplog.messages[-2:] == [
        "settings: LM_CHAT_ACTIVITY_LOG must be 'text', 'json' or 'off'; the default is used",
        "settings: LM_CHAT_ACTIVITY_DETAIL must be 'true' or 'false'; it stays off",
    ]


# --provider on the command line, with variables for another one


BOTH = {"LM_CHAT_BASE_URL": "http://vllm:8000/v1", "LM_CHAT_MODEL": "qwen"}


@pytest.mark.parametrize(
    "environ", [BOTH, {**BOTH, "LM_CHAT_PROVIDER": "openai"}, {**BOTH, "LM_CHAT_PROVIDER": "nope"}]
)
def test_the_address_is_not_used_for_another_provider(
    file: Path, environ: dict[str, str], caplog: pytest.LogCaptureFixture
) -> None:
    """It would send the key of Claude to the server of another provider."""
    settings = load_settings(file, environ, provider="claude")
    assert _active(settings) == ("Claude", "https://claude.example/v1", "")
    assert "LM_CHAT_BASE_URL and LM_CHAT_MODEL not used" in caplog.text


@pytest.mark.parametrize(
    ("environ", "provider"),
    [
        (BOTH, "mine"),
        ({**BOTH, "LM_CHAT_PROVIDER": "claude"}, "anthropic"),
        ({**BOTH, "LM_CHAT_PROVIDER": "google"}, "gemini"),
    ],
)
def test_the_address_is_used_when_the_provider_is_the_same(
    file: Path, environ: dict[str, str], provider: str, caplog: pytest.LogCaptureFixture
) -> None:
    settings = load_settings(file, environ, provider=provider)
    assert _active(settings)[1:] == ("http://vllm:8000/v1", "qwen")
    assert "not used" not in caplog.text


def test_the_command_line_wins_over_an_unknown_provider_without_a_warning(
    file: Path, caplog: pytest.LogCaptureFixture
) -> None:
    settings = load_settings(file, {"LM_CHAT_PROVIDER": "nope"}, provider="claude")
    assert _active(settings)[0] == "Claude"
    assert "LM_CHAT" not in caplog.text


# No home folder


@pytest.mark.usefixtures("no_home")
def test_with_no_home_the_built_in_settings_are_used_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        settings = load_settings(environ={"LM_CHAT_MODEL": "m"})
    assert _active(settings) == ("LM Studio", "http://localhost:1234/v1", "m")
    assert "this user has no home folder, and LM_CHAT_SETTINGS_PATH is not set" in caplog.text
    assert "no settings file was looked for" in caplog.text


@pytest.mark.usefixtures("no_home")
def test_with_no_home_a_full_path_needs_none(
    file: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("LM_CHAT_SETTINGS_PATH", str(file))
    assert load_settings(environ={}).profile().name == "Mine"
    assert "home" not in caplog.text


@pytest.mark.usefixtures("no_home")
def test_with_no_home_a_variable_that_needs_one_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LM_CHAT_SETTINGS_PATH", "~/settings.json")
    with pytest.raises(ConfigError, match=r"^LM_CHAT_SETTINGS_PATH: no home folder is known for '~' in "):
        load_settings(environ={})


def test_a_variable_with_a_tilde_uses_the_home_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LM_CHAT_SETTINGS_PATH", "~/settings.json")
    assert default_settings_path() == Path.home() / "settings.json"
