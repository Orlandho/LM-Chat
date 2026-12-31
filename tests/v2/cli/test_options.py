# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``cli.options``: parsing and how the options select and adjust the settings."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

import pytest

from orlandodorival.lm_chat.agent import AgentBudgets, ApprovalRule
from orlandodorival.lm_chat.app.settings import (
    ActivityLog,
    AppSettings,
    SettingsStore,
    StageChanges,
    default_settings_path,
    to_json,
)
from orlandodorival.lm_chat.cli.options import (
    CliOptions,
    build_parser,
    parse_args,
    profile_key,
    resolve_settings,
)
from orlandodorival.lm_chat.cli.terminal import ApprovalPolicy
from orlandodorival.lm_chat.domain import ConfigError
from orlandodorival.lm_chat.providers.presets import PRESETS

from .helpers import write_settings


def _parse(*argv: str) -> CliOptions:
    options = parse_args(["--stage", "s.usda", *argv], out=io.StringIO(), err=io.StringIO())
    assert isinstance(options, CliOptions)
    return options


def test_defaults() -> None:
    options = _parse()
    assert options.stage == Path("s.usda")
    assert options.prompts == ()
    assert options.approval is ApprovalPolicy.ASK
    assert not options.enable_python
    assert not options.save
    assert options.save_as is None
    assert options.settings_path == default_settings_path()


def test_every_flag() -> None:
    options = _parse(
        "--prompt", "a", "--prompt", "b", "--provider", "gemini", "--model", "m", "--settings", "x.json",
        "--no-mcp", "--max-rounds", "3", "--deny-all", "--enable-run-python", "--save-as", "o.usda", "--json",
        "--activity-log", "json",
    )  # fmt: skip
    assert options.prompts == ("a", "b")
    assert (options.provider, options.model, options.max_rounds) == ("gemini", "m", 3)
    assert options.settings_path == Path("x.json")
    assert options.no_mcp
    assert options.approval is ApprovalPolicy.DENY_ALL
    assert options.enable_python
    assert options.save_as == Path("o.usda")
    assert options.json
    assert options.activity_log is ActivityLog.JSON
    assert _parse("--approve-writes", "--save").approval is ApprovalPolicy.APPROVE_WRITES


@pytest.mark.parametrize(
    ("in_file", "variable", "option", "expected"),
    [
        (None, "", (), None),  # and then ``main`` writes nothing
        ("text", "", (), ActivityLog.TEXT),
        ("text", "json", (), ActivityLog.JSON),
        ("text", "json", ("--activity-log", "off"), ActivityLog.OFF),
        (None, "", ("--activity-log", "text"), ActivityLog.TEXT),
    ],
)
def test_the_option_of_the_activity_log_wins_over_the_variable_and_the_file(
    tmp_path: Path, in_file: str | None, variable: str, option: tuple[str, ...], expected: ActivityLog | None
) -> None:
    path = write_settings(tmp_path / "settings.json", activity_log=in_file, activity_detail=True)
    settings = resolve_settings(_parse("--settings", str(path), *option), {"LM_CHAT_ACTIVITY_LOG": variable})
    assert (settings.activity_log, settings.activity_detail) == (expected, True)


@pytest.mark.parametrize(
    ("name", "key"),
    [("Claude API", "anthropic"), ("google", "gemini"), ("LM Studio", "lmstudio"), ("lm_studio", "lmstudio")],
)
def test_profile_key(name: str, key: str) -> None:
    assert profile_key(name) == key


def test_missing_settings_file_gives_the_builtin_profiles(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """It says so: the name can have a typing error (LMCHAT-167)."""
    settings = resolve_settings(_parse("--settings", str(tmp_path / "none.json")))
    assert settings.profile().name == "LM Studio"
    assert "--settings names a file that does not exist, and the built-in settings" in caplog.text


def test_provider_from_the_file_or_the_builtins(tmp_path: Path) -> None:
    file = write_settings(tmp_path / "s.json")
    assert resolve_settings(_parse("--settings", str(file))).profile().name == "Scripted"
    assert (
        resolve_settings(_parse("--settings", str(file), "--provider", "scripted")).profile().name
        == "Scripted"
    )

    gemini = resolve_settings(_parse("--settings", str(file), "--provider", "google"))
    assert gemini.profile().name == "Gemini"
    assert [p.name for p in gemini.profiles] == ["Scripted", "Gemini"]


@pytest.mark.parametrize(
    ("name", "preset"), [("gemini", "gemini"), ("google", "gemini"), ("gemini_openai", "gemini_openai")]
)
def test_gemini_names_select_the_native_or_the_compatible_preset(
    tmp_path: Path, name: str, preset: str
) -> None:
    settings = resolve_settings(_parse("--settings", str(tmp_path / "none.json"), "--provider", name))
    config = settings.profile().config
    assert (config.kind, config.base_url) == (PRESETS[preset].kind, PRESETS[preset].base_url)
    assert settings.profile().api_key_env == ("GEMINI_API_KEY", "GOOGLE_API_KEY")


def test_unknown_provider_lists_the_choices(tmp_path: Path) -> None:
    file = write_settings(tmp_path / "s.json")
    with pytest.raises(ConfigError, match=r"unknown provider 'nope'; choose one of: .*Gemini.*Scripted"):
        resolve_settings(_parse("--settings", str(file), "--provider", "nope"))


def test_an_option_wins_over_its_variable(tmp_path: Path) -> None:
    file = write_settings(tmp_path / "s.json")
    environ = {"LM_CHAT_PROVIDER": "openai", "LM_CHAT_BASE_URL": "https://gw/v1", "LM_CHAT_MODEL": "env"}

    from_variables = resolve_settings(_parse("--settings", str(file)), environ).profile()
    assert (from_variables.name, from_variables.default_model) == ("OpenAI", "env")
    assert from_variables.config.base_url == "https://gw/v1"

    model = resolve_settings(_parse("--settings", str(file), "--model", "typed"), environ).profile()
    assert (model.name, model.default_model) == ("OpenAI", "typed")
    assert model.config.base_url == "https://gw/v1"

    other = resolve_settings(_parse("--settings", str(file), "--provider", "scripted"), environ).profile()
    assert (other.name, other.default_model) == ("Scripted", "m-1")
    assert other.config.base_url == "http://127.0.0.1:9/v1"


def test_the_settings_option_wins_over_its_variable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "LM_CHAT_SETTINGS_PATH", str(write_settings(tmp_path / "variable.json", "from-variable"))
    )
    typed = write_settings(tmp_path / "typed.json", "from-option")
    assert resolve_settings(_parse()).profile().default_model == "from-variable"
    assert resolve_settings(_parse("--settings", str(typed))).profile().default_model == "from-option"


def test_model_rounds_and_mcp_adjustments(tmp_path: Path) -> None:
    server = {"name": "fs", "command": "npx", "args": ["server"]}
    file = write_settings(tmp_path / "s.json", mcp_servers=[server], budgets={"max_tool_rounds": 5})

    kept = resolve_settings(_parse("--settings", str(file)))
    assert [s.name for s in kept.mcp_servers] == ["fs"]
    assert kept.budgets.max_tool_rounds == 5

    adjusted = resolve_settings(
        _parse("--settings", str(file), "--model", "big", "--max-rounds", "2", "--no-mcp")
    )
    assert adjusted.profile().default_model == "big"
    assert adjusted.budgets.max_tool_rounds == 2
    assert adjusted.mcp_servers == ()


def test_the_command_line_takes_neither_the_rule_nor_the_limit_of_the_window(tmp_path: Path) -> None:
    """Its options decide, and a line typed after a limit would answer the next question."""
    budgets = {"max_tool_rounds": 5, "approval_timeout_s": 50}
    file = write_settings(tmp_path / "s.json", approval_without_window="approve-writes", budgets=budgets)
    settings = resolve_settings(
        _parse("--settings", str(file)), {"LM_CHAT_APPROVAL_WITHOUT_WINDOW": "approve-writes"}
    )
    assert settings.approval_without_window is ApprovalRule.DENY_ALL
    assert settings.budgets == AgentBudgets(max_tool_rounds=5)


# What takes protection away, from the file and from an option (LMCHAT-124)


def _resolved(tmp_path: Path, *options: str, **file: object) -> tuple[CliOptions, AppSettings]:
    path = write_settings(tmp_path / "s.json", "m-1", **file)
    parsed = _parse("--settings", str(path), *options)
    return parsed, resolve_settings(parsed, {})


@pytest.mark.parametrize("in_file", [None, "ask", "approve-writes", "deny-all"])
@pytest.mark.parametrize(
    ("option", "policy"),
    [
        ("", ApprovalPolicy.ASK),
        ("--ask", ApprovalPolicy.ASK),
        ("--approve-writes", ApprovalPolicy.APPROVE_WRITES),
        ("--deny-all", ApprovalPolicy.DENY_ALL),
    ],
)
def test_an_option_for_approvals_wins_over_the_file(
    tmp_path: Path, in_file: str | None, option: str, policy: ApprovalPolicy
) -> None:
    file = {} if in_file is None else {"stage_changes": in_file}
    options, settings = _resolved(tmp_path, *filter(None, [option]), **file)
    assert (options.approval, options.says_approval) == (policy, bool(option))
    assert settings.stage_changes is (StageChanges.ASK if option else StageChanges(in_file or "ask"))


@pytest.mark.parametrize(
    ("in_file", "option", "offered"),
    [
        ({}, "", True),
        ({}, "--no-run-python", False),
        ({"allow_python": False}, "", False),
        ({"allow_python": False}, "--enable-run-python", True),
        ({"allow_python": True}, "", True),
        ({"allow_python": True}, "--no-run-python", False),
        ({"allow_python_in_kit": True}, "", True),
        ({"allow_python_in_kit": True}, "--no-run-python", False),
        ({"allow_python_in_kit": False}, "", False),
        ({"allow_python_in_kit": False}, "--enable-run-python", True),
        ({"allow_python": False, "allow_python_in_kit": True}, "", False),
        ({"allow_python": True, "allow_python_in_kit": False}, "", True),
    ],
)
def test_an_option_for_python_wins_over_the_file(
    tmp_path: Path, in_file: dict[str, object], option: str, offered: bool
) -> None:
    _options, settings = _resolved(tmp_path, *filter(None, [option]), **in_file)
    assert settings.allow_python is offered


@pytest.mark.parametrize(
    ("in_file", "option", "used"),
    [
        ({}, "", True),
        ({"use_mcp_servers": True}, "--no-mcp", False),
        ({"use_mcp_servers": False}, "", False),
        ({"use_mcp_servers": False}, "--with-mcp", True),
    ],
)
def test_an_option_for_mcp_wins_over_the_file(
    tmp_path: Path, in_file: dict[str, object], option: str, used: bool
) -> None:
    server = {"name": "fs", "command": "npx"}
    _options, settings = _resolved(tmp_path, *filter(None, [option]), mcp_servers=[server], **in_file)
    assert settings.use_mcp_servers is used
    assert [s.name for s in settings.mcp_servers] == (["fs"] if used else [])


def test_the_time_to_start_an_mcp_server_comes_from_the_file(tmp_path: Path) -> None:
    assert _resolved(tmp_path)[1].mcp_start_timeout_s == 60
    assert _resolved(tmp_path, mcp_start_timeout_s=90)[1].mcp_start_timeout_s == 90


@pytest.mark.parametrize(
    "options",
    [
        ("--ask", "--approve-writes"),
        ("--ask", "--deny-all"),
        ("--approve-writes", "--deny-all"),
        ("--enable-run-python", "--no-run-python"),
        ("--no-mcp", "--with-mcp"),
    ],
)
def test_options_that_contradict_each_other_are_a_usage_error(options: tuple[str, str]) -> None:
    with pytest.raises(SystemExit) as stop:
        _parse(*options)
    assert stop.value.code == 2


ONE_RUN = {
    *("--stage", "--prompt", "--settings", "--save", "--save-as", "--overwrite", "--json", "--help"),
    *("--list-chats", "--export-chat", "--to", "--import-chat"),
}


def test_the_help_says_for_each_option_which_setting_keeps_it() -> None:
    known = to_json(SettingsStore(Path("none.json")).load())
    budgets = known["budgets"]
    assert isinstance(budgets, dict)
    fields = {*known, *budgets, "default_model"}
    help_text = build_parser(io.StringIO(), io.StringIO()).format_help()
    options = " ".join(help_text.partition("\noptions:\n")[2].partition("\napprovals:\n")[0].split())
    parts = re.split(r" (?=--[a-z][a-z-]+ )", f" {options}")
    said = {part.split()[0]: re.search(r"\(setting: (\w+)", part) for part in parts if part.startswith("--")}
    assert {name for name, setting in said.items() if setting is None} == ONE_RUN
    named = {setting.group(1) for setting in said.values() if setting is not None}
    assert named == {
        *("active_profile", "default_model", "use_mcp_servers", "max_tool_rounds"),
        *("stage_changes", "allow_python", "activity_log"),
    }
    assert named <= fields


def test_unreadable_settings_file_is_a_config_error(tmp_path: Path) -> None:
    file = tmp_path / "s.json"
    file.write_text(json.dumps([1, 2]), encoding="utf-8")
    with pytest.raises(ConfigError):
        resolve_settings(_parse("--settings", str(file)))
