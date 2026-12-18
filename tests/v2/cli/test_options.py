# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``cli.options``: parsing and how the options select and adjust the settings."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from orlandodorival.lm_chat.app.settings import default_settings_path
from orlandodorival.lm_chat.cli.options import CliOptions, parse_args, profile_key, resolve_settings
from orlandodorival.lm_chat.cli.terminal import ApprovalPolicy
from orlandodorival.lm_chat.domain import ConfigError

from .helpers import write_settings


def _parse(*argv: str) -> CliOptions:
    return parse_args(["--stage", "s.usda", *argv], out=io.StringIO(), err=io.StringIO())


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
    )  # fmt: skip
    assert options.prompts == ("a", "b")
    assert (options.provider, options.model, options.max_rounds) == ("gemini", "m", 3)
    assert options.settings_path == Path("x.json")
    assert options.no_mcp
    assert options.approval is ApprovalPolicy.DENY_ALL
    assert options.enable_python
    assert options.save_as == Path("o.usda")
    assert options.json
    assert _parse("--approve-writes", "--save").approval is ApprovalPolicy.APPROVE_WRITES


@pytest.mark.parametrize(
    ("name", "key"),
    [("Claude API", "anthropic"), ("google", "gemini"), ("LM Studio", "lmstudio"), ("lm_studio", "lmstudio")],
)
def test_profile_key(name: str, key: str) -> None:
    assert profile_key(name) == key


def test_missing_settings_file_gives_the_builtin_profiles(tmp_path: Path) -> None:
    settings = resolve_settings(_parse("--settings", str(tmp_path / "none.json")))
    assert settings.profile().name == "LM Studio"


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


def test_unknown_provider_lists_the_choices(tmp_path: Path) -> None:
    file = write_settings(tmp_path / "s.json")
    with pytest.raises(ConfigError, match=r"unknown provider 'nope'; choose one of: .*Gemini.*Scripted"):
        resolve_settings(_parse("--settings", str(file), "--provider", "nope"))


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


def test_unreadable_settings_file_is_a_config_error(tmp_path: Path) -> None:
    file = tmp_path / "s.json"
    file.write_text(json.dumps([1, 2]), encoding="utf-8")
    with pytest.raises(ConfigError):
        resolve_settings(_parse("--settings", str(file)))
