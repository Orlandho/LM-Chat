# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``app.settings_panel``: the tabs, editing, Apply, and what asks for a second click (LMCHAT-128).

The controller, the settings file and the parsers of the command line and of the MCP server are the real ones.
``Widgets`` stands for omni.ui. Providers, keys and MCP servers have their own files.
"""

from __future__ import annotations

import argparse
import copy
import io
import json
from dataclasses import fields, replace
from pathlib import Path

import pytest

from orlandodorival.lm_chat.agent import ApprovalRule, StageChanges
from orlandodorival.lm_chat.app._panel_settings import PYTHON_RISK, SETTINGS, Setting
from orlandodorival.lm_chat.app.environment import (
    ACTIVITY_DETAIL_VARIABLE,
    ACTIVITY_LOG_VARIABLE,
    APPROVAL_VARIABLE,
    BASE_URL_VARIABLE,
    MODEL_VARIABLE,
    PROVIDER_VARIABLE,
    load_settings,
)
from orlandodorival.lm_chat.app.panel_state import Kind, Tab, Tone
from orlandodorival.lm_chat.app.settings import (
    SETTINGS_PATH_VARIABLE,
    AppSettings,
    ProviderProfile,
    SettingsStore,
    default_settings,
    to_json,
)
from orlandodorival.lm_chat.app.settings_panel import ONE_RUN
from orlandodorival.lm_chat.cli.options import build_parser as cli_parser
from orlandodorival.lm_chat.domain import JsonObject, JsonValue
from orlandodorival.lm_chat.mcp_server.main import build_parser as mcp_parser
from orlandodorival.lm_chat.providers import ProviderConfig

from .panel_support import Panel, Widgets

APPLIES = "Applies to the window, the command line and MCP."
SAVED = "Saved for the window, the command line and MCP."

# Another value for each setting: what the user does in the row, and what the file then has.
OTHER: dict[str, tuple[str | bool, JsonValue]] = {
    "profile.base_url": ("http://gpu:9000/v1", "http://gpu:9000/v1"),
    "profile.default_model": (" qwen ", "qwen"),
    "profile.temperature": ("0.35", 0.35),
    "profile.max_output_tokens": ("4000", 4000),
    "profile.context_window": ("32768", 32768),
    "profile.kind": ("anthropic", "anthropic"),
    "profile.api_key_env": ("MY_KEY, OTHER_KEY", ["MY_KEY", "OTHER_KEY"]),
    "profile.request_timeout_s": ("300", 300.0),
    "profile.connect_timeout_s": ("2.5", 2.5),
    "stage_changes": ("deny-all", "deny-all"),
    "allow_python": (False, False),
    "approval_without_window": ("approve-writes", "approve-writes"),
    "use_mcp_servers": (False, False),
    "live_server.enabled": (True, True),
    "live_server.port": ("5000", 5000),
    "file_server.allow_writes": (True, True),
    "file_server.save_on_exit": (True, True),
    "budgets.max_tool_rounds": ("12", 12),
    "budgets.max_calls_per_round": ("3", 3),
    "budgets.max_repairs": ("0", 0),
    "budgets.tool_timeout_s": ("30.5", 30.5),
    "budgets.approval_timeout_s": ("45", 45.0),
    "mcp_start_timeout_s": ("90", 90.0),
    "save_history": (False, False),
    "activity_log": ("json", "json"),
    "activity_detail": (True, True),
}


def _leaf(data: JsonObject, setting: Setting) -> JsonValue:
    """What ``to_json`` has for ``setting``."""
    if setting.of_profile:
        profiles = data["profiles"]
        assert isinstance(profiles, list)
        active = next(p for p in profiles if isinstance(p, dict) and p["name"] == data["active_profile"])
        return active.get(setting.path[-1])
    value: JsonValue = data
    for name in setting.path:
        assert isinstance(value, dict)
        value = value[name]
    return value


def _ids(setting: Setting) -> str:
    return setting.key


# ------------------------------------------------------------------ nothing is missing (item 10)

IN_THE_PANEL = {
    "--provider": "provider",
    "--model": "profile.default_model",
    "--no-mcp": "use_mcp_servers",
    "--with-mcp": "use_mcp_servers",
    "--max-rounds": "budgets.max_tool_rounds",
    "--ask": "stage_changes",
    "--approve-writes": "stage_changes",
    "--deny-all": "stage_changes",
    "--enable-run-python": "allow_python",
    "--no-run-python": "allow_python",
    "--activity-log": "activity_log",
    "--allow-writes": "file_server.allow_writes",
    "--read-only": "file_server.allow_writes",
    "--save-on-exit": "file_server.save_on_exit",
    "--no-save-on-exit": "file_server.save_on_exit",
}
OF_ONE_RUN = {
    "--help": "it only shows the help",
    "--stage": "the scene to open",
    "--prompt": "the question",
    "--settings": "which settings file is read: it cannot be in that file. The tab General shows its path",
    "--save": "it writes the scene that was opened",
    "--save-as": "where to save this scene",
    "--save-to": "where to save this scene",
    "--overwrite": "it allows this one save to replace a file",
    "--json": "who reads the output of this run",
    "--list-chats": "the chats, which are not settings: they have their own buttons in the window",
    "--export-chat": "as --list-chats",
    "--to": "as --list-chats",
    "--import-chat": "as --list-chats",
}
ELSEWHERE_IN_THE_PANEL = {
    "profiles": "provider",
    "active_profile": "provider",
    "mcp_servers": "server.new",
    "profile.name": "profile.name",
    "profile.config.api_key": "key",
    "profile.saved_key": "key",
    "allow_python_in_kit": "allow_python",  # one switch for both
}
NO_SETTING = {
    "skipped_mcp_servers": "what is wrong in the file; the tab General says it",
    "profile.config.extra_headers": "it is in no file",
}


def _options(parser: argparse.ArgumentParser) -> set[str]:
    return {option for action in parser._actions for option in action.option_strings if option[:2] == "--"}


def _fields() -> set[str]:
    """The names of all the fields, down to each value: ``budgets.max_repairs``, ``profile.config.kind``."""
    settings, names = default_settings(), set[str]()
    for field in fields(AppSettings):
        value: object = getattr(settings, field.name)
        inside = fields(value) if hasattr(value, "__dataclass_fields__") else ()  # type: ignore[arg-type]
        names |= {f"{field.name}.{inner.name}" for inner in inside} or {field.name}
    of_profile = {field.name for field in fields(ProviderProfile)} - {"config"}
    of_profile |= {f"config.{field.name}" for field in fields(ProviderConfig)}
    return names | {f"profile.{name}" for name in of_profile}


def test_every_option_and_every_field_is_in_the_panel_or_has_a_reason_not_to_be(tmp_path: Path) -> None:
    options = _options(cli_parser(io.StringIO(), io.StringIO())) | _options(mcp_parser())
    assert options == IN_THE_PANEL.keys() | OF_ONE_RUN.keys()
    assert not IN_THE_PANEL.keys() & OF_ONE_RUN.keys()

    listed = {f"{'profile.' if s.of_profile else ''}{'.'.join(s.path)}" for s in SETTINGS}
    assert _fields() == listed | ELSEWHERE_IN_THE_PANEL.keys() | NO_SETTING.keys()
    assert not listed & (ELSEWHERE_IN_THE_PANEL.keys() | NO_SETTING.keys())

    panel = Panel(tmp_path)
    shown = {row.key: tab for tab in Tab for row in panel.go(tab).state.rows}
    assert {s.key: s.tab for s in SETTINGS}.items() <= shown.items()
    assert {*IN_THE_PANEL.values(), *ELSEWHERE_IN_THE_PANEL.values()} <= shown.keys()
    assert panel.go(Tab.GENERAL).row("one_run").help == ONE_RUN
    assert not panel.file.exists()  # looking at it writes nothing


# ------------------------------------------------------------------ one field each


@pytest.mark.parametrize("setting", SETTINGS, ids=_ids)
def test_each_setting_writes_its_own_field_and_nothing_else(tmp_path: Path, setting: Setting) -> None:
    panel = Panel(tmp_path).go(setting.tab)
    before = to_json(default_settings())
    raw, wanted = OTHER[setting.key]
    row = panel.row(setting.key)
    assert (row.label, row.kind, row.risk) == (setting.label, setting.kind, setting.risk)
    assert row.value == row.saved != raw

    panel.set(setting.key, raw)
    if setting.risk and raw == setting.risky:
        panel.press("confirm")
    assert panel.row(setting.key).value == raw
    assert panel.row(setting.key).saved == row.saved
    assert not panel.file.exists()

    assert panel.apply() == SAVED
    after = to_json(panel.settings)
    assert _leaf(after, setting) == wanted
    expected = copy.deepcopy(before)
    target: JsonValue = expected
    if setting.of_profile:
        assert isinstance(expected["profiles"], list)
        target = expected["profiles"][0]
    else:
        for name in setting.path[:-1]:
            assert isinstance(target, dict)
            target = target[name]
    assert isinstance(target, dict)
    target[setting.path[-1]] = wanted
    assert after == expected
    row = panel.row(setting.key)
    assert row.value == row.saved == setting.show(setting.read(_target(panel.settings, setting)))
    assert "apply" not in panel.enabled
    path = ("profiles", "LM Studio", *setting.path) if setting.of_profile else setting.path
    assert (panel.clicked, panel.saves) == ([{path}], 1)


def _target(settings: AppSettings, setting: Setting) -> object:
    return settings.profile() if setting.of_profile else settings


@pytest.mark.parametrize(
    ("key", "typed", "valid"),
    [
        ("budgets.max_tool_rounds", "0", "a whole number, 1 or more"),
        ("budgets.max_tool_rounds", "8.5", "a whole number, 1 or more"),
        ("budgets.max_tool_rounds", "", "a whole number, 1 or more"),
        ("budgets.max_repairs", "-1", "a whole number, 0 or more"),
        ("budgets.tool_timeout_s", "0", "a number above 0, 600 at most"),
        ("budgets.tool_timeout_s", "601", "a number above 0, 600 at most"),
        ("budgets.tool_timeout_s", "nan", "a number above 0, 600 at most"),
        ("budgets.approval_timeout_s", "-3", "0, or a number above 0"),
        ("budgets.approval_timeout_s", "soon", "0, or a number above 0"),
        ("mcp_start_timeout_s", "inf", "a number above 0"),
        ("mcp_start_timeout_s", "1e999", "a number above 0"),
        ("live_server.port", "80", "0, or a whole number from 1024 to 65535"),
        ("live_server.port", "65536", "0, or a whole number from 1024 to 65535"),
        ("profile.temperature", "2.1", "a number from 0 to 2, or nothing"),
        ("profile.max_output_tokens", "0", "a whole number, 1 or more, or nothing"),
        ("profile.max_output_tokens", "9" * 5000, "a whole number, 1 or more, or nothing"),
        ("budgets.max_tool_rounds", "9" * 400, "a whole number, 1 or more"),
        ("profile.connect_timeout_s", "", "a number above 0"),
        ("profile.base_url", "localhost:1234", "an http:// or https:// address with a host"),
        ("profile.base_url", "", "an http:// or https:// address with a host"),
        ("profile.api_key_env", "sk-1234", "the name of a variable, such as OPENAI_API_KEY"),
    ],
    ids=lambda value: str(value)[:30],
)
def test_a_value_that_is_not_valid_is_not_saved_and_the_text_says_what_is(
    tmp_path: Path, key: str, typed: str, valid: str
) -> None:
    tab = next(setting.tab for setting in SETTINGS if setting.key == key)
    panel = Panel(tmp_path).go(tab)
    panel.set(key, typed)
    row = panel.row(key)
    assert row.valid.startswith(valid)
    assert valid in row.problem
    assert (row.value, row.enabled) == (typed, True)

    panel.go(Tab.GENERAL)
    message = panel.apply()
    assert message.startswith(f"Nothing was saved. {row.label}: ")
    assert valid in message
    assert (panel.state.tab, panel.state.tone) == (tab, Tone.BAD)  # where it can be corrected
    assert panel.row(key).value == typed
    assert not panel.file.exists()
    assert (panel.clicked, panel.saves) == ([], 0)

    raw, _wanted = OTHER[key]
    panel.set(key, raw)
    assert panel.row(key).problem == ""
    assert panel.apply() == SAVED


def test_a_field_can_be_unset_again(tmp_path: Path) -> None:
    profile: JsonObject = {"name": "P", "base_url": "http://h/v1", "temperature": 1, "max_output_tokens": 5}
    panel = Panel(tmp_path, {"profiles": [profile], "budgets": {"approval_timeout_s": 9}})
    assert panel.row("profile.temperature").value == "1"
    panel.set("profile.temperature", "")
    panel.go(Tab.LIMITS).set("budgets.approval_timeout_s", "0")
    assert panel.apply() == SAVED
    assert panel.saved["profiles"] == [{"name": "P", "base_url": "http://h/v1", "max_output_tokens": 5}]
    assert panel.saved["budgets"] == {"approval_timeout_s": None}


# ------------------------------------------------------------------ editing


def test_nothing_is_written_until_apply_and_discard_forgets_it(tmp_path: Path) -> None:
    panel = Panel(tmp_path, {"schema_version": 2, "later": 1}).go(Tab.LIMITS)
    before = panel.file.read_bytes()
    assert (panel.message, panel.enabled & {"apply", "discard"}) == (APPLIES, set())
    panel.set("budgets.max_repairs", "7")
    panel.go(Tab.GENERAL).set("save_history", False)
    panel.controller.leave()
    panel.controller.open()  # Back, and the gear again
    assert panel.row("save_history").value is False
    assert panel.go(Tab.LIMITS).row("budgets.max_repairs").value == "7"
    panel.press("discard")
    assert panel.row("budgets.max_repairs").value == "2"
    assert "apply" not in panel.enabled
    assert (panel.file.read_bytes(), panel.saves) == (before, 0)


def test_what_is_typed_back_is_no_change(tmp_path: Path) -> None:
    panel = Panel(tmp_path).go(Tab.LIMITS)
    panel.set("budgets.max_tool_rounds", "80")
    assert "apply" in panel.enabled
    panel.set("budgets.max_tool_rounds", "8")
    assert "apply" not in panel.enabled


def test_typing_keeps_the_widgets(tmp_path: Path) -> None:
    """The drawing makes new widgets when ``layout`` changes, and a new field has no cursor."""
    panel = Panel(tmp_path, {"profile_changes": {"OpenAI": {}}, "active_profile": "OpenAI"})
    texts = {
        "profile.base_url": "https://models.example/v2",
        "profile.name": "Anthropic 2",
        "profile.temperature": "1.x5",
        "key": "placeholder-key",
    }
    for key, text in texts.items():
        for end in range(len(text) + 1):
            before = panel.state
            panel.set(key, text[:end])
            assert panel.state.layout == before.layout
            assert panel.row(key).layout == next(row for row in before.rows if row.key == key).layout
    panel.go(Tab.PERMISSIONS)
    before = panel.state
    panel.set("stage_changes", "approve-writes")
    assert panel.state.layout == before.layout
    assert [
        row.key for row, old in zip(panel.state.rows, before.rows, strict=True) if row.layout != old.layout
    ]


def test_a_late_click_does_nothing(tmp_path: Path) -> None:
    panel = Panel(tmp_path, {"allow_python": False}).go(Tab.PERMISSIONS)
    panel.set("allow_python", True)
    panel.press("confirm")
    panel.press("apply")
    state = panel.state
    for button in ("confirm", "cancel", "apply", "discard", "nothing"):
        panel.controller.press(button)
    panel.controller.edit("budgets.max_repairs", "9")  # its tab is not on the screen
    assert panel.state is state
    assert panel.message == SAVED


def test_a_click_after_leaving_does_nothing(tmp_path: Path) -> None:
    file: JsonObject = {"allow_python": False}
    panel = Panel(tmp_path, file).go(Tab.PERMISSIONS)
    panel.set("stage_changes", "deny-all")
    panel.set("allow_python", True)
    panel.controller.leave()
    assert panel.question is None
    for button in ("confirm", "apply", "discard"):
        panel.controller.press(button)
    panel.controller.edit("allow_python", True)
    assert panel.saved == file
    panel.controller.open()
    assert (panel.row("stage_changes").value, panel.row("allow_python").value) == ("deny-all", False)
    assert panel.question is None


def test_a_window_that_cannot_draw_it_does_not_stop_a_click(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    panel = Panel(tmp_path).go(Tab.GENERAL)
    panel.view.broken = True
    panel.controller.edit("save_history", False)
    panel.controller.press("apply")
    assert panel.saved["save_history"] is False
    assert "could not show the settings" in caplog.text


# ------------------------------------------------------------------ variables


@pytest.mark.parametrize(
    ("name", "value", "key"),
    [
        (PROVIDER_VARIABLE, "ollama", "provider"),
        (BASE_URL_VARIABLE, "http://user:placeholder-pw@gw/v1", "profile.base_url"),
        (MODEL_VARIABLE, "env-model", "profile.default_model"),
        (APPROVAL_VARIABLE, "approve-writes", "approval_without_window"),
        (ACTIVITY_LOG_VARIABLE, "json", "activity_log"),
        (ACTIVITY_DETAIL_VARIABLE, "true", "activity_detail"),
    ],
)
def test_a_variable_that_wins_is_told_next_to_the_setting_and_never_written(
    tmp_path: Path, name: str, value: str, key: str
) -> None:
    environ = {name: value}
    panel = Panel(tmp_path, {"schema_version": 2}, environ=environ)
    notes = {row.key: row.note for tab in Tab for row in panel.go(tab).state.rows if row.note}
    text = f"The variable {name} is set and wins over this. A change here has no effect in this program."
    assert notes == {key: text}

    panel.go(Tab.LIMITS).set("budgets.max_repairs", "5")
    assert panel.apply() == SAVED
    assert panel.saved == {"schema_version": 2, "budgets": {"max_repairs": 5}}
    assert load_settings(panel.file, environ) != panel.settings  # it does win
    assert "placeholder-pw" not in panel.everything_shown()


def test_the_variables_of_a_provider_are_told_for_that_provider_only(tmp_path: Path) -> None:
    environ = {PROVIDER_VARIABLE: "claude", MODEL_VARIABLE: "env-model"}
    panel = Panel(tmp_path, environ=environ)
    assert panel.row("provider").value == "LM Studio"
    assert panel.row("profile.default_model").note == ""
    panel.set("provider", "Anthropic")
    assert MODEL_VARIABLE in panel.row("profile.default_model").note
    assert BASE_URL_VARIABLE not in panel.row("profile.base_url").note


def test_a_variable_that_is_not_valid_does_not_close_the_panel(tmp_path: Path) -> None:
    panel = Panel(tmp_path, environ={PROVIDER_VARIABLE: "nobody"})
    assert "LM_CHAT_PROVIDER: unknown provider 'nobody'" in panel.row("provider").note
    panel.set("profile.default_model", "m")
    assert panel.apply() == SAVED


# ------------------------------------------------------------------ what takes protection away


@pytest.mark.parametrize("setting", [setting for setting in SETTINGS if setting.risk], ids=_ids)
def test_less_protection_needs_a_second_click_and_more_needs_one(tmp_path: Path, setting: Setting) -> None:
    panel = Panel(tmp_path, {"allow_python": False}).go(setting.tab)
    safe, risky = panel.row(setting.key).value, setting.show(setting.risky)
    assert safe != risky

    panel.set(setting.key, risky)
    row = panel.question
    assert row is not None
    assert row.question is not None
    assert (row.key, row.question.text, row.value) == (setting.key, setting.risk, safe)
    assert panel.view.values[setting.key] == safe
    assert "apply" not in panel.enabled
    panel.press("cancel")
    assert (panel.question, panel.row(setting.key).value) == (None, safe)
    assert "apply" not in panel.enabled

    panel.set(setting.key, risky)
    panel.go(Tab.GENERAL).go(setting.tab)  # leaving the tab is not a yes
    assert (panel.question, panel.row(setting.key).value) == (None, safe)

    panel.set(setting.key, risky)
    panel.press("confirm")
    assert panel.row(setting.key).value == risky
    assert panel.apply() == SAVED
    assert setting.read(panel.settings) == setting.risky

    panel.set(setting.key, safe)
    assert panel.question is None
    assert panel.apply() == SAVED
    assert setting.read(panel.settings) != setting.risky


def test_the_risky_settings_are_these() -> None:
    assert {(s.key, s.risky) for s in SETTINGS if s.risk} == {
        ("stage_changes", StageChanges.APPROVE_WRITES),
        ("allow_python", True),
        ("file_server.allow_writes", True),
        ("approval_without_window", ApprovalRule.APPROVE_WRITES),
    }
    risk = next(s.risk for s in SETTINGS if s.key == "file_server.allow_writes")
    assert "every AI client that starts this server, on any scene" in risk


@pytest.mark.parametrize("file", [None, {}, {"allow_python": True}, {"allow_python_in_kit": True}])
def test_python_is_on_and_one_click_turns_it_off(tmp_path: Path, file: JsonObject | None) -> None:
    """As LM Chat comes. Then it takes two clicks to turn it on again."""
    panel = Panel(tmp_path, file).go(Tab.PERMISSIONS)
    row = panel.row("allow_python")
    assert (row.value, row.saved, row.note) == (True, True, "")
    assert "asks before each run" in row.help
    panel.set("allow_python", False)
    assert panel.question is None
    assert panel.apply() == SAVED
    assert (panel.settings.allow_python, panel.settings.allow_python_in_kit) == (False, False)
    assert panel.saved["allow_python"] is False

    panel.set("allow_python", True)
    question = panel.question
    assert question is not None
    assert question.question is not None
    assert (question.question.text, question.value) == (PYTHON_RISK, False)


@pytest.mark.parametrize("file", [{"allow_python_in_kit": False}, {"allow_python_in_kit": "yes"}])
def test_python_turned_on_in_a_file_that_said_no_in_2_1_is_on(tmp_path: Path, file: JsonObject) -> None:
    panel = Panel(tmp_path, file).go(Tab.GENERAL)
    panel.set("save_history", False)
    assert panel.apply() == SAVED
    assert panel.saved == {**file, "save_history": False}  # the no stays, and nothing is said over it
    row = panel.go(Tab.PERMISSIONS).row("allow_python")
    assert (row.value, row.saved) == (False, False)

    panel.set("allow_python", True)
    assert panel.question is not None
    panel.press("confirm")
    assert panel.apply() == SAVED
    assert panel.saved == {**file, "save_history": False, "allow_python": True}
    assert panel.settings.allow_python


def test_one_switch_for_both_fields_of_python(tmp_path: Path) -> None:
    panel = Panel(tmp_path, {"allow_python": False, "allow_python_in_kit": True}).go(Tab.PERMISSIONS)
    row = panel.row("allow_python")
    assert (row.value, row.saved) == (True, True)
    assert "in Omniverse only" in row.note
    panel.set("allow_python", False)
    assert panel.apply() == SAVED
    assert not panel.settings.allow_python_in_kit
    assert not panel.settings.allow_python
    panel.set("allow_python", True)
    panel.press("confirm")
    panel.apply()
    assert panel.saved["allow_python"] is True
    assert panel.saved["allow_python_in_kit"] is False
    assert panel.row("allow_python").note == ""


@pytest.mark.parametrize("more", [{}, {"allow_python": False}])
def test_off_and_on_again_makes_the_older_python_field_the_new_one(tmp_path: Path, more: JsonObject) -> None:
    """The older one alone decides for both, so without the new one in the file Python would be off."""
    panel = Panel(tmp_path, {"allow_python_in_kit": True, **more}).go(Tab.PERMISSIONS)
    panel.set("allow_python", False)
    panel.set("allow_python", True)
    panel.press("confirm")
    assert panel.apply() == SAVED
    assert panel.saved == {"allow_python": True, "allow_python_in_kit": False}
    assert panel.settings.allow_python


# ------------------------------------------------------------------ other programs


def test_what_another_program_changed_is_shown_and_not_overwritten(tmp_path: Path) -> None:
    panel = Panel(tmp_path, {"budgets": {"max_tool_rounds": 5}, "stage_changes": "ask"}).go(Tab.LIMITS)
    panel.set("budgets.max_tool_rounds", "20")
    panel.set("budgets.max_repairs", "6")
    theirs: JsonObject = {"budgets": {"max_tool_rounds": 9}, "stage_changes": "deny-all", "later": "x"}
    panel.write(theirs)

    message = panel.apply()
    assert message.startswith(
        'Nothing was saved: another program changed "Steps for each question" meanwhile.'
    )
    assert panel.saved == theirs
    assert (panel.clicked, panel.saves) == ([], 0)
    row = panel.row("budgets.max_tool_rounds")
    assert (row.value, row.saved) == ("9", "9")
    assert row.note == "Another program changed this meanwhile. You had: 20."
    assert panel.row("budgets.max_repairs").value == "6"  # nothing else of the user is lost

    panel.set("budgets.max_tool_rounds", "21")
    assert panel.row("budgets.max_tool_rounds").note == ""
    assert panel.apply() == SAVED
    assert panel.saved == {**theirs, "budgets": {"max_tool_rounds": 21, "max_repairs": 6}}
    assert panel.clicked == [{("budgets", "max_tool_rounds"), ("budgets", "max_repairs")}]


def test_a_change_of_another_program_in_another_field_does_not_matter(tmp_path: Path) -> None:
    panel = Panel(tmp_path, {"stage_changes": "ask"}).go(Tab.LIMITS)
    panel.set("budgets.max_repairs", "6")
    panel.write({"stage_changes": "deny-all", "budgets": {"max_tool_rounds": 3}, "use_mcp_servers": False})
    assert panel.apply() == SAVED
    assert panel.saved == {
        "stage_changes": "deny-all",
        "budgets": {"max_tool_rounds": 3, "max_repairs": 6},
        "use_mcp_servers": False,
    }
    assert panel.go(Tab.PERMISSIONS).row("stage_changes").value == "deny-all"
    assert panel.clicked == [{("budgets", "max_repairs")}]  # what the user decided, and no more


def test_opening_again_reads_the_file_and_keeps_what_was_not_applied(tmp_path: Path) -> None:
    panel = Panel(tmp_path, {}).go(Tab.PERMISSIONS)
    panel.set("stage_changes", "deny-all")
    panel.go(Tab.GENERAL).set("save_history", False)
    panel.controller.leave()
    panel.write({"stage_changes": "approve-writes", "activity_log": "json"})
    panel.controller.open()
    assert (panel.row("save_history").value, panel.row("activity_log").value) == (False, "json")
    row = panel.go(Tab.PERMISSIONS).row("stage_changes")
    assert row.value == "approve-writes"
    assert row.note.endswith("You had: Never change anything.")


def test_a_text_that_was_typed_back_does_not_hide_the_new_value_of_another_program(tmp_path: Path) -> None:
    panel = Panel(tmp_path, {"budgets": {"max_tool_rounds": 8}}).go(Tab.LIMITS)
    panel.set("budgets.max_tool_rounds", "80")
    panel.set("budgets.max_tool_rounds", "8")
    panel.controller.leave()
    panel.write({"budgets": {"max_tool_rounds": 20}})
    panel.controller.open()
    row = panel.row("budgets.max_tool_rounds")
    assert (row.value, row.saved) == ("20", "20")


@pytest.mark.parametrize("file", [{}, {"allow_python": False, "allow_python_in_kit": True}])
def test_python_does_not_stay_on_behind_a_click_that_turned_it_off(tmp_path: Path, file: JsonObject) -> None:
    """Another program turns on the field that was off when the user turned Python off."""
    panel = Panel(tmp_path, file).go(Tab.PERMISSIONS)
    panel.set("allow_python", False)
    theirs: JsonObject = {"allow_python_in_kit": True, "allow_python": True}
    panel.write(theirs)
    assert panel.apply().startswith('Nothing was saved: another program changed "Let the AI run Python"')
    assert panel.saved == theirs
    row = panel.row("allow_python")
    assert (row.value, row.note) == (True, "Another program changed this meanwhile. You had: off.")
    panel.set("allow_python", False)
    assert panel.apply() == SAVED
    assert panel.saved == {"allow_python_in_kit": False, "allow_python": False}


@pytest.mark.parametrize("broken", ['{"budgets": {"max_repairs": 1},\n oops}', "[]"])
def test_after_a_write_that_fails_nothing_typed_is_lost(tmp_path: Path, broken: str) -> None:
    panel = Panel(tmp_path, {"budgets": {"max_repairs": 1}}).go(Tab.LIMITS)
    panel.set("budgets.max_repairs", "4")
    panel.go(Tab.MODEL).set("key", "placeholder-key")
    panel.file.write_text(broken, encoding="utf-8")
    message = panel.apply()
    assert message.startswith("Nothing was saved: settings.json ")
    assert "Press Apply to try again" in message
    assert "oops" not in message
    assert panel.file.read_text(encoding="utf-8") == broken
    assert not panel.keys
    assert panel.row("key").typed

    panel.write({"later": 1, "budgets": {"max_repairs": 1}})
    assert panel.apply() == SAVED
    assert panel.saved == {"later": 1, "budgets": {"max_repairs": 4}}
    assert panel.keys


def test_a_file_that_cannot_be_read_when_the_panel_opens(tmp_path: Path) -> None:
    panel = Panel(tmp_path, is_open=False)
    panel.file.write_text('{"active_profile": \n}', encoding="utf-8")
    panel.controller.open()
    for tab in Tab:
        assert [row.key for row in panel.go(tab).state.rows] == ["file"]
        assert "The settings cannot be read: settings.json is not valid JSON" in panel.message
        assert not panel.state.buttons
    panel.write({"active_profile": "Ollama"})
    panel.press("read")
    assert panel.go(Tab.MODEL).row("provider").value == "Ollama"


@pytest.mark.usefixtures("no_home")
def test_a_user_with_no_home_folder_reads_why_there_are_no_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    from orlandodorival.lm_chat.app.settings_panel import SettingsController  # noqa: PLC0415 - no Panel here

    monkeypatch.delenv(SETTINGS_PATH_VARIABLE, raising=False)
    view = Widgets()
    controller = SettingsController(environ={})
    controller.bind_view(view)
    controller.open()
    assert "no home folder" in controller.state.message


def test_a_window_that_cannot_use_a_change_says_so(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    def refuse() -> None:
        raise RuntimeError("no graph")

    panel = Panel(tmp_path, on_saved=refuse).go(Tab.GENERAL)
    panel.set("save_history", False)
    assert panel.apply().startswith("Saved, but this window could not use it.")
    assert panel.saved == {"schema_version": 2, "save_history": False}
    assert "no graph" in caplog.text


# ------------------------------------------------------------------ the tab General, and "Restore this tab"


def test_the_file_and_what_is_wrong_in_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fields: JsonObject = {
        "allow_python": "yes",
        "mcp_servers": [{"name": "x"}],
        "stage_changes": "placeholder",
    }
    panel = Panel(tmp_path, fields).go(Tab.GENERAL)
    row = panel.row("settings_file")
    assert (row.kind, row.value, row.note) == (Kind.COPY, str(panel.file), "")
    wrong = panel.row("file_problems").help
    assert "'allow_python' must be true or false" in wrong
    assert "MCP server #1 'x' skipped" in wrong
    assert "placeholder" not in wrong
    monkeypatch.setenv(SETTINGS_PATH_VARIABLE, str(panel.file))
    assert SETTINGS_PATH_VARIABLE in panel.go(Tab.GENERAL).row("settings_file").note


MADE: JsonObject = {
    "schema_version": 2,
    "active_profile": "Mine",
    "profile_changes": {
        "Mine": {
            "kind": "openai_compat",
            "base_url": "http://mine/v1",
            "default_model": "m",
            "temperature": 1,
        },
        "Ollama": {"default_model": "o", "context_window": 9},
        "OpenAI": {"base_url": "https://gw.example/v1", "api_key": "placeholder-gw", "default_model": "x"},
        "Anthropic": {"api_key": "placeholder-an", "default_model": "c"},
    },
    "mcp_servers": [{"name": "files", "command": "c"}],
    **{key: OTHER[key][1] for key in OTHER if "." not in key},
    "live_server": {"enabled": True, "port": 5000},
    "file_server": {"allow_writes": True, "save_on_exit": True},
    "budgets": {"max_tool_rounds": 1, "max_calls_per_round": 1, "tool_timeout_s": 1, "approval_timeout_s": 1},
}


@pytest.mark.parametrize("tab", Tab)
def test_restore_a_tab_and_nothing_that_the_user_made(tmp_path: Path, tab: Tab) -> None:
    panel = Panel(tmp_path, MADE).go(tab)
    before = panel.settings
    panel.press("restore")
    assert panel.question is not None
    panel.press("cancel")
    assert "apply" not in panel.enabled
    panel.press("restore")
    panel.press("confirm")
    assert panel.settings == before
    assert panel.apply() == SAVED

    after, usual = panel.settings, default_settings()
    for setting in SETTINGS:
        if not setting.of_profile:
            expected = usual if setting.tab is tab else before
            assert setting.read(after) == setting.read(expected), setting.key
    assert after.mcp_servers == before.mcp_servers
    assert after.profile("Mine") == before.profile("Mine")
    if tab is not Tab.MODEL:
        assert (after.profiles, after.active_profile) == (before.profiles, before.active_profile)
        return
    assert after.active_profile == "LM Studio"
    assert after.profile("Ollama") == usual.profile("Ollama")
    assert after.profile("OpenAI") == before.profile("OpenAI")  # its key is for that server
    config = replace(usual.profile("Anthropic").config, api_key="placeholder-an")
    assert after.profile("Anthropic") == replace(usual.profile("Anthropic"), config=config)


@pytest.mark.parametrize("off", ["allow_python", "allow_python_in_kit"])
def test_restore_says_that_it_turns_python_on(tmp_path: Path, off: str) -> None:
    """LM Chat comes with Python, so that is the one restored value that takes protection away."""
    panel = Panel(tmp_path, {off: False}).go(Tab.PERMISSIONS)
    panel.press("restore")
    row = panel.question
    assert row is not None
    assert row.question is not None
    assert row.question.text.endswith(f'This turns on "Let the AI run Python". {PYTHON_RISK}')
    assert panel.row("allow_python").value is False
    panel.press("confirm")
    assert panel.apply() == SAVED
    assert panel.settings.allow_python


@pytest.mark.parametrize("tab", Tab)
def test_restore_names_no_risk_where_it_takes_no_protection_away(tmp_path: Path, tab: Tab) -> None:
    less: JsonObject = {
        "allow_python": True,
        "stage_changes": "approve-writes",
        "approval_without_window": "approve-writes",
        "file_server": {"allow_writes": True},
    }
    panel = Panel(tmp_path, less).go(tab)
    panel.press("restore")
    row = panel.question
    assert row is not None
    assert row.question is not None
    assert row.question.text.endswith("your MCP servers stay.")


def test_settings_of_version_1_stay_readable_for_version_1(tmp_path: Path) -> None:
    v1: JsonObject = {
        "default_provider": "claude",
        "execution_mode": "safe",
        "providers": {
            "Claude API": {"base_url": "https://api.anthropic.com/v1", "default_model": "c", "x": 1}
        },
    }
    panel = Panel(tmp_path, v1)
    assert panel.row("provider").value == "Claude API"
    panel.set("profile.default_model", "newer")
    assert panel.apply() == SAVED
    assert v1.items() <= panel.saved.items()
    assert SettingsStore(panel.file).load().profile().default_model == "newer"


def test_no_text_of_the_panel_is_for_a_wide_window_or_in_another_language() -> None:
    """The rows are drawn from 320 px of width: a label is a few words, and the buttons are short."""
    for setting in SETTINGS:
        assert 0 < len(setting.label) <= 40, setting.key
        assert len(setting.help) <= 110, setting.key
        assert setting.label.isascii()
        assert setting.help.isascii()
    assert json.dumps(ONE_RUN)
