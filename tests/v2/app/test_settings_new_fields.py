# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``app.settings``: how the fields of 2.2 are read, and the built-in profiles with ``profile_changes``."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import pytest

from orlandodorival.lm_chat.agent import ApprovalRule
from orlandodorival.lm_chat.app import settings as module
from orlandodorival.lm_chat.app.settings import (
    AppSettings,
    FileServerSettings,
    ProviderProfile,
    SettingsStore,
    StageChanges,
    default_settings,
)
from orlandodorival.lm_chat.providers import ProviderConfig, ProviderKind

KEY = "placeholder-key-0000"
V2: Mapping[str, object] = {"schema_version": 2}
V1: Mapping[str, object] = {
    "default_provider": "LM Studio",
    "providers": {"LM Studio": {"base_url": "http://localhost:1234/v1"}},
}


@pytest.fixture
def store(tmp_path: Path) -> SettingsStore:
    return SettingsStore(tmp_path / "settings.json")


def _load(store: SettingsStore, file: object) -> AppSettings:
    text = file if isinstance(file, str) else json.dumps(file)
    store.path.write_text(text, encoding="utf-8")
    return store.load()


def _custom(store: SettingsStore, **fields: object) -> ProviderProfile:
    """The profile of a file with one profile that has ``fields``."""
    profile = {"name": "Mine", "base_url": "http://localhost:1/v1", **fields}
    return _load(store, {**V2, "profiles": [profile]}).profile()


# The fields


@pytest.mark.parametrize("file", [V2, V1], ids=["v2", "v1"])
def test_a_file_without_the_new_fields_means_what_it_meant_in_2_1_and_python_is_on(
    store: SettingsStore, caplog: pytest.LogCaptureFixture, file: Mapping[str, object]
) -> None:
    """Python is the only one that is not as in 2.1 (LMCHAT-138)."""
    for settings in (default_settings(), _load(store, file)):
        assert settings.stage_changes is StageChanges.ASK
        assert settings.approval_without_window is ApprovalRule.DENY_ALL
        assert (settings.allow_python, settings.file_server) == (True, FileServerSettings(False, False))
        assert (settings.use_mcp_servers, settings.mcp_start_timeout_s, settings.save_history) == (
            *(True, 60.0),
            True,
        )
        assert (settings.profile().temperature, settings.profile().max_output_tokens) == (None, None)
    assert not caplog.records


@pytest.mark.parametrize("file", [V2, V1], ids=["v2", "v1"])
def test_each_new_field_is_read(
    store: SettingsStore, caplog: pytest.LogCaptureFixture, file: Mapping[str, object]
) -> None:
    usual = _load(store, file)
    fields: list[tuple[str, object, AppSettings]] = [
        ("stage_changes", "approve-writes", replace(usual, stage_changes=StageChanges.APPROVE_WRITES)),
        ("stage_changes", "deny-all", replace(usual, stage_changes=StageChanges.DENY_ALL)),
        ("stage_changes", "ask", usual),
        ("allow_python", True, usual),
        ("allow_python", False, replace(usual, allow_python=False)),
        ("use_mcp_servers", False, replace(usual, use_mcp_servers=False)),
        ("mcp_start_timeout_s", 7, replace(usual, mcp_start_timeout_s=7.0)),
        ("save_history", False, replace(usual, save_history=False)),
        ("file_server", None, usual),
        ("file_server", {"later": 1}, usual),
        ("file_server", {"allow_writes": True}, replace(usual, file_server=FileServerSettings(True, False))),
        ("file_server", {"save_on_exit": True}, replace(usual, file_server=FileServerSettings(False, True))),
    ]
    for name, value, expected in fields:
        assert _load(store, {**file, name: value}) == expected, (name, value)
    assert not caplog.records


ASKS = "settings: 'stage_changes' must be 'ask', 'approve-writes' or 'deny-all'; 'ask' is used"
SLOW = "settings: 'mcp_start_timeout_s' must be a number of seconds above 0, without quotes; 60 is used"


@pytest.mark.parametrize(
    ("field", "value", "warning"),
    [
        *[
            ("stage_changes", value, ASKS)
            for value in ("Approve-Writes", "approve-writes ", "approve_writes", "", True, 1, None, KEY)
        ],
        ("stage_changes", ["approve-writes"], ASKS),
        *[
            (
                "allow_python",
                value,
                "settings: 'allow_python' must be true or false, without quotes; it stays off",
            )
            for value in ("true", "false", 1, 0, None, [True], KEY)
        ],
        *[
            (
                "file_server",
                {"allow_writes": value},
                "settings: 'allow_writes' must be true or false, without quotes; it stays off",
            )
            for value in ("true", 1, None)
        ],
        (
            "file_server",
            {"save_on_exit": "true"},
            "settings: 'save_on_exit' must be true or false, without quotes; it stays off",
        ),
        (
            "file_server",
            True,
            "settings: 'file_server' is not an object; the MCP server for a file only reads it",
        ),
        *[
            (
                "save_history",
                value,
                "settings: 'save_history' must be true or false, without quotes; it stays on",
            )
            for value in ("false", 0, None)
        ],
        *[("mcp_start_timeout_s", value, SLOW) for value in ("30", 0, -1, True, None, [30])],
        pytest.param("mcp_start_timeout_s", 10**400, SLOW, id="huge"),
        pytest.param("mcp_start_timeout_s", float("inf"), SLOW, id="infinity"),
        pytest.param("mcp_start_timeout_s", float("nan"), SLOW, id="not a number"),
    ],
)
def test_what_is_not_valid_gives_no_permission_and_has_a_warning(
    store: SettingsStore, caplog: pytest.LogCaptureFixture, field: str, value: object, warning: str
) -> None:
    expected = default_settings()
    if field == "allow_python":  # it is on without the field, and a value that is not valid does not say so
        expected = replace(expected, allow_python=False)
    assert _load(store, {**V2, field: value}) == expected
    assert caplog.messages == [warning]  # it names the valid values, not the one of the file


@pytest.mark.parametrize("value", ["true", "false", 1, 0, None, [True], KEY], ids=repr)
def test_no_mcp_server_starts_with_a_switch_that_is_not_true_or_false(
    store: SettingsStore, caplog: pytest.LogCaptureFixture, value: object
) -> None:
    """They are programs (LMCHAT-126). Without the field they start, as before 2.2."""
    assert _load(store, {**V2, "use_mcp_servers": value}) == replace(
        default_settings(), use_mcp_servers=False
    )
    assert caplog.messages == [
        "settings: 'use_mcp_servers' must be true or false, without quotes; it stays off"
    ]


@pytest.mark.parametrize(
    ("fields", "expected", "warning"),
    [
        ('"allow_python": true, "allow_python": true', {"allow_python": True}, ""),
        *[
            (
                f'"allow_python": {first}, "allow_python": {last}',
                {"allow_python": False},
                "'allow_python' is in the file more than once; it stays off",
            )
            for first, last in (("false", "true"), ("true", "false"), ("true", "1"), ("null", "true"))
        ],
        ('"use_mcp_servers": true, "use_mcp_servers": true', {}, ""),
        (
            '"use_mcp_servers": false, "use_mcp_servers": true',
            {"use_mcp_servers": False},
            "'use_mcp_servers' is in the file more than once; it stays off",
        ),
        (
            '"stage_changes": "approve-writes", "stage_changes": "approve-writes"',
            {"stage_changes": StageChanges.APPROVE_WRITES},
            "",
        ),
        (
            '"stage_changes": "ask", "stage_changes": "approve-writes"',
            {},
            "'stage_changes' is in the file more than once; 'ask' is used",
        ),
        (
            '"stage_changes": "deny-all", "stage_changes": "approve-writes"',
            {"stage_changes": StageChanges.DENY_ALL},
            "'stage_changes' is in the file more than once; 'deny-all' is used",
        ),
        (
            '"stage_changes": null, "stage_changes": "approve-writes"',
            {},
            "'stage_changes' is in the file more than once; 'ask' is used",
        ),
        (
            '"file_server": {"allow_writes": true, "allow_writes": true}',
            {"file_server": FileServerSettings(allow_writes=True)},
            "",
        ),
        (
            '"file_server": {"allow_writes": false, "allow_writes": true}',
            {},
            "'allow_writes' is in the file more than once; it stays off",
        ),
        (
            '"file_server": {"allow_writes": true}, "file_server": {"allow_writes": true}',
            {"file_server": FileServerSettings(allow_writes=True)},
            "",
        ),
        (
            '"file_server": {}, "file_server": {"save_on_exit": true, "allow_writes": true}',
            {"file_server": FileServerSettings(save_on_exit=True)},
            "'file_server' is in the file more than once; its 'allow_writes' stays off",
        ),
        (
            '"file_server": {"allow_writes": true}, "file_server": 1',
            {},
            "'file_server' is in the file more than once; its 'allow_writes' stays off",
        ),
    ],
)
def test_a_permission_that_the_file_has_twice_counts_only_if_all_allow_the_same(
    store: SettingsStore,
    caplog: pytest.LogCaptureFixture,
    fields: str,
    expected: dict[str, object],
    warning: str,
) -> None:
    loaded = _load(store, f'{{"schema_version": 2, {fields}}}')
    for name in ("stage_changes", "allow_python", "use_mcp_servers", "file_server"):
        assert getattr(loaded, name) == expected.get(name, getattr(default_settings(), name)), name
    assert warning in caplog.text
    assert len(caplog.records) == bool(warning)


NEW, OLD = "allow_python", "allow_python_in_kit"
ON, OFF = True, False


@pytest.mark.parametrize("rest", [{}, V2, V1], ids=["nothing else", "v2", "v1"])
@pytest.mark.parametrize(
    ("fields", "offered", "warnings"),
    [
        # Neither one.
        ([], ON, 0),
        # The field of 2.2.
        ([(NEW, "true")], ON, 0),
        ([(NEW, "false")], OFF, 0),
        ([(NEW, '"true"')], OFF, 1),
        ([(NEW, "null")], OFF, 1),
        ([(NEW, "true"), (NEW, "true")], ON, 0),
        ([(NEW, "false"), (NEW, "true")], OFF, 1),
        ([(NEW, "true"), (NEW, "false")], OFF, 1),
        ([(NEW, "true"), (NEW, "1")], OFF, 1),
        # Only the one of 2.1.
        ([(OLD, "true")], ON, 0),
        ([(OLD, "false")], OFF, 0),
        ([(OLD, '"true"')], OFF, 1),
        ([(OLD, "1")], OFF, 1),
        ([(OLD, "null")], OFF, 1),
        ([(OLD, "true"), (OLD, "true")], OFF, 1),
        ([(OLD, "false"), (OLD, "true")], OFF, 1),
        ([(OLD, "true"), (OLD, "false")], OFF, 1),
        # Both: that of 2.2 decides, and the other one says nothing.
        ([(NEW, "true"), (OLD, "true")], ON, 0),
        ([(NEW, "true"), (OLD, "false")], ON, 0),
        ([(NEW, "true"), (OLD, '"no"')], ON, 0),
        ([(NEW, "true"), (OLD, "false"), (OLD, "true")], ON, 1),
        ([(NEW, "false"), (OLD, "true")], OFF, 0),
        ([(NEW, "false"), (OLD, "false")], OFF, 0),
        ([(NEW, "false"), (OLD, "true"), (OLD, "true")], OFF, 1),
        ([(NEW, '"true"'), (OLD, "true")], OFF, 1),
        ([(NEW, "null"), (OLD, "true")], OFF, 1),
        ([(NEW, "true"), (NEW, "true"), (OLD, "false")], ON, 0),
        ([(NEW, "true"), (NEW, "false"), (OLD, "true")], OFF, 1),
    ],
    ids=str,
)
def test_which_files_offer_python(
    store: SettingsStore,
    caplog: pytest.LogCaptureFixture,
    *,
    fields: list[tuple[str, str]],
    offered: bool,
    warnings: int,
    rest: Mapping[str, object],
) -> None:
    """In every host. The order of the two fields in the file does not matter."""
    others = [f"{json.dumps(name)}: {json.dumps(value)}" for name, value in rest.items()]
    for order in (fields, [*(f for f in fields if f[0] == OLD), *(f for f in fields if f[0] == NEW)]):
        caplog.clear()
        said = [f'"{name}": {value}' for name, value in order]
        settings = _load(store, f"{{{', '.join([*said, *others])}}}")
        assert settings.allow_python is offered
        assert len(caplog.records) == warnings, caplog.messages
        assert all("it stays off" in message for message in caplog.messages)
    store.path.unlink()
    assert store.load().allow_python  # and with no file it is on


def test_the_limits_of_a_profile_are_read(store: SettingsStore, caplog: pytest.LogCaptureFixture) -> None:
    usual = _custom(store)
    for temperature in (0, 0.7, 2):
        assert _custom(store, temperature=temperature) == replace(usual, temperature=float(temperature))
    assert _custom(store, max_output_tokens=4096) == replace(usual, max_output_tokens=4096)
    assert _custom(store, temperature=None, max_output_tokens=None) == usual
    assert not caplog.records


@pytest.mark.parametrize(
    ("field", "value", "must_be"),
    [
        *[
            ("temperature", value, "a number from 0 to 2")
            for value in (-0.1, 2.1, "0.5", True, [1], float("nan"), float("inf"))
        ],
        *[
            ("max_output_tokens", value, "a whole number above 0")
            for value in (0, -1, 100.5, "100", True, float("inf"))
        ],
    ],
    ids=repr,
)
def test_a_limit_of_a_profile_that_is_not_valid_is_left_out_with_a_warning(
    store: SettingsStore, caplog: pytest.LogCaptureFixture, field: str, value: object, must_be: str
) -> None:
    usual = _custom(store)
    assert _custom(store, **{field: value}) == usual  # the profile stays
    assert caplog.messages == [
        f"settings: '{field}' of profile 'Mine' skipped: it must be {must_be}, without quotes"
    ]


@pytest.mark.parametrize(
    "fields",
    [{"temperature": -1.0}, {"temperature": 2.5}, {"temperature": float("nan")}, {"max_output_tokens": 0}],
    ids=repr,
)
def test_a_profile_cannot_have_a_limit_that_is_not_valid(fields: dict[str, float]) -> None:
    (name,) = fields
    with pytest.raises(ValueError, match=f"^{name} must be "):
        ProviderProfile(
            "Mine",
            ProviderConfig(ProviderKind.OPENAI_COMPAT, "http://localhost:1/v1"),
            **fields,  # pyright: ignore[reportArgumentType]
        )


# The built-in profiles with changes


def test_profile_changes_change_add_and_take_out_built_in_profiles(
    store: SettingsStore, caplog: pytest.LogCaptureFixture
) -> None:
    usual = default_settings()
    settings = _load(
        store,
        {
            **V2,
            "active_profile": "Mine",
            "profile_changes": {
                "Mine": {"base_url": "http://gpu:8000/v1", "api_key": KEY},
                "OpenAI": {"default_model": "m", "temperature": 0.5, "later": 1},
                "Ollama": None,
                "Never there": None,
            },
        },
    )
    names = [profile.name for profile in usual.profiles if profile.name != "Ollama"]
    assert [profile.name for profile in settings.profiles] == [*names, "Mine"]
    assert settings.profile("OpenAI") == replace(usual.profile("OpenAI"), default_model="m", temperature=0.5)
    assert settings.profile("LM Studio") == usual.profile("LM Studio")
    mine = settings.profile()
    assert (mine.name, mine.config.base_url, mine.config.api_key) == ("Mine", "http://gpu:8000/v1", KEY)
    assert not caplog.records
    assert KEY not in repr(settings)


def test_a_built_in_profile_keeps_what_it_has_in_this_version(
    store: SettingsStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The user changed only the model. A later version knows a new address, and one more profile."""
    usual = default_settings()
    openai = usual.profile("OpenAI")
    moved = replace(openai, config=replace(openai.config, base_url="https://new.example/v2"))
    others = tuple(moved if profile == openai else profile for profile in usual.profiles)
    later = replace(usual, profiles=(*others, replace(openai, name="New")))
    monkeypatch.setattr(module, "default_settings", lambda: later)
    settings = _load(store, {**V2, "profile_changes": {"OpenAI": {"default_model": "m"}}})
    assert settings.profile("OpenAI") == replace(moved, default_model="m")
    assert settings.profile("New") == later.profile("New")


@pytest.mark.parametrize(
    ("changes", "gone", "warning"),
    [
        ({"OpenAI": {"base_url": KEY}}, "OpenAI", "provider profile 'OpenAI' skipped: base_url must be an"),
        (
            {"OpenAI": "m"},
            "OpenAI",
            "provider profile 'OpenAI' skipped: a provider profile must be an object",
        ),
        ({"Mine": {"default_model": "m"}}, "Mine", "provider profile 'Mine' skipped: base_url must be an"),
        ({" ": {"base_url": "http://h/v1"}}, " ", "provider profile '' skipped: a profile needs a name"),
        ([{"name": "OpenAI", "default_model": "m"}], "", "'profile_changes' skipped: it must be an object"),
        (
            {profile.name: None for profile in default_settings().profiles},
            "",
            "'profile_changes' leaves no provider profile; using the default profiles",
        ),
    ],
)
def test_a_profile_change_that_is_not_valid_has_a_warning(
    store: SettingsStore, caplog: pytest.LogCaptureFixture, changes: object, gone: str, warning: str
) -> None:
    """Such a profile is not there, as in ``profiles``: with the usual address, the key would go elsewhere."""
    settings = _load(store, {**V2, "profile_changes": changes})
    assert settings.profiles == tuple(p for p in default_settings().profiles if p.name != gone)
    (message,) = caplog.messages
    assert message.startswith(f"settings: {warning}")
    assert KEY not in message


def test_profile_changes_do_not_count_next_to_profiles(
    store: SettingsStore, caplog: pytest.LogCaptureFixture
) -> None:
    """``profiles`` means what it meant: all the profiles that there are."""
    mine = {"name": "Mine", "base_url": "http://localhost:1/v1"}
    settings = _load(store, {**V2, "profiles": [mine], "profile_changes": {"Other": mine, "Mine": None}})
    assert [profile.name for profile in settings.profiles] == ["Mine"]
    assert caplog.messages == [
        "settings: 'profile_changes' is not used, because the file has its own profiles"
    ]


@pytest.mark.parametrize(
    ("fields", "offered"),
    [
        ('"Allow_Python": false', OFF),
        ('"allow-python": false', OFF),
        ('"allow_python_in_Kit ": "no"', OFF),
        ('"allowPython": 0, "allow_python_in_kit": true', OFF),
        ('"enable_run_python": null', OFF),
        ('"alow_python": false', OFF),
        ('"allow_phyton": false', OFF),
        ('"python_enabled": false', OFF),
        ('"disable_python": true', OFF),
        ('"no_python": 1', OFF),
        ('"disable_python": false', ON),
        ('"enable_python": true', ON),
        ('"Allow_Python": true', ON),
        ('"Allow_Python": false, "allow_python": true', ON),
        ('"allow_writes": false, "my_notes": "no"', ON),
    ],
)
def test_a_no_to_python_with_a_mistake_in_its_name_is_a_no(
    store: SettingsStore, caplog: pytest.LogCaptureFixture, *, fields: str, offered: bool
) -> None:
    """Without the field Python is on, so the mistake would turn on what somebody wanted off."""
    assert _load(store, f'{{"schema_version": 2, {fields}}}').allow_python is offered
    assert ("it is read as a no to 'allow_python', so Python is off" in caplog.text) is not offered
