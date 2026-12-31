# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``app.settings_file``: the group ``file_server`` alone, as the MCP server for a USD file reads it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from orlandodorival.lm_chat.app.settings import SettingsStore
from orlandodorival.lm_chat.app.settings_file import FileServerInUse, FileServerSettings, read_file_server
from orlandodorival.lm_chat.domain.errors import ConfigError

KEY = "placeholder-key-0000"
OFF, WRITES = FileServerSettings(), FileServerSettings(allow_writes=True)
NOT_BOOL = "must be true or false, without quotes; it stays off"


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "settings.json"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("{}", OFF),
        ('{"file_server": null}', OFF),
        ('{"file_server": {}}', OFF),
        ('{"file_server": {"allow_writes": false, "later": 1}}', OFF),
        ('{"file_server": {"allow_writes": true}}', WRITES),
        ('\ufeff{"file_server": {"allow_writes": true}}', WRITES),
        ('{"schema_version": 3, "file_server": {"allow_writes": true}}', WRITES),
        ('{"providers": {}, "file_server": {"allow_writes": true}}', WRITES),
        ('{"file_server": {"save_on_exit": true}}', FileServerSettings(save_on_exit=True)),
        ('{"file_server": {"allow_writes": true, "allow_writes": true}}', WRITES),
        ('{"file_server": {"allow_writes": true}, "file_server": {"allow_writes": true}}', WRITES),
        # Not of this group, so not where it counts.
        ('{"allow_writes": true, "live_server": {"allow_writes": true}}', OFF),
    ],
)
def test_the_group_is_read_as_with_all_the_settings(
    path: Path, caplog: pytest.LogCaptureFixture, text: str, expected: FileServerSettings
) -> None:
    path.write_text(text, encoding="utf-8")
    assert read_file_server(path) == (expected, path)
    assert not caplog.records
    assert SettingsStore(path).load().file_server == expected


@pytest.mark.parametrize(
    ("text", "expected", "problem"),
    [
        *[
            (f'{{"file_server": {{"allow_writes": {value}}}}}', OFF, f"'allow_writes' {NOT_BOOL}")
            for value in ('"true"', "1", "null", "[true]", f'"{KEY}"')
        ],
        ('{"file_server": true}', OFF, "'file_server' is not an object"),
        ('{"file_server": [{"allow_writes": true}]}', OFF, "'file_server' is not an object"),
        ('{"file_server": {"allow_writes": true, "save_on_exit": 1}}', WRITES, f"'save_on_exit' {NOT_BOOL}"),
        (
            '{"file_server": {"allow_writes": 1, "save_on_exit": 1}}',
            OFF,
            f"'allow_writes' {NOT_BOOL}; 'save_on_exit' {NOT_BOOL}",
        ),
        (
            '{"file_server": {"allow_writes": false, "allow_writes": true}}',
            OFF,
            "'allow_writes' is in the file more than once; it stays off",
        ),
        (
            '{"file_server": {}, "file_server": {"allow_writes": true}}',
            OFF,
            "'file_server' is in the file more than once; its 'allow_writes' stays off",
        ),
    ],
)
def test_what_is_not_right_is_off_and_has_one_warning_with_the_file(
    path: Path, caplog: pytest.LogCaptureFixture, text: str, expected: FileServerSettings, problem: str
) -> None:
    path.write_text(text, encoding="utf-8")
    assert read_file_server(path) == (expected, path)
    (message,) = caplog.messages
    assert message.startswith(f"settings: {path}: {problem}")
    assert KEY not in message
    assert SettingsStore(path).load().file_server == expected


@pytest.mark.parametrize(
    ("content", "problem"),
    [
        (b"", "is not valid JSON (line 1, column 1)"),
        (b'{"file_server": {"allow_writes": true},\n}', "is not valid JSON (line "),
        (b'{"file_server": {"allow_writes": true}} {}', "is not valid JSON (line 1, column 41)"),
        (b'[{"file_server": {"allow_writes": true}}]', "does not hold a JSON object"),
        (b'{"file_server": {"allow_writes": true}, "x": "\xff"}', "is not UTF-8 text"),
        (
            b'{"x": ' + b"9" * 5000 + b', "file_server": {"allow_writes": true}}',
            "is not JSON this app can read",
        ),
    ],
    ids=["empty", "a comma too many", "two objects", "a list", "not UTF-8", "a huge number"],
)
def test_a_file_that_is_broken_allows_nothing_and_has_one_warning(
    path: Path, caplog: pytest.LogCaptureFixture, content: bytes, problem: str
) -> None:
    path.write_bytes(content)
    assert read_file_server(path) == (OFF, None)
    (message,) = caplog.messages
    assert message.startswith(f"{path} {problem}")
    with pytest.raises(ConfigError):
        SettingsStore(path).load()


def test_a_missing_comma_that_the_chat_forgives_allows_nothing_here(
    path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The chat reads this file. It is not valid JSON, and a permission needs a file that is."""
    path.write_text('{"file_server": {"allow_writes": true} "allow_python_in_kit": true}', encoding="utf-8")
    assert SettingsStore(path).load().file_server == WRITES
    caplog.clear()
    assert read_file_server(path) == (OFF, None)
    assert caplog.messages == [f"{path} is not valid JSON (line 1, column 40)"]


def test_the_rest_of_the_file_is_not_looked_at(path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """What is wrong there, the programs that use it say."""
    rest = {"profiles": [{"name": 1, "api_key": KEY}], "stage_changes": KEY, "allow_python": 1, "budgets": 2}
    path.write_text(json.dumps({**rest, "file_server": {"allow_writes": True}}), encoding="utf-8")
    assert read_file_server(path) == (WRITES, path)
    assert not caplog.records
    SettingsStore(path).load()
    assert len(caplog.records) > 2


def test_a_file_that_cannot_be_read_allows_nothing(path: Path, caplog: pytest.LogCaptureFixture) -> None:
    path.mkdir()
    assert read_file_server(path) == (OFF, None)
    (message,) = caplog.messages
    assert message.startswith(f"cannot read {path}: ")


def test_the_file_is_the_usual_one_or_the_one_that_the_user_names(
    _isolated_home: Path, path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    usual = _isolated_home / ".omni_lm_chat" / "settings.json"
    assert read_file_server() == (OFF, None)
    assert not caplog.records  # most people have none
    usual.parent.mkdir()
    usual.write_text('{"file_server": {"allow_writes": true}}', encoding="utf-8")
    assert read_file_server() == (WRITES, usual)
    assert read_file_server(Path("~/.omni_lm_chat/settings.json")) == (WRITES, usual)  # no shell in a client

    monkeypatch.setenv("LM_CHAT_SETTINGS_PATH", str(path))
    assert read_file_server() == read_file_server(path) == (OFF, None)
    assert caplog.messages == [f"settings: there is no file {path}; what 'file_server' can allow is off"] * 2
    path.write_text('{"file_server": {"save_on_exit": true}}', encoding="utf-8")
    assert read_file_server() == (FileServerSettings(save_on_exit=True), path)
    assert read_file_server(usual) == (WRITES, usual)


@pytest.mark.usefixtures("no_home")
def test_with_no_home_there_is_no_usual_file(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    assert read_file_server() == (OFF, None)
    assert not caplog.records  # a container needs no settings
    assert read_file_server(Path("~/settings.json")) == (OFF, None)
    monkeypatch.setenv("LM_CHAT_SETTINGS_PATH", "~/settings.json")
    assert read_file_server() == (OFF, None)
    assert [message.partition(" in ")[0] for message in caplog.messages] == [
        "settings: no home folder is known for '~'",
        "settings: LM_CHAT_SETTINGS_PATH: no home folder is known for '~'",
    ]


def _write(path: Path, *, allow_writes: object, save_on_exit: bool = False) -> None:
    group = {"allow_writes": allow_writes, "save_on_exit": save_on_exit}
    path.write_text(json.dumps({"file_server": group}), encoding="utf-8")


def test_a_server_that_runs_loses_a_permission_and_never_gains_one(path: Path) -> None:
    _write(path, allow_writes=True)
    in_use = FileServerInUse(path)
    assert (in_use.settings, in_use.look()) == (WRITES, WRITES)
    _write(path, allow_writes=1)  # not valid, so off
    assert in_use.look() == OFF
    _write(path, allow_writes=True, save_on_exit=True)
    assert in_use.look() == in_use.settings == FileServerSettings(allow_writes=False, save_on_exit=True)
    assert FileServerInUse(path).settings == FileServerSettings(allow_writes=True, save_on_exit=True)


def test_what_the_command_line_says_stays(path: Path) -> None:
    _write(path, allow_writes=False)
    in_use = FileServerInUse(path, allow_writes=True, save_on_exit=False)
    for on in (True, False):
        _write(path, allow_writes=on, save_on_exit=on)
        assert in_use.look() == WRITES
    path.unlink()
    assert in_use.look() == WRITES


def test_a_server_that_runs_goes_on_with_a_broken_file_and_says_so_once(
    path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write(path, allow_writes=True)
    in_use = FileServerInUse(path)
    path.write_text('{"file_server": ', encoding="utf-8")
    for _call in range(3):
        assert in_use.look() == WRITES
    assert [record.levelname for record in caplog.records] == ["WARNING"]
    _write(path, allow_writes=False)
    assert in_use.look() == OFF
