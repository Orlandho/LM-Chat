# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What the MCP server for the open stage keeps on disk, and the lines to paste for its clients.

``app.settings`` (the field ``live_server``), ``app.live_token`` and ``app.live_setup``. The tests of the
server itself are in ``tests/v2/live_server``.
"""

from __future__ import annotations

import json
import logging
import shlex
import stat
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from orlandodorival.lm_chat.app._files import TAIL_BYTES
from orlandodorival.lm_chat.app.live_setup import HIDDEN_TOKEN, TOKEN_VARIABLE, setup_lines
from orlandodorival.lm_chat.app.live_token import TOKEN_FILE, TokenStore
from orlandodorival.lm_chat.app.settings import (
    LIVE_SERVER_PORT,
    LiveServerSettings,
    SettingsStore,
    default_settings,
    default_settings_path,
)
from orlandodorival.lm_chat.domain import ConfigError, JsonObject, JsonValue
from orlandodorival.lm_chat.live_server.security import Gatekeeper, new_token

URL = "http://127.0.0.1:28411/mcp"
ON, OFF = LiveServerSettings(enabled=True), LiveServerSettings()


@pytest.fixture
def store(tmp_path: Path) -> SettingsStore:
    return SettingsStore(tmp_path / "settings.json")


def write(store: SettingsStore, data: object) -> None:
    store.path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")


def written(store: SettingsStore) -> JsonObject:
    data: JsonObject = json.loads(store.path.read_text(encoding="utf-8"))
    return data


# ------------------------------------------------------------------------------- the settings


@pytest.mark.parametrize(
    ("field", "expected", "warned"),
    [
        ({}, OFF, ""),
        ({"enabled": True}, ON, ""),
        ({"enabled": True, "port": 4000, "later": 1}, LiveServerSettings(enabled=True, port=4000), ""),
        ({"enabled": "true"}, OFF, "'enabled' of 'live_server' must be true or false"),
        ({"enabled": 1, "port": 4000}, LiveServerSettings(enabled=False, port=4000), "must be true or false"),
        ({"enabled": True, "port": "4000"}, ON, "'port' of 'live_server' must be a whole number"),
        ({"enabled": True, "port": True}, ON, "must be a whole number"),
        (True, OFF, "'live_server' is not an object"),
        (None, OFF, ""),
    ],
)
def test_only_true_turns_it_on(
    store: SettingsStore, caplog: pytest.LogCaptureFixture, field: JsonValue, expected: object, warned: str
) -> None:
    write(store, {"schema_version": 2, "live_server": field})
    assert store.live_server() == expected
    assert warned in caplog.text
    assert store.load().live_server == expected
    assert ("live_server" in caplog.text) == bool(warned)


def test_it_is_off_without_a_file_and_in_files_from_before(store: SettingsStore) -> None:
    assert LIVE_SERVER_PORT == 28411  # in the documentation, and in what users gave to their clients
    assert store.live_server() == store.load().live_server == default_settings().live_server == OFF
    write(store, {"providers": {}, "default_provider": "x"})  # the format of v1
    assert store.live_server() == store.load().live_server == OFF


def test_save_keeps_it(store: SettingsStore) -> None:
    settings = replace(default_settings(), live_server=LiveServerSettings(enabled=True, port=5000))
    store.save(settings)
    assert store.load() == settings


def test_the_switch_makes_a_file_that_keeps_the_defaults(store: SettingsStore) -> None:
    assert store.switch_live_server(on=True) == ON
    assert written(store) == {"schema_version": 2, "live_server": {"enabled": True, "port": 28411}}
    assert store.load() == replace(default_settings(), live_server=ON)
    if sys.platform != "win32":
        assert stat.S_IMODE(store.path.stat().st_mode) == 0o600


def test_the_file_that_the_switch_makes_loads_without_a_warning(
    store: SettingsStore, caplog: pytest.LogCaptureFixture
) -> None:
    store.switch_live_server(on=True)
    store.load()
    assert not caplog.records


def test_the_switch_changes_nothing_else_of_the_file(store: SettingsStore) -> None:
    """Not even what this version does not know, a key, or the format of v1."""
    files: list[dict[str, object]] = [
        {
            "schema_version": 3,
            "later": {"a": [1, None]},
            "profiles": [{"name": "Mine", "base_url": "http://localhost:1/v1", "api_key": "placeholder"}],
            "live_server": {"port": 5000, "later": "x"},
            "allow_python_in_kit": True,
        },
        {"default_provider": "A", "providers": {"A": {"base_url": "http://localhost:1/v1"}}},
    ]
    for before in files:
        write(store, before)
        loaded = store.load()
        live = store.switch_live_server(on=True)
        after = written(store)
        kept = {"port": 5000, "later": "x"} if "later" in before else {"port": 28411}
        assert after.pop("live_server") == {**kept, "enabled": True}
        before.pop("live_server", None)
        assert after == before
        assert list(after) == list(before)
        assert store.load() == replace(loaded, live_server=live)
        store.switch_live_server(on=False)
        assert store.load().live_server == replace(live, enabled=False)


def test_the_switch_does_not_turn_python_on(store: SettingsStore) -> None:
    """The field twice is off. Writing only the last one back would turn it on."""
    write(store, '{"allow_python_in_kit": false, "allow_python_in_kit": true, "schema_version": 2}')
    assert store.load().allow_python_in_kit is False
    store.switch_live_server(on=True)
    assert store.load().allow_python_in_kit is False
    assert written(store)["allow_python_in_kit"] is False


def test_the_switch_works_in_a_file_with_the_usual_comma_missing(store: SettingsStore) -> None:
    write(store, '{"allow_python_in_kit": true "schema_version": 2}')
    store.switch_live_server(on=True)
    assert (store.load().allow_python_in_kit, store.load().live_server) == (True, ON)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows makes links only for an administrator")
@pytest.mark.parametrize("exists", [True, False])
def test_the_switch_writes_the_file_that_a_link_leads_to(store: SettingsStore, exists: bool) -> None:
    """Who keeps the settings in another folder, such as a repository, has a link here."""
    real = store.path.parent / "repository" / "lm_chat.json"
    real.parent.mkdir()
    if exists:
        real.write_text('{"schema_version": 2, "active_profile": "Ollama"}', encoding="utf-8")
    store.path.symlink_to(Path("repository", "lm_chat.json"))
    store.switch_live_server(on=True)
    assert store.path.is_symlink()
    assert json.loads(real.read_text(encoding="utf-8"))["live_server"]["enabled"] is True
    assert (store.load().live_server, store.load().active_profile) == (
        ON,
        "Ollama" if exists else "LM Studio",
    )
    assert [path.name for path in real.parent.iterdir()] == [real.name]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows makes links only for an administrator")
@pytest.mark.parametrize("target", ["not_connected/lm_chat.json", "settings.json"], ids=["no folder", "loop"])
def test_the_switch_does_not_make_the_folder_that_a_link_leads_to(store: SettingsStore, target: str) -> None:
    """It can be on a disk that is not connected: its file would still say the old choice."""
    store.path.symlink_to(target)
    with pytest.raises(ConfigError):
        store.switch_live_server(on=True)
    assert store.path.is_symlink()
    assert not (store.path.parent / "not_connected").exists()


@pytest.mark.parametrize("content", ["{", "[]", '{"a": tru}'])
def test_the_switch_leaves_a_damaged_file_alone(store: SettingsStore, content: str) -> None:
    write(store, content)
    with pytest.raises(ConfigError):
        store.switch_live_server(on=True)
    assert store.path.read_text(encoding="utf-8") == content


def test_the_switch_does_not_undo_what_another_program_wrote_meanwhile(
    store: SettingsStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(store, {"schema_version": 2})
    loads = json.loads

    def slow_loads(*args: object, **kwargs: object) -> object:
        monkeypatch.setattr(json, "loads", loads)
        write(store, {"schema_version": 2, "active_profile": "new"})  # right after the file was read
        return loads(*args, **kwargs)  # pyright: ignore

    monkeypatch.setattr(json, "loads", slow_loads)
    with pytest.raises(ConfigError, match="changed by another program"):
        store.switch_live_server(on=True)
    assert written(store) == {"schema_version": 2, "active_profile": "new"}


def test_the_switch_sees_a_change_of_the_same_size_at_the_start_of_a_long_file(
    store: SettingsStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new key is as long as the old one, and not in the end that ``FileEnd.of`` holds."""

    def content(key: str) -> dict[str, object]:
        profile = {"name": "Mine", "base_url": "http://localhost:1/v1", "api_key": key}
        return {"schema_version": 2, "profiles": [profile], "later": "x" * 2 * TAIL_BYTES}

    write(store, content("placeholder-1"))
    loads = json.loads

    def slow_loads(*args: object, **kwargs: object) -> object:
        monkeypatch.setattr(json, "loads", loads)
        write(store, content("placeholder-2"))
        return loads(*args, **kwargs)  # pyright: ignore

    monkeypatch.setattr(json, "loads", slow_loads)
    with pytest.raises(ConfigError, match="changed by another program"):
        store.switch_live_server(on=True)
    assert written(store) == content("placeholder-2")


def test_the_switch_keeps_a_file_that_is_gone_for_a_moment(
    store: SettingsStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A program can move the old file away to write the new one. The settings must not go with it."""
    write(store, {"schema_version": 2, "active_profile": "mine"})
    read_bytes, reads = Path.read_bytes, 0

    def only_once(path: Path) -> bytes:
        nonlocal reads
        reads += 1
        if reads > 1:
            raise FileNotFoundError(path)
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", only_once)
    store.switch_live_server(on=True)
    assert written(store)["active_profile"] == "mine"


# ------------------------------------------------------------------------------- the token


def test_the_token_is_made_once_and_only_for_its_owner(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    store = TokenStore(tmp_path / "new" / TOKEN_FILE)
    assert store.read() is None
    token = store.read_or_make()
    Gatekeeper(token)  # it takes it
    assert TokenStore(tmp_path / "new" / TOKEN_FILE).read_or_make() == store.read() == token
    if sys.platform != "win32":
        assert stat.S_IMODE((tmp_path / "new" / TOKEN_FILE).stat().st_mode) == 0o600
        assert stat.S_IMODE((tmp_path / "new").stat().st_mode) == 0o700
    renewed = store.renew()
    assert renewed != token
    assert store.read() == renewed
    assert token not in caplog.text + repr(vars(store))
    assert renewed not in caplog.text + repr(vars(store))


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no such permissions")
@pytest.mark.parametrize("mode", [0o644, 0o640, 0o602])
def test_a_token_that_others_could_read_is_not_used(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, mode: int
) -> None:
    path = tmp_path / TOKEN_FILE
    store = TokenStore(path)
    token = store.read_or_make()
    path.chmod(mode)
    renewed = store.read_or_make()
    assert renewed != token
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert store.read_or_make() == renewed
    assert "could read" in caplog.text
    assert token not in caplog.text


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no such permissions")
def test_a_disk_without_permissions_keeps_its_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """There every file is open to all, whatever is asked. A new token at each start would help nobody."""
    path = tmp_path / TOKEN_FILE
    token = TokenStore(path).read_or_make()
    path.chmod(0o777)

    def ignored(_path: Path, _mode: int) -> None:
        pass

    monkeypatch.setattr(Path, "chmod", ignored)
    assert TokenStore(path).read_or_make() == token


def test_the_token_is_next_to_the_settings_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    token = TokenStore().read_or_make()
    assert json.loads(default_settings_path().with_name(TOKEN_FILE).read_text("utf-8")) == {"token": token}
    monkeypatch.setenv("LM_CHAT_SETTINGS_PATH", str(tmp_path / "other" / "mine.json"))
    TokenStore().read_or_make()
    assert (tmp_path / "other" / TOKEN_FILE).is_file()


# ------------------------------------------------------------------------------- the lines


@pytest.mark.parametrize("windows", [True, False])
def test_the_lines_to_paste(windows: bool) -> None:
    token = new_token()
    lines = setup_lines(URL, token, windows=windows)
    assert shlex.split(lines.claude_code) == [
        *("claude", "mcp", "add", "--transport", "http", "lm-chat-live", URL),
        *("--header", f"Authorization: Bearer {token}"),
    ]
    assert shlex.split(lines.codex) == [
        *("codex", "mcp", "add", "lm-chat-live", "--url", URL),
        *("--bearer-token-env-var", TOKEN_VARIABLE),
    ]
    if windows:
        assert shlex.split(lines.codex_token) == ["setx", TOKEN_VARIABLE, token]
    else:
        assert shlex.split(lines.codex_token) == ["export", f"{TOKEN_VARIABLE}={token}"]
    assert token not in repr(lines)


def test_a_hidden_token_leaves_a_line_that_cannot_work_by_accident() -> None:
    lines = setup_lines(URL, None, windows=True)
    assert f"Bearer {HIDDEN_TOKEN}" in lines.claude_code
    assert HIDDEN_TOKEN in lines.codex_token
    with pytest.raises(Exception, match="only letters"):
        Gatekeeper(HIDDEN_TOKEN + "x" * 32)
