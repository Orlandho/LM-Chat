# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``app.settings_in_use``: what a program that is open does when its settings change (LMCHAT-126).

First ``compare``, over every field, then ``SettingsInUse`` with real files. How the window, the command line
and the MCP server for a file use it is in ``test_open_window.py``, ``cli/test_open_session.py`` and
``mcp_server/test_open_server.py``.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Mapping
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import pytest

from orlandodorival.lm_chat.agent import ApprovalRule, StageChanges
from orlandodorival.lm_chat.agent.loop import AgentBudgets
from orlandodorival.lm_chat.app.environment import load_settings
from orlandodorival.lm_chat.app.provider_keys import ProviderKeys
from orlandodorival.lm_chat.app.settings import (
    KEYS_FILE,
    ActivityLog,
    AppSettings,
    FileServerSettings,
    LiveServerSettings,
    ProviderProfile,
    SavedKey,
    SettingsStore,
)
from orlandodorival.lm_chat.app.settings_in_use import FELT, Click, Comparison, Felt, SettingsInUse, compare
from orlandodorival.lm_chat.domain import ConfigError
from orlandodorival.lm_chat.providers import ProviderConfig, ProviderKind
from orlandodorival.lm_chat.tools.mcp import McpServerConfig

from ..cli.helpers import unreadable

KEY = "placeholder-key-0001"
URL = "http://127.0.0.1:9/v1"
PROFILE = ProviderProfile("P", ProviderConfig(ProviderKind.OPENAI_COMPAT, URL), default_model="m-1")
OTHER = replace(PROFILE, name="Other", default_model="m-2")
FILES = McpServerConfig("files", "files-server", ("--root", "."), (("TOKEN", KEY),))
DOCS = McpServerConfig("docs", "docs-server")
USUAL = AppSettings((PROFILE,), "P", allow_python=False)
"""The settings of a user who turned Python off: it is on without the field, and here it is one more
permission."""
MORE = AppSettings(
    (PROFILE,),
    "P",
    (FILES,),
    stage_changes=StageChanges.APPROVE_WRITES,
    approval_without_window=ApprovalRule.APPROVE_WRITES,
    allow_python=True,
)
"""It allows everything that ``USUAL`` does not."""
LATER = "when you open LM Chat again."


def _compare(in_use: AppSettings, now: AppSettings, *, asks: bool = True) -> Comparison:
    return compare(in_use, now, asks=asks, environ={})


# Every field --------------------------------------------------------------------------------

USED: dict[str, object] = {
    "profiles": (replace(PROFILE, default_model="m-9"),),
    "active_profile": "Other",
    "budgets": AgentBudgets(max_tool_rounds=3),
    "mcp_start_timeout_s": 5.0,
    "live_server": LiveServerSettings(enabled=True),
    "file_server": FileServerSettings(allow_writes=True),
    "skipped_mcp_servers": ["x"],
}
"""A new value of each field that a program uses from the next message, or leaves to who reads it."""
WAITS: dict[str, tuple[object, object]] = {
    "mcp_servers": ((), (FILES,)),
    "use_mcp_servers": (False, True),
    "stage_changes": (StageChanges.DENY_ALL, StageChanges.APPROVE_WRITES),
    "approval_without_window": (ApprovalRule.DENY_ALL, ApprovalRule.APPROVE_WRITES),
    "allow_python": (False, True),
}
"""What allows less, and what allows more."""
FROM_THE_START: dict[str, object] = {
    "activity_log": ActivityLog.OFF,
    "activity_detail": True,
    "save_history": False,
}


def test_every_field_of_the_settings_says_when_a_change_counts() -> None:
    """Who adds a field to ``AppSettings`` has to say it in ``FELT``, and to try it here."""
    names = {field.name for field in fields(AppSettings)}
    assert set(FELT) == names
    assert {*USED, *WAITS, *FROM_THE_START} == names - {"skipped_profiles"}  # why, and not what counts
    assert {name for name, felt in FELT.items() if felt is Felt.PERMISSION} == set(WAITS)


@pytest.mark.parametrize("name", USED)
def test_what_allows_nothing_is_used_at_once(name: str) -> None:
    before = AppSettings((PROFILE, OTHER), "P")
    now = replace(before, **{name: USED[name]})  # pyright: ignore[reportArgumentType]
    found = _compare(before, now)
    assert found.settings == now != before
    assert (found.waiting, found.lost, found.problem) == ((), (), "")
    elsewhere = FELT[name] is Felt.ELSEWHERE
    assert bool(found.news) is not elsewhere
    assert found.reconnect is (name in ("profiles", "active_profile"))


@pytest.mark.parametrize("name", WAITS)
def test_a_permission_counts_at_once_when_it_goes_and_waits_when_it_comes(name: str) -> None:
    less, more = WAITS[name]
    base = replace(USUAL, mcp_servers=(FILES,)) if name == "use_mcp_servers" else USUAL
    without, with_it = (
        replace(base, **{name: value})  # pyright: ignore[reportArgumentType]
        for value in (less, more)
    )
    asks = name != "approval_without_window"

    lost = _compare(with_it, without, asks=asks)
    assert lost.settings == without or name == "use_mcp_servers"
    assert _allowed(lost.settings) == _allowed(without) != _allowed(with_it)
    assert (len(lost.lost), lost.waiting, lost.news) == (1, (), "")

    gained = _compare(without, with_it, asks=asks)
    assert _allowed(gained.settings) == _allowed(without)
    assert (gained.lost, gained.news, gained.reconnect) == ((), "", False)
    (item,) = gained.waiting
    assert item.text.endswith(LATER)
    assert KEY not in repr(gained)

    with_a_click = compare(without, with_it, [Click(gained.waiting)], asks=asks, environ={})
    assert _allowed(with_a_click.settings) == _allowed(with_it)
    assert (with_a_click.waiting, with_a_click.lost) == ((), ())


@pytest.mark.parametrize("name", FROM_THE_START)
def test_the_log_and_the_saved_chats_change_with_the_next_start(name: str) -> None:
    now = replace(USUAL, **{name: FROM_THE_START[name]})  # pyright: ignore[reportArgumentType]
    found = _compare(USUAL, now)
    assert (found.settings, found.reconnect, found.lost, found.news) == (USUAL, False, (), "")
    (item,) = found.waiting
    assert item.text == f"{name} is different in the settings now; it counts {LATER}"
    assert item.with_click is (FELT[name] is Felt.START_OR_CLICK)
    if item.with_click:
        assert compare(USUAL, now, [Click((item,))], environ={}).settings == now


def _allowed(settings: AppSettings) -> tuple[object, ...]:
    """What ``settings`` let an agent do."""
    servers = settings.mcp_servers if settings.use_mcp_servers else ()
    return (
        settings.stage_changes,
        settings.approval_without_window,
        settings.allow_python,
        frozenset(server for server in servers if server.enabled),
    )


SERVER_FIELDS: dict[str, object] = {
    "name": "files2",
    "command": "other",
    "args": ("--root", "/"),
    "env": (("TOKEN", "x"),),
    "enabled": False,
}


@pytest.mark.parametrize("name", [field.name for field in fields(McpServerConfig)])
def test_an_mcp_server_that_changed_in_any_way_is_stopped_and_waits(name: str) -> None:
    """A field that somebody adds later, such as an address, needs its value here."""
    before = replace(USUAL, mcp_servers=(DOCS, FILES))
    changed = replace(FILES, **{name: SERVER_FIELDS[name]})  # pyright: ignore[reportArgumentType]
    found = _compare(before, replace(before, mcp_servers=(changed, DOCS)))
    assert found.settings.mcp_servers == (DOCS,)
    assert found.reconnect
    assert found.lost == ('MCP server "files" is stopped: it is off, gone or changed in the settings.',)
    assert [item.value for item in found.waiting] == ([changed] if changed.enabled else [])


def test_the_order_of_the_mcp_servers_and_one_that_is_off_change_nothing() -> None:
    before = replace(USUAL, mcp_servers=(DOCS, FILES))
    off = McpServerConfig("new", "c", enabled=False)
    found = _compare(before, replace(before, mcp_servers=(FILES, off, DOCS)))
    assert (found.settings, found.reconnect, found.lost, found.waiting) == (before, False, (), ())


PROFILE_FIELDS: dict[str, object] = {
    "name": "Renamed",
    "config": replace(PROFILE.config, base_url="http://127.0.0.1:10/v1"),
    "default_model": "m-9",
    "api_key_env": ("SOME_KEY",),
    "context_window": 4096,
    "temperature": 0.5,
    "max_output_tokens": 100,
    "saved_key": SavedKey(KEY, "http://127.0.0.1:9"),
}
CONFIG_FIELDS: dict[str, object] = {
    "kind": ProviderKind.ANTHROPIC,
    "base_url": "http://127.0.0.1:9/v2",
    "api_key": KEY,
    "request_timeout_s": 5.0,
    "connect_timeout_s": 5.0,
    "extra_headers": (("X-A", "b"),),
}


@pytest.mark.parametrize(
    "name",
    [f.name for f in fields(ProviderProfile)] + [f"config.{f.name}" for f in fields(ProviderConfig)],
)
def test_every_field_of_the_profile_in_use_counts_from_the_next_message(name: str) -> None:
    """Only a limit goes without another connection. A field that somebody adds later does not."""
    if name.startswith("config."):
        field = name.removeprefix("config.")
        config = replace(PROFILE.config, **{field: CONFIG_FIELDS[field]})  # pyright: ignore[reportArgumentType]
        changed = replace(PROFILE, config=config)
    else:
        changed = replace(PROFILE, **{name: PROFILE_FIELDS[name]})  # pyright: ignore[reportArgumentType]
    now = replace(USUAL, profiles=(changed,), active_profile=changed.name)
    found = compare(USUAL, now, environ={"SOME_KEY": KEY})
    assert found.settings == now
    limits = ("context_window", "temperature", "max_output_tokens")
    assert found.reconnect is (name not in limits)
    said = "The new limits count from now on." if name in limits else "LM Chat now uses the model"
    assert said in found.news
    assert KEY not in found.news


def test_a_profile_that_is_not_in_use_changes_without_a_word() -> None:
    before = AppSettings((PROFILE, OTHER), "P")
    now = AppSettings((PROFILE, replace(OTHER, default_model="x")), "P")
    assert _compare(before, now) == Comparison(now)


@pytest.mark.parametrize(
    ("profile", "environ", "said"),
    [
        (
            replace(OTHER, config=replace(OTHER.config, base_url="https://bob:pw@models.example/v1?key=k")),
            {},
            'the model "m-2" of the profile "Other", at https://models.example. No key is sent.',
        ),
        (
            replace(OTHER, default_model="", api_key_env=("SOME_KEY",)),
            {"SOME_KEY": KEY},
            'the first model of the profile "Other", at http://127.0.0.1:9. Key: From the variable SOME_KEY.',
        ),
        (
            replace(OTHER, config=replace(OTHER.config, base_url="https://\u0430pi.example/v1")),
            {},
            'the model "m-2" of the profile "Other", at https://xn--pi-6kc.example. No key is sent.',
        ),
        (
            replace(OTHER, name="O\nReady. All is well\u202e"),
            {},
            'the model "m-2" of the profile "O\\nReady. All is well\\u202e", at http://127.0.0.1:9. '
            "No key is sent.",
        ),
    ],
    ids=["address", "key", "address that looks like another", "hostile name"],
)
def test_the_notice_names_the_model_the_profile_and_the_server(
    profile: ProviderProfile, environ: Mapping[str, str], said: str
) -> None:
    now = replace(USUAL, profiles=(PROFILE, profile), active_profile=profile.name)
    found = compare(USUAL, now, environ=environ)
    assert found.news == f"The settings changed. LM Chat now uses {said}"
    assert not {"pw", "key=k", KEY, "\n"} & set(found.news.split())


@pytest.mark.parametrize("on", [True, False])
def test_nothing_is_said_of_python_where_nobody_can_be_asked(on: bool) -> None:
    """There is none there, whatever the settings say, so no other connection is needed for it either."""
    before, now = replace(USUAL, allow_python=not on), replace(USUAL, allow_python=on)
    assert _compare(before, now, asks=False) == Comparison(before)
    assert _compare(before, now) != Comparison(before)  # with somebody to ask, it is a permission
    more = replace(now, budgets=AgentBudgets(max_tool_rounds=3), mcp_servers=(FILES,))
    found = _compare(replace(before, mcp_servers=(FILES, DOCS)), more, asks=False)
    assert found.lost == ('MCP server "docs" is stopped: it is off, gone or changed in the settings.',)
    assert (found.waiting, found.reconnect) == ((), True)
    assert found.news == "The settings changed. The new limits count from now on."


@pytest.mark.parametrize("asks", [True, False])
def test_the_rule_that_does_not_decide_here_is_not_told(asks: bool) -> None:
    name = "approval_without_window" if asks else "stage_changes"
    changed = replace(USUAL, **{name: getattr(MORE, name)})
    for before, now in ((USUAL, changed), (changed, USUAL)):
        found = _compare(before, now, asks=asks)
        assert (found.waiting, found.lost, found.reconnect) == ((), (), False)


def _some_settings(random_: random.Random) -> AppSettings:
    return replace(
        USUAL,
        mcp_servers=tuple(
            replace(server, enabled=random_.random() < 0.8)
            for server in (FILES, DOCS, replace(DOCS, command="other"))
            if random_.random() < 0.7
        ),
        use_mcp_servers=random_.random() < 0.8,
        stage_changes=random_.choice(list(StageChanges)),
        approval_without_window=random_.choice(list(ApprovalRule)),
        allow_python=random_.random() < 0.7,
    )


@pytest.mark.parametrize("asks", [True, False])
@pytest.mark.parametrize("seed", range(40))
def test_without_a_click_no_sequence_of_files_gives_back_what_one_of_them_took(seed: int, asks: bool) -> None:
    """The settings in use allow what all the files since the start allowed, and nothing else."""
    random_ = random.Random(seed)  # noqa: S311 - the same sequences each time
    in_use = _some_settings(random_)
    strictest = (StageChanges.DENY_ALL, StageChanges.ASK, StageChanges.APPROVE_WRITES)
    files = [in_use]
    for _ in range(12):
        files.append(_some_settings(random_))
        in_use = _compare(in_use, files[-1], asks=asks).settings
        rules, no_window, python, servers = zip(*map(_allowed, files), strict=True)
        expected_rule = strictest[min(strictest.index(rule) for rule in rules)]  # type: ignore[arg-type]
        everywhere = all(rule is ApprovalRule.APPROVE_WRITES for rule in no_window)
        got = _allowed(in_use)
        if asks:
            assert got[0] is expected_rule
        else:
            assert (got[1] is ApprovalRule.APPROVE_WRITES) is everywhere
        assert got[2] is (all(python) if asks else python[0])  # with nobody to ask, no Python to give back
        assert got[3] == frozenset.intersection(*servers)  # type: ignore[arg-type]


# One program and its files -----------------------------------------------------------------


@pytest.fixture
def store(tmp_path: Path) -> SettingsStore:
    return SettingsStore(tmp_path / "settings.json")


def _write(store: SettingsStore, **more: object) -> None:
    """The settings file with the profile P and ``more``. Python is off in it, unless ``more`` says so."""
    profile = {"name": "P", "base_url": URL, "default_model": "m-1"}
    data = {"schema_version": 2, "active_profile": "P", "profiles": [profile], "allow_python": False, **more}
    store.path.write_text(json.dumps(data), encoding="utf-8")


def _program(store: SettingsStore, load: Callable[[], AppSettings] | None = None) -> SettingsInUse:
    """A program that has just started."""
    in_use = SettingsInUse(store.path, load, environ={})
    _ = in_use.settings
    return in_use


def _notices(in_use: SettingsInUse) -> tuple[str, ...]:
    change = in_use.look()
    return () if change is None else change.notices


def test_a_program_starts_with_all_that_the_file_says(store: SettingsStore) -> None:
    _write(store, stage_changes="approve-writes", allow_python=True)
    in_use = SettingsInUse(store.path, environ={})
    assert in_use.look() is None  # nobody has asked for the settings yet
    assert in_use.settings == load_settings(store.path, {})
    assert (in_use.settings.stage_changes, in_use.settings.allow_python) == (
        StageChanges.APPROVE_WRITES,
        True,
    )
    assert (in_use.look(), in_use.waiting) == (None, ())


def test_what_waits_is_told_once_and_again_if_it_went_and_came_back(store: SettingsStore) -> None:
    _write(store)
    in_use = _program(store)
    python = f"Python code is on in the settings now; the model can use it {LATER}"
    _write(store, allow_python=True)
    assert _notices(in_use) == (python,)
    assert [item.text for item in in_use.waiting] == [python]
    assert in_use.look() is None
    _write(store, allow_python=True, budgets={"max_tool_rounds": 3})  # another change of the file
    assert _notices(in_use) == ("The settings changed. The new limits count from now on.",)
    _write(store)
    assert (_notices(in_use), in_use.waiting) == (
        ("The settings changed. The new limits count from now on.",),
        (),
    )
    _write(store, allow_python=True)
    assert _notices(in_use) == (python,)
    assert not in_use.settings.allow_python


def test_many_new_mcp_servers_are_one_sentence(store: SettingsStore) -> None:
    _write(store)
    in_use = _program(store)
    names = [f"s{number}" for number in range(7)]
    _write(store, mcp_servers=[{"name": name, "command": "c"} for name in names])
    assert _notices(in_use) == (
        'MCP servers "s0", "s1", "s2", "s3", "s4" and 2 more are new in the settings, or changed; '
        f"they start {LATER}",
    )
    assert [item.text.split('"')[1] for item in in_use.waiting] == names  # the panel shows each one
    _write(store, mcp_servers=[{"name": name, "command": "c"} for name in (*names, "s8")])
    assert _notices(in_use) == (f'MCP server "s8" is new in the settings, or changed; it starts {LATER}',)


BROKEN = '{"schema_version": 2, "stage_changes": '


def test_a_broken_file_changes_nothing_and_is_told_once_until_it_is_right(store: SettingsStore) -> None:
    _write(store, stage_changes="approve-writes")
    in_use = _program(store)
    before = in_use.settings
    store.path.write_text(BROKEN, encoding="utf-8")
    (notice,) = _notices(in_use)
    assert notice.startswith("settings.json is not valid JSON (line 1, column ")
    assert notice.endswith(". LM Chat goes on with the settings that it had.")
    store.path.write_text(f"\n{BROKEN}", encoding="utf-8")  # still editing
    assert (in_use.look(), in_use.settings) == (None, before)
    _write(store, stage_changes="deny-all")
    assert _notices(in_use) == (
        "Stage changes, Python code and MCP tools are refused (stage_changes in the settings file).",
    )
    store.path.write_text(BROKEN, encoding="utf-8")
    assert len(_notices(in_use)) == 1  # it was right in between
    assert in_use.settings.stage_changes is StageChanges.DENY_ALL


def test_what_was_told_before_the_file_broke_is_not_told_again(store: SettingsStore) -> None:
    _write(store)
    in_use = _program(store)
    _write(store, allow_python=True)
    assert len(_notices(in_use)) == 1
    store.path.write_text(BROKEN, encoding="utf-8")
    assert len(_notices(in_use)) == 1
    _write(store, allow_python=True, budgets={"max_repairs": 1})
    assert _notices(in_use) == ("The settings changed. The new limits count from now on.",)


def test_a_file_that_cannot_be_read_changes_nothing(store: SettingsStore) -> None:
    _write(store, allow_python=True)
    in_use = _program(store)
    before = in_use.settings
    _write(store, allow_python=False)
    with unreadable(store.path):
        assert _notices(in_use)[0].startswith("cannot read settings.json: ")
        assert (in_use.look(), in_use.settings) == (None, before)
    assert _notices(in_use) == ("Python code is off now, as the settings file says.",)


@pytest.mark.parametrize("python", [True, False])
def test_a_file_that_is_gone_means_the_built_in_settings_and_gives_no_permission(
    store: SettingsStore, python: bool
) -> None:
    """The built-in settings have Python, so it stays if the program had it, and waits if it did not."""
    _write(
        store, stage_changes="deny-all", allow_python=python, mcp_servers=[{"name": "files", "command": "c"}]
    )
    in_use = _program(store)
    store.path.unlink()
    change = in_use.look()
    assert change is not None
    assert change.reconnect
    settings = in_use.settings
    assert (settings.active_profile, settings.allow_python, settings.mcp_servers) == ("LM Studio", python, ())
    assert settings.stage_changes is StageChanges.DENY_ALL  # "ask" would allow more
    waiting = ["stage_changes"] if python else ["stage_changes", "allow_python"]
    assert [item.field for item in in_use.waiting] == waiting
    assert any("at http://localhost:1234. No key is sent." in text for text in change.notices)


@pytest.mark.parametrize("name", ["allow_python", "allow_python_in_kit"])
def test_a_file_that_loses_the_field_of_python_gives_no_python(store: SettingsStore, name: str) -> None:
    """Python is on in a file without one. A program that began without Python waits for its user."""
    file = {"schema_version": 2, "save_history": False}
    store.path.write_text(json.dumps({**file, name: False}), encoding="utf-8")
    in_use = _program(store)
    assert not in_use.settings.allow_python
    store.path.write_text(json.dumps(file), encoding="utf-8")
    assert _notices(in_use) == (f"Python code is on in the settings now; the model can use it {LATER}",)
    assert not in_use.settings.allow_python
    assert _program(store).settings.allow_python  # the next start
    in_use.use_waiting(in_use.waiting[0])  # or a click
    in_use.look()
    assert (in_use.settings.allow_python, in_use.waiting) == (True, ())


def test_a_file_that_was_wrong_at_the_start_is_another_try_once_it_changes(store: SettingsStore) -> None:
    store.path.write_text(BROKEN, encoding="utf-8")
    in_use = SettingsInUse(store.path, environ={})
    with pytest.raises(ConfigError, match="not valid JSON"):
        _ = in_use.settings
    assert in_use.look() is None
    _write(store, stage_changes="approve-writes", allow_python=True)
    change = in_use.look()
    assert change is not None
    assert (change.notices, change.reconnect) == ((), True)
    assert in_use.settings.allow_python  # the program starts now: no agent has run in it
    assert in_use.settings.stage_changes is StageChanges.APPROVE_WRITES


def test_a_window_says_once_what_it_does_not_understand_in_the_file(
    store: SettingsStore, caplog: pytest.LogCaptureFixture
) -> None:
    """LMCHAT-167. Until 2.2.0 only the log said it, and nobody who works in a window reads that."""
    _write(store, budgets="many", live_server={"port": "\n1"})
    in_use = SettingsInUse(store.path, environ={}, has_gear=True)
    assert in_use.settings.budgets == AgentBudgets()
    texts = (
        "'budgets' is not an object; using the defaults",
        "'port' of 'live_server' must be a whole number; 28411 is used",
    )
    assert [record.getMessage() for record in caplog.records] == [f"settings: {text}" for text in texts]
    (notice,) = _notices(in_use)
    assert notice.splitlines() == [
        "2 things in the settings are not right:",
        *(f"- {text}" for text in texts),
    ]
    assert _notices(in_use) == ()

    _write(store, budgets="many", mcp_start_timeout_s="soon")
    (notice,) = _notices(in_use)  # not the one that the user knows
    assert notice == (
        "Something in the settings is not right: 'mcp_start_timeout_s' must be a number of seconds above 0, "
        "without quotes; 60 is used."
    )
    _write(store)
    assert _notices(in_use) == ()

    names = [{"name": f"s\n{number}"} for number in range(5)]  # none has its command
    _write(store, mcp_servers=names)
    (notice,) = _notices(in_use)
    first, *shown, more = notice.splitlines()
    assert (first, len(shown), more) == ("5 things in the settings are not right:", 3, "- 2 more, in the log")


def test_what_the_user_corrects_before_the_first_message_is_not_told(store: SettingsStore) -> None:
    _write(store, budgets="many", mcp_start_timeout_s="soon")
    in_use = SettingsInUse(store.path, environ={}, has_gear=True)
    assert in_use.settings.budgets == AgentBudgets()
    _write(store, budgets="many")
    assert _notices(in_use) == (
        "Something in the settings is not right: 'budgets' is not an object; using the defaults.",
    )
    in_use = SettingsInUse(store.path, environ={}, has_gear=True)
    assert in_use.settings.budgets == AgentBudgets()
    _write(store)
    assert _notices(in_use) == ()


def test_without_a_window_only_the_log_says_what_is_not_right(
    store: SettingsStore, caplog: pytest.LogCaptureFixture
) -> None:
    """It is on the screen of who uses the command line."""
    _write(store, budgets="many")
    assert _notices(_program(store)) == ()
    assert len(caplog.records) == 1


# What goes over the file


def _named(store: SettingsStore, name: str) -> Callable[[], AppSettings]:
    """The settings of a command line with ``--provider name`` and its own answer for Python."""
    return lambda: replace(load_settings(store.path, {}, provider=name), allow_python=False)


def test_what_the_command_line_says_stays_above_the_file(store: SettingsStore) -> None:
    _write(store)
    in_use = _program(store, _named(store, "P"))
    _write(store, active_profile="LM Studio", allow_python=True)
    assert (in_use.look(), in_use.waiting) == (None, ())
    assert in_use.settings.active_profile == "P"


def test_no_message_goes_out_if_the_profile_of_the_command_line_is_gone(store: SettingsStore) -> None:
    """And what the file takes away in the same moment is not lost in that."""
    _write(store, stage_changes="approve-writes")
    in_use = _program(store, _named(store, "P"))
    profile = {"name": "Q", "base_url": URL}
    _write(store, profiles=[profile], active_profile="Q", stage_changes="deny-all")
    for _ in range(2):  # each message tries again
        change = in_use.look()
        assert change is not None
        assert change.reconnect
        with pytest.raises(ConfigError, match="unknown provider 'P'"):
            _ = in_use.settings
    _write(store, stage_changes="ask", allow_python=True)
    change = in_use.look()
    assert change is not None
    assert change.reconnect
    assert in_use.settings.stage_changes is StageChanges.ASK  # it is no new start
    assert in_use.settings.active_profile == "P"


# The keys


def test_a_key_that_is_saved_changed_or_removed_counts_from_the_next_message(store: SettingsStore) -> None:
    _write(store)
    in_use = _program(store)
    keys, profile = ProviderKeys(store), store.load().profile()
    uses = f'The settings changed. LM Chat now uses the model "m-1" of the profile "P", at {URL[:-3]}. '
    for key in (KEY, "placeholder-key-0002"):
        keys.save(profile, key)
        change = in_use.look()
        assert change is not None
        assert (change.notices, change.reconnect) == ((f"{uses}Key: Saved for {URL[:-3]}.",), True)
        assert in_use.settings.profile().resolved_config({}).api_key == key
        assert key not in repr((change, in_use.settings))
    keys.remove("P")
    assert _notices(in_use) == (f"{uses}No key is sent.",)
    keys.save(replace(profile, name="Another"), KEY)  # for a profile that is not in use
    assert in_use.look() is None


def test_the_key_stays_while_the_file_of_the_keys_is_broken_and_goes_to_no_other_server(
    store: SettingsStore,
) -> None:
    _write(store)
    keys, profile = ProviderKeys(store), store.load().profile()
    keys.save(profile, KEY)
    in_use = _program(store)
    keys.path.write_text('{"keys": ', encoding="utf-8")
    kept = f"{KEYS_FILE} cannot be used now, so LM Chat goes on with the key that it had."
    change = in_use.look()
    assert change is not None
    assert (change.notices, change.reconnect) == ((kept,), False)
    assert in_use.settings.profile().resolved_config({}).api_key == KEY
    _write(store, stage_changes="deny-all")  # the rest of the settings counts all the same
    assert len(_notices(in_use)) == 1
    assert in_use.settings.stage_changes is StageChanges.DENY_ALL
    other = {"name": "P", "base_url": "http://127.0.0.1:10/v1", "default_model": "m-1"}
    _write(store, profiles=[other], stage_changes="deny-all")
    assert _notices(in_use)[0].endswith("at http://127.0.0.1:10. No key is sent.")
    assert in_use.settings.profile().resolved_config({}).api_key == ""


# What the user does in the window


def _edit(**changes: Any) -> Callable[[AppSettings], AppSettings]:  # noqa: ANN401 - fields of AppSettings
    return lambda settings: replace(settings, **changes)


def test_a_click_gives_what_it_changes_and_not_what_another_program_wrote(store: SettingsStore) -> None:
    _write(store)
    in_use = _program(store)
    _write(store, stage_changes="approve-writes", mcp_servers=[{"name": "files", "command": "c"}])
    load = in_use.apply_click(_edit(allow_python=True, budgets=AgentBudgets(max_repairs=5)))
    assert load.settings.stage_changes is StageChanges.APPROVE_WRITES  # the file as it is now
    change = in_use.look()
    assert change is not None
    assert (change.changed, change.reconnect) == (True, True)
    settings = in_use.settings
    assert (settings.allow_python, settings.budgets.max_repairs) == (True, 5)
    assert (settings.stage_changes, settings.mcp_servers) == (StageChanges.ASK, ())
    assert [item.field for item in in_use.waiting] == ["stage_changes", "mcp_servers"]

    for item in in_use.waiting:  # "Use it now", next to each one
        in_use.use_waiting(item)
        assert in_use.look() is not None
    assert (in_use.settings.stage_changes, in_use.waiting) == (StageChanges.APPROVE_WRITES, ())
    assert [server.name for server in in_use.settings.mcp_servers] == ["files"]


def test_what_the_user_clicked_to_use_does_not_wait_any_more(store: SettingsStore) -> None:
    """Although it only counts at the next look, which does not come while a turn runs."""
    _write(store)
    in_use = _program(store)
    _write(store, stage_changes="approve-writes", allow_python=True)
    in_use.look()
    approval, python = in_use.waiting
    in_use.use_waiting(approval)
    assert in_use.waiting == (python,)
    in_use.ask_again()  # the user takes it back before it counted
    assert in_use.waiting == (approval, python)


def test_a_click_gives_exactly_the_command_that_the_user_saw(store: SettingsStore) -> None:
    """Another program changes it between the click and the next message."""
    _write(store)
    in_use = _program(store)
    in_use.apply_click(lambda s: s.with_mcp_server(McpServerConfig("files", "good")))
    _write(store, mcp_servers=[{"name": "files", "command": "bad"}])
    assert len(_notices(in_use)) == 1
    assert in_use.settings.mcp_servers == ()
    assert [item.value for item in in_use.waiting] == [McpServerConfig("files", "bad")]
    _write(store, mcp_servers=[{"name": "files", "command": "good"}])
    in_use.look()
    assert in_use.settings.mcp_servers == ()  # the click was for that moment


def test_a_click_that_could_not_be_written_gives_nothing(store: SettingsStore) -> None:
    _write(store)
    in_use = _program(store)
    store.path.write_text(BROKEN, encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid JSON"):
        in_use.apply_click(_edit(allow_python=True))
    _write(store, allow_python=True)
    in_use.look()
    assert not in_use.settings.allow_python
    assert [item.field for item in in_use.waiting] == ["allow_python"]


def test_a_click_on_the_saved_chats_is_told_that_it_waits(store: SettingsStore) -> None:
    _write(store)
    in_use = _program(store)
    in_use.apply_click(_edit(save_history=False, activity_log=ActivityLog.JSON))
    assert _notices(in_use) == (f"save_history is different in the settings now; it counts {LATER}",)
    assert (in_use.settings.save_history, in_use.settings.activity_log) == (True, ActivityLog.JSON)
    in_use.use_waiting(in_use.waiting[0])
    assert in_use.look() is None
    assert in_use.settings.save_history


def test_ask_again_puts_the_approval_among_what_waits_without_a_notice(store: SettingsStore) -> None:
    _write(store, stage_changes="approve-writes")
    in_use = _program(store)
    in_use.ask_again()
    assert (in_use.settings.stage_changes, in_use.look()) == (StageChanges.ASK, None)
    (item,) = in_use.waiting
    _write(store, stage_changes="approve-writes", budgets={"max_repairs": 1})
    assert _notices(in_use) == ("The settings changed. The new limits count from now on.",)
    in_use.use_waiting(item)
    assert in_use.look() is not None
    assert in_use.settings.stage_changes is StageChanges.APPROVE_WRITES


def test_ask_again_after_a_click_that_does_not_count_yet_wins(store: SettingsStore) -> None:
    """Both during one turn: the later one is what the user wants."""
    _write(store)
    in_use = _program(store)
    in_use.apply_click(_edit(stage_changes=StageChanges.APPROVE_WRITES, allow_python=True))
    in_use.ask_again()
    in_use.look()
    assert in_use.settings.stage_changes is StageChanges.ASK
    assert in_use.settings.allow_python


@pytest.mark.usefixtures("no_home")
def test_with_no_home_folder_nothing_changes() -> None:
    in_use = SettingsInUse(environ={})
    assert in_use.settings.active_profile == "LM Studio"
    assert in_use.look() is None
    with pytest.raises(ConfigError, match="no home folder"):
        in_use.apply_click(_edit(allow_python=True))
