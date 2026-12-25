# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``app._settings_rebase``: two sides change the same settings."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import replace

import pytest

from orlandodorival.lm_chat.agent import StageChanges
from orlandodorival.lm_chat.app._settings_rebase import changed, rebase
from orlandodorival.lm_chat.app.settings import AppSettings, default_settings
from orlandodorival.lm_chat.tools.mcp import McpServerConfig

Edit = Callable[[AppSettings], AppSettings]

FILES, DOCS = McpServerConfig("files", "f"), McpServerConfig("docs", "d")
START = replace(default_settings(), mcp_servers=(FILES, DOCS))


def _model(name: str, model: str) -> Edit:
    return lambda s: s.with_profile(replace(s.profile(name), default_model=model))


def _rounds(rounds: int) -> Edit:
    return lambda s: replace(s, budgets=replace(s.budgets, max_tool_rounds=rounds))


# Each of them changes another field.
EDITS: tuple[Edit, ...] = (
    _rounds(3),
    lambda s: replace(s, budgets=replace(s.budgets, max_repairs=9)),
    lambda s: replace(s, stage_changes=StageChanges.DENY_ALL),
    lambda s: replace(s, live_server=replace(s.live_server, port=5000)),
    lambda s: replace(s, active_profile="Gemini"),
    _model("OpenAI", "a"),
    lambda s: s.with_profile(replace(s.profile("OpenAI"), temperature=0.5)),
    _model("Ollama", "b"),
    lambda s: s.with_profile(replace(s.profile("LM Studio"), name="New")),
    lambda s: replace(s, profiles=tuple(p for p in s.profiles if p.name != "NVIDIA")),
    lambda s: s.with_mcp_server(replace(FILES, args=("x",))),
    lambda s: s.without_mcp_server("docs"),
    lambda s: s.with_mcp_server(McpServerConfig("third", "t")),
)


@pytest.mark.parametrize("seed", range(40))
def test_the_changes_of_both_sides_stay_when_they_are_about_other_fields(seed: int) -> None:
    edits = random.Random(seed).sample(EDITS, len(EDITS))  # noqa: S311 - the order of a test
    cut = seed % len(edits)
    mine = theirs = both = START
    for edit in edits[:cut]:
        mine = edit(mine)
    for edit in edits[cut:]:
        theirs = edit(theirs)
    for edit in edits:
        both = edit(both)
    merged, conflicts = rebase(START, mine, theirs)
    assert conflicts == ()
    assert replace(merged, profiles=(), mcp_servers=()) == replace(both, profiles=(), mcp_servers=())
    assert set(merged.profiles) == set(both.profiles)
    assert set(merged.mcp_servers) == set(both.mcp_servers)


CASES: tuple[tuple[Edit, Edit, tuple[str, ...]], ...] = (
    (_rounds(3), _rounds(4), ("budgets", "max_tool_rounds")),
    (_model("OpenAI", "a"), _model("OpenAI", "b"), ("profiles", "OpenAI", "default_model")),
    (lambda s: s.without_profile("OpenAI"), _model("OpenAI", "b"), ("profiles", "OpenAI")),
    (_model("OpenAI", "b"), lambda s: s.without_profile("OpenAI"), ("profiles", "OpenAI")),
    (
        lambda s: replace(s, active_profile="OpenAI"),
        lambda s: s.without_profile("OpenAI"),
        ("active_profile",),
    ),
    (
        lambda s: s.without_profile("OpenAI"),
        lambda s: replace(s, active_profile="OpenAI"),
        ("active_profile",),
    ),
    (
        lambda s: s.with_mcp_server(replace(FILES, args=("x",))),
        lambda s: s.with_mcp_server(replace(FILES, enabled=False)),
        ("mcp_servers", "files"),
    ),
    (
        lambda s: s.with_mcp_server(McpServerConfig("new", "a")),
        lambda s: s.with_mcp_server(McpServerConfig("new", "b")),
        ("mcp_servers", "new"),
    ),
)


@pytest.mark.parametrize(("mine", "theirs", "conflict"), CASES)
def test_where_both_changed_the_same_the_file_wins(
    mine: Edit, theirs: Edit, conflict: tuple[str, ...]
) -> None:
    now = theirs(START)
    merged, conflicts = rebase(START, mine(START), now)
    assert conflicts == (conflict,)
    assert replace(merged, profiles=()) == replace(now, profiles=())
    assert set(merged.profiles) == set(now.profiles)


def test_python_is_one_permission_with_two_fields() -> None:
    """The user turns it off, and meanwhile another program turns on the field that was off."""
    off = replace(START, allow_python=False)
    before = replace(off, allow_python_in_kit=True)
    theirs = replace(before, allow_python=True)
    assert rebase(before, off, theirs) == (theirs, (("allow_python",),))
    assert rebase(before, replace(off, allow_python=True), theirs) == (replace(off, allow_python=True), ())
    merged, conflicts = rebase(off, replace(off, allow_python=True), replace(off, allow_python_in_kit=True))
    assert (merged.allow_python, conflicts) == (True, ())
    assert START.allow_python  # as LM Chat comes
    assert rebase(START, off, theirs) == (theirs, (("allow_python",),))


def test_the_same_change_on_both_sides_is_no_conflict() -> None:
    edit = _model("OpenAI", "a")
    assert rebase(START, edit(START), edit(START)) == (edit(START), ())


def test_two_servers_with_one_name_are_two() -> None:
    before = replace(START, mcp_servers=(FILES, replace(FILES, command="second"), DOCS))
    mine = replace(before, mcp_servers=(*before.mcp_servers[:2], replace(DOCS, enabled=False)))
    merged, conflicts = rebase(before, mine, replace(before, allow_python=False))
    assert (merged.mcp_servers, merged.allow_python, conflicts) == (mine.mcp_servers, False, ())


def test_a_new_name_goes_to_the_end_as_in_the_file() -> None:
    mine = replace(START, mcp_servers=(replace(FILES, name="new"), DOCS))
    merged, conflicts = rebase(START, mine, START)
    assert (merged.mcp_servers, conflicts) == ((DOCS, replace(FILES, name="new")), ())


def test_changed_names_the_fields() -> None:
    after = _model("OpenAI", "a")(_rounds(3)(START)).without_mcp_server("docs")
    assert set(changed(START, after)) == {
        ("budgets", "max_tool_rounds"),
        ("profiles", "OpenAI", "default_model"),
        ("mcp_servers", "docs"),
    }
    assert not set(changed(START, START))
