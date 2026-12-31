# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""A server that runs while its settings file changes: it looks before each call (LMCHAT-126).

Real server processes and a real file, which the tests change as the window or an editor would.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from orlandodorival.lm_chat.mcp_server.server import WRITES_OFF, WRITES_TAKEN_AWAY

from ..cli.helpers import CRATE, CREATE_CRATE, copy_example, on_disk, unreadable
from .test_main import LIST_TOOLS, MODULE, call, change, idle_server, log_of, pipe, send
from .test_settings import CHANGE_TOOLS, KEY, READ_TOOLS, allow, usual, warnings_of

__all__ = ["usual"]  # the fixture

SECOND = {"action": "create_prim", "path": "/World/Second", "prim_type": "Cube"}
IS_OFF = "AI clients cannot change the stage any more: allow_writes of file_server is off in"
IS_ON = "allow_writes of file_server is on in"


def listed(server: subprocess.Popen[str]) -> list[str]:
    send(server, LIST_TOOLS)
    return [tool["name"] for tool in json.loads(pipe(server.stdout).readline())["result"]["tools"]]


def text_of(result: dict[str, Any]) -> str:
    return result["content"][0]["text"]


def ends(server: subprocess.Popen[str]) -> None:
    """The client leaves, and the server ends as it should."""
    pipe(server.stdin).close()
    assert pipe(server.stdout).read() == ""
    assert server.wait(timeout=60) == 0


def test_the_next_call_is_refused_once_the_setting_is_off(tmp_path: Path, usual: Path) -> None:
    """Also undoing and saving. What was changed before stays, and the client can still read it."""
    allow(usual, allow_writes=True)
    out = tmp_path / "out.usda"
    arguments = ["-m", MODULE, "--stage", str(copy_example(tmp_path)), "--save-to", str(out)]
    with idle_server(tmp_path, arguments) as server:
        assert listed(server) == [*READ_TOOLS, *CHANGE_TOOLS, "save_stage"]
        change(server, CREATE_CRATE)
        allow(usual, allow_writes=False)
        for tool, fields in (("apply_scene_ops", {"ops": [SECOND]}), ("undo_last", {}), ("save_stage", {})):
            refused = call(server, tool, **fields)
            assert (refused["isError"], text_of(refused)) == (True, WRITES_TAKEN_AWAY)
        assert listed(server) == READ_TOOLS
        assert not call(server, "describe_prim", path=CRATE).get("isError")
        assert call(server, "describe_prim", path="/World/Second")["isError"]

        allow(usual, allow_writes=True)  # and it does not come back
        assert call(server, "apply_scene_ops", ops=[SECOND])["isError"]
        assert listed(server) == READ_TOOLS
        ends(server)
    log = log_of(tmp_path)
    assert log.count(f"{IS_OFF} {usual}") == 1
    assert log.count(f"{IS_ON} {usual} now; it counts when this server starts again") == 1
    assert "1 change was not saved" in log
    assert KEY not in log
    assert not out.exists()


def test_the_list_of_the_tools_already_follows_the_file(tmp_path: Path, usual: Path) -> None:
    allow(usual, allow_writes=True)
    with idle_server(tmp_path, ["-m", MODULE, "--stage", str(copy_example(tmp_path))]) as server:
        assert listed(server) == [*READ_TOOLS, *CHANGE_TOOLS]
        usual.unlink()  # without a file nothing is allowed
        assert listed(server) == READ_TOOLS
        told = text_of(call(server, "apply_scene_ops", ops=[CREATE_CRATE]))
        assert "which allowed changes, is not there any more" in told  # and not that the user turned it off
        ends(server)
    assert f"there is no file {usual} now" in log_of(tmp_path)


@pytest.mark.parametrize("start", ["off", "no file", "broken"])
def test_a_setting_that_goes_on_waits_for_the_next_start(tmp_path: Path, usual: Path, start: str) -> None:
    if start == "off":
        allow(usual, allow_writes=False)
    elif start == "broken":
        usual.write_text('{"file_server": ', encoding="utf-8")
    arguments = ["-m", MODULE, "--stage", str(copy_example(tmp_path))]
    with idle_server(tmp_path, arguments) as server:
        assert listed(server) == READ_TOOLS
        if start == "broken":  # it is not a permission that the user did not give (LMCHAT-167)
            told = text_of(call(server, "apply_scene_ops", ops=[CREATE_CRATE]))
            assert told.startswith("This server is read-only, because the settings file of LM Chat cannot be")
        for save_on_exit in (False, True):  # a second change of the file is no second line
            allow(usual, allow_writes=True, save_on_exit=save_on_exit)
            refused = call(server, "apply_scene_ops", ops=[CREATE_CRATE])
            assert (refused["isError"], text_of(refused)) == (True, WRITES_OFF)
            assert listed(server) == READ_TOOLS
        ends(server)
    assert log_of(tmp_path).count(f"{IS_ON} {usual} now; it counts when this server starts again") == 1
    with idle_server(tmp_path, arguments) as server:  # the next start
        change(server, CREATE_CRATE)
        ends(server)


def test_a_file_in_the_middle_of_an_edit_changes_nothing(tmp_path: Path, usual: Path) -> None:
    whole = allow(usual, allow_writes=True)
    with idle_server(tmp_path, ["-m", MODULE, "--stage", str(copy_example(tmp_path))]) as server:
        usual.write_bytes(whole[: len(whole) // 2])
        change(server, CREATE_CRATE)
        change(server, SECOND)
        allow(usual, allow_writes=False)
        assert text_of(call(server, "undo_last")) == WRITES_TAKEN_AWAY
        ends(server)
    broken, unsaved = warnings_of(log_of(tmp_path))
    assert f"{usual} is not valid JSON" in broken
    assert "2 changes were not saved" in unsaved
    assert KEY not in log_of(tmp_path)


def test_a_file_that_cannot_be_read_for_a_moment_is_read_again(tmp_path: Path, usual: Path) -> None:
    """As on Windows while another program has it open: its content did not change."""
    allow(usual, allow_writes=True)
    with idle_server(tmp_path, ["-m", MODULE, "--stage", str(copy_example(tmp_path))]) as server:
        allow(usual, allow_writes=False)
        with unreadable(usual):
            change(server, CREATE_CRATE)
        assert text_of(call(server, "undo_last")) == WRITES_TAKEN_AWAY
        ends(server)


@pytest.mark.parametrize("option", ["--allow-writes", "--read-only"])
def test_an_option_stays_above_the_file(tmp_path: Path, usual: Path, option: str) -> None:
    on = option == "--allow-writes"
    allow(usual, allow_writes=on)
    with idle_server(tmp_path, ["-m", MODULE, "--stage", str(copy_example(tmp_path)), option]) as server:
        tools = listed(server)
        assert tools == READ_TOOLS + (CHANGE_TOOLS if on else [])
        allow(usual, allow_writes=not on)
        assert bool(call(server, "apply_scene_ops", ops=[CREATE_CRATE]).get("isError")) is not on
        assert listed(server) == tools
        ends(server)
    assert IS_OFF not in log_of(tmp_path)
    assert IS_ON not in log_of(tmp_path)


@pytest.mark.parametrize("saves", [True, False])
def test_saving_on_exit_follows_the_file(tmp_path: Path, usual: Path, saves: bool) -> None:
    allow(usual, allow_writes=True, save_on_exit=not saves)
    out = tmp_path / "out.usda"
    arguments = ["-m", MODULE, "--stage", str(copy_example(tmp_path)), "--save-to", str(out)]
    with idle_server(tmp_path, arguments) as server:
        change(server, CREATE_CRATE)
        allow(usual, allow_writes=True, save_on_exit=saves)
        ends(server)  # without another call
    assert out.exists() is saves
    if saves:
        assert 'def Cube "Crate"' in on_disk(out)
