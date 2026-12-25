# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The tab MCP of the settings panel (LMCHAT-128): the servers that LM Chat uses, and the two that it is.

The server for the open stage is the real one, on a real socket, over a real usd-core stage. Values that stand
for keys are placeholders.
"""

from __future__ import annotations

import asyncio
import json
import shlex
import socket
import sys
from collections.abc import AsyncGenerator, Iterator
from pathlib import Path

import pytest

from orlandodorival.lm_chat.app.live import LiveController
from orlandodorival.lm_chat.app.live_setup import file_setup_lines
from orlandodorival.lm_chat.app.live_token import TOKEN_FILE, TokenStore
from orlandodorival.lm_chat.app.panel_state import Kind, Tab, Tone
from orlandodorival.lm_chat.app.settings import SETTINGS_PATH_VARIABLE
from orlandodorival.lm_chat.domain import JsonObject
from orlandodorival.lm_chat.mcp_server.main import build_parser
from orlandodorival.lm_chat.tools.mcp import McpHub, McpServerConfig, McpServerState

from ..live_server.host_support import TwoStages
from ..live_server.support import PATIENCE, ManualClock
from ..tools.test_mcp import SERVER
from .panel_support import Panel

SAVED = "Saved for the window, the command line and MCP."
SECRET = "placeholder-secret-0001"  # noqa: S105 - of nothing
FILES: JsonObject = {
    "name": "files",
    "command": "npx",
    "args": ["-y", "server files", ""],
    "env": {"TOKEN": SECRET, "MODE": "fast"},
    "note": "mine",
}
DOCS: JsonObject = {"name": "docs", "command": "docs-server", "enabled": False}


def _panel(folder: Path, *servers: JsonObject, running: tuple[McpServerState, ...] = ()) -> Panel:
    fields: JsonObject = {"mcp_servers": [*(servers or (FILES, DOCS))]}
    return Panel(folder, fields, running=running).go(Tab.MCP)


def _servers(panel: Panel) -> dict[str, tuple[str, str]]:
    """The servers in the list: how each one is, and its note."""
    return {row.label: (row.help, row.note) for row in panel.state.rows if row.kind is Kind.ITEM}


# ------------------------------------------------------------------ the servers that LM Chat uses


def test_the_list_says_how_each_server_is(tmp_path: Path) -> None:
    names = ("one", "two", "three", "four")
    entries: list[JsonObject] = [{"name": name, "command": "c"} for name in names]
    how = (("one", True, 12), ("two", True, 1), ("three", False, 3))
    running = tuple(McpServerState(*state) for state in how)
    panel = _panel(tmp_path, *entries, DOCS, running=running)
    assert {name: text for name, (text, _note) in _servers(panel).items()} == {
        "one": "Running, 12 tools",
        "two": "Running, 1 tool",
        "three": "Not running. The log says why",
        "four": "Not started",
        "docs": "Off",
    }
    panel.set("use_mcp_servers", False)
    assert {text for text, _note in _servers(panel).values()} == {"Off"}


def test_the_list_says_that_a_server_is_still_starting(tmp_path: Path) -> None:
    panel = _panel(tmp_path, running=(McpServerState(str(FILES["name"]), False, 0, starting=True),))
    assert _servers(panel)[str(FILES["name"])] == ("Still starting", "")


async def test_the_hub_says_how_its_servers_are(tmp_path: Path) -> None:
    def server(name: str, mode: str) -> McpServerConfig:
        return McpServerConfig(name, sys.executable, ("-I", str(SERVER), mode, str(tmp_path / f"{name}.pid")))

    hub = McpHub((server("notes", "modern"), server("bad", "modern+exit")))
    try:
        await hub.start()
        states = hub.states
        assert [(state.name, state.runs) for state in states] == [("notes", True), ("bad", False)]
        assert states[0].tools == len(hub.tools) > 0
        assert states[1].tools == 0
    finally:
        await hub.aclose()


def test_add_a_server_after_its_whole_command_line(tmp_path: Path) -> None:
    panel = Panel(tmp_path).go(Tab.MCP)
    panel.press("server.new")
    assert panel.row("server").label == "New MCP server"
    assert "restore" not in panel.rows
    panel.set("server.name", " blender ")
    panel.set("server.command", "/opt/my tools/server")
    panel.set("server.args", "--root\n/scenes and more\n\n--hidden\u200btext\n")
    panel.set("server.variable", "TOKEN")
    panel.set("server.value", SECRET)
    panel.press("server.add_variable")
    assert panel.row("server.env:TOKEN").help == "It has a value, not shown here."
    assert (panel.view.values["server.variable"], panel.view.values["server.value"]) == ("", "")
    panel.set("server.variable", "MODE")
    panel.set("server.value", "x")

    panel.press("server.finish")
    row = panel.question
    assert row is not None
    assert row.question is not None
    assert "will run on this computer with your rights" in row.question.text
    line = "'/opt/my tools/server' --root '/scenes and more' '--hidden\\u200btext'"
    assert row.question.detail == f"{line}\nWith a value for: TOKEN, MODE"
    panel.press("cancel")
    assert panel.row("server.name").value == " blender "  # still in the form, as typed
    panel.press("server.finish")
    panel.press("confirm")
    assert _servers(panel) == {"blender": ("Not saved yet", "")}
    assert not panel.file.exists()
    assert panel.apply() == SAVED
    assert panel.saved["mcp_servers"] == [
        {
            "name": "blender",
            "command": "/opt/my tools/server",
            "args": ["--root", "/scenes and more", "--hidden\u200btext"],
            "env": {"TOKEN": SECRET, "MODE": "x"},
            "enabled": True,
        }
    ]
    assert _servers(panel) == {"blender": ("Not started", "")}
    assert panel.clicked == [{("mcp_servers", "blender")}]
    assert SECRET not in f"{panel.everything_shown()}{panel.view.states!r}"


def test_what_does_not_change_the_command_needs_no_second_click(tmp_path: Path) -> None:
    panel = _panel(tmp_path)
    panel.press("server:files:0:edit")
    assert [key for key in panel.rows if key.startswith("server.env:")] == [
        "server.env:TOKEN",
        "server.env:MODE",
    ]
    panel.set("server.enabled", False)
    panel.set("server.name", "my files")
    panel.press("server.finish")
    assert panel.question is None
    assert panel.apply() == SAVED
    same = {name: FILES[name] for name in ("command", "args", "env")}
    assert panel.saved["mcp_servers"] == [DOCS, {**same, "name": "my files", "enabled": False}]
    assert SECRET not in panel.everything_shown()


@pytest.mark.parametrize(
    ("key", "value"),
    [("server.command", "other"), ("server.args", "-y\nother"), ("server.variable", "NODE_OPTIONS")],
)
def test_a_changed_command_shows_the_whole_line_again(tmp_path: Path, key: str, value: str) -> None:
    panel = _panel(tmp_path)
    panel.press("server:files:0:edit")
    panel.set(key, value)
    assert panel.apply() != SAVED  # Apply goes through the form first
    row = panel.question
    assert row is not None
    assert row.question is not None
    assert value.rsplit("\n", maxsplit=1)[-1] in row.question.detail
    assert panel.saved["mcp_servers"] == [FILES, DOCS]
    panel.press("confirm")
    assert panel.apply() == SAVED
    entry = panel.saved["mcp_servers"]
    assert isinstance(entry, list)
    assert isinstance(entry[0], dict)
    assert entry[0]["note"] == "mine"  # what LM Chat does not know stays
    env = entry[0]["env"]
    assert isinstance(env, dict)
    assert env["TOKEN"] == SECRET


def test_apply_on_another_tab_goes_through_a_form_that_is_not_done(tmp_path: Path) -> None:
    panel = _panel(tmp_path)
    panel.press("server.new")
    panel.set("server.name", "files")
    panel.go(Tab.GENERAL)
    for typed, message in (
        (None, "An MCP server needs a name and a command."),
        (("server.command", "c"), "Another MCP server has that name."),
        (("server.value", SECRET), "A variable needs a name, without the sign =."),
    ):
        if typed is not None:
            panel.set(*typed)
        assert panel.go(Tab.GENERAL).apply() == message
        assert (panel.state.tab, panel.state.tone) == (Tab.MCP, Tone.BAD)
    assert panel.saved["mcp_servers"] == [FILES, DOCS]

    panel.press("server.cancel")
    panel.press("server.new")  # an empty form is no change
    panel.go(Tab.GENERAL).set("save_history", False)
    assert panel.apply() == SAVED
    assert panel.state.tab is Tab.GENERAL
    assert _servers(panel.go(Tab.MCP)).keys() == {"files", "docs"}


def test_the_state_names_the_value_of_a_variable_while_it_is_typed(tmp_path: Path) -> None:
    panel = _panel(tmp_path)
    panel.press("server.new")
    panel.set("server.variable", "TOKEN")
    panel.set("server.value", "placeholder-value")
    assert panel.go(Tab.MODEL).state.typed == ("server.value",)
    panel.controller.leave(typed_stays=True)
    panel.controller.open()
    assert panel.go(Tab.MCP).state.typed == ("server.value",)
    panel.press("server.add_variable")
    assert panel.state.typed == ()


def test_the_value_of_a_variable_does_not_stay_behind(tmp_path: Path) -> None:
    panel = Panel(tmp_path, {"mcp_servers": [DOCS]}).go(Tab.MCP)
    panel.press("server:docs:0:edit")
    panel.set("server.name", "papers")
    panel.set("server.variable", "TOKEN")
    panel.set("server.value", SECRET)
    panel.controller.leave()
    panel.controller.open()
    assert panel.row("server.name").value == "papers"  # the rest of the form does
    assert (panel.row("server.variable").value, panel.row("server.value").typed) == ("", False)
    panel.press("server.finish")
    assert panel.apply() == SAVED
    assert SECRET not in json.dumps(panel.saved)


def test_take_a_variable_and_a_server_out(tmp_path: Path) -> None:
    panel = _panel(tmp_path)
    panel.press("server:files:0:edit")
    panel.press("server.remove:MODE")
    panel.press("server.finish")
    assert panel.question is not None  # the program runs in another way
    panel.press("confirm")
    panel.press("server:docs:1:edit")
    panel.press("server.remove")
    panel.press("cancel")
    panel.press("server.remove")
    panel.press("confirm")
    assert _servers(panel).keys() == {"files"}
    assert panel.apply() == SAVED
    assert panel.saved["mcp_servers"] == [{**FILES, "env": {"TOKEN": SECRET}}]


def test_what_the_form_cannot_say_stays_for_the_file(tmp_path: Path) -> None:
    lines: JsonObject = {"name": "lines", "command": "c", "args": ["a\nb"]}
    panel = _panel(tmp_path, FILES, {**DOCS, "name": "files"}, lines, {"name": "broken"})
    assert _servers(panel)["files"][1] == "The file has this name twice, so change it there."
    assert not {"server:files:0:edit", "server:files:1:edit"} & panel.enabled
    assert "servers that LM Chat cannot use" in panel.row("server.new").help
    panel.press("server:lines:2:edit")
    row = panel.row("server.args")
    assert (row.enabled, "line break" in row.note) == (False, True)
    panel.set("server.enabled", False)
    panel.press("server.finish")
    assert panel.apply() == SAVED
    assert panel.saved["mcp_servers"] == [
        FILES,
        {**DOCS, "name": "files"},
        {**lines, "enabled": False},
        {"name": "broken"},
    ]


def test_a_server_that_another_program_changed(tmp_path: Path) -> None:
    panel = _panel(tmp_path)
    panel.press("server:docs:1:edit")
    panel.set("server.enabled", True)
    panel.press("server.finish")
    panel.press("confirm")
    theirs = {**DOCS, "command": "another-program"}
    panel.write({"mcp_servers": [theirs]})
    assert panel.apply().startswith('Nothing was saved: another program changed "docs" meanwhile.')
    assert panel.saved["mcp_servers"] == [theirs]
    assert _servers(panel) == {"docs": ("Off", "Another program changed this meanwhile.")}

    panel.press("server:docs:0:edit")
    panel.set("server.enabled", True)
    panel.controller.leave()
    panel.write({"mcp_servers": [DOCS]})  # while the form is open
    panel.controller.open()
    panel.press("server.finish")
    assert panel.message.startswith("Another program changed this server meanwhile.")
    assert panel.row("server.enabled").value is True


@pytest.mark.parametrize("theirs", [[FILES, {"name": "third", "command": "c"}], [{**FILES, "command": "c"}]])
def test_the_switch_does_not_start_a_server_that_the_user_did_not_see(
    tmp_path: Path, theirs: list[JsonObject]
) -> None:
    panel = Panel(tmp_path, {"use_mcp_servers": False, "mcp_servers": [FILES]}).go(Tab.MCP)
    panel.set("use_mcp_servers", True)
    panel.press("confirm")
    now: JsonObject = {"use_mcp_servers": False, "mcp_servers": [*theirs]}
    panel.write(now)
    panel.go(Tab.GENERAL)
    assert "another program changed the MCP servers meanwhile" in panel.apply()
    assert (panel.saved, panel.clicked) == (now, [])
    notes = {name: note for name, (_text, note) in _servers(panel.go(Tab.MCP)).items() if note}
    assert notes == {str(theirs[-1]["name"]): "Another program changed this meanwhile."}
    row = panel.row("use_mcp_servers")
    assert (row.value, "turn them on again" in row.note) == (False, True)
    panel.set("use_mcp_servers", True)
    panel.press("confirm")
    assert panel.apply() == SAVED
    assert panel.clicked == [{("use_mcp_servers",)}]


# ------------------------------------------------------------------ the server for the open stage


@pytest.fixture
async def live(tmp_path: Path) -> AsyncGenerator[LiveController]:
    controller = LiveController(
        TwoStages(tmp_path),
        lambda: False,
        settings_path=tmp_path / "settings.json",
        clock=ManualClock(),
        windows=False,
    )
    yield controller
    await controller.close()


async def _settled(live: LiveController) -> None:
    assert live.task is not None
    await asyncio.wait_for(asyncio.shield(live.task), PATIENCE)


@pytest.fixture
def taken_port() -> Iterator[int]:
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        yield other.getsockname()[1]


async def test_the_server_for_the_open_stage_follows_apply(
    tmp_path: Path, live: LiveController, taken_port: int
) -> None:
    panel = Panel(tmp_path, live=live).go(Tab.MCP)
    assert panel.row("live.status").help == "Off. No other AI can reach the stage."
    panel.set("live_server.enabled", True)
    panel.set("live_server.port", str(taken_port))
    assert live.task is None  # until Apply
    assert panel.apply() == SAVED
    assert panel.saved["live_server"] == {"enabled": True, "port": taken_port}
    await _settled(live)
    row = panel.row("live.status")
    assert f"cannot use port {taken_port} of this computer: another program uses it" in row.help
    assert row.tone is Tone.BAD

    panel.set("live_server.port", "0")
    panel.apply()
    await _settled(live)
    first = live.url
    assert first is not None
    assert panel.row("live.status").help == f"On, at {first}, for this computer only."
    assert first in str(panel.row("live.claude_code").value)

    panel.go(Tab.LIMITS).set("budgets.max_repairs", "4")
    panel.apply()
    assert live.url == first  # it goes on with a change of something else
    panel.go(Tab.MCP).set("live_server.enabled", False)
    panel.apply()
    await _settled(live)
    assert (live.url, panel.row("live_server.enabled").value) == (None, False)


async def test_another_port_starts_the_server_again(tmp_path: Path, live: LiveController) -> None:
    panel = Panel(tmp_path, {"live_server": {"enabled": True, "port": 0}}, live=live).go(Tab.MCP)
    live.start()
    await _settled(live)
    first = live.url
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    panel.set("live_server.port", str(port))
    panel.apply()
    await _settled(live)
    assert (live.url != first, live.url) == (True, f"http://127.0.0.1:{port}/mcp")


async def test_what_another_program_wrote_does_not_turn_the_server_on(
    tmp_path: Path, live: LiveController
) -> None:
    panel = Panel(tmp_path, live=live).go(Tab.LIMITS)
    panel.set("budgets.max_repairs", "4")
    panel.write({"live_server": {"enabled": True, "port": 0}})
    assert panel.apply() == SAVED
    assert live.task is None


async def test_another_port_does_not_turn_on_what_another_program_turned_on(
    tmp_path: Path, live: LiveController
) -> None:
    panel = Panel(tmp_path, live=live).go(Tab.MCP)
    panel.set("live_server.port", "50321")
    panel.write({"live_server": {"enabled": True}})
    assert panel.apply() == SAVED
    assert panel.saved["live_server"] == {"enabled": True, "port": 50321}
    await _settled(live)
    assert (live.state.on, live.url) == (False, None)


async def test_the_button_of_a_question_that_turns_the_server_off_shows_in_the_panel(
    tmp_path: Path, live: LiveController
) -> None:
    """``LiveController.switch`` is that button. It writes the file, and what is not applied yet stays."""
    panel = Panel(tmp_path, {"live_server": {"enabled": True, "port": 0}}, live=live).go(Tab.LIMITS)
    live.start()
    await _settled(live)
    panel.set("budgets.max_repairs", "4")
    live.switch(on=False)
    await _settled(live)
    assert panel.go(Tab.MCP).row("live_server.enabled").value is False
    assert panel.row("live.status").buttons == ()
    assert panel.go(Tab.LIMITS).row("budgets.max_repairs").value == "4"
    assert panel.apply() == SAVED
    assert panel.saved["live_server"] == {"enabled": False, "port": 0}


@pytest.mark.parametrize("on", [True, False])
async def test_what_another_omniverse_chose_for_the_server_is_one_click_away(
    tmp_path: Path, live: LiveController, on: bool
) -> None:
    """The switch shows the file. This Omniverse can be the other way round, and then a button says so."""
    panel = Panel(tmp_path, {"live_server": {"enabled": not on, "port": 0}}, live=live).go(Tab.MCP)
    live.start()
    if not on:
        await _settled(live)
    panel.write({"live_server": {"enabled": on, "port": 0}})
    panel.controller.open()
    assert (panel.row("live_server.enabled").value, live.state.on) == (on, not on)
    (button,) = panel.row("live.status").buttons
    assert button.label == ("Turn it on here" if on else "Turn it off here")
    panel.press(button.id)
    await _settled(live)
    assert (live.url is not None) is on
    assert panel.row("live.status").buttons == ()
    assert panel.saved["live_server"] == {"enabled": on, "port": 0}


async def test_the_token_is_shown_only_when_asked_and_goes_with_the_panel(
    tmp_path: Path, live: LiveController
) -> None:
    store = TokenStore(tmp_path / TOKEN_FILE)
    token = store.renew()
    panel = Panel(tmp_path, live=live).go(Tab.MCP)
    assert "<press-Show-the-token>" in str(panel.row("live.claude_code").value)
    panel.press("live.token")
    assert token in str(panel.row("live.claude_code").value)
    assert token in str(panel.row("live.codex_token").value)
    assert token not in repr(panel.state)
    for typed_stays in (False, True):  # also if a question takes the place of the panel
        panel.controller.leave(typed_stays=typed_stays)
        assert token not in json.dumps([str(row.value) for row in panel.state.rows])
        assert token not in str(panel.view.values.values())  # the window let go of it too
        panel.controller.open()
        assert token not in json.dumps([str(row.value) for row in panel.state.rows])
        panel.press("live.token")

    panel.press("live.new_token")
    row = panel.question
    assert row is not None
    assert row.question is not None
    assert "Every AI loses its connection" in row.question.text
    assert store.read() == token
    panel.press("confirm")
    assert store.read() != token


# ------------------------------------------------------------------ the server for a file


@pytest.mark.parametrize("named", [False, True])
def test_the_lines_for_another_ai_start_the_server_that_reads_these_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, named: bool
) -> None:
    folder = tmp_path / "my settings"
    folder.mkdir()
    if named:
        monkeypatch.setenv(SETTINGS_PATH_VARIABLE, str(folder / "settings.json"))
    panel = Panel(folder).go(Tab.MCP)
    line = str(panel.row("file_setup.claude_code").value)
    servers = json.loads(str(panel.row("file_setup.json").value))["mcpServers"]
    assert servers["lm-chat"]["command"] == "lmchat-mcp"
    assert line.startswith("claude mcp add --transport stdio lm-chat -- lmchat-mcp --stage ")
    commands = [servers["lm-chat"]["args"]]
    if sys.platform != "win32":  # shlex reads the backslashes of a path as escapes
        commands.append(shlex.split(line.partition(" -- lmchat-mcp ")[2]))
    for arguments in commands:
        options = build_parser().parse_args(arguments)
        assert options.stage == Path("<path-to>/scene.usda")
        assert options.settings == (panel.file if named else None)
        assert (options.allow_writes, options.save_on_exit) == (None, None)  # the settings decide


def test_the_lines_without_a_panel() -> None:
    line, lines = file_setup_lines()
    assert "--settings" not in f"{line}{lines}"
