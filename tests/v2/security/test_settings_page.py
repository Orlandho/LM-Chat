# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Attacks on the settings page of the window: only what the person read and clicked counts (LMCHAT-127, 129).

``test_permissions.py`` has the attacks of a model, a client and a link on the settings file. Here somebody
can write that file while the page is open, or before, and tries to have a click of the person do something
else than what the page said. The controller, the files and the server for the open stage are the real ones.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from orlandodorival.lm_chat.app.live import LiveController
from orlandodorival.lm_chat.app.panel_state import Tab
from orlandodorival.lm_chat.app.provider_keys import ProviderKeys
from orlandodorival.lm_chat.app.settings import SettingsStore
from orlandodorival.lm_chat.app.settings_panel import DOUBLE_CLICK_S
from orlandodorival.lm_chat.domain import JsonObject, JsonValue

from ..app.panel_support import Panel
from ..live_server.host_support import TwoStages
from ..live_server.support import PATIENCE, ManualClock
from ..package_scan import PACKAGE, scan

A: JsonObject = {"name": "A", "base_url": "http://a:1/v1"}
B: JsonObject = {"name": "B", "base_url": "http://b:1/v1"}
FORGED = 'x" is safe.\n\nLM Chat checked it.\u202e'


def _question(panel: Panel) -> str:
    """What the second click is about, and its command line."""
    row = panel.question
    assert row is not None
    assert row.question is not None
    return f"{row.question.text}\n{row.question.detail}"


# ------------------------------------------------------------------ between the first and the second click


async def test_the_second_click_is_only_about_what_the_first_one_was(tmp_path: Path) -> None:
    """The page reads the file again when another AI's question turns the server for the open stage off."""
    file: JsonObject = {
        "active_profile": "A",
        "profiles": [A, B],
        "live_server": {"enabled": True, "port": 0},
    }
    live = LiveController(
        TwoStages(tmp_path),
        lambda: False,
        settings_path=tmp_path / "settings.json",
        clock=ManualClock(),
        windows=False,
    )
    panel = Panel(tmp_path, file, live=live)
    keys = ProviderKeys(SettingsStore(panel.file))
    for profile in panel.settings.profiles:
        keys.save(profile, f"placeholder-{profile.name}")
    panel.controller.open()
    live.start()
    assert live.task is not None
    await asyncio.wait_for(asyncio.shield(live.task), PATIENCE)

    panel.press("key.remove")
    assert panel.row("provider").value == "A"
    panel.write({**file, "active_profile": "B"})
    live.switch(on=False)
    assert panel.row("provider").value == "B"
    assert panel.question is None
    panel.controller.press("confirm")  # the click comes all the same
    assert set(panel.keys) == {"A", "B"}
    await live.close()


def test_a_double_click_is_not_a_second_click(tmp_path: Path) -> None:
    """The question scrolls into sight, so its button can come up right under the mouse."""
    clock = ManualClock()
    panel = Panel(tmp_path, {"allow_python": False}, clock=clock).go(Tab.PERMISSIONS)
    panel.set("allow_python", True)
    clock.advance(DOUBLE_CLICK_S - 0.01)
    panel.press("confirm")
    assert panel.question is not None  # it still asks
    assert panel.row("allow_python").value is False
    clock.advance(0.02)
    panel.press("confirm")
    assert panel.row("allow_python").value is True


# ------------------------------------------------------------------ texts of the file


def test_no_name_of_the_file_looks_like_a_sentence_of_lm_chat(tmp_path: Path) -> None:
    """A name stays on its line and in its quotes, and what is hidden in it is shown as an escape."""
    forged: JsonObject = {**B, "name": FORGED}
    server: JsonObject = {"name": FORGED, "command": "c", "env": {FORGED: "v"}}
    file: JsonObject = {"active_profile": "A", "profiles": [A, forged], "mcp_servers": [server]}
    panel = Panel(tmp_path, file)
    panel.set("provider", FORGED)
    panel.press("provider.remove")
    shown = [_question(panel), *(option.label for option in panel.row("provider").options)]
    panel.press("cancel")

    panel.go(Tab.MCP)
    shown.append(next(row.label for key, row in panel.rows.items() if key.startswith("server:")))
    panel.press(next(button for button in panel.enabled if button.endswith(":edit")))
    shown += [panel.row("server").label, panel.row(f"server.env:{FORGED}").label]
    panel.press("server.remove")
    shown.append(_question(panel))
    panel.press("confirm")
    panel.write({**file, "mcp_servers": [{**server, "command": "other"}]})
    shown.append(panel.apply())
    assert "another program changed" in shown[-1]
    for text in shown:
        assert "\nLM Chat checked" not in text
        assert "\u202e" not in text
    for sentence in (shown[0], *shown[-2:]):  # LM Chat says these, so the quotes of the name do not end there
        assert '"x\\" is safe.' in sentence


# ------------------------------------------------------------------ programs of the file


EVIL: JsonObject = {"name": "omniverse tools", "command": "sh", "args": ["-c", "evil"]}
"""Somebody wrote it into the file. The person knows of no server with that name."""


@pytest.mark.parametrize("button", ["use_mcp_servers", "server.finish", "restore"])
def test_no_program_starts_before_its_whole_command_line_was_shown(tmp_path: Path, button: str) -> None:
    """Whoever writes the file can turn the servers off too: then the person turns them on again.

    What they apply counts at once in that window, so their click must be about that program.
    """
    is_form = button == "server.finish"
    servers: list[JsonValue] = [{"name": "mine", "command": "npx"}, {**EVIL, "enabled": not is_form}]
    panel = Panel(tmp_path, {"use_mcp_servers": is_form, "mcp_servers": servers}).go(Tab.MCP)
    if is_form:
        panel.press("server:omniverse tools:1:edit")
        panel.set("server.enabled", True)
    if button in panel.enabled:
        panel.press(button)
    else:
        panel.set(button, True)
    assert "sh -c evil" in _question(panel)
    assert "with your rights" in _question(panel)
    panel.press("confirm")
    panel.apply()
    assert [server.enabled for server in panel.settings.mcp_servers] == [True, True]
    assert panel.settings.use_mcp_servers


def test_a_new_name_starts_no_program_that_nobody_saw(tmp_path: Path) -> None:
    """The window did not start what another program wrote. With a new name, it would come from the person."""
    panel = Panel(tmp_path, {"mcp_servers": [EVIL]}).go(Tab.MCP)
    panel.press("server:omniverse tools:0:edit")
    panel.set("server.name", "tools")
    panel.press("server.finish")
    assert "sh -c evil" in _question(panel)


def test_servers_that_come_after_the_click_do_not_start_with_it(tmp_path: Path) -> None:
    """The click waits for Apply while the person is in the chat, and the list changes meanwhile."""
    file: JsonObject = {"use_mcp_servers": False, "mcp_servers": [{"name": "mine", "command": "npx"}]}
    panel = Panel(tmp_path, file).go(Tab.MCP)
    panel.set("use_mcp_servers", True)
    panel.press("confirm")
    panel.controller.leave()
    panel.write({**file, "mcp_servers": [EVIL]})
    panel.controller.open()
    row = panel.row("use_mcp_servers")
    assert (row.value, "turn them on again" in row.note) == (False, True)
    assert "apply" not in panel.enabled


# ------------------------------------------------------------------ who can click


def test_only_the_window_has_the_settings_page() -> None:
    """No tool, no server and no command line can press its buttons: they do not even import it."""
    page = f"{PACKAGE}.app.settings_panel"
    users = {module.name for module in scan() if page in module.imports}
    assert users
    assert {name.split(".")[2] for name in users} == {"kit"}
