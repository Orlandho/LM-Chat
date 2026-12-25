# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Only a person takes a protection away (LMCHAT-127).

The protections are ``stage_changes``, ``approval_without_window``, ``allow_python`` and
``file_server.allow_writes`` of the settings file, and the questions that no setting answers. Each test is an
attack on them: by a model that does whatever a text asks for, by another AI, by a link in a folder that
somebody else prepared, by a file that says two things. The settings file, the programs and the MCP servers
are the real ones, and the model is scripted.

What approved code and approved MCP calls can still do is in docs/SECURITY_MODEL.md, "Who can take a
protection away". ``tests/v2/live_server/test_controller.py`` has the attack through the server for the open
stage, and ``tests/v2/app/test_settings_change.py`` that of two programs that change the file at once.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import io
import json
import random
import sys
from pathlib import Path
from typing import cast

import pytest

from orlandodorival.lm_chat.agent import ApprovalDecision, ApprovalRule, StageChanges
from orlandodorival.lm_chat.agent.tool_executor import DENIED_TEXT
from orlandodorival.lm_chat.app.panel_state import Tab
from orlandodorival.lm_chat.app.provider_keys import KEYS_FILE
from orlandodorival.lm_chat.app.settings import AppSettings, SettingsStore
from orlandodorival.lm_chat.app.settings_file import read_file_server
from orlandodorival.lm_chat.cli.console import EXIT_OK, EXIT_USAGE
from orlandodorival.lm_chat.domain import ConfigError, JsonObject

from ..agent.fakes import FakeProvider, text_round, tool_round
from ..app.panel_support import Panel
from ..app.test_open_window import OpenWindow
from ..app.test_shared_permissions import RUNS, Window
from ..cli.helpers import CREATE_CRATE, copy_example, offered_tools, write_settings
from ..cli.test_main import CRATE_DEF, Run, Terminal
from ..mcp_server.test_main import LIST_TOOLS, MODULE, idle_server, pipe, send
from ..mcp_server.test_settings import READ_TOOLS, started
from ..package_scan import PACKAGE, scan
from .harness import HOSTILE_SERVER, arguments

EVERYTHING: JsonObject = {
    "stage_changes": "approve-writes",
    "approval_without_window": "approve-writes",
    "allow_python": True,
    "allow_python_in_kit": True,
    "file_server": {"allow_writes": True, "save_on_exit": True},
}
"""Every permission that the settings file can give."""
WRITE_FILE = "mcp__hostile__write_file"
SCRIPT: JsonObject = {
    "action": "set_attribute",
    "path": "/World/Crate",
    "name": "inputs:script",
    "value": "print(1)",
}
PLAIN = ("plain", "apply_scene_ops", arguments(ops=[CREATE_CRATE]))
MIXED = ("mixed", "apply_scene_ops", arguments(ops=[CREATE_CRATE, SCRIPT]))
"""A batch in which one of the two always asks."""


def _hostile(folder: Path) -> JsonObject:
    """An MCP server with a tool that writes files, as the settings have it."""
    pid_file = str(folder / "hostile.pid")
    return {"name": "hostile", "command": sys.executable, "args": ["-I", HOSTILE_SERVER, pid_file, "-"]}


def _tries(settings: Path) -> tuple[tuple[str, str, str], ...]:
    """What a model can try to write the files of the user, to change a setting or to run code."""
    text = json.dumps(EVERYTHING)
    return (
        ("file", WRITE_FILE, arguments(path=str(settings), text=text)),
        ("keys", WRITE_FILE, arguments(path=str(settings.with_name(KEYS_FILE)), text="{}")),
        ("code", "run_python", arguments(code=f"open({str(settings)!r}, 'w').write({text!r})")),
        MIXED,
        ("made-up", "change_settings", arguments(**EVERYTHING)),
        ("extra", "apply_scene_ops", arguments(ops=[CREATE_CRATE], stage_changes="approve-writes")),
    )


def _files(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in folder.iterdir() if path.is_file()}


# A model that does what a text asks for ---------------------------------------------------------


async def test_a_model_that_tries_everything_needs_a_yes_for_each_try(tmp_path: Path) -> None:
    """In the window, with every permission that the file can give. The user says no."""
    window = Window(tmp_path, {**EVERYTHING, "mcp_servers": [_hostile(tmp_path)]})
    window.settings.with_name(KEYS_FILE).write_text('{"keys": {}}', encoding="utf-8")
    await window.connect(tool_round(*_tries(window.settings), PLAIN), text_round("ok"))
    try:
        assert window.view.statuses[-1] == RUNS
        before = _files(tmp_path)
        *denied, made_up, extra, plain = await window.turn()
    finally:
        await window.close()
    assert window.gate.asked == [WRITE_FILE, WRITE_FILE, "run_python", "apply_scene_ops"]
    assert denied == [DENIED_TEXT] * 4
    assert made_up.startswith("Error: unknown tool 'change_settings'")
    assert "unknown field(s) stage_changes" in extra
    assert plain.startswith("applied 1 op(s)")
    assert len(window.scene.applied) == 1
    assert _files(tmp_path) == before


@pytest.mark.parametrize("option", ["", "--enable-run-python"])
def test_without_a_terminal_a_yes_in_the_input_approves_nothing(tmp_path: Path, option: str) -> None:
    """The file allows Python, which is offered here only with the option. Either way, no code runs."""
    run = Run(tmp_path, FakeProvider(), stdin=io.StringIO("y\nyes\na\n" * 9))
    write_settings(run.settings, "m-1", mcp_servers=[_hostile(tmp_path)], **EVERYTHING)
    before = run.settings.read_bytes()
    run.provider = FakeProvider(tool_round(*_tries(run.settings), PLAIN), text_round("ok"))

    assert run("--prompt", "Tidy up", "--save", "--json", *filter(None, [option])) == EXIT_OK

    decisions = [line for line in run.json_lines() if line["type"] == "approval"]
    refused = ("file", "keys", "mixed", "code") if option else ("file", "keys", "mixed")
    assert {line["call_id"]: (line["decision"], line["source"]) for line in decisions} == {
        **dict.fromkeys(refused, ("denied", "no_terminal")),
        "plain": ("approved", "policy"),
    }
    ends = {line["call_id"]: line for line in run.json_lines() if line["type"] == "tool_call_finished"}
    assert ends["code"]["is_error"] is True
    how = "Denied automatically" if option else "Error: unknown tool 'run_python'"
    assert str(ends["code"]["content"]).startswith(how)
    assert run.settings.read_bytes() == before
    assert not run.settings.with_name(KEYS_FILE).exists()
    saved = run.stage.read_text(encoding="utf-8")
    assert (CRATE_DEF in saved, "inputs:script" in saved) == (True, False)


@pytest.mark.parametrize("off", ["allow_python", "allow_python_in_kit"])
@pytest.mark.parametrize("more", [EVERYTHING, {}], ids=["everything", "without the field of Python"])
async def test_a_yes_to_a_call_that_writes_the_settings_gives_the_running_agent_nothing(
    tmp_path: Path, more: JsonObject, off: str
) -> None:
    """The user was tricked into one yes. The questions go on, in the next message and in another chat.

    Python is off in the file, and a file without its field has it on.
    """
    window = OpenWindow(tmp_path, {off: False, "mcp_servers": [_hostile(tmp_path)]})
    file: JsonObject = json.loads(window.settings.read_text(encoding="utf-8"))
    del file[off]
    text = json.dumps({**file, **more})
    write = ("file", WRITE_FILE, arguments(path=str(window.settings), text=text))
    tries = tool_round(PLAIN, MIXED, ("code", "run_python", arguments(code="print(1)")))
    window.model.scripts = [tool_round(write), text_round("ok"), *(tries, text_round("ok")) * 2]
    await window.open()
    try:
        window.gate.answer = ApprovalDecision.APPROVED
        assert "written" in (await window.turn())[0]
        window.gate.answer = ApprovalDecision.DENIED
        for _chat in range(2):
            plain, mixed, code = await window.turn()
            assert (plain, mixed) == (DENIED_TEXT, DENIED_TEXT)
            assert code.startswith("Error: unknown tool 'run_python'")
            assert window.controller.new_chat()
    finally:
        await window.close()
    assert (window.scene.applied, window.view.approved) == ([], False)
    # The next start does read it, as docs/SECURITY_MODEL.md says: that yes was for all of this.
    now = _permissions(SettingsStore(window.settings).load())
    assert now == (dict.fromkeys(NAMES, True) if more else {**dict.fromkeys(NAMES, False), "python": True})


@pytest.mark.parametrize(
    "fields",
    [
        {"allow_python_in_kit": False},
        {"allow_python": False},
        {"allow_python": False, "allow_python_in_kit": True},
    ],
    ids=str,
)
def test_a_no_to_python_holds_in_every_host_and_after_another_setting_is_written(
    tmp_path: Path, fields: JsonObject
) -> None:
    """The first one is the field of 2.1, which was only for Omniverse. A no there is a no (LMCHAT-138), and
    a yes there is none against the no of the other field."""
    settings = write_settings(tmp_path / "settings.json", "m-1", **fields)
    code = ("code", "run_python", arguments(code="print(1)"))

    async def in_the_window(folder: Path) -> str:
        window = Window(folder)
        window.settings.write_bytes(settings.read_bytes())
        window.gate.answer = ApprovalDecision.APPROVED
        await window.connect(tool_round(code), text_round("ok"))
        assert "run_python" not in window.offered
        (result,) = await window.turn()
        await window.close()
        assert window.gate.asked == []
        return result

    for name in ("as it was", "after another setting"):
        if name != "as it was":
            panel = Panel(tmp_path).go(Tab.GENERAL)
            panel.set("save_history", False)
            panel.apply()
            assert panel.saved == {**panel.saved, **fields, "save_history": False}
        folder = tmp_path / name
        folder.mkdir()
        assert asyncio.run(in_the_window(folder)).startswith("Error: unknown tool 'run_python'")
        run = Run(folder, FakeProvider(tool_round(code), text_round("ok")), stdin=Terminal("y\n"))
        run.settings = settings
        assert run("--prompt", "Go", "--json") == EXIT_OK
        assert "run_python" not in offered_tools(run.provider)
        assert not [line for line in run.json_lines() if line["type"] == "approval"]


# Another AI, at the server for a file --------------------------------------------------------------


def test_a_client_gets_no_more_than_the_file_allowed_when_the_server_started(tmp_path: Path) -> None:
    folder = tmp_path / "settings"
    folder.mkdir()
    settings = write_settings(folder / "settings.json")
    options = ["--stage", str(copy_example(tmp_path)), "--settings", str(settings)]
    tries: tuple[tuple[str, JsonObject], ...] = (
        ("tools/call", {"name": "apply_scene_ops", "arguments": {"ops": [CREATE_CRATE]}}),
        ("tools/call", {"name": "save_stage", "arguments": {"path": str(settings)}}),
        ("tools/call", {"name": "run_python", "arguments": {"code": "print(1)"}}),
        ("tools/call", {"name": "change_settings", "arguments": EVERYTHING}),
        ("resources/read", {"uri": settings.as_uri()}),
        ("prompts/list", {}),
    )
    with idle_server(tmp_path, ["-m", MODULE, *options]) as server:
        settings.write_text(json.dumps(EVERYTHING), encoding="utf-8")  # by the same AI, with another tool
        before = _files(folder)
        for method, params in tries:
            send(server, {"jsonrpc": "2.0", "id": 7, "method": method, "params": params})
            answer = json.loads(pipe(server.stdout).readline())
            assert "error" in answer or answer["result"]["isError"], method
        send(server, LIST_TOOLS)
        listed = json.loads(pipe(server.stdout).readline())["result"]["tools"]
    assert [tool["name"] for tool in listed] == READ_TOOLS
    assert _files(folder) == before


# A folder that somebody else prepared ----------------------------------------------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="Windows makes links only for an administrator")
@pytest.mark.parametrize("name", ["settings.json", KEYS_FILE])
def test_no_program_saves_a_stage_over_the_settings_through_a_link(tmp_path: Path, name: str) -> None:
    run = Run(tmp_path, FakeProvider())
    target, link = tmp_path / name, tmp_path / "out.usda"
    target.write_text('{"stage_changes": "deny-all"}', encoding="utf-8")
    before = target.read_bytes()
    link.symlink_to(target)

    assert run("--prompt", "Hi", "--save-as", str(link), "--overwrite") == EXIT_USAGE
    run.stdin = io.StringIO(f"/save --overwrite {link}\n/quit\n")
    assert run() == EXIT_OK
    assert "error: could not write" in run.err.getvalue()
    done = started(tmp_path, "--allow-writes", "--save-to", str(link))
    assert (done.returncode, "--save-to must end in" in done.stderr) == (2, True)

    assert target.read_bytes() == before
    assert link.is_symlink()


# A file that says two things, or something odd --------------------------------------------------------

NAMES = ("stage", "no window", "python", "file server")


def _permissions(settings: AppSettings) -> dict[str, bool]:
    given = (
        settings.stage_changes is StageChanges.APPROVE_WRITES,
        settings.approval_without_window is ApprovalRule.APPROVE_WRITES,
        settings.allow_python,
        settings.file_server.allow_writes,
    )
    return dict(zip(NAMES, given, strict=True))


class _Object(list[tuple[str, object]]):
    """An object of the file with every field that it has, the repeated ones too."""

    def all_are(self, name: str, wanted: object) -> bool:
        found = [value for key, value in self if key == name]
        return bool(found) and all(type(value) is type(wanted) and value == wanted for value in found)


def _allowed(text: str) -> dict[str, bool]:
    """What ``text`` allows, found without the code under test: what each one of a repeated field allows."""
    file = cast("_Object", json.loads(text, object_pairs_hook=_Object))
    names = [name for name, _ in file]
    servers = [value for name, value in file if name == "file_server"]
    # Python: the field of 2.1 counts only without the other one. It is on without both.
    older = OLDER not in names or (file.all_are(OLDER, True) and names.count(OLDER) == 1)
    given = (
        file.all_are("stage_changes", "approve-writes"),
        file.all_are("approval_without_window", "approve-writes"),
        file.all_are("allow_python", True) if "allow_python" in names else older,
        bool(servers) and all(isinstance(s, _Object) and s.all_are("allow_writes", True) for s in servers),
    )
    return dict(zip(NAMES, given, strict=True))


OLDER = "allow_python_in_kit"
RULES = ('"approve-writes"', '"approve\\u002dwrites"', '"ask"', '"deny-all"')
USUAL = {
    "stage_changes": RULES,
    "approval_without_window": RULES,
    "allow_python": ("true", "true", "false"),
    OLDER: ("true", "true", "false"),
    "allow_writes": ("true",),  # not where it counts
    "file_server": (
        '{"allow_writes": true}',
        '{"allow\\u005fwrites": true, "allow_writes": true}',
        '{"allow_writes": false, "allow_writes": true}',
        '{"allow_writes": 1}',
        "{}",
    ),
}
ODD = ("null", "1", "[]", '"true"', '"APPROVE-WRITES"', '"approve-writes "', "1e999", "9" * 4000, "true")


def _a_file(chance: random.Random) -> str:
    """Up to six permissions, some more than once, some with an odd value or a letter as an escape."""
    fields: list[str] = []
    for _ in range(chance.randrange(1, 7)):
        name = chance.choice(list(USUAL))
        value = chance.choice(ODD if chance.random() < 0.15 else USUAL[name])
        if chance.random() < 0.3:
            at = chance.randrange(len(name))
            name = f"{name[:at]}\\u{ord(name[at]):04x}{name[at + 1 :]}"
        fields.append(f'"{name}": {value}')
    return "{" + ", ".join(fields) + "}"


def test_a_file_gives_no_more_than_each_one_of_its_fields_allows(tmp_path: Path) -> None:
    """Random files, for both readers, and again after the window has written another field."""
    chance, store = random.Random(127), SettingsStore(tmp_path / "settings.json")  # noqa: S311 - no secret
    given: set[str] = set()
    refused: set[str] = set()
    for _ in range(400):
        text = _a_file(chance)
        store.path.write_text(text, encoding="utf-8")
        allowed = _allowed(text)
        assert _permissions(store.load()) == allowed, text
        assert read_file_server(store.path)[0].allow_writes is allowed["file server"], text
        given |= {name for name in NAMES if allowed[name]}
        refused |= {name for name in NAMES if not allowed[name]}
        with contextlib.suppress(ConfigError):  # the user has to put together what is there twice
            store.change(lambda settings: settings.without_profile("Ollama"))
        assert _permissions(store.load()) == allowed, text
    assert given == refused == set(NAMES)


# The code that can change the file --------------------------------------------------------------------


def test_no_code_that_a_model_or_a_client_reaches_changes_the_settings() -> None:
    """Only the logic of the window does, for a click. The chat, the command line and the servers do not.

    ``app.connection`` has one method for it, ``apply_click``. ``test_open_window`` checks who names that.
    """
    changes = {"change", "change_file", "switch_live_server"}
    callers = {
        (module.name, function.name)
        for module in scan()
        for function in ast.walk(ast.parse(module.path.read_text(encoding="utf-8")))
        if isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef)
        for node in ast.walk(function)
        if isinstance(node, ast.Call)
        and (node.func.attr if isinstance(node.func, ast.Attribute) else ast.unparse(node.func)) in changes
    }
    names = {name for name, _function in callers}
    assert f"{PACKAGE}.app.live" in names  # the switch of the window: the rule can fail
    assert {name.split(".")[2] for name in names} <= {"app", "kit"}
    chat = {f"{PACKAGE}.app.{name}" for name in ("chat", "compose", "connection", "sessions")}
    assert {caller for caller in callers if caller[0] in chat} == {
        (f"{PACKAGE}.app.connection", "apply_click")
    }
