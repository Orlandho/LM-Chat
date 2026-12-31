# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``file_server`` of the settings file and the options over it, in real server processes."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from mcp import Client, StdioServerParameters, stdio_client

from ..cli.helpers import CRATE, CREATE_CRATE, EXAMPLE_STAGE, copy_example, on_disk
from .test_main import EXTENSION_ROOT, LIST_TOOLS, MODULE, call, change, idle_server, log_of, pipe, send

KEY = "placeholder-key-0000"
READ_TOOLS = ["scene_snapshot", "describe_prim", "find_prims", "audit_missing_assets", "get_layer_stack"]
CHANGE_TOOLS = ["apply_scene_ops", "undo_last"]


@pytest.fixture
def usual(_isolated_home: Path) -> Path:
    """The path of the settings file that every program of this user reads."""
    folder = _isolated_home / ".omni_lm_chat"
    folder.mkdir()
    return folder / "settings.json"


def allow(path: Path, **fields: object) -> bytes:
    """Write a settings file with ``fields`` as its ``file_server``, and a key. Returns what it holds."""
    profile = {"name": "Mine", "base_url": "http://localhost:1/v1", "api_key": KEY}
    data = {"schema_version": 2, "profiles": [profile], "file_server": fields}
    path.write_text(json.dumps(data), encoding="utf-8")
    return content(path)


def content(path: Path) -> bytes:
    return path.read_bytes()


def started(tmp_path: Path, *options: str) -> subprocess.CompletedProcess[str]:
    """A server whose client leaves at once: what it says at the start, and its exit code."""
    done = subprocess.run(
        [sys.executable, "-m", MODULE, "--stage", str(copy_example(tmp_path)), *options],
        cwd=EXTENSION_ROOT,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )
    assert done.stdout == ""
    assert "Traceback" not in done.stderr
    return done


def tools_of(done: subprocess.CompletedProcess[str]) -> list[str]:
    """The tools that the log says a server serves."""
    assert done.returncode == 0, done.stderr
    return done.stderr.partition(" with tools: ")[2].partition("\n")[0].split(", ")


def warnings_of(log: str) -> list[str]:
    return [line for line in log.splitlines() if line.startswith(("WARNING", "ERROR"))]


@pytest.mark.parametrize("on", [True, False])
async def test_a_client_can_change_the_stage_only_with_the_setting_on(
    tmp_path: Path, usual: Path, on: bool
) -> None:
    before = allow(usual, allow_writes=on)
    file = copy_example(tmp_path)
    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-m", MODULE, "--stage", str(file)],
        env={"PYTHONPATH": str(EXTENSION_ROOT)},
    )
    with (tmp_path / "server.log").open("w", encoding="utf-8") as log:
        async with Client(stdio_client(parameters, errlog=log), read_timeout_seconds=60) as client:
            names = [tool.name for tool in (await client.list_tools()).tools]
            applied = await client.call_tool("apply_scene_ops", {"ops": [CREATE_CRATE]})
            found = await client.call_tool("describe_prim", {"path": CRATE})
    assert names == READ_TOOLS + (CHANGE_TOOLS if on else [])
    assert applied.is_error is found.is_error is not on
    said = f"AI clients can change the stage, because {usual} says so (allow_writes of file_server)"
    assert log_of(tmp_path).count(said) == on
    assert content(usual) == before
    assert file.read_bytes() == EXAMPLE_STAGE.read_bytes()


WATCHED = """
import json, sys
sys.modules["aiohttp"] = None  # as where it is not installed
opened = []

def watch(event, args):
    if event == "open":
        opened.append(str(args[0]))

sys.addaudithook(watch)
from orlandodorival.lm_chat.mcp_server.main import main
report = sys.argv.pop(1)
code = main()
ours = sorted(name for name in sys.modules if name.startswith("orlandodorival.lm_chat.app"))
with open(report, "w", encoding="utf-8") as file:
    json.dump({"opened": opened, "ours": ours}, file)
sys.exit(code)
"""


def test_it_reads_the_settings_without_the_packages_of_the_chat_and_opens_no_file_with_keys(
    tmp_path: Path, usual: Path
) -> None:
    before = allow(usual, allow_writes=True)
    for name in ("provider_keys.json", "live_server_token.json"):
        usual.with_name(name).write_text(json.dumps({"keys": {"Mine": KEY}, "token": KEY}), encoding="utf-8")
    report = tmp_path / "report.json"
    script = ["-c", WATCHED, str(report), "--stage", str(copy_example(tmp_path))]
    with idle_server(tmp_path, script) as server:
        change(server, CREATE_CRATE)
        pipe(server.stdin).close()
        assert server.wait(timeout=60) == 0
    seen: dict[str, list[str]] = json.loads(report.read_text(encoding="utf-8"))
    assert {name for name in seen["opened"] if ".omni_lm_chat" in name} == {str(usual)}
    app = "orlandodorival.lm_chat.app"
    assert seen["ours"] == [app, f"{app}._files", f"{app}.settings_file"]
    assert KEY not in log_of(tmp_path)
    assert content(usual) == before
    names = ["live_server_token.json", "provider_keys.json", "settings.json"]
    assert sorted(path.name for path in usual.parent.iterdir()) == names


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ('{"file_server": {"allow_writes": true}', " is not valid JSON (line 1, column 39)"),
        (
            '{"file_server": {"allow_writes": "true"}}',
            ": 'allow_writes' must be true or false, without quotes;",
        ),
        (
            '{"file_server": {"allow_writes": 0, "allow_writes": true}}',
            ": 'allow_writes' is in the file more",
        ),
    ],
    ids=["broken", "odd", "twice"],
)
def test_a_file_that_is_not_right_leaves_the_server_read_only_with_one_warning(
    tmp_path: Path, usual: Path, text: str, problem: str
) -> None:
    usual.write_text(text, encoding="utf-8")
    with idle_server(tmp_path, ["-m", MODULE, "--stage", str(copy_example(tmp_path))]) as server:
        send(server, LIST_TOOLS)
        listed = json.loads(pipe(server.stdout).readline())["result"]["tools"]
        assert [tool["name"] for tool in listed] == READ_TOOLS
        assert call(server, "apply_scene_ops", ops=[CREATE_CRATE])["isError"]
        pipe(server.stdin).close()
        assert pipe(server.stdout).read() == ""
        assert server.wait(timeout=60) == 0
    (warning,) = warnings_of(log_of(tmp_path))
    assert f"{usual}{problem}" in warning


def test_no_settings_file_is_as_before_and_one_that_the_user_names_has_to_be_there(tmp_path: Path) -> None:
    usual = started(tmp_path)
    assert tools_of(usual) == READ_TOOLS
    assert warnings_of(usual.stderr) == []
    named = started(tmp_path, "--settings", str(tmp_path / "none.json"))
    assert tools_of(named) == READ_TOOLS
    (warning,) = warnings_of(named.stderr)
    assert f"there is no file {tmp_path / 'none.json'};" in warning


def test_an_option_wins_over_the_file_in_both_directions(
    tmp_path: Path, usual: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    allow(usual, allow_writes=True)
    assert tools_of(started(tmp_path, "--read-only")) == READ_TOOLS
    off = tmp_path / "off.json"
    allow(off, allow_writes=False)
    with_option = started(tmp_path, "--settings", str(off), "--allow-writes")
    assert tools_of(with_option) == READ_TOOLS + CHANGE_TOOLS
    assert "says so" not in with_option.stderr  # the user who wrote the option knows

    # And --settings over the variable, which wins over the usual file.
    monkeypatch.setenv("LM_CHAT_SETTINGS_PATH", str(off))
    assert tools_of(started(tmp_path)) == READ_TOOLS
    assert tools_of(started(tmp_path, "--settings", str(usual))) == READ_TOOLS + CHANGE_TOOLS

    for both in (("--allow-writes", "--read-only"), ("--save-on-exit", "--no-save-on-exit")):
        done = started(tmp_path, *both)
        assert done.returncode == 2
        assert "not allowed with argument" in done.stderr


@pytest.mark.parametrize(
    ("setting", "options", "saves"),
    [
        (True, ("--save-to",), True),
        (True, ("--save-to", "--no-save-on-exit"), False),
        (False, ("--save-to",), False),
        (False, ("--save-to", "--save-on-exit"), True),
        (True, (), False),  # there is no file to save to, and that is not an error
    ],
)
def test_saving_on_exit_comes_from_the_file_and_needs_a_file_to_save_to(
    tmp_path: Path, usual: Path, setting: bool, options: tuple[str, ...], saves: bool
) -> None:
    allow(usual, allow_writes=True, save_on_exit=setting)
    file, out = copy_example(tmp_path), tmp_path / "out.usda"
    arguments = ["-m", MODULE, "--stage", str(file), *options]
    if options:
        arguments.insert(arguments.index("--save-to") + 1, str(out))
    with idle_server(tmp_path, arguments) as server:
        change(server, CREATE_CRATE)
        pipe(server.stdin).close()
        assert server.wait(timeout=60) == 0
    ending = f"1 change was saved to {out.resolve()}" if saves else "1 change was not saved"
    assert f"the server ends, and {ending}" in log_of(tmp_path)
    assert out.exists() == saves
    if saves:
        assert 'def Cube "Crate"' in on_disk(out)
    assert file.read_bytes() == EXAMPLE_STAGE.read_bytes()


@pytest.mark.parametrize(
    ("text", "options"),
    [
        (None, ()),
        ('{"file_server": {"allow_writes": false}}', ()),
        ('{"file_server": {"allow_writes": true}', ()),
        ('{"file_server": {"allow_writes": true}}', ("--read-only",)),
    ],
    ids=["no file", "off", "broken", "--read-only"],
)
def test_a_file_to_save_to_without_permission_to_change_is_a_usage_error_as_before(
    tmp_path: Path, usual: Path, text: str | None, options: tuple[str, ...]
) -> None:
    if text is not None:
        usual.write_text(text, encoding="utf-8")
    done = started(tmp_path, "--save-to", str(tmp_path / "out.usda"), *options)
    assert done.returncode == 2
    said = "error: --save-to needs --allow-writes, or allow_writes of file_server in the settings"
    if text is not None and not text.endswith("}}"):  # the user did allow it, so that is not what is wrong
        said = (
            "error: --save-to needs permission to change the stage, and there is none: the settings file"
        )
    assert said in done.stderr


def test_no_tool_shows_or_changes_the_settings(tmp_path: Path, usual: Path) -> None:
    before = allow(usual, allow_writes=True, save_on_exit=True)
    arguments = ["--stage", str(copy_example(tmp_path)), "--save-to", str(tmp_path / "out.usda")]
    with idle_server(tmp_path, ["-m", MODULE, *arguments]) as server:
        send(server, LIST_TOOLS)
        listed: list[dict[str, Any]] = json.loads(pipe(server.stdout).readline())["result"]["tools"]
        send(server, {"jsonrpc": "2.0", "id": 4, "method": "resources/list"})
        assert "error" in json.loads(pipe(server.stdout).readline())  # tools are all that there is
    assert [tool["name"] for tool in listed] == [*READ_TOOLS, *CHANGE_TOOLS, "save_stage"]
    assert not any(word in json.dumps(listed) for word in ("settings", "file_server", "--allow-writes"))
    assert content(usual) == before
