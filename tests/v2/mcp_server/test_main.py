# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The command line, and ``python -m orlandodorival.lm_chat.mcp_server`` as a real stdio process."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import tomllib
from collections.abc import Generator, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import IO

import pytest
from mcp import Client, StdioServerParameters, stdio_client

from orlandodorival.lm_chat.mcp_server.main import main

from ..cli.helpers import CRATE, CREATE_CRATE, REPO_ROOT, copy_example

EXTENSION_ROOT = REPO_ROOT / "exts" / "orlandodorival.lm_chat"
MODULE = "orlandodorival.lm_chat.mcp_server"

INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "0"},
    },
}
INITIALIZED = {"jsonrpc": "2.0", "method": "notifications/initialized"}
LIST_TOOLS = {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}


def lines(*messages: object) -> str:
    return "".join(json.dumps(message) + "\n" for message in messages)


@pytest.fixture
def stdout_restored() -> Iterator[None]:
    """``main`` owns its process and keeps file descriptor 1 redirected; put it back."""
    saved = os.dup(1)
    yield
    os.dup2(saved, 1)
    os.close(saved)


@pytest.fixture
def process(tmp_path: Path) -> Iterator[subprocess.Popen[str]]:
    """A server that has answered ``initialize`` and is now idle. Stderr goes to server.log."""
    with idle_server(tmp_path, ["-m", MODULE, "--stage", str(copy_example(tmp_path))]) as child:
        yield child


@contextmanager
def idle_server(tmp_path: Path, arguments: list[str]) -> Generator[subprocess.Popen[str]]:
    group = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)  # so Ctrl-Break reaches only the child
    with (
        (tmp_path / "server.log").open("w", encoding="utf-8") as log,
        subprocess.Popen(
            [sys.executable, *arguments],
            cwd=EXTENSION_ROOT,
            env={**os.environ, "TF_DEBUG": "SDF_LAYER"},  # USD writes its debug output to stdout
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
            encoding="utf-8",
            creationflags=group,
        ) as child,
    ):
        try:
            send(child, INITIALIZE)
            assert json.loads(pipe(child.stdout).readline())["id"] == 1
            send(child, INITIALIZED)
            yield child
        finally:
            child.kill()


def pipe(stream: IO[str] | None) -> IO[str]:
    assert stream is not None
    return stream


def send(child: subprocess.Popen[str], message: object) -> None:
    pipe(child.stdin).write(lines(message))
    pipe(child.stdin).flush()


@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_stdio_process_end_to_end(tmp_path: Path, mode: str) -> None:
    """Both protocol eras: the 2026-07-28 revision, and the older initialize handshake."""
    file = copy_example(tmp_path)
    original = file.read_bytes()
    out = tmp_path / "out.usda"
    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-m", MODULE, "--stage", str(file), "--allow-writes", "--save-to", str(out)],
        env={"PYTHONPATH": str(EXTENSION_ROOT)},
    )
    log_file = tmp_path / "server.log"
    with log_file.open("w", encoding="utf-8") as log:
        async with Client(stdio_client(parameters, errlog=log), mode=mode, read_timeout_seconds=60) as client:
            names = [tool.name for tool in (await client.list_tools()).tools]
            applied = await client.call_tool("apply_scene_ops", {"ops": [CREATE_CRATE]})
            saved = await client.call_tool("save_stage")
            for _ in range(10):  # a busy machine can need more than one wait for the list of files
                if saved.is_error:
                    saved = await client.call_tool("save_stage")

    assert names[-3:] == ["apply_scene_ops", "undo_last", "save_stage"]
    assert applied.structured_content["data"]["created_paths"] == [CRATE]
    assert not saved.is_error
    assert '"Crate"' in out.read_text(encoding="utf-8")
    assert file.read_bytes() == original
    assert "serving" in log_file.read_text(encoding="utf-8")  # logs go to stderr


def test_stdout_carries_only_the_protocol_even_when_usd_prints(
    process: subprocess.Popen[str], tmp_path: Path
) -> None:
    # The fixture has already read the first line, written after the stage was opened.
    send(process, LIST_TOOLS)
    assert json.loads(pipe(process.stdout).readline())["id"] == 2
    pipe(process.stdin).close()
    assert pipe(process.stdout).read() == ""  # nor anything while the stage closes
    assert process.wait(timeout=20) == 0
    assert "SdfLayer" in (tmp_path / "server.log").read_text(encoding="utf-8")


def test_an_idle_server_stops_when_interrupted(process: subprocess.Popen[str], tmp_path: Path) -> None:
    # Windows can send only Ctrl-Break to one process group; the server handles both alike.
    process.send_signal(getattr(signal, "CTRL_BREAK_EVENT", signal.SIGINT))
    assert process.wait(timeout=20) == 130
    assert "Traceback" not in (tmp_path / "server.log").read_text(encoding="utf-8")


def test_a_client_that_closes_stdout_has_disconnected(process: subprocess.Popen[str], tmp_path: Path) -> None:
    pipe(process.stdout).close()
    send(process, LIST_TOOLS)
    assert process.wait(timeout=20) == 0  # with stdin still open
    assert "Traceback" not in (tmp_path / "server.log").read_text(encoding="utf-8")


SERVE_WITH_LISTING_SCRIPT = """
import sys
from orlandodorival.lm_chat.scene import list_stage_files
list_stage_files.__file__ = sys.argv.pop(1)
from orlandodorival.lm_chat.mcp_server.main import main
sys.exit(main())
"""
ENDLESS_LISTING = """
import socket
with socket.create_connection(("127.0.0.1", {port})) as test:
    test.sendall(b"up")
    test.recv(1)  # until the test ends
"""


@pytest.mark.parametrize("how", ["stdin closed", "stdout closed", "interrupted"])
def test_the_process_that_lists_the_files_ends_with_the_server(tmp_path: Path, how: str) -> None:
    script = tmp_path / "listing.py"
    with socket.create_server(("127.0.0.1", 0)) as listener:
        listener.settimeout(60)
        script.write_text(ENDLESS_LISTING.format(port=listener.getsockname()[1]), encoding="utf-8")
        arguments = ["--stage", str(copy_example(tmp_path)), "--allow-writes"]
        arguments += ["--save-to", str(tmp_path / "out.usda")]
        with idle_server(tmp_path, ["-c", SERVE_WITH_LISTING_SCRIPT, str(script), *arguments]) as server:
            listing, _ = listener.accept()
            with listing:
                listing.settimeout(60)
                assert listing.recv(2) == b"up"
                if how == "stdin closed":
                    pipe(server.stdin).close()
                elif how == "stdout closed":
                    pipe(server.stdout).close()
                    send(server, LIST_TOOLS)
                else:
                    server.send_signal(getattr(signal, "CTRL_BREAK_EVENT", signal.SIGINT))
                assert server.wait(timeout=60) == (130 if how == "interrupted" else 0)
                with suppress(ConnectionResetError):  # how Windows can report the same
                    assert listing.recv(1) == b""  # its end closed the connection


TAKE_STDOUT = """
import os, sys
from orlandodorival.lm_chat.mcp_server.main import _take_stdout
for descriptor in map(int, sys.argv[1:]):
    os.close(descriptor)
client = _take_stdout()
os.write(2, b"log")
os.write(1, b"print")
os.write(client, str(client).encode())
"""


@pytest.mark.parametrize("closed", [[], ["0"], ["2"], ["0", "2"]])
def test_the_protocol_never_takes_a_standard_descriptor(closed: list[str]) -> None:
    done = subprocess.run(
        [sys.executable, "-c", TAKE_STDOUT, *closed],
        cwd=EXTENSION_ROOT,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    )
    assert int(done.stdout) > 2  # and nothing else reached the client


@pytest.mark.usefixtures("stdout_restored")
def test_usage_and_stage_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    file = str(copy_example(tmp_path))
    assert main(["--stage", str(tmp_path / "missing.usda")]) == 1
    assert "no such file" in capsys.readouterr().err
    assert main(["--stage", file, "--allow-writes", "--save-to", file]) == 2
    assert "must not be the --stage file" in capsys.readouterr().err
    assert main(["--stage", file, "--save-to", str(tmp_path / "out.usda")]) == 2
    assert capsys.readouterr().out == ""


@pytest.mark.usefixtures("stdout_restored", "no_home")
def test_with_no_home_a_path_with_a_tilde_is_a_clear_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--stage", "~/scene.usda"]) == 1
    assert "error: no home folder is known for '~' in " in capsys.readouterr().err
    assert main(["--stage", str(copy_example(tmp_path)), "--allow-writes", "--save-to", "~/out.usda"]) == 2
    assert "error: no home folder is known for '~' in " in capsys.readouterr().err


@pytest.mark.usefixtures("stdout_restored")
def test_a_missing_sdk_is_explained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delitem(sys.modules, f"{MODULE}.server", raising=False)
    monkeypatch.setitem(sys.modules, "mcp", None)  # makes "import mcp" raise ModuleNotFoundError
    assert main(["--stage", str(copy_example(tmp_path))]) == 1
    assert "mcp-server extra" in capsys.readouterr().err


def test_the_extra_pins_what_the_tests_run_with() -> None:
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    tested = (REPO_ROOT / "requirements-test.txt").read_text(encoding="utf-8").splitlines()
    extra = project["optional-dependencies"]["mcp-server"]
    assert {pin.split("==")[0] for pin in extra} == {"mcp", "usd-core"}
    assert set(extra) <= set(tested)
