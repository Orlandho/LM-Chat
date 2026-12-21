# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The command line, and ``python -m orlandodorival.lm_chat.mcp_server`` as a real stdio process."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters, stdio_client

from orlandodorival.lm_chat.mcp_server.main import main

from ..cli.helpers import CRATE, CREATE_CRATE, REPO_ROOT, copy_example

EXTENSION_ROOT = REPO_ROOT / "exts" / "orlandodorival.lm_chat"
MODULE = "orlandodorival.lm_chat.mcp_server"


@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_stdio_process_end_to_end(tmp_path: Path, mode: str) -> None:
    """Both protocol eras: the 2026-07-28 revision, and the older initialize handshake."""
    file = copy_example(tmp_path)
    original = file.read_bytes()
    out = tmp_path / "out.usda"
    process = StdioServerParameters(
        command=sys.executable,
        args=["-m", MODULE, "--stage", str(file), "--allow-writes", "--save-to", str(out)],
        env={"PYTHONPATH": str(EXTENSION_ROOT)},
    )
    log_file = tmp_path / "server.log"
    with log_file.open("w", encoding="utf-8") as log:
        async with Client(stdio_client(process, errlog=log), mode=mode, read_timeout_seconds=60) as client:
            names = [tool.name for tool in (await client.list_tools()).tools]
            applied = await client.call_tool("apply_scene_ops", {"ops": [CREATE_CRATE]})
            saved = await client.call_tool("save_stage")

    assert names[-3:] == ["apply_scene_ops", "undo_last", "save_stage"]
    assert applied.structured_content["data"]["created_paths"] == [CRATE]
    assert not saved.is_error
    assert '"Crate"' in out.read_text(encoding="utf-8")
    assert file.read_bytes() == original
    assert "serving" in log_file.read_text(encoding="utf-8")  # logs go to stderr


def test_stdout_stays_empty_and_the_server_stops_when_stdin_closes(tmp_path: Path) -> None:
    done = subprocess.run(
        [sys.executable, "-m", MODULE, "--stage", str(copy_example(tmp_path))],
        cwd=EXTENSION_ROOT,
        input="",
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert (done.returncode, done.stdout) == (0, ""), done.stderr


def test_usage_and_stage_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    file = str(copy_example(tmp_path))
    assert main(["--stage", str(tmp_path / "missing.usda")]) == 1
    assert "no such file" in capsys.readouterr().err
    assert main(["--stage", file, "--allow-writes", "--save-to", file]) == 2
    assert "must not be the --stage file" in capsys.readouterr().err
    assert main(["--stage", file, "--save-to", str(tmp_path / "out.usda")]) == 2
    assert capsys.readouterr().out == ""


def test_a_missing_sdk_is_explained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delitem(sys.modules, f"{MODULE}.server", raising=False)
    monkeypatch.setitem(sys.modules, "mcp", None)  # makes "import mcp" raise ModuleNotFoundError
    assert main(["--stage", str(copy_example(tmp_path))]) == 1
    assert "mcp-server extra" in capsys.readouterr().err
