# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The memory that the undo steps of the MCP server may take, and the script that measures it."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from mcp import Client

from orlandodorival.lm_chat.mcp_server import server as server_module
from orlandodorival.lm_chat.mcp_server.server import StageServer
from orlandodorival.lm_chat.scene.usd_file import UsdFileStage

from ..cli.helpers import CRATE, CREATE_CRATE, REPO_ROOT, copy_example, usd_stage

CHANGES = 12


async def _changed(client: Client) -> None:
    assert not (await client.call_tool("apply_scene_ops", {"ops": [CREATE_CRATE]})).is_error
    for size in range(1, CHANGES):
        op = {"action": "set_attribute", "path": CRATE, "name": "size", "value": float(size)}
        assert not (await client.call_tool("apply_scene_ops", {"ops": [op]})).is_error


async def _undo_all(client: Client, stage: UsdFileStage) -> list[int]:
    """Undo until there is nothing left, and return what the server said that remained each time."""
    remaining: list[int] = []
    sizes = [*map(float, range(CHANGES - 2, 0, -1)), 2.0]  # a new cube has 2
    while (data := (await client.call_tool("undo_last")).structured_content["data"])["undone"]:
        remaining.append(data["remaining_steps"])
        if len(remaining) < CHANGES:  # the last one takes the crate away
            size = usd_stage(stage).GetAttributeAtPath(f"{CRATE}.size").Get()
            assert size == sizes[len(remaining) - 1]
    assert remaining == list(range(len(remaining)))[::-1]
    return remaining


@pytest.mark.parametrize("limit", ["everything", "half", "nothing"])
async def test_over_the_limit_the_oldest_steps_are_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: str
) -> None:
    file = copy_example(tmp_path)
    if limit == "half":
        stage = UsdFileStage.open(file)
        server = StageServer(stage, allow_writes=True)
        async with Client(server.server) as client:
            await _changed(client)
            monkeypatch.setattr(server_module, "MAX_UNDO_BYTES", stage.undo_bytes // 2)
    elif limit == "nothing":
        monkeypatch.setattr(server_module, "MAX_UNDO_BYTES", 0)

    stage = UsdFileStage.open(file)
    async with Client(StageServer(stage, allow_writes=True).server) as client:
        await _changed(client)
        undone = len(await _undo_all(client, stage))
    least, most = {"everything": (CHANGES, CHANGES), "half": (4, 8), "nothing": (1, 1)}[limit]
    assert least <= undone <= most


async def test_a_server_that_can_save_keeps_small_steps_too(tmp_path: Path) -> None:
    """It reads the USD stage to list its files. After the first checkpoint, undo would take that for code."""
    stage = UsdFileStage.open(copy_example(tmp_path))
    server = StageServer(stage, allow_writes=True, save_to=tmp_path / "out.usda")
    try:
        async with Client(server.server) as client:
            await _changed(client)
            stage.checkpoint()
            assert 0 < stage.undo_bytes < 1_000 * CHANGES
    finally:
        server.close()


def test_the_measuring_script_runs() -> None:
    script = REPO_ROOT / "scripts" / "measure_undo.py"
    done = subprocess.run(
        [sys.executable, str(script), "--prims", "200", "--changes", "3"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=240,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    titles, figures = done.stdout.splitlines()
    assert titles.split()[:2] == ["prims", "format"]
    assert figures.split()[:2] == ["200", "usda"]
    assert figures.split()[7] == "3"  # every change could be undone
