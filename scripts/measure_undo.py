# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Measure what a small change to a large USD file costs in the MCP server: time and memory.

    python scripts/measure_undo.py
    python scripts/measure_undo.py --prims 100000 --changes 200 --format usdc

It writes a stage of cubes to a temporary folder and starts the real MCP server on it, as a
process. Then it moves a cube, again and again, and at the end it undoes every step that the
server still has. It needs the packages of the server (``pip install -r requirements-test.txt``),
and no network, GPU or Omniverse.

The table has one line for each size:

- open: from the start of the process to its first answer;
- first, median and slowest: one ``apply_scene_ops`` call that moves one cube;
- undo: one ``undo_last`` call, the median, and how many steps could be undone;
- memory: what the server process has resident after it opened the file, after the changes, and
  the difference.

The figures depend on the machine: compare only runs on the same one.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

EXTENSION = Path(__file__).resolve().parents[1] / "exts" / "orlandodorival.lm_chat"
PER_GROUP = 100  # prims of one group: the group itself and its cubes
TITLES = (
    "prims", "format", "open s", "first s", "median s", "slowest s", "undo s", "undone",
    "open MB", "after MB", "added MB",
)  # fmt: skip


def write_stage(folder: Path, prims: int, format_name: str) -> Path:
    """Write a stage of about ``prims`` prims, in groups of cubes that each have a position."""
    text = folder / "cubes.usda"
    with text.open("w", encoding="utf-8") as file:
        file.write('#usda 1.0\n(\n    defaultPrim = "World"\n)\n\ndef Xform "World"\n{\n')
        for group in range(prims // PER_GROUP):
            file.write(f'    def Xform "Group_{group}"\n    {{\n')
            for cube in range(PER_GROUP - 1):
                file.write(
                    f'        def Cube "Cube_{cube}"\n        {{\n'
                    f"            double3 xformOp:translate = ({cube}, {group}, 0)\n"
                    '            uniform token[] xformOpOrder = ["xformOp:translate"]\n        }\n\n'
                )
            file.write("    }\n\n")
        file.write("}\n")
    if format_name == "usda":
        return text
    from pxr import Sdf

    crate = folder / "cubes.usdc"
    Sdf.Layer.FindOrOpen(str(text)).Export(str(crate))
    return crate


class Server:
    """The MCP server as a process, and one call at a time over its stdin and stdout."""

    def __init__(self, stage: Path, log: Path) -> None:
        # In a virtual environment on Windows, python.exe starts the real one: measure that one.
        python = getattr(sys, "_base_executable", sys.executable) if sys.platform == "win32" else sys.executable
        module = "orlandodorival.lm_chat.mcp_server"
        with log.open("w", encoding="utf-8") as errors:
            self._process = subprocess.Popen(
                [python, "-m", module, "--stage", str(stage), "--allow-writes"],
                env={**os.environ, "PYTHONPATH": os.pathsep.join([str(EXTENSION), *filter(None, sys.path)])},
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=errors,
                encoding="utf-8",
            )
        self._log = log
        self._last_id = 0
        client = {"name": "measure_undo", "version": "0"}
        self._request("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": client})
        self._send({"method": "notifications/initialized"})

    def __enter__(self) -> Server:
        return self

    def __exit__(self, *_: object) -> None:
        self._process.stdin.close()
        self._process.wait(timeout=60)

    def call(self, tool: str, arguments: dict[str, Any]) -> tuple[float, dict[str, Any]]:
        """Call ``tool``. Returns the seconds it took and its data."""
        started = time.perf_counter()
        result = self._request("tools/call", {"name": tool, "arguments": arguments})
        seconds = time.perf_counter() - started
        if result.get("isError"):
            raise SystemExit(f"{tool} failed: {result['content']}")
        return seconds, result["structuredContent"]["data"]

    def memory_mb(self) -> float | None:
        """The resident memory of the process; None where this script cannot tell."""
        pid = self._process.pid
        if sys.platform == "win32":
            command = ["powershell", "-NoProfile", "-Command", f"[long]((Get-Process -Id {pid}).WorkingSet64/1024)"]
        else:
            command = ["ps", "-o", "rss=", "-p", str(pid)]
        try:
            return int(subprocess.run(command, capture_output=True, text=True, check=True).stdout) / 1024
        except (OSError, ValueError, subprocess.CalledProcessError):
            return None

    def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self._last_id += 1
        self._send({"id": self._last_id, "method": method, "params": params})
        for line in self._process.stdout:
            message = json.loads(line)
            if message.get("id") == self._last_id:
                if "error" in message:
                    raise SystemExit(f"{method} failed: {message['error']}")
                return message["result"]
        raise SystemExit(f"the server ended:\n{self._log.read_text(encoding='utf-8')}")

    def _send(self, message: dict[str, Any]) -> None:
        self._process.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        self._process.stdin.flush()


def measure(folder: Path, prims: int, format_name: str, changes: int) -> list[str]:
    """One line of the table."""
    stage = write_stage(folder, prims, format_name)
    started = time.perf_counter()
    with Server(stage, folder / "server.log") as server:
        opened = time.perf_counter() - started
        before = server.memory_mb()
        times: list[float] = []
        for number in range(changes):
            path = f"/World/Group_{number % (prims // PER_GROUP)}/Cube_7"
            move = {"action": "set_transform", "path": path, "translate": [number, 1.5, 2]}
            times.append(server.call("apply_scene_ops", {"ops": [move]})[0])
        after = server.memory_mb()
        undos: list[float] = []
        while (undo := server.call("undo_last", {}))[1]["undone"]:
            undos.append(undo[0])
    added = None if before is None or after is None else after - before
    return [
        f"{prims:,}",
        format_name,
        *(f"{value:.3f}" for value in (opened, times[0], statistics.median(times), max(times))),
        f"{statistics.median(undos):.3f}",
        str(len(undos)),
        *("n/a" if value is None else f"{value:.0f}" for value in (before, after, added)),
    ]


def main() -> None:
    """Measure each size and print the table."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--prims", type=int, nargs="+", default=[10_000, 100_000], help="sizes of the stage")
    parser.add_argument("--changes", type=int, default=100, help="how many times to move a cube")
    parser.add_argument("--format", choices=("usda", "usdc"), default="usda", help="file format of the stage")
    options = parser.parse_args()
    if min(options.prims) < PER_GROUP or options.changes < 1:
        parser.error(f"--prims must be at least {PER_GROUP}, and --changes at least 1")
    print("  ".join(f"{title:>9}" for title in TITLES))
    for prims in options.prims:
        with tempfile.TemporaryDirectory(prefix="lm-chat-undo-") as folder:
            line = measure(Path(folder), prims, options.format, options.changes)
        print("  ".join(f"{cell:>9}" for cell in line), flush=True)


if __name__ == "__main__":
    main()
