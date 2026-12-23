# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Use the installed commands ``lmchat-mcp`` and ``lmchat`` as a client and as a user would.

    python tests/check_commands.py --stage /scene.usda [--save-to /tmp/out.usda] -- docker exec -i box

What follows ``--`` is written before each command, so the same check serves a package in this
environment (nothing), in a container (``docker exec -i``), an image (``docker run --rm -i``) and
another computer (``ssh``). The paths are those that the commands see.

- MCP server: the handshake, the list of tools, a read, a change, an undo, a save if ``--save-to`` is
  given, and the end when the client closes stdin.
- Command line: a turn with a scripted model that reads the scene, changes it and answers. The model is
  a small server on 127.0.0.1. The command gets its address in the ``LM_CHAT_*`` variables, which
  ``docker`` passes on with ``-e NAME``. A container needs ``--network host`` to reach it.

It uses only the standard library, so it runs where nothing is installed. The scene needs the prim
``/World``. ``tests/test_package.py`` and the CI job that builds the package use it.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import IO, Any

LIMIT_SECONDS = 120.0
ANSWER = "The crate is in the scene."
CRATE = {"action": "create_prim", "path": "/World/Crate", "prim_type": "Cube"}
MODEL_CALLS: tuple[tuple[str, dict[str, object]], ...] = (
    ("scene_snapshot", {}),
    ("apply_scene_ops", {"ops": [CRATE]}),
)


class CheckError(Exception):
    """A command did not do what it should."""


def require(condition: object, problem: str) -> None:
    """Fail with ``problem`` unless ``condition`` holds. Not ``assert``: ``python -O`` removes it."""
    if not condition:
        raise CheckError(problem)


def command_line(prefix: Sequence[str], name: str, *arguments: str) -> list[str]:
    """``prefix``, then the command. Without a prefix, the full path of the one in ``PATH``."""
    found = name if prefix else shutil.which(name)
    if found is None:
        raise CheckError(f"{name} is not in PATH")
    return [*prefix, found, *arguments]


class McpClient:
    """JSON-RPC lines over the stdin and stdout of a server."""

    def __init__(self, process: subprocess.Popen[str]) -> None:
        self._process = process
        self._last_id = 0

    def notify(self, method: str) -> None:
        """Send a message that has no answer."""
        self._send({"jsonrpc": "2.0", "method": method})

    def request(self, method: str, **params: object) -> dict[str, Any]:
        """The result of ``method``."""
        self._last_id += 1
        self._send({"jsonrpc": "2.0", "id": self._last_id, "method": method, "params": params})
        line = _pipe(self._process.stdout).readline()
        require(line, f"the server ended instead of answering {method}")
        answer = json.loads(line)
        require(answer.get("id") == self._last_id and "result" in answer, f"{method} answered {line}")
        return answer["result"]

    def call(self, tool: str, **arguments: object) -> dict[str, Any]:
        """The result of a tool call, also of one that failed."""
        return self.request("tools/call", name=tool, arguments=arguments)

    def _send(self, message: object) -> None:
        stdin = _pipe(self._process.stdin)
        stdin.write(json.dumps(message) + "\n")
        stdin.flush()


def _pipe(stream: IO[str] | None) -> IO[str]:
    if stream is None:
        raise CheckError("the process has no pipe")
    return stream


def _worked(result: dict[str, Any]) -> str:
    text = json.dumps(result)
    require(not result.get("isError"), f"the tool failed: {text}")
    return text


@contextmanager
def _time_limit(process: subprocess.Popen[str]) -> Generator[None]:
    """End a process that hangs, so that the check fails instead of waiting for ever."""
    timer = threading.Timer(LIMIT_SECONDS, process.kill)
    timer.start()
    try:
        yield
    finally:
        timer.cancel()


def check_mcp_server(prefix: Sequence[str], stage: str, save_to: str | None) -> None:
    """Read, change, undo and save through ``lmchat-mcp``. Its log goes to stderr."""
    saving = ["--save-to", save_to] if save_to else []
    command = command_line(prefix, "lmchat-mcp", "--stage", stage, "--allow-writes", *saving)
    with (
        subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8"
        ) as process,
        _time_limit(process),
    ):
        try:
            client = McpClient(process)
            about = {"name": "check_commands", "version": "0"}
            client.request("initialize", protocolVersion="2025-06-18", capabilities={}, clientInfo=about)
            client.notify("notifications/initialized")
            tools = [tool["name"] for tool in client.request("tools/list")["tools"]]
            require({"scene_snapshot", "apply_scene_ops"} <= set(tools), f"tools: {tools}")
            require("/World" in _worked(client.call("scene_snapshot")), "/World is not in the scene")
            _worked(client.call("apply_scene_ops", ops=[CRATE]))
            _worked(client.call("undo_last"))
            if save_to:
                _worked(client.call("apply_scene_ops", ops=[CRATE]))
                saved = client.call("save_stage")
                while "still running" in json.dumps(saved):  # it is listing the files that the scene uses
                    saved = client.call("save_stage")
                _worked(saved)
            _pipe(process.stdin).close()
            require(_pipe(process.stdout).read() == "", "stdout has more than the protocol")
            require((code := process.wait()) == 0, f"exit code {code}")
        finally:
            process.kill()


class _ScriptedModel(BaseHTTPRequestHandler):
    """The streaming API of OpenAI: asks for each call of ``MODEL_CALLS``, then answers with text."""

    requests: list[dict[str, Any]]

    def do_POST(self) -> None:
        """Answer the next request."""
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        turn = len(self.requests)
        self.requests.append(body)
        delta: dict[str, object] = {"content": ANSWER}
        if turn < len(MODEL_CALLS):
            name, arguments = MODEL_CALLS[turn]
            function = {"name": name, "arguments": json.dumps(arguments)}
            delta = {"tool_calls": [{"index": 0, "id": f"call_{turn}", "function": function}]}
        finish = "tool_calls" if "tool_calls" in delta else "stop"
        choice = {"index": 0, "delta": delta, "finish_reason": finish}
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(f"data: {json.dumps({'choices': [choice]})}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, format: str, *args: object) -> None:
        """Print nothing."""


def check_cli(prefix: Sequence[str], stage: str) -> None:
    """A turn of ``lmchat`` with approved changes. Nothing is saved."""

    class Model(_ScriptedModel):
        requests: list[dict[str, Any]] = []  # noqa: RUF012 - one list for each run

    command = command_line(prefix, "lmchat", "--stage", stage, "--prompt", "Add a crate", "--approve-writes")
    with ThreadingHTTPServer(("127.0.0.1", 0), Model) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            done = subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                timeout=LIMIT_SECONDS,
                check=False,
                env={
                    **os.environ,
                    "LM_CHAT_PROVIDER": "openai",
                    "LM_CHAT_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1",
                    "LM_CHAT_MODEL": "scripted",
                    "PYTHONIOENCODING": "utf-8",
                },
            )
        finally:
            server.shutdown()
    print(done.stdout)
    require(done.returncode == 0, f"exit code {done.returncode}")
    require(ANSWER in done.stdout, "the answer of the model is not in the output")
    results = [m["content"] for m in Model.requests[-1]["messages"] if m["role"] == "tool"]
    require(len(results) == len(MODEL_CALLS), f"the model got {len(results)} results")
    require("/World" in results[0], f"the scene was not read: {results[0]}")
    require("/World/Crate" in results[1], f"the scene was not changed: {results[1]}")


def main() -> int:
    """Run both checks. Exit code 1 if one fails."""
    parser = argparse.ArgumentParser(description="Check the installed commands lmchat-mcp and lmchat.")
    parser.add_argument("--stage", required=True, metavar="FILE", help="a USD file with the prim /World")
    parser.add_argument("--save-to", metavar="FILE", help="save a copy here through the MCP server")
    parser.add_argument("--only", choices=["lmchat-mcp", "lmchat"], help="check only this command")
    parser.add_argument("prefix", nargs="*", help="what to write before each command, after --")
    arguments = parser.parse_args()
    try:
        if arguments.only != "lmchat":
            check_mcp_server(arguments.prefix, arguments.stage, arguments.save_to)
            print("lmchat-mcp: ok")
        if arguments.only != "lmchat-mcp":
            check_cli(arguments.prefix, arguments.stage)
            print("lmchat: ok")
    except (CheckError, OSError, subprocess.TimeoutExpired) as error:
        print(f"check failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
