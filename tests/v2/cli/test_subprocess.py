# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``python -m orlandodorival.lm_chat.cli`` as a real process, against a local fake server.

The server speaks the OpenAI-compatible streaming API on 127.0.0.1 and answers each
request with the next scripted SSE stream, so one full turn (a tool call, then the
answer) runs through the real HTTP adapter with no network access.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import cast

import pytest
import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import TestServer

from orlandodorival.lm_chat.app.provider_keys import ProviderKeys
from orlandodorival.lm_chat.app.settings import ProviderProfile, SettingsStore
from orlandodorival.lm_chat.providers import ProviderConfig, ProviderKind

from ..tools.test_mcp import SERVER as FAKE_MCP_SERVER
from ..tools.test_mcp import has_ended
from .helpers import EXAMPLE_STAGE, REPO_ROOT, copy_example

EXTENSION_ROOT = REPO_ROOT / "exts" / "orlandodorival.lm_chat"
TIMEOUT_S = 120.0


def _chunk(delta: dict[str, object], finish: str | None = None) -> bytes:
    payload = {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    return f"data: {json.dumps(payload)}\n\n".encode()


def tool_call_stream(call_id: str, name: str, arguments: str) -> list[bytes]:
    call = {"index": 0, "id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}
    return [_chunk({"tool_calls": [call]}), _chunk({}, "tool_calls"), b"data: [DONE]\n\n"]


def text_stream(text: str) -> list[bytes]:
    return [_chunk({"role": "assistant", "content": text}), _chunk({}, "stop"), b"data: [DONE]\n\n"]


def _gemini_stream(part: dict[str, object]) -> list[bytes]:
    candidate = {"index": 0, "content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}
    return [f"data: {json.dumps({'candidates': [candidate]})}\r\n\r\n".encode()]


class ChatServer:
    """Answers each chat request with the next scripted stream; records paths, bodies and keys.

    It has the routes of the OpenAI-compatible and the Gemini streaming APIs.
    """

    def __init__(self, *streams: list[bytes]) -> None:
        self.streams = list(streams)
        self.paths: list[str] = []
        self.bodies: list[dict[str, object]] = []
        self.keys: list[str | None] = []
        self._server = TestServer(self._app(), host="127.0.0.1")

    def _app(self) -> web.Application:
        app = web.Application()
        app.router.add_post("/v1/chat/completions", self._chat)
        app.router.add_post("/v1/models/{call}", self._chat)
        return app

    async def _chat(self, request: web.Request) -> web.StreamResponse:
        self.paths.append(request.path)
        self.bodies.append(await request.json())
        self.keys.append(request.headers.get("Authorization"))
        if not self.streams:
            return web.Response(
                status=500, text='{"error": "no more scripts"}', content_type="application/json"
            )
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for chunk in self.streams.pop(0):
            await response.write(chunk)
        return response

    @property
    def base_url(self) -> str:
        return str(self._server.make_url("/v1"))

    async def start(self) -> None:
        await self._server.start_server()

    async def stop(self) -> None:
        await self._server.close()


@pytest_asyncio.fixture
async def crate_server() -> AsyncIterator[ChatServer]:
    ops = json.dumps({"ops": [{"action": "create_prim", "path": "/World/Crate", "prim_type": "Cube"}]})
    server = ChatServer(
        tool_call_stream("call_1", "apply_scene_ops", ops), text_stream("Added /World/Crate.")
    )
    await server.start()
    try:
        yield server
    finally:
        await server.stop()


# A container: a user that the system does not know, with no HOME, and a disk that is read-only. The
# audit hook refuses what Python would write, for every user and on every system. It runs before the
# package is imported, so it covers the import too.
CONTAINER = """
import errno, os, runpy, sys
try:
    import pwd
except ImportError:  # Windows
    pass
else:
    def unknown(uid):
        raise KeyError(f"getpwuid(): uid not found: {uid}")
    pwd.getpwuid = unknown
CHANGES = ("os.mkdir", "os.rename", "os.remove", "os.rmdir", "os.link", "os.symlink", "os.truncate")
def read_only(event, args):
    writes = event == "open" and not isinstance(args[0], int) and args[0] != os.devnull and (
        args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT))
    if writes or event in CHANGES:
        raise OSError(errno.EROFS, os.strerror(errno.EROFS), str(args[0]))
sys.addaudithook(read_only)
runpy.run_module("orlandodorival.lm_chat.cli", run_name="__main__", alter_sys=True)
"""
HOME_VARIABLES = ("HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH")


def _files(folder: Path) -> list[Path]:
    return sorted(folder.rglob("*"))


def cli_environment() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(EXTENSION_ROOT), os.environ.get("PYTHONPATH")]))
    env["PYTHONIOENCODING"] = "utf-8"
    return env


async def _run_cli(
    *args: str,
    stdin: bytes = b"",
    program: tuple[str, ...] = ("-m", "orlandodorival.lm_chat.cli"),
    env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        *program,
        *args,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=cli_environment() if env is None else env,
    )
    out, err = await asyncio.wait_for(process.communicate(stdin), TIMEOUT_S)
    assert process.returncode is not None
    return process.returncode, out.decode("utf-8"), err.decode("utf-8")


async def test_python_m_runs_a_full_turn_and_saves_a_copy(tmp_path: Path, crate_server: ChatServer) -> None:
    stage = copy_example(tmp_path)
    original = stage.read_text(encoding="utf-8")
    settings = tmp_path / "settings.json"
    profile = {
        "name": "Local",
        "kind": "openai_compat",
        "base_url": crate_server.base_url,
        "default_model": "m-1",
    }
    settings.write_text(json.dumps({"schema_version": 2, "active_profile": "Local", "profiles": [profile]}))
    out_file = tmp_path / "out.usda"

    code, out, err = await _run_cli(
        "--stage", str(stage), "--settings", str(settings), "--prompt", "Add a crate",
        "--approve-writes", "--save-as", str(out_file),
    )  # fmt: skip

    assert code == 0, err
    assert "Added /World/Crate." in out
    assert "-> apply_scene_ops [write]" in out
    assert 'def Cube "Crate"' in out_file.read_text(encoding="utf-8")
    assert stage.read_text(encoding="utf-8") == original
    assert len(crate_server.bodies) == 2
    first = crate_server.bodies[0]
    assert first["model"] == "m-1"
    tools = [tool["function"]["name"] for tool in first["tools"]]  # type: ignore[index, union-attr]
    assert "apply_scene_ops" in tools
    assert "run_python" not in tools  # it is on, and there is no terminal to approve it
    assert "| run_python: off (stdin or stderr is not a terminal, so nobody could approve the code)" in err


async def test_python_m_runs_a_full_turn_with_the_native_gemini_adapter(tmp_path: Path) -> None:
    ops = {"ops": [{"action": "create_prim", "path": "/World/Crate", "prim_type": "Cube"}]}
    call: dict[str, object] = {
        "functionCall": {"name": "apply_scene_ops", "args": ops},
        "thoughtSignature": "c2lnbmF0dXJl",
    }
    server = ChatServer(_gemini_stream(call), _gemini_stream({"text": "Added /World/Crate."}))
    await server.start()
    settings = tmp_path / "settings.json"
    profile = {"name": "Gemini", "kind": "gemini", "base_url": server.base_url}
    settings.write_text(json.dumps({"schema_version": 2, "active_profile": "Gemini", "profiles": [profile]}))
    out_file = tmp_path / "out.usda"
    try:
        code, out, err = await _run_cli(
            "--stage", str(copy_example(tmp_path)), "--settings", str(settings), "--provider", "gemini",
            "--model", "gemini-x", "--prompt", "Add a crate", "--approve-writes", "--save-as", str(out_file),
        )  # fmt: skip
    finally:
        await server.stop()

    assert code == 0, err
    assert "Added /World/Crate." in out
    assert 'def Cube "Crate"' in out_file.read_text(encoding="utf-8")
    assert server.paths == ["/v1/models/gemini-x:streamGenerateContent"] * 2
    second = json.dumps(server.bodies[1])
    assert "functionResponse" in second
    assert "c2lnbmF0dXJl" in second  # the thought signature goes back with its call


@pytest.mark.parametrize("same_server", [True, False], ids=["its server", "another server"])
async def test_python_m_uses_the_key_saved_in_the_window(tmp_path: Path, same_server: bool) -> None:
    """The key goes to the server that it was saved for, and to no other one that the settings name."""
    key = "placeholder-saved-key-0001"
    server = ChatServer(text_stream("Hello."))
    await server.start()
    url = server.base_url
    settings = tmp_path / "settings.json"
    profile = {"name": "Local", "base_url": url, "default_model": "m-1"}
    settings.write_text(json.dumps({"schema_version": 2, "profiles": [profile]}))
    saved_for = url if same_server else "https://models.example/v1"
    config = ProviderConfig(ProviderKind.OPENAI_COMPAT, saved_for)
    ProviderKeys(SettingsStore(settings)).save(ProviderProfile("Local", config), key)
    try:
        code, out, err = await _run_cli(
            "--stage", str(copy_example(tmp_path)), "--settings", str(settings), "--prompt", "Hi",
            "--activity-log", "json",
        )  # fmt: skip
    finally:
        await server.stop()

    assert code == 0, err
    assert "Hello." in out
    assert server.keys == ([f"Bearer {key}"] if same_server else [None])
    lines = err.splitlines()
    assert f"LM-Chat CLI | Local: m-1 | key: {'saved' if same_server else 'none'}" in lines
    warning = (
        "lmchat: WARNING: settings: The saved key of 'Local' is for https://models.example, "
        f"so it is not sent to {url.removesuffix('/v1')}; save the key again if it is for this server."
    )
    assert lines.count(warning) == (0 if same_server else 1)
    assert '"model": "m-1"' in err  # the record of the turn
    assert key not in out + err


async def test_python_m_without_a_terminal_denies_the_write(tmp_path: Path, crate_server: ChatServer) -> None:
    stage = copy_example(tmp_path)
    original = stage.read_text(encoding="utf-8")
    settings = tmp_path / "settings.json"
    profile = {
        "name": "Local",
        "kind": "openai_compat",
        "base_url": crate_server.base_url,
        "default_model": "m-1",
    }
    settings.write_text(json.dumps({"schema_version": 2, "active_profile": "Local", "profiles": [profile]}))

    code, out, err = await _run_cli(
        "--stage", str(stage), "--settings", str(settings), "--prompt", "Add a crate", "--save", stdin=b"y\n"
    )

    assert code == 0, err
    assert "denied: stdin or stderr is not a terminal" in err
    assert "Denied automatically" in out
    assert stage.read_text(encoding="utf-8") == original


def shared_settings(folder: Path, server: ChatServer, **fields: object) -> Path:
    """The settings file of a user who also has the window: its permissions, and an MCP server that works."""
    profile = {"name": "Local", "kind": "openai_compat", "base_url": server.base_url, "default_model": "m-1"}
    mcp = {
        "name": "fake",
        "command": sys.executable,
        "args": ["-I", FAKE_MCP_SERVER, "modern", str(folder / "pid")],
    }
    file = {"schema_version": 2, "active_profile": "Local", "profiles": [profile], "mcp_servers": [mcp]}
    path = folder / "settings.json"
    path.write_text(json.dumps({**file, **fields}), encoding="utf-8")
    return path


def offered_kinds(body: dict[str, object]) -> set[str]:
    """What the tools of a request are for: ``scene``, ``python`` and ``mcp``."""
    tools = cast("list[dict[str, dict[str, str]]]", body["tools"])
    names = [tool["function"]["name"] for tool in tools]
    kinds = {"run_python": "python", "apply_scene_ops": "scene"}
    return {kinds[name] for name in names if name in kinds} | {
        "mcp" for name in names if name.startswith("mcp__")
    }


PERMISSIONS = {"stage_changes": "approve-writes", "allow_python": False, "use_mcp_servers": False}
"""Each one the other way round than the default."""


async def test_the_permissions_of_the_file_hold_in_a_real_process(
    tmp_path: Path, crate_server: ChatServer
) -> None:
    """No option says anything, and nobody is there to ask (LMCHAT-124)."""
    stage = copy_example(tmp_path)
    settings = shared_settings(tmp_path, crate_server, **PERMISSIONS)

    code, _out, err = await _run_cli(
        "--stage", str(stage), "--settings", str(settings), "--prompt", "Add a crate", "--save"
    )

    assert code == 0, err
    assert 'def Cube "Crate"' in stage.read_text(encoding="utf-8")
    assert offered_kinds(crate_server.bodies[0]) == {"scene"}
    assert not (tmp_path / "pid.starts").exists()  # the MCP server was not started
    assert "Stage changes run without asking (stage_changes in the settings file)." in err.splitlines()
    off = "| run_python: off (--enable-run-python, or allow_python in the settings file)"
    assert any(line.endswith(off) for line in err.splitlines())


async def test_the_options_win_over_the_permissions_of_the_file_in_a_real_process(
    tmp_path: Path, crate_server: ChatServer
) -> None:
    stage = copy_example(tmp_path)
    original = stage.read_text(encoding="utf-8")
    settings = shared_settings(tmp_path, crate_server, **PERMISSIONS)

    code, _out, err = await _run_cli(
        "--stage", str(stage), "--settings", str(settings), "--prompt", "Add a crate", "--save",
        "--ask", "--enable-run-python", "--with-mcp",
    )  # fmt: skip

    assert code == 0, err
    assert stage.read_text(encoding="utf-8") == original
    assert "denied: stdin or stderr is not a terminal" in err
    assert offered_kinds(crate_server.bodies[0]) == {"scene", "python", "mcp"}
    assert "in the settings file)" not in err


async def test_the_time_of_the_file_to_start_an_mcp_server_holds_in_a_real_process(tmp_path: Path) -> None:
    """The server runs and never answers. With the default, this would take a minute (LMCHAT-65)."""
    server = ChatServer(text_stream("hi"))
    await server.start()
    settings = shared_settings(tmp_path, server, mcp_start_timeout_s=0.5)
    settings.write_text(settings.read_text(encoding="utf-8").replace('"modern"', '"modern+mute"'), "utf-8")
    try:
        code, _out, err = await _run_cli(
            "--stage", str(copy_example(tmp_path)), "--settings", str(settings), "--prompt", "hi"
        )
    finally:
        await server.stop()
    assert code == 0, err
    assert "answered nothing within 0.5 s" in err
    assert "To give it more time, raise mcp_start_timeout_s in the settings" in err
    assert offered_kinds(server.bodies[0]) == {"scene"}


async def test_a_container_with_no_home_and_a_read_only_disk_completes_a_turn(
    tmp_path: Path, crate_server: ChatServer
) -> None:
    """Provider, address, model and key come from variables only, and no file is written."""
    stage = copy_example(tmp_path)
    key = "sk-SENTINEL-0123456789"
    env = {name: value for name, value in cli_environment().items() if name.upper() not in HOME_VARIABLES}
    env |= {
        "LM_CHAT_PROVIDER": "openai",
        "LM_CHAT_BASE_URL": crate_server.base_url,
        "LM_CHAT_MODEL": "m-env",
        "OPENAI_API_KEY": key,
        "HTTP_PROXY": "http://127.0.0.1:9",  # not for a server on this machine
    }
    before = _files(tmp_path)

    code, out, err = await _run_cli(
        "--stage",
        str(stage),
        "--prompt",
        "Add a crate",
        "--approve-writes",
        program=("-c", CONTAINER),
        env=env,
    )

    assert code == 0, err
    assert "Added /World/Crate." in out
    assert [body["model"] for body in crate_server.bodies] == ["m-env"] * 2
    assert crate_server.keys == [f"Bearer {key}"] * 2
    assert key not in out + err
    assert "this user has no home folder, and LM_CHAT_SETTINGS_PATH is not set" in err
    assert "settings: built-in (this user has no home folder)" in err
    assert f"server: {crate_server.base_url.removesuffix('/v1')} (LM_CHAT_BASE_URL)" in err
    assert _files(tmp_path) == before


async def test_the_container_of_the_tests_refuses_to_write(tmp_path: Path) -> None:
    """Without this, the test above could pass although the disk of its container is not read-only."""
    env = {name: value for name, value in cli_environment().items() if name.upper() not in HOME_VARIABLES}
    probe = CONTAINER.partition("runpy.run_module")[0] + "\n".join(
        [
            "import pathlib",
            "new = sys.argv[1]",
            "for attempt in (pathlib.Path.home, lambda: open(new, 'w'), lambda: os.mkdir(new)):",
            "    try:",
            "        attempt()",
            "    except Exception as error:",
            "        print(type(error).__name__)",
        ]
    )
    code, out, err = await _run_cli(str(tmp_path / "new"), program=("-c", probe), env=env)
    assert (code, out.split()) == (0, ["RuntimeError", "OSError", "OSError"]), err


class SilentServer(ChatServer):
    """After its scripts, it takes the next request and does not answer until ``stop``."""

    def __init__(self, *streams: list[bytes]) -> None:
        super().__init__(*streams)
        self.asked = asyncio.Event()
        self._ends = asyncio.Event()

    async def _chat(self, request: web.Request) -> web.StreamResponse:
        if not self.streams:
            self.asked.set()
            await self._ends.wait()
        return await super()._chat(request)

    async def stop(self) -> None:
        self._ends.set()
        await super().stop()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows ends a process without a signal")
@pytest.mark.parametrize(("name", "code"), [("SIGTERM", 143), ("SIGHUP", 129)])
async def test_a_stop_signal_ends_the_cli_and_the_servers_it_started(
    tmp_path: Path, name: str, code: int
) -> None:
    """In the middle of a turn that has changed the stage, with an MCP server that has a child process."""
    ops = {"ops": [{"action": "create_prim", "path": "/World/Crate", "prim_type": "Cube"}]}
    server = SilentServer(tool_call_stream("call_1", "apply_scene_ops", json.dumps(ops)))
    await server.start()
    stage, settings, pid_file = copy_example(tmp_path), tmp_path / "settings.json", tmp_path / "mcp.pid"
    data = {
        "schema_version": 2,
        "active_profile": "Local",
        "profiles": [
            {"name": "Local", "kind": "openai_compat", "base_url": server.base_url, "default_model": "m-1"}
        ],
        "mcp_servers": [
            {
                "name": "fake",
                "command": sys.executable,
                "args": [FAKE_MCP_SERVER, "modern+child", str(pid_file)],
            }
        ],
    }
    settings.write_text(json.dumps(data), encoding="utf-8")
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "orlandodorival.lm_chat.cli", "--stage", str(stage),
        "--settings", str(settings), "--prompt", "Add a crate", "--approve-writes", "--save",
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
        env=cli_environment(),
    )  # fmt: skip
    try:
        async with asyncio.timeout(TIMEOUT_S):
            await server.asked.wait()
            child_file = tmp_path / "mcp.pid.child"
            while not child_file.exists():  # noqa: ASYNC110 - another process creates it
                await asyncio.sleep(0.02)
            process.send_signal(getattr(signal, name))
            process.send_signal(getattr(signal, name))  # one more changes nothing
            _, err = await process.communicate()
            assert process.returncode == code, err.decode()
            assert f"1 change was not saved: {name} ended the session." in err.decode()
            assert "Traceback" not in err.decode()
            for file in (pid_file, child_file):
                while not has_ended(int(file.read_text(encoding="utf-8"))):  # noqa: ASYNC110 - as above
                    await asyncio.sleep(0.02)
    finally:
        if process.returncode is None:
            process.kill()
        await server.stop()
    assert stage.read_bytes() == EXAMPLE_STAGE.read_bytes()


async def test_python_m_help() -> None:
    code, out, _err = await _run_cli("--help")
    assert code == 0
    assert "usage: lmchat" in out
