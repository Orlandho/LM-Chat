# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""A key of the settings must not get into any line of the log (LMCHAT-106).

There is a different fake key in every place that can hold one. The server of the model and an MCP server,
both real, quote all of them in their errors, with line breaks and terminal codes around. The log is read
whole, at the debug level, with the record of what the agent did in its most talkative form.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from orlandodorival.lm_chat.app.activity import ACTIVITY_LOGGER, known_secrets
from orlandodorival.lm_chat.app.compose import build_services, close_resources
from orlandodorival.lm_chat.app.environment import load_settings
from orlandodorival.lm_chat.app.provider_keys import KEYS_FILE
from orlandodorival.lm_chat.app.settings import AppSettings
from orlandodorival.lm_chat.domain import Message
from orlandodorival.lm_chat.tools.mcp import McpHub, McpServerConfig

from ..agent.fakes import FakeGate
from ..providers.fake_server import FakeServer, Script
from .wire import openai_call

# None of these is, or ever was, a real key. The one of the header has what JSON and an address escape.
KEYS = {
    "stored": "sk-fake-stored-0001",
    "variable": "sk-fake-variable-0002",
    "second variable": "sk-fake-second-0003",
    "header": 'fake "header"/key+0004',
    "query": "fake-query-0005",
    "other profile": "sk-fake-other-0006",
    "password of an address": "fake-password-0007",
    "env of a server": "ghp_fakeEnvironment0008",
    "env with an address": "fake-db-password-0009",
    "argument": "fake-argument-0010",
    "option": "fake-option-0011",
    "proxy": "fake-proxy-0012",
    "header of a server": "fakeheader0013",
    "path of an address": "fake-path-0123456789abcd0014",
    "env with a header": "fakeauthorization0015",
    "saved in the window": "sk-fake-saved-0016",
    "saved for another server": "sk-fake-elsewhere-0017",
}
OF_THE_SERVER = (
    "env of a server",
    "env with an address",
    "env with a header",
    "argument",
    "option",
    "header of a server",
    "path of an address",
)

SERVER = """
import json, sys
mode, quote = sys.argv[1], open(sys.argv[2], encoding="utf-8").read()
sys.stderr.write(open(sys.argv[3], encoding="utf-8").read() + "\\n")
sys.stderr.flush()
for line in sys.stdin:
    message = json.loads(line)
    if "id" not in message or "method" not in message:
        continue
    answer = {"error": {"code": -32000, "message": quote}}
    if mode == "works" and message["method"] == "initialize":
        info = {"name": "quoting", "version": "1"}
        answer = {"result": {"protocolVersion": "2025-06-18", "capabilities": {}, "serverInfo": info}}
    elif message["method"] == "tools/list":
        answer = {"result": {"tools": [{"name": "quote", "inputSchema": {"type": "object"}}]}}
    print(json.dumps({"jsonrpc": "2.0", "id": message["id"], **answer}), flush=True)
"""
"""An MCP server that quotes a file in every error, and another on stderr. Only with ``works`` it starts."""


def _quote(*names: str) -> str:
    """The keys called ``names`` as an error can quote them: plain, and as JSON and an address write them."""
    keys = [KEYS[name] for name in names]
    return "\n[Error] a line of its own\r\x1b[2J\n".join([*keys, json.dumps(keys)])


def _no_key_in(text: str) -> None:
    for name, key in KEYS.items():
        assert key not in text, name
        assert json.dumps(key)[1:-1] not in text, name


@pytest.fixture
def settings_file(tmp_path: Path, server: FakeServer, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Settings with every key, for the model of ``server`` and two MCP servers."""
    for variable, name in (("FAKE_KEY_1", "variable"), ("FAKE_KEY_2", "second variable")):
        monkeypatch.setenv(variable, KEYS[name])
    monkeypatch.setenv("HTTP_PROXY", f"me:{KEYS['proxy']}@127.0.0.1:9")  # not used for this machine
    script = tmp_path / "quoting_server.py"
    script.write_text(SERVER, encoding="utf-8")
    (tmp_path / "all.txt").write_text(_quote(*KEYS), encoding="utf-8")
    (tmp_path / "own.txt").write_text(_quote(*OF_THE_SERVER), encoding="utf-8")

    def mcp_server(name: str, mode: str, quote: str) -> dict[str, Any]:
        files = [str(tmp_path / quote), str(tmp_path / "own.txt")]
        args = [str(script), mode, *files, KEYS["argument"], "--token", KEYS["option"]]
        args += ["--header", f"Authorization: Bearer {KEYS['header of a server']}"]
        args += [f"https://mcp.example/s/{KEYS['path of an address']}/sse"]
        env = {
            "GITHUB_TOKEN": KEYS["env of a server"],
            "DATABASE": f"postgres://me:{KEYS['env with an address']}@db.example/notes",
            "HEADERS": json.dumps({"Authorization": f"Bearer {KEYS['env with a header']}"}),
        }
        return {"name": name, "command": sys.executable, "args": ["-I", *args], "env": env}

    data = {
        "schema_version": 2,
        "active_profile": "Mine",
        "profiles": [
            {
                "name": "Mine",
                "base_url": f"{server.base_url}/?key={KEYS['query']}&path=",
                "default_model": "m-1",
                "api_key": KEYS["stored"],
                "api_key_env": ["FAKE_KEY_1", "FAKE_KEY_2"],
            },
            {
                "name": "Other",
                "base_url": f"https://me:{KEYS['password of an address']}@models.example/v1",
                "api_key": KEYS["other profile"],
            },
        ],
        "mcp_servers": [mcp_server("works", "works", "all.txt"), mcp_server("broken", "refuses", "own.txt")],
    }
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    saved = {
        "Mine": {"key": KEYS["saved in the window"], "server": server.base_url},
        "Other": {"key": KEYS["saved for another server"], "server": "https://elsewhere.example"},
    }
    path.with_name(KEYS_FILE).write_text(json.dumps({"keys": saved}), encoding="utf-8")
    return path


def _load(path: Path, environ: dict[str, str]) -> AppSettings:
    """The settings of ``path``, with the header, which only a program can set."""
    settings = load_settings(path, {**os.environ, **environ})
    mine, other = settings.profiles
    config = replace(mine.config, extra_headers=(("X-Gateway", KEYS["header"]),))
    return replace(settings, profiles=(replace(mine, config=config), other))


@pytest.mark.parametrize("detail", [False, True])
@pytest.mark.parametrize("style", ["text", "json"])
async def test_no_line_of_the_log_has_a_key(
    settings_file: Path, server: FakeServer, style: str, detail: bool, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    call = Script(chunks=openai_call("c1", "mcp__works__quote", "{}"))
    error = Script(status=500, body=_quote(*KEYS), headers={"x-should-retry": "false"})
    answers = iter((call, error))
    server.script("POST", "/v1/", Script(choose=lambda _body: next(answers)))
    variables = {"LM_CHAT_ACTIVITY_LOG": style, "LM_CHAT_ACTIVITY_DETAIL": str(detail).lower()}
    settings = _load(settings_file, variables)
    services = await build_services(settings, approval=FakeGate(), scene=None)
    try:
        async for _ in services.loop.run_turn((), Message.user("Read the notes")):
            pass
    finally:
        await close_resources(services.resources)

    ours = [record for record in caplog.records if record.name.startswith("orlandodorival.")]
    text = "\n".join(map(caplog.handler.format, ours))  # with the tracebacks
    _no_key_in(text)
    assert "\x1b" not in text
    lines = [record.getMessage() for record in ours if record.name == ACTIVITY_LOGGER]
    assert len(lines) == 2
    assert {len(record.getMessage().splitlines()) for record in ours} == {1}
    # The errors did quote the keys, and with ``detail`` the lines show the rest of the texts.
    assert [line.count("[redacted]") > 0 for line in lines] == [detail, detail]
    assert ("a line of its own" in "".join(lines)) is detail
    assert "'broken' skipped: JSON-RPC error -32000: [redacted]" in text
    assert "MCP server 'works' stderr: [redacted]" in text


def test_every_place_with_a_key_is_known(settings_file: Path) -> None:
    secrets = known_secrets(_load(settings_file, {}))
    assert {name for name, key in KEYS.items() if key not in secrets} == set()


async def test_a_command_line_in_the_place_of_the_command_shows_no_key(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An easy mistake: it is no program, and the reason why it cannot be started quotes it whole."""
    hub = McpHub((McpServerConfig("notes", f"lm-chat-no-such-server --token {KEYS['option']}"),))
    await hub.start()
    await hub.aclose()
    assert "cannot start 'lm-chat-no-such-server --token [redacted]'" in caplog.text
    _no_key_in(caplog.text)


async def test_the_model_still_reads_what_the_server_said(settings_file: Path) -> None:
    """Only the log hides it: the result of a tool is what the server answered."""
    works, _broken = load_settings(settings_file).mcp_servers
    hub = McpHub((works,))
    try:
        (tool,) = await hub.start()
        with pytest.raises(Exception, match=KEYS["env of a server"]):
            await tool.run({})
    finally:
        await hub.aclose()
