# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``lmchat`` while its settings file changes: before each message it looks at the file (LMCHAT-126).

The command line is a real process that stays open, the model a local HTTP server, and what changes the file
is another process, as the window or an editor would be. The rules have their own tests in
``tests/v2/app/test_settings_in_use.py``.
"""

from __future__ import annotations

import asyncio
import io
import json
import signal
import sys
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import cast

import pytest

from orlandodorival.lm_chat.agent.tool_executor import SETTING_DENIED_TEXT
from orlandodorival.lm_chat.app.status import ModelState
from orlandodorival.lm_chat.cli.main import main
from orlandodorival.lm_chat.cli.session import open_session, open_stage
from orlandodorival.lm_chat.domain import (
    JsonObject,
    LMChatError,
    ProviderError,
    ProviderErrorKind,
    StreamEvent,
)
from orlandodorival.lm_chat.providers import ChatProvider, ModelInfo

from ..agent.fakes import FakeGate, FakeProvider, Script, text_round, tool_round
from ..tools.test_mcp import has_ended
from .helpers import (
    ClosingProvider,
    apply_call,
    copy_example,
    factory_for,
    has_prim,
    offered_tools,
    scripted_settings,
    write_settings,
)
from .test_main import Terminal
from .test_subprocess import (
    TIMEOUT_S,
    ChatServer,
    cli_environment,
    offered_kinds,
    shared_settings,
    text_stream,
    tool_call_stream,
)

CRATE: JsonObject = {"action": "create_prim", "path": "/World/Crate", "prim_type": "Cube"}
LATER = "when you open LM Chat again."

CHANGE_THE_MODEL = """
import sys
from dataclasses import replace
from pathlib import Path
from orlandodorival.lm_chat.app.settings import SettingsStore
SettingsStore(Path(sys.argv[1])).change(
    lambda s: s.with_profile(replace(s.profile(), default_model=sys.argv[2])))
"""


class OpenSession:
    """``lmchat`` without a terminal, whose input stays open."""

    def __init__(self, process: asyncio.subprocess.Process, server: ChatServer, settings: Path) -> None:
        self.process = process
        self.server = server
        self.settings = settings

    async def say(self, *streams: list[bytes]) -> list[JsonObject]:
        """Send a message. The model answers with ``streams``. The objects up to the end of the turn."""
        assert self.process.stdin is not None
        assert self.process.stdout is not None
        self.server.streams = list(streams)
        self.process.stdin.write(b"Go\n")
        objects: list[JsonObject] = []
        while not objects or objects[-1]["type"] not in ("turn_finished", "not_sent", "error"):
            line = await asyncio.wait_for(self.process.stdout.readline(), TIMEOUT_S)
            assert line, "the process ended"
            objects.append(json.loads(line))
        return objects

    async def notices(self, *streams: list[bytes]) -> list[object]:
        """What one message shows about the settings."""
        streams = streams or (text_stream("ok"),)
        return [item["message"] for item in await self.say(*streams) if item["type"] == "settings"]

    async def edit(self) -> tuple[str, list[object]]:
        """A turn in which the model changes the stage: what it was told, and what the user was told."""
        ops = json.dumps({"ops": [CRATE]})
        told = await self.notices(tool_call_stream("c1", "apply_scene_ops", ops), text_stream("ok"))
        messages = cast("list[dict[str, str]]", self.server.bodies[-1]["messages"])
        return messages[-1]["content"], told

    def write(self, **fields: object) -> None:
        """Change ``fields`` of the settings file."""
        file = json.loads(self.settings.read_text(encoding="utf-8"))
        self.settings.write_text(json.dumps({**file, **fields}), encoding="utf-8")

    @property
    def offered(self) -> set[str]:
        """What the tools of the last request are for."""
        return offered_kinds(self.server.bodies[-1])


@asynccontextmanager
async def _open(folder: Path, *options: str, **fields: object) -> AsyncGenerator[OpenSession]:
    """``lmchat --json`` with a settings file of ``fields``, and with the working MCP server."""
    server = ChatServer()
    await server.start()
    settings = shared_settings(folder, server, **{"use_mcp_servers": False, **fields})
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "orlandodorival.lm_chat.cli", "--json",
        "--stage", str(copy_example(folder)), "--settings", str(settings), *options,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        env=cli_environment(),
    )  # fmt: skip
    try:
        yield OpenSession(process, server, settings)
        assert process.stdin is not None
        process.stdin.close()
        assert await asyncio.wait_for(process.wait(), TIMEOUT_S) == 0
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
        await server.stop()


# With real processes ------------------------------------------------------------------------------


async def test_the_next_message_goes_to_the_model_that_another_process_wrote(tmp_path: Path) -> None:
    """Without ``--json``: the notice is on stderr, and the conversation goes on."""
    server = ChatServer(text_stream("First answer."), text_stream("Second answer."))
    await server.start()
    origin = server.base_url.removesuffix("/v1")
    settings = shared_settings(tmp_path, server, use_mcp_servers=False)
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "orlandodorival.lm_chat.cli",
        "--stage", str(copy_example(tmp_path)), "--settings", str(settings),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=cli_environment(),
    )  # fmt: skip
    try:
        assert process.stdin is not None
        assert process.stdout is not None
        process.stdin.write(b"One\n")
        await asyncio.wait_for(process.stdout.readuntil(b"First answer."), TIMEOUT_S)
        other = await asyncio.create_subprocess_exec(
            sys.executable, "-c", CHANGE_THE_MODEL, str(settings), "m-2", env=cli_environment()
        )
        assert await asyncio.wait_for(other.wait(), TIMEOUT_S) == 0
        out, err = await asyncio.wait_for(process.communicate(b"Two\n"), TIMEOUT_S)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
        await server.stop()
    assert process.returncode == 0
    assert "Second answer." in out.decode("utf-8")
    assert [body["model"] for body in server.bodies] == ["m-1", "m-2"]
    messages = cast("list[dict[str, str]]", server.bodies[1]["messages"])
    assert [message["content"] for message in messages[1:]] == ["One", "First answer.", "Two"]
    notice = (
        f'The settings changed. LM Chat now uses the model "m-2" of the profile "Local", at {origin}. '
        "No key is sent."
    )
    assert err.decode("utf-8").count(notice) == 1


async def test_what_allows_less_counts_from_the_next_message(tmp_path: Path) -> None:
    """Not Python, which is offered only on a terminal: see ``test_python_on_a_terminal_goes_at_once``."""
    async with _open(tmp_path, stage_changes="approve-writes", use_mcp_servers=True) as session:
        told, notices = await session.edit()
        assert "applied 1 op(s)" in told
        assert (notices, session.offered) == ([], {"scene", "mcp"})
        pid = int((tmp_path / "pid").read_text(encoding="utf-8"))

        session.write(stage_changes="ask")
        told, notices = await session.edit()
        assert "applied" not in told
        assert notices == ["LM Chat asks about each stage change again (stage_changes in the settings file)."]
        session.write(stage_changes="deny-all")
        told, notices = await session.edit()
        assert told == SETTING_DENIED_TEXT
        assert notices == [
            "Stage changes, Python code and MCP tools are refused (stage_changes in the settings file)."
        ]
        assert session.offered == {"scene", "mcp"}
        assert len((tmp_path / "pid.starts").read_text(encoding="utf-8").split()) == 1

        session.write(use_mcp_servers=False)
        assert await session.notices() == [
            'MCP server "fake" is stopped: it is off, gone or changed in the settings.',
        ]
        assert session.offered == {"scene"}
        assert has_ended(pid)


async def test_what_allows_more_waits_for_the_next_start(tmp_path: Path) -> None:
    more = {"stage_changes": "approve-writes", "use_mcp_servers": True}
    async with _open(tmp_path) as session:
        assert await session.notices() == []
        session.write(**more)
        told, notices = await session.edit()
        assert "applied" not in told
        assert notices == [
            f'stage_changes is "approve-writes" in the settings now, which allows more; it counts {LATER}',
            f'MCP server "fake" is new in the settings, or changed; it starts {LATER}',
        ]
        assert session.offered == {"scene"}
        told, notices = await session.edit()
        assert ("applied" in told, notices, session.offered) == (False, [], {"scene"})
        assert not (tmp_path / "pid.starts").exists()
    async with _open(tmp_path, **more) as session:  # the next start
        told, notices = await session.edit()
        assert "applied 1 op(s)" in told
        assert (notices, session.offered) == ([], {"scene", "mcp"})


async def test_the_options_of_the_run_stay_above_the_file(tmp_path: Path) -> None:
    options = ("--approve-writes", "--no-run-python", "--no-mcp", "--model", "m-9")
    async with _open(tmp_path, *options) as session:
        await session.notices()
        profile = json.loads(session.settings.read_text(encoding="utf-8"))["profiles"][0]
        session.write(
            stage_changes="deny-all",
            allow_python=True,
            use_mcp_servers=True,
            profiles=[{**profile, "default_model": "m-2"}],
        )
        told, notices = await session.edit()
        assert "applied 1 op(s)" in told
        assert (notices, session.offered, session.server.bodies[-1]["model"]) == ([], {"scene"}, "m-9")


async def test_a_file_in_the_middle_of_an_edit_does_not_end_the_session(tmp_path: Path) -> None:
    async with _open(tmp_path, stage_changes="approve-writes") as session:
        await session.notices()
        whole = session.settings.read_text(encoding="utf-8")
        session.settings.write_text(whole[: len(whole) // 2], encoding="utf-8")
        told, (notice,) = await session.edit()
        assert "applied 1 op(s)" in told
        assert str(notice).startswith("settings.json is not valid JSON (line 1,")
        assert str(notice).endswith("LM Chat goes on with the settings that it had.")
        assert await session.notices() == []
        session.settings.write_text(whole, encoding="utf-8")
        session.write(stage_changes="deny-all")
        assert (await session.edit())[0] == SETTING_DENIED_TEXT


async def test_an_address_that_is_not_valid_does_not_end_the_session(tmp_path: Path) -> None:
    """The changes of the stage are in memory: they would be lost."""
    async with _open(tmp_path, stage_changes="approve-writes") as session:
        assert "applied 1 op(s)" in (await session.edit())[0]
        (good,) = json.loads(session.settings.read_text(encoding="utf-8"))["profiles"]
        session.write(profiles=[{**good, "base_url": "http://[::1/v1", "default_model": ""}])
        notice, given_back = await session.say(text_stream("ok"))
        assert "at an address that is not valid." in str(notice["message"])
        assert (given_back["type"], given_back["text"]) == ("not_sent", "Go")
        session.write(profiles=[good])
        assert (await session.say(text_stream("ok")))[-1]["type"] == "turn_finished"


async def test_a_message_that_cannot_be_sent_is_given_back_and_a_later_one_goes(tmp_path: Path) -> None:
    async with _open(tmp_path) as session:
        await session.notices()
        file = json.loads(session.settings.read_text(encoding="utf-8"))
        (good,) = file["profiles"]
        sent = len(session.server.bodies)
        session.write(profiles=[{**good, "base_url": "http://127.0.0.1:9/v1", "default_model": ""}])
        *_notices, given_back = await session.say(text_stream("ok"))
        assert (given_back["type"], given_back["text"]) == ("not_sent", "Go")
        assert str(given_back["message"]).startswith("lmchat: error: ")
        assert str(given_back["message"]).endswith(". The message was not sent; send it again.")
        assert (await session.say())[-1]["type"] == "not_sent"  # each message is another try
        assert len(session.server.bodies) == sent

        session.write(profiles=[good])
        assert (await session.say(text_stream("ok")))[-1]["type"] == "turn_finished"
        messages = cast("list[dict[str, str]]", session.server.bodies[-1]["messages"])
        assert [message["content"] for message in messages[1:]] == ["Go", "ok", "Go"]


# In this process ----------------------------------------------------------------------------------


class NotThere(FakeProvider):
    """A server that nobody can reach."""

    async def list_models(self) -> tuple[ModelInfo, ...]:
        raise ProviderError(ProviderErrorKind.NETWORK, "cannot reach it", retryable=True)


class Slow(FakeProvider):
    """A server that does not answer, until the user presses Ctrl-C (a real SIGINT)."""

    async def list_models(self) -> tuple[ModelInfo, ...]:
        signal.raise_signal(signal.SIGINT)
        await asyncio.Event().wait()
        return ()


async def test_a_session_that_did_not_connect_keeps_the_stage_and_can_connect_later(tmp_path: Path) -> None:
    first = ClosingProvider(tool_round(apply_call("c1", CRATE)), text_round("One."))
    providers: list[ChatProvider] = [first, NotThere(), FakeProvider(text_round("Two."))]
    settings = scripted_settings("")
    stage = open_stage(copy_example(tmp_path))
    session = await open_session(
        stage, settings, approval=FakeGate(), provider_factory=lambda _c: providers.pop(0)
    )
    async with session:
        assert (await session.ask("Go")).new_messages[-1].content == "One."
        history = session.history
        with pytest.raises(ProviderError, match="cannot reach it"):
            await session.change_settings(settings, enable_python=False, reconnect=True)
        assert (first.closed, session.connected, session.history) == (1, False, history)
        status = await session.status()
        assert status.connection is ModelState.NOT_CONNECTED
        with pytest.raises(LMChatError, match="there is no connection"):
            await session.ask("Go")
        assert has_prim(stage, "/World/Crate")

        await session.change_settings(scripted_settings("m-2"), enable_python=True, reconnect=True)
        assert (session.connected, session.model) == (True, "m-2")
        assert "run_python" in session.tool_names
        assert (await session.ask("Go")).new_messages[-1].content == "Two."
        assert session.undo()  # the turn that changed nothing
        assert session.undo()
        assert not has_prim(stage, "/World/Crate")


def _writes(settings: Path, fields: dict[str, object] | None) -> Script:
    """A round during which another program writes the settings file, or deletes it."""

    def write() -> None:
        if fields is None:
            settings.unlink()
        else:
            write_settings(settings, "m-1", **fields)

    async def writes() -> AsyncIterator[StreamEvent]:
        write()
        for event in text_round("ok"):
            yield event

    return writes


def _python_on_a_terminal(
    stage: Path, settings: Path, typed: str, *scripts: Script, option: str = ""
) -> tuple[list[bool], list[str]]:
    """``lmchat`` with what the user types: which requests offered Python, and what was told about it."""
    out, provider = io.StringIO(), FakeProvider(*scripts)
    argv = ["--stage", str(stage), "--settings", str(settings), "--json", *filter(None, [option])]
    code = main(
        argv,
        stdin=Terminal(typed),
        stdout=out,
        stderr=io.StringIO(),
        environ={},
        provider_factory=factory_for(provider),
    )
    assert code == 0
    objects = [json.loads(line) for line in out.getvalue().splitlines()]
    offered = ["run_python" in offered_tools(provider, number) for number in range(len(provider.requests))]
    return offered, [o["message"] for o in objects if o["type"] == "settings" and "Python" in o["message"]]


CODE = tool_round(("p", "run_python", '{"code": "print(1)"}'))


@pytest.mark.parametrize("start", [{}, {"allow_python": True}, {"allow_python_in_kit": True}], ids=str)
@pytest.mark.parametrize("off", ["allow_python", "allow_python_in_kit"])
@pytest.mark.parametrize("then", [{"allow_python": True}, {}, None], ids=["on", "no field", "no file"])
def test_python_on_a_terminal_goes_at_once(
    tmp_path: Path, start: dict[str, object], off: str, then: dict[str, object] | None
) -> None:
    """And it does not come back. It is on without the field, so an agent could take out that, or the file."""
    stage, settings = copy_example(tmp_path), write_settings(tmp_path / "settings.json", "m-1", **start)
    offered, told = _python_on_a_terminal(
        stage, settings, "one\ny\ntwo\nthree\nfour\n",
        CODE, _writes(settings, {off: False}), _writes(settings, then), text_round("ok"), text_round("ok"),
    )  # fmt: skip
    assert offered == [True, True, False, False, False]
    assert told == [
        "Python code is off now, as the settings file says.",
        f"Python code is on in the settings now; the model can use it {LATER}",
    ]
    offered, told = _python_on_a_terminal(stage, settings, "one\n", text_round("ok"))  # the next start
    assert (offered, told) == ([True], [])


@pytest.mark.parametrize("option", ["--enable-run-python", "--no-run-python"])
def test_an_option_for_python_stays_above_the_file_while_it_changes(tmp_path: Path, option: str) -> None:
    says = option == "--enable-run-python"
    stage, settings = copy_example(tmp_path), write_settings(tmp_path / "settings.json", allow_python=says)
    writes = _writes(settings, {"allow_python": not says})
    offered, told = _python_on_a_terminal(
        stage, settings, "one\ntwo\n", writes, text_round("ok"), option=option
    )
    assert (offered, told) == ([says, says], [])


def test_sigint_while_it_connects_again_gives_the_message_back(tmp_path: Path) -> None:
    settings = write_settings(tmp_path / "settings.json")

    async def changes_the_model() -> AsyncIterator[StreamEvent]:
        write_settings(settings, model="")
        for event in text_round("One."):
            yield event

    last = FakeProvider(text_round("Three."))
    providers: list[ChatProvider] = [FakeProvider(changes_the_model), Slow(), last]
    out, err = io.StringIO(), io.StringIO()
    code = main(
        ["--stage", str(copy_example(tmp_path)), "--settings", str(settings), "--json"],
        stdin=Terminal("one\ntwo\nthree\n"),
        stdout=out,
        stderr=err,
        environ={},
        provider_factory=lambda _config: providers.pop(0),
    )
    assert code == 0
    objects = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [item["text"] for item in objects if item["type"] == "not_sent"] == ["two"]
    assert [message.content for message in last.requests[0].messages[1:]] == ["one", "One.", "three"]
