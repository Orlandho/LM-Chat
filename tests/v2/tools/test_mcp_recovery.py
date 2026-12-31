# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""MCP servers that go down, are not there at start (LMCHAT-105) or are slow to start (LMCHAT-65), with
real server processes.

The hours and days are simulated: the hub gets a clock that moves only when the hub sleeps or the
test says so. The other limits only end a test that would otherwise wait forever.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import sys
from collections.abc import Callable, Sequence
from dataclasses import replace
from math import inf
from pathlib import Path

import pytest

from orlandodorival.lm_chat.domain import ToolExecutionError
from orlandodorival.lm_chat.tools import _mcp_rpc
from orlandodorival.lm_chat.tools._mcp_session import McpSession, RemoteTool
from orlandodorival.lm_chat.tools.base import Tool
from orlandodorival.lm_chat.tools.mcp import McpHub, McpServerConfig, McpServerState, kill_all_now

from .test_mcp import SERVER, has_ended

HOUR = 3600.0

BROKEN_SERVER = """
import os, sys
with open(sys.argv[2] + ".starts", "a+", encoding="utf-8") as starts:
    starts.write(str(os.getpid()) + "\\n")
    starts.seek(0)
    started = len(starts.readlines())
print("cannot reach the database", flush=True)  # not the protocol
sys.exit(started if sys.argv[1] == "other-code" else 7)
"""
"""A server that does not work: it says so and exits, with 7 or with another code each time."""


@pytest.fixture(autouse=True)
def _wait_long_for_the_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    """A busy machine can take seconds to end a process. These limits only end a broken test."""
    monkeypatch.setattr(_mcp_rpc, "_EXIT_CODE_WAIT_S", 60.0)
    monkeypatch.setattr(_mcp_rpc, "_EXIT_REASON_WAIT_S", 60.0)


class Time:
    """The clock and the sleep of a hub. A sleep takes no time, except the one that would pass
    ``stop_at``: it sets ``stopped`` and lasts until ``go_on`` is set."""

    def __init__(self, stop_at: float = inf) -> None:
        self.now = 0.0
        self.stop_at = stop_at
        self.waits: list[float] = []
        self.stopped = asyncio.Event()
        self.go_on = asyncio.Event()

    async def sleep(self, delay: float) -> None:
        self.waits.append(delay)
        if self.now + delay > self.stop_at:
            self.stopped.set()
            await self.go_on.wait()
        self.now += delay


def _server(name: str, tmp_path: Path, *, mode: str = "modern", script: str = SERVER) -> McpServerConfig:
    return McpServerConfig(name, sys.executable, ("-I", script, mode, str(tmp_path / f"{name}.pid")))


def _late(name: str, tmp_path: Path, *, mode: str = "modern") -> tuple[McpServerConfig, Path]:
    """A server whose program is not there yet, and where it goes."""
    script = tmp_path / f"{name}.py"
    return _server(name, tmp_path, mode=mode, script=str(script)), script


def _hub(time: Time, *configs: McpServerConfig) -> McpHub:
    hub = McpHub(configs, sleep=time.sleep, clock=lambda: time.now)
    hub.probe_timeout_s = hub.start_timeout_s = 120.0  # a slow machine starts no process twice
    hub.shutdown_grace_s = 1.0
    return hub


def _lines(name: str, suffix: str, tmp_path: Path) -> list[str]:
    path = tmp_path / f"{name}.pid.{suffix}"
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


def _tools(hub: McpHub) -> dict[str, Tool]:
    return {tool.spec.name: tool for tool in hub.tools}


async def _until(happened: Callable[[], bool]) -> None:
    """Wait for something that another process or task does. The limit only ends a broken test."""
    async with asyncio.timeout(120):
        while not happened():  # noqa: ASYNC110 - the signal can come from another process
            await asyncio.sleep(0.02)


def _logged(caplog: pytest.LogCaptureFixture, level: int) -> list[str]:
    """The messages of LM Chat at ``level`` or above, without the one about a tool of the server."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.name.startswith("orlandodorival")
        and record.levelno >= level
        and "'bad_schema'" not in record.getMessage()
    ]


async def _crash(hub: McpHub, name: str) -> None:
    with pytest.raises(ToolExecutionError, match="stopped during the call"):
        await _tools(hub)[f"mcp__{name}__crash"].run({})


async def test_a_server_that_goes_down_five_times_in_a_day_is_still_available(tmp_path: Path) -> None:
    time = Time()
    hub = _hub(time, _server("s", tmp_path))
    await hub.start()
    try:
        for _ in range(5):
            time.now += 24 * HOUR / 5
            await _crash(hub, "s")
            assert await _tools(hub)["mcp__s__echo"].run({"a": 1}) == '{"a": 1}'
    finally:
        await hub.aclose()
    assert len(_lines("s", "starts", tmp_path)) == 1 + 5


async def test_a_server_that_always_crashes_is_left_alone_but_not_for_ever(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The model calls it once a minute for an hour."""
    time = Time()
    hub = _hub(time, _server("s", tmp_path))
    await hub.start()
    crash = _tools(hub)["mcp__s__crash"]
    refused: list[str] = []
    try:
        with caplog.at_level(logging.INFO):
            for minute in range(60):
                time.now = minute * 60.0
                with pytest.raises(ToolExecutionError) as error:
                    await crash.run({})
                if "during the call" not in str(error.value):
                    refused.append(str(error.value))
        # It crashes at 0, and again after the restarts at 1, 2 and 3, at 11, 12 and 13, and so on.
        assert len(_lines("s", "starts", tmp_path)) == 1 + 6 * 3
        assert refused[0] == (
            "the MCP server 's' is not running and was already restarted 3 times in the last 600 s. "
            "It can be tried again in 420 s"
        )
        assert len(refused) == 60 - (1 + 6 * 3)
        *restarts, why = _logged(caplog, logging.WARNING)[:4]
        assert all("restarting MCP server 's'" in line for line in restarts)
        assert why == "MCP server 's' keeps stopping: it was restarted 3 times in 600 s"
        (state,) = hub.states
        assert (state.runs, state.problem) == (False, why.partition("' ")[2])
        time.now += HOUR
        assert await _tools(hub)["mcp__s__echo"].run({}) == "{}"
    finally:
        await hub.aclose()


async def test_a_server_that_went_away_is_logged_once_and_found_when_it_is_back(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config, script = _late("s", tmp_path)
    shutil.copy(SERVER, script)
    time = Time()
    hub = _hub(time, config)
    await hub.start()
    echo = _tools(hub)["mcp__s__echo"]
    try:
        await _crash(hub, "s")
        script.write_text(BROKEN_SERVER, encoding="utf-8")
        with caplog.at_level(logging.INFO):
            for minute in range(60):
                time.now = minute * 60.0
                with pytest.raises(ToolExecutionError, match=r"could not be restarted|already restarted 3"):
                    await echo.run({})
            assert len(_lines("s", "starts", tmp_path)) <= 1 + 2 * 6 * 3  # each restart launches it twice
            warnings = [text for text in _logged(caplog, logging.INFO) if "cannot be read" not in text]
            assert warnings == [
                "restarting MCP server 's' (restart 1)",
                "MCP server 's' could not be restarted: the MCP server 's' exited with code 7",
            ]
            caplog.clear()
            shutil.copy(SERVER, script)
            time.now += HOUR
            assert await echo.run({}) == "{}"
            assert _logged(caplog, logging.INFO) == ["MCP server 's' is available now"]
            # It ran, so the same reason is news again.
            await _crash(hub, "s")
            script.write_text(BROKEN_SERVER, encoding="utf-8")
            caplog.clear()
            with pytest.raises(ToolExecutionError, match="could not be restarted"):
                await echo.run({})
            assert warnings[1] in _logged(caplog, logging.WARNING)
    finally:
        await hub.aclose()


async def test_a_server_that_appears_later_gets_its_tools_offered(tmp_path: Path) -> None:
    config, script = _late("late", tmp_path)
    time = Time(stop_at=20.0)
    hub = _hub(time, config, _server("ok", tmp_path))
    at_start = await hub.start()
    try:
        assert {tool.spec.name.split("__")[1] for tool in at_start} == {"ok"}
        await time.stopped.wait()
        assert time.waits == [5, 10, 20]
        assert hub.tools == at_start
        shutil.copy(SERVER, script)
        time.go_on.set()
        await _until(lambda: hub.tools != at_start)
        tools = hub.tools
        # The order of the configuration, and the tools that were there are the same objects.
        assert [tool.spec.name.split("__")[1] for tool in tools] == ["late"] * 6 + ["ok"] * 6
        assert tools[6:] == at_start
        by_name = _tools(hub)
        assert await by_name["mcp__late__echo"].run({"b": 2}) == '{"b": 2}'
        await _crash(hub, "late")  # from now on it is a server like the others
        assert await by_name["mcp__late__echo"].run({}) == "{}"
        assert time.waits == [5, 10, 20]  # it is not tried again once it runs
    finally:
        await hub.aclose()


async def test_the_name_of_an_offered_tool_never_changes(tmp_path: Path) -> None:
    """Both servers have the same name in a tool's name, and the first one comes later."""
    config, script = _late("my server", tmp_path)
    time = Time(stop_at=0.0)
    hub = _hub(time, config, _server("my.server", tmp_path))
    at_start = {tool.spec.name: tool for tool in await hub.start()}
    try:
        await time.stopped.wait()
        shutil.copy(SERVER, script)
        time.go_on.set()
        await _until(lambda: len(hub.tools) > len(at_start))
        now = _tools(hub)
        assert len(now) == len(hub.tools) == 2 * len(at_start)
        assert {name: now[name] for name in at_start} == at_start
        [new] = [name for name in now if name.startswith("mcp__my_server__echo_")]
        await now[new].run({})
        assert _lines("my server", "calls", tmp_path) == ["echo"]
        await now["mcp__my_server__echo"].run({})
        assert _lines("my.server", "calls", tmp_path) == ["echo"]
    finally:
        await hub.aclose()


async def test_a_server_that_is_down_for_an_hour_costs_little(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config, script = _late("s", tmp_path)
    script.write_text(BROKEN_SERVER, encoding="utf-8")
    time = Time(stop_at=HOUR)
    hub = _hub(time, config)
    with caplog.at_level(logging.DEBUG):
        try:
            assert await hub.start() == ()
            assert _logged(caplog, logging.WARNING)[-1] == (
                "MCP server 's' skipped: the MCP server 's' exited with code 7; "
                "LM Chat goes on trying to start it"
            )
            caplog.clear()
            await time.stopped.wait()
            assert time.waits == [5, 10, 20, 40, 80, 160] + [300] * 11  # the last one is not over
            assert len(_lines("s", "starts", tmp_path)) == 2 * (1 + 16)  # each try launches it twice
            assert _logged(caplog, logging.INFO) == []
            caplog.clear()
            shutil.copy(SERVER, script)
            time.go_on.set()
            await _until(lambda: bool(hub.tools))
            assert _logged(caplog, logging.INFO) == ["MCP server 's' is available now"]
        finally:
            await hub.aclose()


async def test_only_new_reasons_are_logged_and_only_a_few(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """An error text can hold a number that changes each time, here the exit code."""
    config, script = _late("s", tmp_path, mode="other-code")
    script.write_text(BROKEN_SERVER, encoding="utf-8")
    time = Time(stop_at=HOUR)
    hub = _hub(time, config)
    with caplog.at_level(logging.WARNING):
        try:
            await hub.start()
            await time.stopped.wait()
        finally:
            await hub.aclose()
    skipped = [text for text in _logged(caplog, logging.WARNING) if "skipped" in text]
    assert len(set(skipped)) == len(skipped) == 5


GIVEN_UP = (
    "It was started 3 times and never answered in time, so LM Chat does not start it again. To try again, "
    "turn the LM Chat extension off and on, or restart the command line"
)


@pytest.mark.parametrize("silent", ["the handshake", "the list of tools"])
async def test_a_server_that_never_answers_is_started_only_three_times(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, silent: str
) -> None:
    """Each start may open a page to sign in (``npx mcp-remote``)."""
    handshake = silent == "the handshake"
    time = Time()
    hub = _hub(time, _server("s", tmp_path, mode="modern+mute" if handshake else "modern+listless"))
    if handshake:  # how far a start gets in this time does not matter: it ends because the time ran out
        hub.start_timeout_s = 0.3
        why = "MCP server 's' is running but answered nothing within 0.3 s"
    else:
        hub.request_timeout_s = 0.05
        why = "it started, but did not list its tools in time"
    others = asyncio.all_tasks()
    with caplog.at_level(logging.INFO):
        try:
            assert await hub.start() == ()
            await _until(lambda: asyncio.all_tasks() == others)  # it tries no more, with the hub open
            assert time.waits == [5, 10]
            assert len(_lines("s", "starts", tmp_path)) <= 3
            first, last = (text for text in _logged(caplog, logging.WARNING) if "skipped" in text)
            assert first.startswith(f"MCP server 's' skipped: {why}")
            assert first.endswith("; LM Chat goes on trying to start it")
            assert last.startswith(f"MCP server 's' skipped: {why}")
            assert last.endswith(f". {GIVEN_UP}")
        finally:
            await hub.aclose()
    assert kill_all_now() == 0


async def test_only_silent_starts_in_a_row_count(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """A server that exits is no reason to give up, and it starts the count again."""
    config, script = _late("s", tmp_path, mode="modern+listless")
    shutil.copy(SERVER, script)
    waits: list[float] = []

    async def sleep(delay: float) -> None:
        waits.append(delay)
        if len(waits) == 2:  # the third start exits, and the next three are silent again
            script.write_text(BROKEN_SERVER, encoding="utf-8")
        else:
            shutil.copy(SERVER, script)

    hub = McpHub([config], sleep=sleep)
    hub.probe_timeout_s = hub.start_timeout_s = 120.0
    hub.request_timeout_s = 0.05
    others = asyncio.all_tasks()
    try:
        await hub.start()
        await _until(lambda: asyncio.all_tasks() == others)
        assert waits == [5, 10, 20, 40, 80]
        assert _logged(caplog, logging.WARNING)[-1].endswith(GIVEN_UP)
    finally:
        await hub.aclose()


async def test_a_key_that_cannot_be_given_to_a_server_is_not_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Half an emoji, which JSON can hold: Linux and macOS cannot start the server, and Windows can."""
    config = replace(_server("s", tmp_path), env=(("API_KEY", "sk-secret-\ud83d"),))
    hub = _hub(Time(stop_at=0.0), config)
    with caplog.at_level(logging.DEBUG):
        tools = await hub.start()
        await hub.aclose()
    if sys.platform != "win32":
        assert tools == ()
        assert "skipped: unexpected error during start: UnicodeEncodeError" in caplog.text
    assert "sk-secret" not in caplog.text


async def test_a_call_that_the_server_got_before_it_died_is_not_sent_again(tmp_path: Path) -> None:
    hub = _hub(Time(), _server("s", tmp_path))
    await hub.start()
    try:
        await _crash(hub, "s")
        assert _lines("s", "calls", tmp_path) == ["crash"]
        await _tools(hub)["mcp__s__echo"].run({})  # by the server that took its place
        assert len(_lines("s", "starts", tmp_path)) == 2
        assert _lines("s", "calls", tmp_path) == ["crash", "echo"]
    finally:
        await hub.aclose()


async def _held(name: str, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> int:
    """Wait until the server runs and the hub reads what it writes. Its PID. Needs the debug log.

    Before that, asyncio may still be creating the process, and nobody could kill it yet.
    """
    await _until(lambda: "fake MCP server starting" in caplog.text)
    return int(_lines(name, "starts", tmp_path)[-1])


async def _close(hub: McpHub, how: str) -> None:
    if how == "aclose":
        await hub.aclose()
    elif how == "kill_now":
        hub.kill_now(timeout_s=60.0)
    else:
        kill_all_now(timeout_s=60.0)


@pytest.mark.parametrize("how", ["aclose", "kill_now", "kill_all_now"])
@pytest.mark.parametrize("starting", [False, True], ids=["between two tries", "during a try"])
async def test_closing_ends_the_tries(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, how: str, starting: bool
) -> None:
    caplog.set_level(logging.DEBUG)
    others = asyncio.all_tasks()
    config, script = _late("s", tmp_path)
    time = Time(stop_at=0.0)
    hub = _hub(time, config)
    await hub.start()
    await time.stopped.wait()
    shutil.copy(SERVER, script)
    pid = None
    if starting:
        (tmp_path / "s.pid.hold").touch()  # it runs, and does not answer
        time.go_on.set()
        pid = await _held("s", tmp_path, caplog)
    await _close(hub, how)
    assert pid is None or has_ended(pid)
    if how == "aclose":
        assert asyncio.all_tasks() == others
    await _until(lambda: asyncio.all_tasks() == others)  # after a kill, the event loop may go on
    time.go_on.set()
    await hub.aclose()
    assert _lines("s", "starts", tmp_path) == ([] if pid is None else [str(pid)])
    assert kill_all_now() == 0
    assert hub.tools == ()


@pytest.mark.parametrize("restart", [False, True], ids=["the first start", "a restart"])
async def test_kill_now_ends_a_server_that_is_starting(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, restart: bool
) -> None:
    others = asyncio.all_tasks()
    hub = _hub(Time(), _server("s", tmp_path))
    if restart:
        await hub.start()
        await _crash(hub, "s")
    (tmp_path / "s.pid.hold").touch()
    caplog.set_level(logging.DEBUG)
    work = asyncio.ensure_future(_tools(hub)["mcp__s__echo"].run({}) if restart else hub.start())
    pid = await _held("s", tmp_path, caplog)
    hub.kill_now(timeout_s=60.0)
    assert has_ended(pid)
    if restart:
        with pytest.raises(ToolExecutionError, match="shut down"):
            await work
    else:
        assert await work == ()
    await hub.aclose()
    assert kill_all_now() == 0
    assert asyncio.all_tasks() == others


async def test_a_kill_while_the_process_is_created_stops_it_afterwards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spawn = _mcp_rpc._spawn  # pyright: ignore[reportPrivateUsage]
    created, go_on = asyncio.Event(), asyncio.Event()

    async def slow_spawn(
        executable: str, args: tuple[str, ...], env: dict[str, str]
    ) -> _mcp_rpc.ServerProcess:
        process = await spawn(executable, args, env)
        created.set()
        await go_on.wait()
        return process

    monkeypatch.setattr(_mcp_rpc, "_spawn", slow_spawn)
    hub = _hub(Time(), _server("s", tmp_path))
    start = asyncio.create_task(hub.start())
    await created.wait()
    hub.kill_now()
    go_on.set()
    assert await start == ()
    assert kill_all_now() == 0
    assert all(has_ended(int(pid)) for pid in _lines("s", "starts", tmp_path))


async def test_a_cancelled_start_tries_nothing_again(tmp_path: Path) -> None:
    others = asyncio.all_tasks()
    time = Time()
    missing = McpServerConfig("missing", str(tmp_path / "no-such-program"))
    (tmp_path / "held.pid.hold").touch()
    hub = _hub(time, missing, _server("held", tmp_path))
    start = asyncio.create_task(hub.start())
    await _until((tmp_path / "held.pid.starts").exists)
    start.cancel()
    with pytest.raises(asyncio.CancelledError):
        await start
    assert asyncio.all_tasks() == others
    assert time.waits == []
    assert kill_all_now() == 0


async def test_a_server_that_appears_later_with_the_real_sleep_and_clock(tmp_path: Path) -> None:
    config, script = _late("s", tmp_path)
    hub = McpHub([config])
    hub.retry_wait_s = 0.01
    await hub.start()
    try:
        shutil.copy(SERVER, script)
        await _until(lambda: bool(hub.tools))
        assert await _tools(hub)["mcp__s__echo"].run({}) == "{}"
    finally:
        await hub.aclose()


# Slow to start (LMCHAT-65). ``GRACE_S`` is what the hub is told to wait. It is over when the test says so.

GRACE_S = 8.0


def _hold(name: str, tmp_path: Path) -> Path:
    """Have the server run and not answer, for as long as the file that this returns is there."""
    hold = tmp_path / f"{name}.pid.hold"
    hold.touch()
    return hold


def _servers_of(tools: Sequence[Tool]) -> list[str]:
    return [tool.spec.name.split("__")[1] for tool in tools]


async def test_a_ready_server_does_not_wait_for_a_slow_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    time = Time(stop_at=0.0)
    list_tools = McpSession.list_tools

    async def list_and_end_the_grace(self: McpSession, timeout_s: float) -> tuple[RemoteTool, ...]:
        tools = await list_tools(self, timeout_s)
        time.go_on.set()
        return tools

    monkeypatch.setattr(McpSession, "list_tools", list_and_end_the_grace)
    hold = _hold("slow", tmp_path)
    hub = _hub(time, _server("slow", tmp_path), _server("fast", tmp_path))
    late: list[bool] = []
    hub.on_late_start = late.append
    try:
        at_start = await hub.start(GRACE_S)
        assert time.waits == [GRACE_S]
        assert _servers_of(at_start) == ["fast"] * 6
        assert hub.states == (
            McpServerState("slow", False, 0, starting=True),
            McpServerState("fast", True, 6),
        )
        assert await _tools(hub)["mcp__fast__echo"].run({"a": 1}) == '{"a": 1}'
        assert late == []

        hold.unlink()
        await _until(lambda: bool(late))
        assert late == [True]
        # The order of the configuration, and the tools that were there are the same objects.
        assert _servers_of(hub.tools) == ["slow"] * 6 + ["fast"] * 6
        assert hub.tools[6:] == at_start
        assert hub.states == (McpServerState("slow", True, 6), McpServerState("fast", True, 6))
        assert await _tools(hub)["mcp__slow__echo"].run({"b": 2}) == '{"b": 2}'
        assert len(_lines("slow", "starts", tmp_path)) == 1  # the same process
    finally:
        await hub.aclose()
    assert kill_all_now() == 0


@pytest.mark.parametrize("mode", ["modern", "modern-future"], ids=["ready", "failed"])
async def test_nothing_waits_when_no_server_is_starting_any_more(tmp_path: Path, mode: str) -> None:
    others = asyncio.all_tasks()
    hub = _hub(Time(stop_at=0.0), _server("one", tmp_path), _server("two", tmp_path, mode=mode))  # no end
    late: list[bool] = []
    hub.on_late_start = late.append
    try:
        tools = await hub.start(GRACE_S)
        works = mode == "modern"
        assert _servers_of(tools) == ["one"] * 6 + ["two"] * 6 * works
        assert [(state.runs, state.starting) for state in hub.states] == [(True, False), (works, False)]
        assert bool(hub.states[1].problem) is not works
        assert late == []  # who called ``start`` sees it
    finally:
        await hub.aclose()
    assert asyncio.all_tasks() == others


async def test_a_slow_server_that_cannot_be_used_is_a_failure_only_when_it_failed(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    hold = _hold("s", tmp_path)
    time = Time(stop_at=GRACE_S)  # the grace is over at once, and the first wait after it is not
    hub = _hub(time, _server("s", tmp_path, mode="modern-future"))
    late: list[bool] = []
    hub.on_late_start = late.append
    try:
        assert await hub.start(GRACE_S) == ()
        assert hub.states == (McpServerState("s", False, 0, starting=True),)
        assert _logged(caplog, logging.WARNING) == []
        hold.unlink()
        await _until(lambda: bool(late))
        assert late == [False]
        (state,) = hub.states
        assert (state.runs, state.starting) == (False, False)
        assert "supports none of" in state.problem
        assert len(_logged(caplog, logging.WARNING)) == 1
        await _until(time.stopped.is_set)
        assert time.waits == [GRACE_S, 5]  # it is tried again, as one that failed at once
    finally:
        await hub.aclose()


@pytest.mark.parametrize("again", [False, True], ids=["the first start", "another try"])
async def test_a_server_that_answers_does_not_run_until_it_has_listed_its_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, again: bool
) -> None:
    """It can still fail, and then the user was told that it runs."""
    listing = asyncio.Event()
    list_tools = McpSession.list_tools

    async def note_and_list(self: McpSession, timeout_s: float) -> tuple[RemoteTool, ...]:
        listing.set()
        return await list_tools(self, timeout_s)

    monkeypatch.setattr(McpSession, "list_tools", note_and_list)
    config, script = _late("s", tmp_path, mode="modern+listless")
    time = Time(stop_at=0.0 if again else inf)
    hub = _hub(time, config if again else _server("s", tmp_path, mode="modern+listless"))
    hub.request_timeout_s = 120.0
    try:
        assert await hub.start(None if again else GRACE_S) == ()
        shutil.copy(SERVER, script)
        time.go_on.set()
        await _until(listing.is_set)
        (state,) = hub.states
        assert (state.runs, state.starting, bool(state.problem)) == (False, not again, again)
    finally:
        await hub.aclose()
    assert all(map(has_ended, map(int, _lines("s", "starts", tmp_path))))


async def test_the_time_to_start_counts_from_the_start_and_not_from_the_end_of_the_grace(
    tmp_path: Path,
) -> None:
    hub = _hub(Time(stop_at=GRACE_S), _server("s", tmp_path, mode="modern+mute"))
    hub.start_timeout_s = 0.3
    late: list[bool] = []
    hub.on_late_start = late.append
    try:
        await hub.start(GRACE_S)
        hub.start_timeout_s = 120.0  # for a start that would begin now
        await _until(lambda: bool(late))
        assert late == [False]
        assert "answered nothing within 0.3 s" in hub.states[0].problem
    finally:
        await hub.aclose()


@pytest.mark.parametrize("how", ["aclose", "kill_now", "kill_all_now"])
@pytest.mark.parametrize("soon", [False, True], ids=["when it runs", "at once"])
async def test_closing_ends_a_server_that_is_still_starting(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, how: str, soon: bool
) -> None:
    """With what it started, which on Windows is so only until the server has ended by itself."""
    caplog.set_level(logging.DEBUG)
    others = asyncio.all_tasks()
    hold = _hold("s", tmp_path)
    hub = _hub(Time(), _server("s", tmp_path, mode="modern+child"))
    late: list[bool] = []
    hub.on_late_start = late.append
    assert await hub.start(GRACE_S) == ()
    pids: list[int] = []
    if not soon:
        child = tmp_path / "s.pid.child"
        await _until(child.exists)
        pids = [await _held("s", tmp_path, caplog), int(child.read_text(encoding="utf-8"))]
    await _close(hub, how)
    if how == "aclose":
        assert asyncio.all_tasks() == others
    await _until(lambda: asyncio.all_tasks() == others)  # after a kill, the event loop may go on
    hold.unlink()
    await hub.aclose()
    await _until(lambda: all(map(has_ended, [*pids, *map(int, _lines("s", "starts", tmp_path))])))
    assert kill_all_now() == 0
    assert (hub.tools, late) == ((), [])


async def test_cancelling_the_start_during_the_grace_leaves_nothing(tmp_path: Path) -> None:
    others = asyncio.all_tasks()
    _hold("held", tmp_path)
    time = Time(stop_at=0.0)
    hub = _hub(time, _server("held", tmp_path))
    start = asyncio.create_task(hub.start(GRACE_S))
    await _until((tmp_path / "held.pid.starts").exists)
    start.cancel()
    with pytest.raises(asyncio.CancelledError):
        await start
    await _until(lambda: asyncio.all_tasks() == others)
    assert kill_all_now() == 0
    assert time.waits == [GRACE_S]


async def test_closing_during_the_grace_ends_what_is_still_starting(tmp_path: Path) -> None:
    others = asyncio.all_tasks()
    _hold("held", tmp_path)
    time = Time(stop_at=0.0)
    hub = _hub(time, _server("held", tmp_path))
    start = asyncio.create_task(hub.start(GRACE_S))
    await _until((tmp_path / "held.pid.starts").exists)
    await hub.aclose()
    time.go_on.set()  # the grace is over
    assert await start == ()
    assert kill_all_now() == 0
    await _until(lambda: asyncio.all_tasks() == others)
    assert hub.tools == ()
