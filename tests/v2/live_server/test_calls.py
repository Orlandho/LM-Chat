# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""How a call ends: approved, too late, cancelled or hung up. The clock moves only when a test says so.

``host.has_crate`` looks at the real stage, so "nothing changed" is checked and not only read.
"""

from __future__ import annotations

import asyncio
import dataclasses
import socket
import time
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from pathlib import Path

import pytest

from orlandodorival.lm_chat.domain.errors import ToolExecutionError
from orlandodorival.lm_chat.domain.values import JsonValue
from orlandodorival.lm_chat.live_server.calls import CallRunner, ServedCall
from orlandodorival.lm_chat.live_server.limits import Limits
from orlandodorival.lm_chat.live_server.port import (
    CallDone,
    CallEndedError,
    Ending,
    LiveCall,
    LiveClient,
    PreparedCall,
)

from ..cli.helpers import copy_example
from .support import (
    ALL_TOOLS,
    MAKE_CRATE,
    Host,
    ManualClock,
    Prepared,
    asking,
    connected,
    exchange,
    in_session,
    modern,
    modern_call,
    open_session,
    port_of,
    serving,
    session_call,
    until,
)


@pytest.fixture
def host(tmp_path: Path) -> Host:
    return Host(copy_example(tmp_path))


@pytest.fixture
def clock() -> ManualClock:
    return ManualClock()


def _will_run(monkeypatch: pytest.MonkeyPatch, work: Callable[[], Awaitable[CallDone]]) -> None:
    """Make every call approved at once, and ``work`` what it does."""

    async def prepare(_self: Host, _call: LiveCall) -> PreparedCall:
        return Prepared(work)

    monkeypatch.setattr(Host, "prepare", prepare)


# --------------------------------------------------------------------------- the time


def test_the_default_limit_leaves_codex_ten_seconds() -> None:
    assert Limits().call_seconds == 50  # Codex: tool_timeout_sec = 60


async def test_nobody_approves_in_time(host: Host, clock: ManualClock) -> None:
    async with (
        serving(host, clock=clock) as server,
        asking(server, modern_call(server, "apply_scene_ops", MAKE_CRATE)) as reply,
    ):
        question = await host.question()
        assert question.call.deadline == clock.time() + 50
        clock.advance(49.9)
        assert (await exchange(server, modern(server, "tools/list"))).status == 200  # others go on
        assert not reply.done()
        clock.advance(0.1)
        answer = await reply
        assert answer.result["isError"] is True
        assert "nobody approved this change in LM Chat within 50 seconds" in answer.text
        assert "Nothing changed" in answer.text
        await until(lambda: host.gone == 1)  # the question was put away
        assert question.answer.cancelled()
        with pytest.raises(CallEndedError):
            question.call.start()
    assert not host.has_crate


async def test_an_approval_in_the_last_moment_counts(host: Host, clock: ManualClock) -> None:
    async with (
        serving(host, clock=clock) as server,
        asking(server, modern_call(server, "apply_scene_ops", MAKE_CRATE)) as reply,
    ):
        question = await host.question()
        clock.advance(49.9)
        question.answer.set_result(True)
        assert "isError" not in (await reply).result
    assert host.has_crate


async def test_an_approval_after_the_time_does_nothing_even_before_the_timer_runs(
    host: Host, clock: ManualClock
) -> None:
    """Omniverse can stand still for a minute: then the click and the timer come in the same frame."""
    async with (
        serving(host, clock=clock) as server,
        asking(server, modern_call(server, "apply_scene_ops", MAKE_CRATE)) as reply,
    ):
        question = await host.question()
        clock.advance(50, wake=False)
        question.answer.set_result(True)
        assert "nobody approved this change" in (await reply).text
    assert not host.has_crate


@pytest.mark.parametrize("approval_first", [True, False])
async def test_the_approval_and_the_timer_in_the_same_turn_of_the_loop(
    host: Host, clock: ManualClock, approval_first: bool
) -> None:
    """Whichever wins, the answer says what happened to the stage."""
    async with (
        serving(host, clock=clock) as server,
        asking(server, modern_call(server, "apply_scene_ops", MAKE_CRATE)) as reply,
    ):
        question = await host.question()
        steps: list[Callable[[], None]] = [
            lambda: question.answer.set_result(True),
            lambda: clock.advance(50),
        ]
        for step in steps if approval_first else reversed(steps):
            step()
        text = (await reply).text
        assert host.has_crate == ("nobody approved" not in text)
        await asyncio.sleep(0)
    assert host.has_crate == ("nobody approved" not in text)


async def test_a_host_that_ignores_its_cancellation_cannot_change_anything(
    host: Host, clock: ManualClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    approved = asyncio.Event()
    outcomes: list[str] = []

    async def change() -> CallDone:
        outcomes.append("changed")
        return CallDone("changed")

    async def stubborn(_self: Host, _call: LiveCall) -> PreparedCall:
        while not approved.is_set():
            try:
                await approved.wait()
            except asyncio.CancelledError:
                outcomes.append("cancelled")
        outcomes.append("goes on")
        return Prepared(change)

    monkeypatch.setattr(Host, "prepare", stubborn)
    async with (
        serving(host, clock=clock) as server,
        asking(server, modern_call(server, "apply_scene_ops", MAKE_CRATE)) as reply,
    ):
        await until(lambda: clock.sleeping)
        clock.advance(50)
        assert "Nothing changed" in (await reply).text  # it did not wait for the host
        approved.set()
        await until(lambda: "goes on" in outcomes)
    assert outcomes == ["cancelled", "goes on"]


async def test_a_change_that_started_is_waited_for(
    host: Host, clock: ManualClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    started, finish = asyncio.Event(), asyncio.Event()

    async def slow() -> CallDone:
        started.set()
        await finish.wait()
        return CallDone("changed")

    _will_run(monkeypatch, slow)
    async with (
        serving(host, clock=clock) as server,
        asking(server, modern_call(server, "apply_scene_ops", MAKE_CRATE)) as reply,
    ):
        await started.wait()
        clock.advance(1000)
        assert (await exchange(server, modern(server, "tools/list"))).status == 200
        assert not reply.done()  # it cannot say that nothing changed, so it says nothing yet
        finish.set()
        assert (await reply).text == "changed"


async def test_a_read_that_takes_too_long_is_stopped(
    host: Host, clock: ManualClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def never() -> CallDone:
        await asyncio.Event().wait()
        raise AssertionError

    _will_run(monkeypatch, never)
    async with (
        serving(host, clock=clock) as server,
        asking(server, modern_call(server, "find_prims", {})) as reply,
    ):
        await until(lambda: clock.sleeping)
        clock.advance(50)
        answer = await reply
    assert answer.result["isError"] is True
    assert "did not end within 50 seconds" in answer.text


async def test_reads_that_come_together_run_in_different_turns_of_the_loop(
    host: Host, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In Omniverse a turn is a frame. A read of a large stage takes long, so several would hold one."""
    loop = asyncio.get_running_loop()
    turn, ran_in = 0, list[int]()

    def count() -> None:
        nonlocal turn, counting
        turn += 1
        counting = loop.call_soon(count)

    async def read() -> CallDone:
        ran_in.append(turn)
        return CallDone("read")

    _will_run(monkeypatch, read)
    counting = loop.call_soon(count)
    calls = Limits().calls
    async with serving(host) as server, AsyncExitStack() as stack:
        wires = [await stack.enter_async_context(connected(server)) for _ in range(calls)]
        for wire in wires:
            wire.send(modern_call(server, "find_prims", {}))
        time.sleep(0.1)  # noqa: ASYNC251 - the loop stands still, so that it finds all of them in one turn
        assert all(["read" in (await wire.reply()).text for wire in wires])
    counting.cancel()
    assert len(set(ran_in)) == calls


# --------------------------------------------------------------------------- the client gives up


async def test_hanging_up_ends_the_call(host: Host) -> None:
    async with serving(host) as server:
        async with connected(server) as wire:
            wire.send(modern_call(server, "apply_scene_ops", MAKE_CRATE))
            question = await host.question()
            wire.hang_up()
            await until(lambda: host.gone == 1)
        with pytest.raises(CallEndedError):
            question.call.start()
    assert not host.has_crate


@pytest.mark.parametrize("turns", range(5))
async def test_an_approval_after_the_client_left_does_nothing_even_before_the_loop_knows(
    host: Host, turns: int
) -> None:
    """Omniverse can stand still while it opens a stage: the client gives up, and the user clicks."""
    async with serving(host) as server:
        with socket.create_connection(("127.0.0.1", port_of(server))) as client:
            client.sendall(modern_call(server, "apply_scene_ops", MAKE_CRATE))
            question = await host.question()
        time.sleep(0.2)  # noqa: ASYNC251 - the loop stands still, as in Omniverse
        for _ in range(turns):
            await asyncio.sleep(0)
        if not question.answer.done():  # the loop can know by then, and the question is put away
            question.answer.set_result(True)
        await until(lambda: question.call.started or question.call.ending is not None)
        assert question.call.ending is Ending.HUNG_UP
    assert not host.has_crate


async def test_hanging_up_is_seen_behind_many_requests_that_came_at_once(host: Host) -> None:
    """aiohttp 3.14 stops reading a connection that sent some dozens of requests together."""
    async with serving(host) as server:
        async with connected(server) as wire:
            wire.send(modern_call(server, "apply_scene_ops", MAKE_CRATE) + 100 * modern(server, "tools/list"))
            question = await host.question()
        await until(lambda: host.gone == 1)
        assert question.call.ending is Ending.HUNG_UP
    assert not host.has_crate


@pytest.mark.parametrize("ends", ["cancelled", "delete"])
async def test_a_session_ends_only_its_own_calls(host: Host, ends: str) -> None:
    """Two clients use the same request id, as the SDKs do: each one counts from zero."""
    async with serving(host) as server:
        mine, other = await open_session(server), await open_session(server)
        async with (
            asking(server, session_call(server, mine, "apply_scene_ops", MAKE_CRATE, 3)) as my_reply,
            asking(server, session_call(server, other, "apply_scene_ops", MAKE_CRATE, 3)) as other_reply,
        ):
            questions = [await host.question() for _ in range(2)]
            if ends == "delete":
                end = in_session(server, mine, "ping").replace(b"POST", b"DELETE", 1)
            else:
                end = in_session(server, mine, "notifications/cancelled", {"requestId": 3}, None)
            assert (await exchange(server, end)).status in {202, 204}
            assert (await my_reply).text == "Not run: the call was cancelled. Nothing changed."
            await until(lambda: host.gone == 1)
            assert not host.has_crate
            [left] = [question for question in questions if not question.answer.done()]
            left.answer.set_result(True)
            assert "isError" not in (await other_reply).result
    assert host.has_crate


async def test_a_cancellation_that_fits_nothing_is_ignored(host: Host) -> None:
    async with serving(host) as server:
        session = await open_session(server)
        async with asking(server, session_call(server, session, "apply_scene_ops", MAKE_CRATE, 1)) as reply:
            question = await host.question()
            odd: list[JsonValue] = [2, "1", True, None, [1], {}]
            for request_id in odd:
                cancel = in_session(
                    server, session, "notifications/cancelled", {"requestId": request_id}, None
                )
                assert (await exchange(server, cancel)).status == 202
            question.answer.set_result(True)
            assert (await reply).status == 200
    assert host.has_crate


async def test_an_id_that_is_still_in_use_is_refused(host: Host) -> None:
    async with serving(host) as server:
        session = await open_session(server)
        async with asking(server, session_call(server, session, "apply_scene_ops", MAKE_CRATE, 1)) as reply:
            question = await host.question()
            again = await exchange(server, session_call(server, session, "find_prims", {}, 1))
            assert (again.status, again.error["code"]) == (400, -32600)
            question.answer.set_result(True)
            assert "isError" not in (await reply).result
        assert (await exchange(server, session_call(server, session, "find_prims", {}, 1))).status == 200


async def test_calls_that_end_leave_room_for_others(host: Host) -> None:
    async with serving(host, limits=Limits(calls=2)) as server:
        for _ in range(5):
            async with connected(server) as wire:
                wire.send(modern_call(server, "apply_scene_ops", MAKE_CRATE))
                await host.question()
        await until(lambda: host.gone == 5)
        assert "isError" not in (await exchange(server, modern_call(server, "find_prims", {}))).result


# --------------------------------------------------------------------------- the server starts every change


def test_a_host_can_neither_start_nor_end_a_call() -> None:
    """So a host that forgets the end of the time cannot be written: only ``CallRunner`` lets a call act."""
    offered = {name for name in dir(LiveCall) if not name.startswith("_")}
    assert offered == {"ending"}  # with the fields, which are the attributes of an instance
    assert {"start", "end"} <= set(dir(ServedCall))


@pytest.mark.parametrize("ending", [*Ending, None])
async def test_what_a_host_prepared_runs_only_if_the_call_still_counts(
    host: Host, clock: ManualClock, monkeypatch: pytest.MonkeyPatch, ending: Ending | None
) -> None:
    """The host does not look at the end of the call at all, as one that forgot it."""
    ran: list[bool] = []
    calls: list[ServedCall] = []

    async def change() -> CallDone:
        ran.append(calls[0].started)
        return CallDone("changed")

    async def prepare(_self: Host, call: LiveCall) -> PreparedCall:
        assert isinstance(call, ServedCall)
        calls.append(call)
        if ending is not None:
            call.end(ending)
        return Prepared(change)

    monkeypatch.setattr(Host, "prepare", prepare)
    async with serving(host, clock=clock) as server:
        reply = await exchange(server, modern_call(server, "apply_scene_ops", MAKE_CRATE))
    if ending is None:
        assert (reply.text, ran) == ("changed", [True])
    else:
        assert "Nothing changed" in reply.text
        assert ran == []


# --------------------------------------------------------------------------- the host fails


@pytest.mark.parametrize("where", ["prepare", "run"])
async def test_an_unexpected_error_is_a_generic_result_and_goes_to_the_log(
    host: Host, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, where: str
) -> None:
    async def broken(*_: object) -> CallDone:
        raise RuntimeError("internal detail")

    if where == "prepare":
        monkeypatch.setattr(Host, "prepare", broken)
    else:
        _will_run(monkeypatch, broken)
    async with serving(host) as server:
        reply = await exchange(server, modern_call(server, "find_prims", {}))
    assert reply.result["isError"] is True
    assert "internal detail" not in reply.text
    assert "internal detail" in caplog.text


async def test_the_error_of_a_change_that_nobody_waits_for_goes_to_the_log(
    host: Host, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    started, finish = asyncio.Event(), asyncio.Event()

    async def breaks_late() -> CallDone:
        started.set()
        await finish.wait()
        raise RuntimeError("late detail")

    _will_run(monkeypatch, breaks_late)
    async with serving(host) as server:
        async with connected(server) as wire:
            wire.send(modern_call(server, "apply_scene_ops", MAKE_CRATE))
            await started.wait()
        assert (await exchange(server, modern(server, "tools/list"))).status == 200  # it knows by now
        finish.set()
        await until(lambda: "late detail" in caplog.text)


async def test_a_host_that_cancels_its_own_call_answers_too(
    host: Host, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def cancelled() -> CallDone:
        raise asyncio.CancelledError

    _will_run(monkeypatch, cancelled)
    async with serving(host) as server:
        reply = await exchange(server, modern_call(server, "find_prims", {}))
    assert reply.result["isError"] is True


async def test_a_long_error_is_cut(host: Host, monkeypatch: pytest.MonkeyPatch) -> None:
    async def fails() -> CallDone:
        raise ToolExecutionError("x" * 100_000)

    _will_run(monkeypatch, fails)
    async with serving(host) as server:
        reply = await exchange(server, modern_call(server, "find_prims", {}))
    assert "60000 more characters truncated]" in reply.text


async def test_nothing_runs_after_the_close(host: Host, clock: ManualClock) -> None:
    runner = CallRunner(host, clock, Limits())
    [tool] = [tool for tool in host.tools() if tool.name == "find_prims"]
    call = runner.new_call(LiveClient("", ""), tool, {}, lambda: False)
    runner.close()
    result = await runner.run(call)
    assert result["isError"] is True
    assert host.called == []


async def test_many_clients_at_once_get_their_own_answers(host: Host) -> None:
    async with serving(host, limits=dataclasses.replace(Limits(), calls=64)) as server:

        async def client(number: int) -> None:
            name = f"nothing{number}"
            request = modern_call(server, "find_prims", {"name_contains": name}, f"id-{number}")
            async with connected(server) as wire:
                for _ in range(5):
                    wire.send(request)
                    reply = await wire.reply()
                    assert reply.json["id"] == f"id-{number}"
                    assert reply.result["structuredContent"]["data"]["paths"] == []
                    wire.send(modern(server, "tools/list", request_id=number))
                    reply = await wire.reply()
                    assert (reply.json["id"], len(reply.result["tools"])) == (number, len(ALL_TOOLS))

        await asyncio.gather(*(client(number) for number in range(20)))
