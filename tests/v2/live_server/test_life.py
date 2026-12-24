# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Start and close of the live server: the port, the connections and the tasks."""

from __future__ import annotations

import asyncio
import socket
import time
from collections.abc import Callable, Coroutine
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPResponse
from pathlib import Path

import pytest

from orlandodorival.lm_chat.live_server.limits import Limits
from orlandodorival.lm_chat.live_server.port import (
    CallDone,
    CallEndedError,
    LiveCall,
    LiveServerError,
    PreparedCall,
)
from orlandodorival.lm_chat.live_server.server import LiveServer

from ..cli.helpers import copy_example
from .support import (
    MAKE_CRATE,
    PATIENCE,
    TOKEN,
    Host,
    Prepared,
    asking,
    connected,
    exchange,
    http,
    in_session,
    modern,
    modern_call,
    open_session,
    port_of,
    serving,
    until,
)

LONGEST_CLOSE = 3.0  # seconds, a requirement


@pytest.fixture
def host(tmp_path: Path) -> Host:
    return Host(copy_example(tmp_path))


async def test_nothing_listens_before_start_and_after_aclose(host: Host) -> None:
    server = LiveServer(host, token=TOKEN, port=0)
    assert (server.port, server.url) == (None, None)
    await server.aclose()  # it never started
    await server.start()
    port = port_of(server)
    await server.start()  # it already runs
    assert port_of(server) == port
    assert (await exchange(server, modern(server, "tools/list"))).status == 200
    await server.aclose()
    await server.aclose()
    assert (server.port, server.url) == (None, None)
    with pytest.raises(OSError):
        await asyncio.open_connection("127.0.0.1", port)


async def test_it_starts_and_closes_many_times_on_one_port(host: Host) -> None:
    before = len(asyncio.all_tasks())
    async with serving(host) as server:
        port = port_of(server)
    server = LiveServer(host, token=TOKEN, port=port)
    rounds, start = 20, time.monotonic()
    for _ in range(rounds):
        await server.start()
        assert server.port == port
        async with connected(server) as wire:
            wire.send(modern(server, "tools/list"))
            assert (await wire.reply()).status == 200
            await server.aclose()  # with a client connected, right after an answer
            assert await wire.closed()
    assert time.monotonic() - start < rounds * Limits().close_seconds  # idle connections are not waited for
    await until(lambda: len(asyncio.all_tasks()) == before)  # no task is left behind


async def test_start_and_close_at_the_same_time_end_as_the_last_one_says(host: Host) -> None:
    server = LiveServer(host, token=TOKEN, port=0)
    await asyncio.gather(server.start(), server.start(), server.aclose(), server.start(), server.aclose())
    assert server.port is None
    await asyncio.gather(server.aclose(), server.start())
    assert (await exchange(server, modern(server, "tools/list"))).status == 200
    await asyncio.gather(server.aclose(), server.aclose())
    assert server.port is None


async def test_a_port_that_is_taken_is_an_error_that_the_user_understands(host: Host) -> None:
    async with serving(host) as first:
        second = LiveServer(host, token=TOKEN, port=port_of(first))
        with pytest.raises(LiveServerError, match=f"cannot use port {first.port} of this computer: another"):
            await second.start()
        assert second.port is None
        await second.aclose()
        assert (await exchange(first, modern(first, "tools/list"))).status == 200
    await second.start()  # the first one is gone
    await second.aclose()


async def test_the_port_of_another_program_is_not_shared(host: Host) -> None:
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        with pytest.raises(LiveServerError):
            await LiveServer(host, token=TOKEN, port=other.getsockname()[1]).start()


async def test_another_program_cannot_share_the_port(host: Host) -> None:
    async with serving(host) as server:
        with socket.socket() as other:
            other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # on Windows, this takes a port over
            with pytest.raises(OSError):
                other.bind(("127.0.0.1", port_of(server)))
                other.listen()


@pytest.mark.parametrize("port", [-1, 1, 80, 1023, 65536, 10**9])
def test_a_port_out_of_range_is_refused(host: Host, port: int) -> None:
    with pytest.raises(LiveServerError, match="from 1024 to 65535"):
        LiveServer(host, token=TOKEN, port=port)


async def test_closing_refuses_the_calls_that_wait_and_tells_the_clients(host: Host) -> None:
    async with serving(host) as server:
        port = port_of(server)
        async with (
            asking(server, modern_call(server, "apply_scene_ops", MAKE_CRATE)) as reply,
            connected(server) as idle,
            connected(server) as half,
        ):
            question = await host.question()
            idle.send(modern(server, "tools/list"))
            assert (await idle.reply()).status == 200
            half.send(http(server, b"{", {"Content-Length": "1000"}))
            before = time.monotonic()
            await server.aclose()
            assert time.monotonic() - before < LONGEST_CLOSE
            assert (await reply).text == "Not run: LM Chat stopped serving the stage. Nothing changed."
            assert (await reply).headers["connection"] == "close"
            assert await idle.closed()
            assert await half.closed()
        with pytest.raises(CallEndedError):
            question.call.start()
        assert host.gone == 1
        again = LiveServer(host, token=TOKEN, port=port)
        await again.start()
        await again.aclose()
    assert not host.has_crate


@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")  # asyncio drops a socket open
async def test_a_client_that_connects_while_it_closes_is_not_left_waiting(host: Host) -> None:
    loop = asyncio.get_running_loop()
    for turns in range(6):
        server = LiveServer(host, token=TOKEN, port=0)
        await server.start()
        with socket.socket() as client:
            client.setblocking(False)
            connecting = asyncio.create_task(loop.sock_connect(client, ("127.0.0.1", port_of(server))))
            for _ in range(turns):
                await asyncio.sleep(0)
            await server.aclose()
            await asyncio.gather(connecting, return_exceptions=True)
            try:
                async with asyncio.timeout(PATIENCE):
                    assert await loop.sock_recv(client, 1) == b"", turns
            except TimeoutError:
                pytest.fail(f"the connection is still open, {turns} turns after the client came")
            except OSError:
                pass  # reset, or never connected


async def test_a_host_that_does_not_end_cannot_hold_the_close(
    host: Host, monkeypatch: pytest.MonkeyPatch
) -> None:
    started, give_up = asyncio.Event(), asyncio.Event()

    async def stuck() -> CallDone:
        started.set()
        while not give_up.is_set():
            try:
                await give_up.wait()
            except asyncio.CancelledError:
                continue
        return CallDone("")

    async def prepare(_self: Host, _call: LiveCall) -> PreparedCall:
        return Prepared(stuck)

    monkeypatch.setattr(Host, "prepare", prepare)
    async with serving(host) as server:
        async with connected(server) as wire:
            wire.send(modern_call(server, "apply_scene_ops", MAKE_CRATE))
            await started.wait()
            before = time.monotonic()
            await server.aclose()
            assert time.monotonic() - before < LONGEST_CLOSE
            assert await wire.closed()
        give_up.set()


async def test_a_new_run_knows_nothing_of_the_one_before(host: Host) -> None:
    async with serving(host) as server:
        session = await open_session(server)
        await server.aclose()
        await server.start()
        assert (await exchange(server, in_session(server, session, "ping"))).status == 404


async def test_a_start_that_is_cancelled_leaves_no_listener(host: Host) -> None:
    async with serving(host) as server:
        port = port_of(server)
    for turns in range(4):
        starting = asyncio.create_task((server := LiveServer(host, token=TOKEN, port=port)).start())
        for _ in range(turns):
            await asyncio.sleep(0)
        starting.cancel()
        await asyncio.gather(starting, return_exceptions=True)
        await server.aclose()
        with socket.socket() as probe:
            assert probe.connect_ex(("127.0.0.1", port)) != 0, turns


def test_it_works_on_a_loop_that_advances_once_per_frame(host: Host) -> None:
    """As in Omniverse: one turn of the loop, then the frame is drawn. The client is another program."""
    loop = asyncio.new_event_loop()
    server = LiveServer(host, token=TOKEN, port=0)

    def frames_until(condition: Callable[[], bool]) -> None:
        end = time.monotonic() + PATIENCE
        while not condition():
            assert time.monotonic() < end
            loop.call_soon(loop.stop)
            loop.run_forever()
            time.sleep(0.005)

    def run(work: Coroutine[None, None, None]) -> None:
        task = loop.create_task(work)
        frames_until(task.done)
        task.result()

    def ask(port: int, request: bytes) -> str:
        with socket.create_connection(("127.0.0.1", port), timeout=PATIENCE) as link:
            link.sendall(request)
            response = HTTPResponse(link)
            response.begin()
            return response.read().decode()

    with ThreadPoolExecutor() as pool:
        run(server.start())
        port = port_of(server)
        listed = pool.submit(ask, port, modern(server, "tools/list"))
        frames_until(listed.done)
        assert "apply_scene_ops" in listed.result()
        waiting = pool.submit(ask, port, modern_call(server, "apply_scene_ops", MAKE_CRATE))
        frames_until(lambda: not host.questions.empty())
        before = time.monotonic()
        run(server.aclose())
        assert time.monotonic() - before < LONGEST_CLOSE
        frames_until(waiting.done)
        assert "stopped serving" in waiting.result()
    assert not host.has_crate
    loop.close()
