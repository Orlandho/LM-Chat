# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Attacks on the live server, each one over a real socket.

After every attack the server must still answer a right request. ``alive`` checks it.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import logging
import socket
import sys
from collections.abc import AsyncGenerator, Iterator
from contextlib import AsyncExitStack
from pathlib import Path

import pytest

from orlandodorival.lm_chat.live_server.limits import Limits
from orlandodorival.lm_chat.live_server.port import LiveServerError
from orlandodorival.lm_chat.live_server.security import Gatekeeper, new_token
from orlandodorival.lm_chat.live_server.server import LiveServer

from ..cli.helpers import copy_example
from .support import (
    MAKE_CRATE,
    NO_ANSWER,
    PATIENCE,
    TOKEN,
    Host,
    asking,
    connected,
    exchange,
    http,
    modern,
    modern_call,
    port_of,
    rpc,
    serving,
    until,
)

LARGEST = Limits().message_bytes
UPGRADE: dict[str, str | None] = {
    "Connection": "Upgrade",
    "Upgrade": "websocket",
    "Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ==",
    "Sec-WebSocket-Version": "13",
}


@pytest.fixture
def host(tmp_path: Path) -> Host:
    return Host(copy_example(tmp_path))


@pytest.fixture
async def server(host: Host) -> AsyncGenerator[LiveServer]:
    async with serving(host) as server:
        yield server


@pytest.fixture(autouse=True)
def _nothing_fails_inside(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    """An attack may end in a refusal, never in an error of the server."""
    yield
    records = [*caplog.get_records("call"), *caplog.get_records("teardown")]
    assert not [record.getMessage() for record in records if record.levelno >= logging.ERROR]


async def alive(server: LiveServer) -> bool:
    return (await exchange(server, modern(server, "tools/list"))).status == 200


# --------------------------------------------------------------------------- the network


async def test_it_listens_on_the_loopback_address_only(server: LiveServer) -> None:
    port = port_of(server)
    assert server.url == f"http://127.0.0.1:{port}/mcp"
    # Any other address of this computer must be free. The whole of 127/8 is loopback on Linux.
    others = ["::1"] if socket.has_ipv6 else []
    if sys.platform == "linux":
        others.append("127.0.0.2")
    for address in others:
        with pytest.raises(OSError):
            await asyncio.open_connection(address, port)


@pytest.mark.parametrize(
    "name",
    [
        "evil.example:{port}",  # DNS rebinding: the page's own name, which points to 127.0.0.1
        "127.0.0.1.evil.example:{port}",
        "localhost.evil.example:{port}",
        "127.0.0.1",
        "127.0.0.1:1",
        "127.0.0.1:{port}@evil.example",
        "0.0.0.0:{port}",
        "[::1]:{port}",
        "2130706433:{port}",
        "",
    ],
)
async def test_another_host_is_refused(server: LiveServer, name: str) -> None:
    right, wrong = f"Host: 127.0.0.1:{server.port}\r\n", f"Host: {name.format(port=server.port)}\r\n"
    request = modern(server, "tools/list").replace(right.encode(), wrong.encode())
    assert (await exchange(server, request)).status == 421
    assert await alive(server)


async def test_no_host_and_two_hosts_are_refused(server: LiveServer) -> None:
    request = modern(server, "tools/list")
    none = request.replace(f"Host: 127.0.0.1:{server.port}\r\n".encode(), b"")
    assert (await exchange(server, none)).status in {400, 421}
    for second in ("evil.example", f"127.0.0.1:{server.port}"):
        both = request.replace(b"\r\nHost:", f"\r\nHost: {second}\r\nHost:".encode())
        assert (await exchange(server, both)).status in {400, 421}  # newer versions of aiohttp refuse it


async def test_localhost_is_accepted(server: LiveServer) -> None:
    request = modern(server, "tools/list").replace(b"Host: 127.0.0.1:", b"Host: LocalHost:")
    assert (await exchange(server, request)).status == 200


@pytest.mark.parametrize("origin", ["https://evil.example", "null", "", "http://127.0.0.1:{port}", "file://"])
async def test_a_web_page_is_refused_even_with_the_token(server: LiveServer, origin: str) -> None:
    for method in ("POST", "OPTIONS", "GET", "DELETE"):
        headers = {"Origin": origin.format(port=server.port)}
        reply = await exchange(server, http(server, rpc("ping"), headers, method=method))
        assert reply.status == 403
        assert not [name for name in reply.headers if name.startswith("access-control")]


async def test_a_preflight_and_options_give_nothing_away(server: LiveServer) -> None:
    preflight = {
        "Origin": "https://evil.example",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "authorization",
        "Access-Control-Request-Private-Network": "true",
        "Authorization": None,
    }
    page = await exchange(server, http(server, headers=preflight, method="OPTIONS"))
    stranger = await exchange(server, http(server, headers={"Authorization": None}, method="OPTIONS"))
    for reply, status in ((page, 403), (stranger, 401)):
        assert reply.status == status
        assert "allow" not in reply.headers
        assert not [name for name in reply.headers if name.startswith("access-control")]
        assert reply.headers["server"] == "LM-Chat"  # neither Python's version nor aiohttp's


# --------------------------------------------------------------------------- the token


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        "Bearer",
        "Bearer ",
        "Bearer wrong",
        f"Bearer {TOKEN}x",
        f"Bearer {TOKEN[:-1]}",
        f"Bearer {TOKEN.swapcase()}",
        f"Basic {TOKEN}",
        TOKEN,
        f"Bearer {TOKEN}, Bearer {TOKEN}",
        f"Bearer {TOKEN}\r\nAuthorization: Bearer {TOKEN}",
        "Bearer \udcff\udcfe",
    ],
)
async def test_without_the_token_nothing_is_read(server: LiveServer, host: Host, value: str | None) -> None:
    # The body never comes: the answer must not wait for it.
    headers = {"Authorization": value, "Content-Length": "1000"}
    for method, path in (("POST", "/mcp"), ("GET", "/"), ("BREW", "/admin")):
        reply = await exchange(server, http(server, b"", headers, method=method, path=path))
        assert reply.status in {400, 401}
        if reply.status == 401:
            assert reply.headers["www-authenticate"] == "Bearer"
        assert TOKEN.encode() not in reply.body
    assert host.called == []


async def test_a_token_in_the_address_does_not_count(server: LiveServer) -> None:
    for query in (f"?access_token={TOKEN}", f"?token={TOKEN}", f"#{TOKEN}"):
        stranger = http(server, rpc("ping"), {"Authorization": None}, path=f"/mcp{query}")
        reply = await exchange(server, stranger)
        assert reply.status in {400, 401}
        assert TOKEN.encode() not in reply.body
        with_both = await exchange(server, http(server, rpc("ping"), path=f"/mcp{query}"))
        assert with_both.status in {400, 404}  # so nobody gets used to an address that holds it
        assert TOKEN.encode() not in with_both.body


async def test_the_scheme_is_read_in_any_case(server: LiveServer) -> None:
    request = modern(server, "tools/list").replace(b"Authorization: Bearer", b"authorization: bEARER")
    assert (await exchange(server, request)).status == 200


async def test_the_token_is_in_no_log_error_or_repr(host: Host, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    async with serving(host) as server:
        bad_requests = [
            http(server, rpc("ping"), {"Authorization": f"Bearer {TOKEN}\x00"}),
            http(server, rpc("ping"), {f"Bad header {TOKEN}": "x"}),
            http(server, rpc("ping"), path=f"/{TOKEN} HTTP/9.9 "),
            http(server, rpc("ping"), {"X": TOKEN * 1000}),
            http(server, b"{" + TOKEN.encode()),
            http(server, rpc(TOKEN * 2)),
            http(server, rpc("ping"), {"Content-Length": TOKEN}),
            http(server, rpc("ping"), {"Transfer-Encoding": TOKEN}),
            http(server, TOKEN.encode(), UPGRADE),
            http(server, TOKEN.encode(), {**UPGRADE, "Authorization": None}),
        ]
        answers = [await exchange(server, request) for request in bad_requests]
        shown = [repr(server), str(vars(server)), repr(server._gatekeeper), repr(vars(server._gatekeeper))]  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(LiveServerError) as taken:
            await LiveServer(host, token=TOKEN, port=port_of(server)).start()
    assert all(answer.status == 0 or 400 <= answer.status < 500 for answer in answers), answers
    everything = [
        caplog.text,
        *(str(record.__dict__) for record in caplog.records),
        *(str(answer) for answer in answers),
        *shown,
        str(taken.value),
        repr(taken.value.__cause__),
    ]
    assert not [text for text in everything if TOKEN in text]


@pytest.mark.parametrize("token", ["", " " * 40, "short", "a" * 31, "a" * 40 + "\r\nX: y", "ñ" * 40])
def test_a_weak_or_unusable_token_is_refused(host: Host, token: str) -> None:
    with pytest.raises(LiveServerError) as info:
        LiveServer(host, token=token, port=0)
    assert not token.strip() or token not in str(info.value)


def test_new_tokens_are_long_different_and_accepted() -> None:
    tokens = {new_token() for _ in range(100)}
    assert len(tokens) == 100
    assert min(len(token) for token in tokens) >= 43  # 256 bits
    for token in tokens:
        Gatekeeper(token)


# --------------------------------------------------------------------------- HTTP


async def test_other_paths_methods_and_types_are_refused(server: LiveServer) -> None:
    body = rpc("ping")
    cases = [
        (http(server, body, path="/"), 404),
        (http(server, body, path="/mcp/"), 404),
        (http(server, body, path="/mcp/../mcp"), 404),
        (http(server, body, path="/mcp?x=1"), 404),
        (http(server, body, path=f"http://127.0.0.1:{server.port}/mcp"), 404),
        (http(server, method="GET"), 405),
        (http(server, body, method="PUT"), 405),
        (http(server, method="OPTIONS"), 405),
        (http(server, body, {"Content-Type": "text/plain"}), 415),
        (http(server, body, {"Content-Type": None}), 415),
        (http(server, gzip.compress(b" " * 200 * LARGEST), {"Content-Encoding": "gzip"}), 415),
    ]
    for request, status in cases:
        reply = await exchange(server, request)
        assert reply.status == status, request[:200]
    assert await alive(server)


async def test_a_message_that_is_too_large_is_refused_before_it_comes(server: LiveServer) -> None:
    reply = await exchange(server, http(server, b"", {"Content-Length": str(LARGEST + 1)}))
    assert reply.status == 413
    assert reply.headers["connection"] == "close"  # the client must not send the next request here
    reply = await exchange(server, http(server, b"", {"Content-Length": "9" * 30}))
    assert reply.status in {400, 413}
    assert await alive(server)


async def test_a_large_message_within_the_limit_can_wait_for_the_user(server: LiveServer, host: Host) -> None:
    """aiohttp stops and resumes reading for one of this size."""
    request = modern_call(server, "apply_scene_ops", MAKE_CRATE)
    body = request.partition(b"\r\n\r\n")[2] + b" " * (LARGEST - 2000)
    headers = {
        "MCP-Protocol-Version": "2026-07-28",
        "Mcp-Method": "tools/call",
        "Mcp-Name": "apply_scene_ops",
    }
    async with asking(server, http(server, body, dict(headers))) as reply:
        (await host.question()).answer.set_result(True)
        assert "isError" not in (await reply).result
    assert host.has_crate


async def test_a_body_without_a_length_is_limited_too(server: LiveServer) -> None:
    chunked: dict[str, str | None] = {"Content-Length": None, "Transfer-Encoding": "chunked"}
    chunk = b"10000\r\n" + b" " * 0x10000 + b"\r\n"
    reply = await exchange(server, http(server, b"", chunked) + chunk * 4 + b"1\r\n \r\n")
    assert reply.status == 413  # one byte more than the limit, and nothing after it
    reply = await exchange(server, http(server, b"", chunked) + chunk * 30)
    assert reply.status in {0, 413}
    body = rpc("ping")
    small = b"%x\r\n%b\r\n0\r\n\r\n" % (len(body), body)
    reply = await exchange(server, http(server, small, chunked))
    assert (reply.status, reply.error["code"]) == (400, -32600)  # it was read: a session is missing
    assert await alive(server)


@pytest.mark.parametrize(
    "wrong", [b"zz\r\n{}\r\n", b"-1\r\n", b"5\r\n{}", b"2\r\n{}XX\r\n", b"f" * 40 + b"\r\n"]
)
async def test_a_body_in_wrong_chunks_is_refused(host: Host, wrong: bytes) -> None:
    """The parser of aiohttp in C says nothing more about the body, and the one in Python raises."""
    async with serving(host, limits=Limits(request_seconds=0.5)) as server:
        head = http(server, b"", {"Content-Length": None, "Transfer-Encoding": "chunked"})
        async with connected(server) as together, connected(server) as apart:
            together.send(head + wrong)
            apart.send(head + b"1\r\n{\r\n")
            await apart.drain()
            assert (await together.reply()).status in {0, 400}
            apart.send(wrong)
            assert (await apart.reply()).status in {0, 400}
        assert await alive(server)


async def test_headers_without_end_are_cut(host: Host) -> None:
    async with serving(host, limits=Limits(request_seconds=10 * PATIENCE)) as server:
        async with connected(server) as wire:
            wire.send(f"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{server.port}\r\n".encode())
            with pytest.raises(ConnectionError):  # the server ends it, however patient the client is
                async with asyncio.timeout(PATIENCE):
                    while True:
                        wire.send(b"X-A: " + b"a" * 4000 + b"\r\n")
                        await wire.drain()
        assert await alive(server)


@pytest.mark.parametrize(
    "noise",
    [
        b"\x16\x03\x01\x02\x00\x01\x00\x01\xfc\x03\x03" + bytes(200),  # somebody tries TLS
        b"\r\n\r\n\r\n\r\n",
        b"GET\r\n\r\n",
        b"\x00" * 5000,
        b"POST /mcp HTTP/1.1\r\nContent-Length: -5\r\n\r\n",
        b"POST /mcp HTTP/1.1\r\nContent-Length: 3\r\nContent-Length: 4\r\n\r\nabcd",
        b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n",
    ],
)
async def test_what_is_not_http_gets_a_short_no(server: LiveServer, noise: bytes) -> None:
    async with connected(server) as wire:
        wire.send(noise)
        wire.end()
        reply = await wire.reply()
    assert reply.status in {0, 400, 401, 421}
    assert b"Traceback" not in reply.body
    assert await alive(server)


async def test_an_upgrade_is_not_followed(server: LiveServer) -> None:
    reply = await exchange(server, http(server, rpc("ping"), UPGRADE))
    assert reply.status in {0, 400}  # aiohttp 3.12, of Kit 107, closes the connection
    assert await alive(server)


async def test_a_second_request_while_one_waits_ends_the_connection(server: LiveServer, host: Host) -> None:
    async with connected(server) as wire:
        wire.send(modern_call(server, "apply_scene_ops", MAKE_CRATE))
        question = await host.question()
        wire.send(modern(server, "tools/list"))
        assert await wire.reply() == NO_ANSWER
    await until(lambda: host.gone == 1)
    assert question.answer.cancelled()
    assert not host.has_crate


# --------------------------------------------------------------------------- slowness and floods


@pytest.mark.parametrize("sent", [0, 1, 30, -1])
async def test_a_request_that_never_ends_is_cut(host: Host, sent: int) -> None:
    async with serving(host, limits=Limits(request_seconds=0.5)) as server:
        async with connected(server) as wire:
            wire.send(modern(server, "tools/list")[:sent] if sent else b"")
            assert await wire.closed()
        # The same on a connection that already was good once.
        async with connected(server) as wire:
            wire.send(modern(server, "tools/list"))
            assert (await wire.reply()).status == 200
            wire.send(modern(server, "tools/list")[: sent or 1])
            assert await wire.closed()
        assert await alive(server)


async def test_an_idle_connection_is_closed_in_the_end(host: Host) -> None:
    limits = Limits(idle_seconds=0.5, request_seconds=10 * PATIENCE)
    async with serving(host, limits=limits) as server, connected(server) as wire:
        for _ in range(3):
            wire.send(modern(server, "tools/list"))
            assert (await wire.reply()).status == 200  # it stays open between requests
        assert await wire.closed()


async def test_the_limit_of_bytes_is_for_each_request_and_not_for_a_connection(server: LiveServer) -> None:
    request = http(server, rpc("ping") + b" " * (LARGEST // 2))
    async with connected(server) as wire:
        for _ in range(4):
            wire.send(request)
            assert (await wire.reply()).status == 400  # it was read: a session is missing


async def test_an_idle_connection_has_more_time_than_a_request(host: Host) -> None:
    async with serving(host, limits=Limits(request_seconds=0.5)) as server, connected(server) as idle:
        idle.send(modern(server, "tools/list"))
        assert (await idle.reply()).status == 200
        async with connected(server) as other:
            assert await other.closed()  # so the time for a request is over
        idle.send(modern(server, "tools/list"))
        assert (await idle.reply()).status == 200


async def test_a_call_that_waits_is_not_taken_for_an_idle_connection(host: Host) -> None:
    limits = Limits(request_seconds=0.5, idle_seconds=0.5)
    async with (
        serving(host, limits=limits) as server,
        asking(server, modern_call(server, "apply_scene_ops", MAKE_CRATE)) as reply,
    ):
        question = await host.question()
        async with connected(server) as other:  # it goes over both limits meanwhile
            assert await other.closed()
        question.answer.set_result(True)
        assert (await reply).status == 200
    assert host.has_crate


async def test_strangers_cannot_take_every_connection(host: Host) -> None:
    limits = Limits(connections=4, request_seconds=10 * PATIENCE)
    async with serving(host, limits=limits) as server, AsyncExitStack() as stack:
        good = await stack.enter_async_context(connected(server))
        good.send(modern(server, "tools/list"))
        assert (await good.reply()).status == 200
        strangers = [await stack.enter_async_context(connected(server)) for _ in range(12)]
        assert await strangers[0].closed()  # the oldest one made room
        assert await alive(server)
        good.send(modern(server, "tools/list"))
        assert (await good.reply()).status == 200


async def test_connections_whose_calls_wait_are_never_the_ones_to_go(host: Host) -> None:
    limits = Limits(connections=2, request_seconds=10 * PATIENCE)
    async with serving(host, limits=limits) as server, AsyncExitStack() as stack:
        waiting = [await stack.enter_async_context(connected(server)) for _ in range(2)]
        for index, wire in enumerate(waiting):
            crate = {"ops": [{"action": "create_prim", "path": f"/World/C{index}", "prim_type": "Cube"}]}
            wire.send(modern_call(server, "apply_scene_ops", crate))  # pyright: ignore[reportArgumentType]
        questions = [await host.question() for _ in waiting]
        async with connected(server) as late:
            assert await late.closed()
        for question in questions:
            question.answer.set_result(True)
        assert [(await wire.reply()).status for wire in waiting] == [200, 200]


async def test_calls_at_the_same_time_are_limited(host: Host) -> None:
    async with serving(host, limits=Limits(calls=1)) as server:
        async with asking(server, modern_call(server, "apply_scene_ops", MAKE_CRATE)) as reply:
            question = await host.question()
            busy = await exchange(server, modern_call(server, "find_prims", {}))
            assert busy.result["isError"] is True
            assert "too many calls" in busy.text
            question.answer.set_result(False)
            await reply
        after = await exchange(server, modern_call(server, "find_prims", {}))
        assert "isError" not in after.result


# --------------------------------------------------------------------------- messages

HALF = "\\ud83d"  # half of a surrogate pair, as an escape


@pytest.mark.parametrize(
    ("body", "code", "request_id"),
    [
        (b"", -32700, None),
        (b"{", -32700, None),
        (b"hello", -32700, None),
        (b"\xff\xfe{}", -32700, None),
        (b"[" * 200_000, -32700, None),
        (b"[" * 100_000 + b"]" * 100_000, -32700, None),
        (b'{"a":' * 30_000 + b"1" + b"}" * 30_000, -32700, None),
        (b'{"jsonrpc":"2.0","id":1,"method":"ping","params":{"x":NaN}}', -32700, None),
        (b'{"jsonrpc":"2.0","id":1,"method":"ping","params":{"x":-Infinity}}', -32700, None),
        (b'{"jsonrpc":"2.0","id":1,"method":"ping","params":{"x":1e999}}', -32700, None),
        (b'{"jsonrpc":"2.0","id":1,"method":"ping","params":{"x":' + b"9" * 100_000 + b"}}", -32700, None),
        (b'{"jsonrpc":"2.0","id":' + b"9" * 5_000 + b',"method":"ping"}', -32700, None),
        (b'{"jsonrpc":"2.0","id":1,"id":2,"method":"ping"}', -32700, None),
        (b"[]", -32600, None),
        (b"[" + rpc("ping") + b"," + rpc("ping") + b"]", -32600, None),
        (b"null", -32600, None),
        (b"5", -32600, None),
        (b'"ping"', -32600, None),
        (b"{}", -32600, None),
        (b'{"id":1,"method":"ping"}', -32600, 1),
        (b'{"jsonrpc":"1.0","id":1,"method":"ping"}', -32600, 1),
        (b'{"jsonrpc":2.0,"id":1,"method":"ping"}', -32600, 1),
        (b'{"jsonrpc":"2.0","id":null,"method":"ping"}', -32600, None),
        (b'{"jsonrpc":"2.0","id":true,"method":"ping"}', -32600, None),
        (b'{"jsonrpc":"2.0","id":1.5,"method":"ping"}', -32600, None),
        (b'{"jsonrpc":"2.0","id":{},"method":"ping"}', -32600, None),
        (b'{"jsonrpc":"2.0","id":"' + b"x" * 257 + b'","method":"ping"}', -32600, None),
        (b'{"jsonrpc":"2.0","id":1}', -32600, 1),
        (b'{"jsonrpc":"2.0","id":1,"method":5}', -32600, 1),
        (b'{"jsonrpc":"2.0","id":1,"method":["ping"]}', -32600, 1),
        (b'{"jsonrpc":"2.0","id":1,"method":"ping","params":[1]}', -32600, 1),
        (b'{"jsonrpc":"2.0","id":1,"method":"ping","params":null}', -32600, 1),
        (b'{"jsonrpc":"2.0","id":1,"result":{}}', -32600, 1),  # an answer: this server asks nothing
        (b'{"jsonrpc":"2.0","id":1,"error":{"code":1,"message":"x"}}', -32600, 1),
        (f'{{"jsonrpc":"2.0","id":1,"method":"{HALF}"}}'.encode(), -32600, 1),
        (f'{{"jsonrpc":"2.0","id":"{HALF}","method":"ping"}}'.encode(), -32600, None),
        (f'{{"jsonrpc":"2.0","id":1,"method":"a","params":{{"{HALF}":1}}}}'.encode(), -32600, 1),
    ],
    ids=lambda value: str(value)[:40],
)
async def test_a_bad_message_gets_a_clean_error(
    server: LiveServer, host: Host, body: bytes, code: int, request_id: int | None
) -> None:
    reply = await exchange(server, http(server, body))
    assert reply.status == 400
    assert reply.json == {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": code, "message": reply.error["message"]},
    }
    assert len(reply.body) < 400
    assert "Traceback" not in reply.error["message"]
    assert host.called == []
    assert await alive(server)


async def test_a_whole_surrogate_pair_and_escapes_are_text(server: LiveServer) -> None:
    name = json.dumps('😀 \\"]}[{ \\\\')  # brackets and quotes inside a string are no nesting
    body = b'{"jsonrpc":"2.0","id":1,"method":%b}' % name.encode()
    reply = await exchange(server, http(server, body))
    assert (reply.status, reply.error["code"]) == (400, -32600)
    assert "Mcp-Session-Id" in reply.error["message"]  # so the message itself was fine


async def test_huge_numbers_reach_the_tool_as_numbers_it_can_refuse(server: LiveServer) -> None:
    for number in ("9223372036854775807", "-9999999999999999999", "1e308"):
        request = modern_call(server, "find_prims", {"limit": 7}).replace(b'"limit": 7', b'"limit": 7')
        head, _, body = request.partition(b"\r\n\r\n")
        body = body.replace(b'"limit": 7', b'"limit": ' + number.encode())
        length = f"Content-Length: {len(body)}".encode()
        lines = [length if line.startswith(b"Content-Length") else line for line in head.split(b"\r\n")]
        reply = await exchange(server, b"\r\n".join(lines) + b"\r\n\r\n" + body)
        assert reply.result["isError"] is True
        assert reply.text.startswith("Invalid arguments")


async def test_reading_the_worst_message_does_not_hold_the_loop(server: LiveServer) -> None:
    """The loop is the one that draws Omniverse. The limit is wide, for a slow CI machine."""
    loop = asyncio.get_running_loop()
    quotes = b'"' + b'\\"' * (LARGEST // 2 - 2)  # a pattern would try every quote as a start: minutes
    pairs = b"[" + b"[],[" * (LARGEST // 4 - 2) + b"]"
    for body in (quotes, pairs, b"[" * LARGEST, b"{" * LARGEST, b'"\\' * (LARGEST // 2)):
        before = loop.time()
        assert (await exchange(server, http(server, body))).status == 400
        assert loop.time() - before < 2
