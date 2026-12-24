# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The live server through the official Python SDK's own client, over Streamable HTTP.

The client checks every answer against the schema of the protocol version, and structured content
against each tool's output schema.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import httpx2
import pytest
from mcp import Client, MCPError
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult, TextContent

from orlandodorival.lm_chat.live_server.server import LiveServer
from orlandodorival.lm_chat.mcp_server.server import StageServer
from orlandodorival.lm_chat.scene.usd_file import UsdFileStage

from ..cli.helpers import CRATE, copy_example
from .support import ALL_TOOLS, DENIED, MAKE_CRATE, MODERN, PATIENCE, TOKEN, Host, serving, until

Mode = Literal["auto", "legacy"]
MODES: tuple[Mode, ...] = ("auto", "legacy")


@pytest.fixture
def host(tmp_path: Path) -> Host:
    return Host(copy_example(tmp_path))


@asynccontextmanager
async def sdk_client(server: LiveServer, mode: Mode, token: str = TOKEN) -> AsyncGenerator[Client]:
    assert server.url is not None
    http_client = httpx2.AsyncClient(
        headers={"Authorization": f"Bearer {token}"},
        timeout=httpx2.Timeout(30, read=300),  # the SDK's own
        trust_env=False,  # neither the proxy nor the certificates of this machine
    )
    async with (
        http_client,
        Client(streamable_http_client(server.url, http_client=http_client), mode=mode) as client,
    ):
        yield client


def text_of(result: CallToolResult) -> str:
    [block] = result.content
    assert isinstance(block, TextContent)
    return block.text


@pytest.mark.parametrize("mode", MODES)
async def test_a_client_connects_lists_reads_and_changes(host: Host, mode: Mode) -> None:
    async with serving(host) as server, sdk_client(server, mode) as client:
        assert client.protocol_version == (MODERN if mode == "auto" else "2025-11-25")
        assert client.server_info is not None
        assert client.server_info.name == "lm-chat-live"
        assert "50 seconds" in (client.instructions or "")
        assert [tool.name for tool in (await client.list_tools()).tools] == ALL_TOOLS

        for name in ("scene_snapshot", "audit_missing_assets", "get_layer_stack"):
            result = await client.call_tool(name)
            assert not result.is_error, text_of(result)
            assert text_of(result).startswith(f'<untrusted-data tool="{name}"')

        for approved in (False, True):
            change = asyncio.create_task(client.call_tool("apply_scene_ops", MAKE_CRATE))
            (await host.question()).answer.set_result(approved)
            result = await change
            assert result.is_error is not approved
            if not approved:
                assert text_of(result) == DENIED
        found = await client.call_tool("find_prims", {"name_contains": "crate"})
        assert found.structured_content["data"]["paths"] == [CRATE]

        failed = await client.call_tool("describe_prim", {"path": "/Nope"})
        assert failed.is_error
        with pytest.raises(MCPError, match="Unknown tool"):
            await client.call_tool("run_python", {"code": "1"})


async def test_both_servers_list_the_same_tools(host: Host) -> None:
    """The stdio server adds its own ``undo_last``: in Omniverse, undo belongs to the user."""

    async def listed(client: Client) -> list[dict[str, Any]]:
        return [tool.model_dump() for tool in (await client.list_tools()).tools]

    async with serving(host) as server, sdk_client(server, "auto") as client:
        live = await listed(client)
    async with Client(StageServer(UsdFileStage.open(host.file), allow_writes=True).server) as client:
        from_file = await listed(client)
    assert live == [tool for tool in from_file if tool["name"] != "undo_last"]
    assert all(tool["output_schema"] and tool["annotations"] for tool in live)


@pytest.mark.parametrize("mode", MODES)
async def test_a_client_that_gives_up_changes_nothing(host: Host, mode: Mode) -> None:
    async with serving(host) as server, sdk_client(server, mode) as client:
        change = asyncio.create_task(client.call_tool("apply_scene_ops", MAKE_CRATE))
        question = await host.question()
        change.cancel()
        await asyncio.gather(change, return_exceptions=True)
        await until(lambda: host.gone == 1)
        assert question.answer.cancelled()
        assert [tool.name for tool in (await client.list_tools()).tools] == ALL_TOOLS  # still connected
    assert not host.has_crate


@pytest.mark.parametrize("mode", MODES)
async def test_two_clients_wait_at_the_same_time(host: Host, mode: Mode) -> None:
    async with (
        serving(host) as server,
        sdk_client(server, mode) as one,
        sdk_client(server, mode) as two,
    ):
        changes = [
            asyncio.create_task(client.call_tool("apply_scene_ops", MAKE_CRATE)) for client in (one, two)
        ]
        questions = [await host.question() for _ in changes]
        assert not (
            await one.call_tool("find_prims", {"name_contains": "crate"})
        ).is_error  # reads do not wait
        questions[0].answer.set_result(False)
        questions[1].answer.set_result(True)
        results = await asyncio.gather(*changes)
    assert sorted(bool(result.is_error) for result in results) == [False, True]
    assert host.has_crate


@pytest.mark.parametrize("mode", MODES)
async def test_a_client_without_the_token_gets_nowhere(host: Host, mode: Mode) -> None:
    async with serving(host) as server:
        with pytest.RaisesGroup(pytest.RaisesExc(MCPError, match="Send the token"), flatten_subgroups=True):
            async with asyncio.timeout(PATIENCE), sdk_client(server, mode, "x" * 43) as client:
                await client.list_tools()
    assert host.called == []


@pytest.mark.parametrize("mode", MODES)
async def test_the_server_closes_under_a_client_that_waits(host: Host, mode: Mode) -> None:
    async with serving(host) as server, sdk_client(server, mode) as client:
        change = asyncio.create_task(client.call_tool("apply_scene_ops", MAKE_CRATE))
        await host.question()
        await server.aclose()
        result = await change
        assert result.is_error
        assert "stopped serving" in text_of(result)
    assert not host.has_crate
