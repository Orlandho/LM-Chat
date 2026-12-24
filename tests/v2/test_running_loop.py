# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What needs a running asyncio loop is called from coroutines only, checked on the source.

Omniverse runs its loop for one step in each frame, and calls the code of buttons, windows and events between
two steps, when no loop is running. ``asyncio.get_running_loop`` raises there, Omniverse logs it, and the
button does nothing. Tests without Omniverse do not see that: pytest calls everything from a running loop.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator

import pytest

from .package_scan import PACKAGE, scan

# Those of asyncio, and then those of aiohttp, which ask for the running loop themselves.
NEED_A_LOOP = {"get_running_loop", "create_task", "current_task", "all_tasks", "timeout", "timeout_at"} | {
    "ClientSession",
    "TCPConnector",
    "Server",
}
MODULES = ("asyncio", "aiohttp", "web", "aiohttp.web", "")  # "" is a name imported by itself
# They never run inside Omniverse.
PROGRAMS = ("cli", "mcp_server")
# Functions that only coroutines call. A new one is fine here if no button, window or event can reach it.
ONLY_FROM_COROUTINES = {
    "agent.tool_executor._stops",
    "agent.tool_executor._is_over",
    "live_server.questions._Open.__init__",
    "live_server.server._Running.__init__",
    "providers._http.HttpClient._get_session",
}


def _calls_outside_coroutines(node: ast.AST, inside: tuple[str, ...], *, runs: bool) -> Iterator[str]:
    """The functions that call one of ``NEED_A_LOOP`` with no loop given. ``runs``: a coroutine has it."""
    for child in ast.iter_child_nodes(node):
        names, running = inside, runs
        if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names, running = (*inside, child.name), isinstance(child, ast.AsyncFunctionDef)
        elif isinstance(child, ast.Lambda):
            running = False
        elif isinstance(child, ast.Call) and not runs:
            module, _, called = ast.unparse(child.func).rpartition(".")
            gives_the_loop = called in ("current_task", "all_tasks") and (child.args or child.keywords)
            if module in MODULES and called in NEED_A_LOOP and not gives_the_loop:
                yield ".".join(inside)
        yield from _calls_outside_coroutines(child, names, runs=running)


def test_nothing_that_omniverse_calls_needs_a_running_loop() -> None:
    found = {
        call
        for module in scan()
        if module.layer not in PROGRAMS and ".tests" not in module.name
        for call in _calls_outside_coroutines(
            ast.parse(module.path.read_text("utf-8")), (module.name.removeprefix(f"{PACKAGE}."),), runs=False
        )
    }
    assert found == ONLY_FROM_COROUTINES


@pytest.mark.parametrize(
    ("source", "found"),
    [
        ("def click(): asyncio.get_running_loop()", True),
        ("def click(): get_running_loop()", True),  # from asyncio import get_running_loop
        ("def click(): return aiohttp.ClientSession()", True),
        ("async def turn():\n def click(): asyncio.create_task(work())", True),
        ("async def turn(): button(lambda: asyncio.create_task(work()))", True),
        ("async def turn(): asyncio.create_task(work())", False),
        ("def click(loop): loop.create_task(work()), asyncio.current_task(loop=loop)", False),
    ],
)
def test_what_the_check_sees(source: str, found: bool) -> None:
    assert bool([*_calls_outside_coroutines(ast.parse(source), (), runs=False)]) is found
