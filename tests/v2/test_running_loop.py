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

from .package_scan import PACKAGE, scan

NEED_A_LOOP = ("get_running_loop", "create_task", "current_task", "all_tasks", "timeout", "timeout_at")
# They never run inside Omniverse.
PROGRAMS = ("cli", "mcp_server")
# Functions that only coroutines call. A new one is fine here if no button, window or event can reach it.
ONLY_FROM_COROUTINES = {
    "agent.tool_executor._stops",
    "agent.tool_executor._is_over",
    "live_server.questions._Open.__init__",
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
            called = ast.unparse(child.func)
            gives_the_loop = called in ("asyncio.current_task", "asyncio.all_tasks") and child.args
            if called in {f"asyncio.{name}" for name in NEED_A_LOOP} and not gives_the_loop:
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
