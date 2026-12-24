# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What the CLI and the MCP server share for when the system stops them.

The stop of a running session is in ``tests/v2/cli/test_subprocess.py`` and
``tests/v2/mcp_server/test_main.py``.
"""

from __future__ import annotations

import asyncio
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from orlandodorival.lm_chat.scene.stopping import (
    UnsavedChanges,
    changes_were,
    handled_by,
    signals_wake,
    stop_signals,
)

from ..cli.helpers import copy_example
from ..package_scan import EXT_ROOT


def test_changes_are_counted_from_the_last_save() -> None:
    changes = UnsavedChanges()
    assert changes.count == 0
    for _ in range(3):
        changes.add()
    assert changes.count == 3
    changes.undone_to(1)
    assert changes.count == 1
    changes.saved()
    assert changes.count == 0


def test_undoing_a_saved_change_is_a_change_that_the_file_does_not_have() -> None:
    changes = UnsavedChanges()
    changes.add()
    changes.add()
    changes.saved()
    changes.undone_to(1)
    assert changes.count == 1
    changes.add()  # as many as when it was saved, but not the same ones
    assert (changes.made, changes.count) == (2, 2)
    changes.undone_to(0)
    assert changes.count == 2


def test_one_change_is_not_a_plural() -> None:
    assert [changes_were(1), changes_were(2)] == ["1 change was", "2 changes were"]


def test_the_handlers_are_put_back() -> None:
    before = [signal.getsignal(number) for number in stop_signals()]
    with handled_by(lambda _number, _frame: None, stop_signals()):
        assert [signal.getsignal(number) for number in stop_signals()] != before
    assert [signal.getsignal(number) for number in stop_signals()] == before


@pytest.mark.skipif(sys.platform == "win32", reason="on Windows the event loop does it itself")
def test_a_signal_wakes_an_idle_loop_whenever_it_comes() -> None:
    """Another thread gets the signal here, so it does not interrupt the wait of the loop."""
    nothing_else_happens_s = 10.0

    def signal_this_thread() -> None:
        time.sleep(0.1)  # until the loop is idle; if it is not yet, the test only proves less
        signal.pthread_kill(threading.get_ident(), signal.SIGTERM)

    async def wait_for_it() -> float:
        loop, noticed = asyncio.get_running_loop(), asyncio.Event()
        loop.call_later(nothing_else_happens_s, lambda: None)
        started = loop.time()
        with (
            handled_by(lambda _number, _frame: loop.call_soon_threadsafe(noticed.set), [signal.SIGTERM]),
            signals_wake(loop),
        ):
            thread = threading.Thread(target=signal_this_thread)
            thread.start()
            await noticed.wait()
            thread.join()
        return loop.time() - started

    before = signal.set_wakeup_fd(-1)
    assert asyncio.run(wait_for_it()) < nothing_else_happens_s
    assert signal.set_wakeup_fd(before) == -1


OPEN_FOR_EVER = """
import os, sys, time
from orlandodorival.lm_chat.scene.usd_file import UsdFileStage
host, process = sys.argv.pop(1), sys.argv.pop(1)
if process == "first":
    os.getpid = lambda: 1

def read_a_large_file(_path):
    print("opening", file=sys.stderr, flush=True)
    time.sleep(600)

UsdFileStage.open = read_a_large_file
if host == "cli":
    from orlandodorival.lm_chat.cli.main import main
else:
    from orlandodorival.lm_chat.mcp_server.main import main
sys.exit(main())
"""


@pytest.mark.skipif(sys.platform == "win32", reason="Windows ends a process without a signal")
@pytest.mark.parametrize(("process", "code"), [("any", -signal.SIGTERM), ("first", 143)])
@pytest.mark.parametrize("host", ["cli", "mcp_server"])
def test_sigterm_ends_a_host_that_still_opens_the_stage(
    tmp_path: Path, host: str, process: str, code: int
) -> None:
    """The signal itself does it, at once. For the first process of a container, a handler has to."""
    with subprocess.Popen(
        [sys.executable, "-c", OPEN_FOR_EVER, host, process, "--stage", str(copy_example(tmp_path))],
        cwd=EXT_ROOT,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    ) as child:
        try:
            assert child.stderr is not None
            assert child.stderr.readline() == "opening\n"
            child.send_signal(signal.SIGTERM)
            assert child.wait(timeout=60) == code
        finally:
            child.kill()
