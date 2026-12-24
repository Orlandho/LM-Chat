# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What the hosts without Kit (the CLI and the MCP server) share for when the system stops them.

A service or a container is stopped with SIGTERM, and a program whose terminal or SSH session is gone
gets SIGHUP. By default both end the process at once, and with it the changes that are only in memory.
The hosts handle them between two steps of their event loop, so a change to the stage is never cut in
half, and they say how many changes were not saved (``UnsavedChanges``). Standard library only.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import socket
import sys
import threading
from collections.abc import Callable, Generator, Iterable
from types import FrameType

SignalHandler = Callable[[int, FrameType | None], object]


def stop_signals() -> tuple[signal.Signals, ...]:
    """SIGTERM and SIGHUP. Not SIGHUP on Windows, nor when it is ignored: ``nohup`` starts a program so."""
    if sys.platform == "win32" or signal.getsignal(signal.SIGHUP) is signal.SIG_IGN:
        return (signal.SIGTERM,)
    return (signal.SIGTERM, signal.SIGHUP)


def exit_code_for(number: int) -> int:
    """The exit code of a program that signal ``number`` stopped, as shells show it: 143 for SIGTERM."""
    return 128 + number


@contextlib.contextmanager
def handled_by(handler: SignalHandler, numbers: Iterable[signal.Signals]) -> Generator[None]:
    """While the block runs, ``handler`` handles the signals ``numbers``. Only for the main thread."""
    previous = {number: signal.signal(number, handler) for number in numbers}
    try:
        yield
    finally:
        for number, old in previous.items():
            signal.signal(number, signal.SIG_DFL if old is None else old)


@contextlib.contextmanager
def signals_wake(loop: asyncio.AbstractEventLoop) -> Generator[None]:
    """While the block runs, every signal wakes ``loop``, so that its Python handler runs at once.

    Python runs a handler between two of its own steps. A signal that comes just before the loop starts
    to wait, or that the system gives to another thread, does not end that wait: an idle program would
    not notice it until something else happened. On Windows the loop of asyncio does this itself.
    """
    if sys.platform == "win32" or threading.current_thread() is not threading.main_thread():
        yield
        return
    reader, writer = socket.socketpair()
    with reader, writer:
        reader.setblocking(False)
        writer.setblocking(False)
        loop.add_reader(reader, reader.recv, 4096)
        previous = signal.set_wakeup_fd(writer.fileno(), warn_on_full_buffer=False)
        try:
            yield
        finally:
            signal.set_wakeup_fd(previous)
            loop.remove_reader(reader)


def let_signals_stop_the_start() -> None:
    """Make sure that the stop signals end a program that is still starting: it has nothing to lose yet.

    Their default action does it, and at once: a Python handler would wait until usd-core has read the
    whole file. But the kernel ignores that default for the first process of a container, so there a
    handler ends it, a little later.
    """
    if os.getpid() == 1:
        for number in stop_signals():
            signal.signal(number, lambda stopped_by, _frame: os._exit(exit_code_for(stopped_by)))


class UnsavedChanges:
    """Counts the changes that the stage and its last saved file do not share.

    It counts steps, however many of them can still be undone. A change that was saved and then undone
    counts too, because the file still has it.
    """

    def __init__(self) -> None:
        self._made = 0
        self._saved = 0  # ``made`` at the last save
        self._lowest = 0  # the lowest ``made`` since then: up to there, stage and file are the same

    @property
    def made(self) -> int:
        """How many changes the stage has now, saved or not: the point that ``undone_to`` goes back to."""
        return self._made

    @property
    def count(self) -> int:
        """How many changes are not saved."""
        return (self._made - self._lowest) + (self._saved - self._lowest)

    def add(self) -> None:
        """Note one more change."""
        self._made += 1

    def undone_to(self, made: int) -> None:
        """Note that the stage is again as it was when ``made`` had this value."""
        self._made = made
        self._lowest = min(self._lowest, made)

    def saved(self) -> None:
        """Note that a file has the stage as it is now."""
        self._saved = self._lowest = self._made


def changes_were(count: int) -> str:
    """'1 change was', '3 changes were'."""
    return "1 change was" if count == 1 else f"{count} changes were"
