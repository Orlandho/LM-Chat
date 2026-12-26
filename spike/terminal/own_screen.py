"""Keeps everything that is not the interface away from the screen (prototype).

Descriptors 1 and 2 go to a pipe while the interface runs: USD writes its warnings there from C++, and
the MCP servers inherit them. The interface draws on a copy of the terminal.
"""
from __future__ import annotations

import contextlib
import os
import signal
import sys
import threading
from collections.abc import Callable, Generator
from typing import TextIO

from textual import events
from textual.driver import Driver

if sys.platform == "win32":
    from textual.drivers.windows_driver import WindowsDriver as SystemDriver
else:
    from textual.drivers.linux_driver import LinuxDriver as SystemDriver


@contextlib.contextmanager
def own_screen(on_line: Callable[[str], None]) -> Generator[TextIO]:
    """Give a stream on the terminal; what others write on 1 and 2 goes to ``on_line``, line by line."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved_out, saved_err = os.dup(1), os.dup(2)
    screen = open(os.dup(1), "w", encoding="utf-8", errors="replace", newline="")  # noqa: SIM115
    reading, writing = os.pipe()
    os.dup2(writing, 1)
    os.dup2(writing, 2)
    os.close(writing)

    def read() -> None:
        with open(reading, encoding="utf-8", errors="replace") as lines:
            for line in lines:
                on_line(line.rstrip("\n"))

    reader = threading.Thread(target=read, name="lmchat-noise", daemon=True)
    reader.start()
    # Both drivers, and what asks for the size of the terminal, look at these two.
    before = sys.__stdout__, sys.__stderr__
    sys.__stdout__ = sys.__stderr__ = screen  # type: ignore[misc]
    try:
        yield screen
    finally:
        sys.__stdout__, sys.__stderr__ = before  # type: ignore[misc]
        os.dup2(saved_out, 1)
        os.dup2(saved_err, 2)
        os.close(saved_out)
        os.close(saved_err)
        reader.join(1)
        screen.close()


class OwnDriver(SystemDriver):
    """Textual's driver, on ``screen``, with a Ctrl-C that also stops code that blocks the event loop."""

    code_runs: Callable[[], bool] = staticmethod(lambda: False)

    def process_message(self, message: events.Message) -> None:  # on the thread that reads the keyboard
        if isinstance(message, events.Key) and message.key == "ctrl+c" and type(self).code_runs():
            if sys.platform == "win32":
                signal.raise_signal(signal.SIGINT)
            else:
                signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
            return
        super().process_message(message)


__all__ = ["Driver", "OwnDriver", "own_screen"]
