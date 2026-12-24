# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""A chat store whose saves wait for the test, for what happens while a thread saves."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

from orlandodorival.lm_chat.app.history import ChatSession, HistoryStore, NotReplaced

TIMEOUT_S = 30.0  # only a broken test waits this long


class HeldStore(HistoryStore):
    """``save`` waits until the test opens the gate, and notes who saves and how many do it at once.

    With a ``problem``, it raises that in place of saving. With ``refuse_all``, so does ``save_if_unchanged``.
    """

    def __init__(self, directory: Path) -> None:
        super().__init__(directory)
        self.arrived = threading.Semaphore(0)
        self.gate = threading.Event()
        self.problem: Exception | None = None
        self.refuse_all = False
        self.saved: list[int] = []
        self.threads: set[int] = set()
        self._running = threading.Lock()

    def save(self, session: ChatSession) -> ChatSession:
        assert self._running.acquire(blocking=False), "two saves at once"
        try:
            self.arrived.release()
            assert self.gate.wait(TIMEOUT_S)
            if self.problem is not None:
                raise self.problem
            self.saved.append(len(session.messages))
            self.threads.add(threading.get_ident())
            return super().save(session)
        finally:
            self._running.release()

    def save_if_unchanged(self, session: ChatSession) -> ChatSession | NotReplaced:
        if self.refuse_all and self.problem is not None:
            raise self.problem
        return super().save_if_unchanged(session)

    async def wait_for_a_save(self) -> None:
        assert await asyncio.to_thread(self.arrived.acquire, timeout=TIMEOUT_S)

    def open_soon(self) -> None:
        """Open the gate from another thread, most likely while this one waits for the save."""
        threading.Timer(0.05, self.gate.set).start()
