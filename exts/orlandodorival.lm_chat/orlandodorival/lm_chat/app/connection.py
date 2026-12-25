# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The connection of a chat: it builds the agent graph, gives it to the chat, replaces it and releases it.

Kit-free. ``kit/extension.py`` says when to connect and when to close, and its ``ServiceFactory`` has the
Kit pieces. The graph itself is made by ``app.compose``, and ``app.chat.ChatController`` uses it.

A model that is not there yet (LMCHAT-105)
    When the graph cannot be built because the server of the model does not answer, is busy or lists no
    model, ``Connection`` tries again in the background: after ``RETRY_WAIT_S``, then after twice as long
    each time, up to ``RETRY_WAIT_MAX_S``. That is one small request a minute, because
    ``build_services`` chooses the model before it starts any MCP server. A message that the user sends
    meanwhile does not wait for the next try: it starts one, or joins the one that runs.

    What waiting cannot change is not tried again: a profile that does not exist, a key that the server
    rejects, an address where another web server answers. Nor is an unexpected error.

    Only connecting is tried again. A turn that a provider error ends is over: it may have changed the
    stage, so nothing here sends it again. The graph stays, and the next message makes a new request to
    a server that may be back.

    Each reason why there is no connection is a warning once, not at every try, and the status changes
    only when the reason does. Then one line says that it is connected.

Closing
    ``close`` and a new ``connect`` cancel the try that runs and the next ones. A graph that is half
    built then closes what it has (``build_services``), and the next graph is built only when that one and
    every older one are closed. So the MCP servers of two graphs never run at the same time, and nothing is
    left when ``Connection.closing`` is done.

Everything runs on the host's event loop, and no method blocks.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Coroutine, Sequence
from typing import Any, Protocol

from ..agent.approval import ApprovalGate
from ..domain.errors import LMChatError, ProviderError
from .activity import flat_line
from .chat import CONNECTING, ChatController
from .compose import NoModelsError, Services, Sleep, close_resources

__all__ = ["RETRY_WAIT_MAX_S", "RETRY_WAIT_S", "Connection", "ServiceFactory"]

_LOG = logging.getLogger(__name__)

RETRY_WAIT_S = 2.0
"""The first wait: a server that the user started together with the app needs a few seconds."""
RETRY_WAIT_MAX_S = 60.0
"""The longest wait: a server that is back is found within a minute, without a message."""
_MAX_REASONS = 5  # an error text can hold a time or a request number: each one would be new


class ServiceFactory(Protocol):
    """Builds the agent graph around the host's approval gate."""

    async def build(self, approval: ApprovalGate | None) -> Services:
        """Build every service. On failure, release what was built and raise.

        ``approval`` None says that there is no window, so nobody to ask. It can be called again after
        it failed (``Connection``).

        Raises:
            LMChatError: a configuration or provider problem the user can fix.
        """
        ...


async def _release(ending: Sequence[asyncio.Task[None] | None], services: Services | None) -> None:
    """Wait until the tasks of ``ending`` have ended, then close ``services``."""
    await asyncio.gather(*(task for task in ending if task is not None), return_exceptions=True)
    if services is not None:
        await close_resources(services.resources)


def _waiting_can_help(error: LMChatError) -> bool:
    """Whether the same graph may be built later, with nothing changed on this side."""
    return isinstance(error, NoModelsError) or (isinstance(error, ProviderError) and error.retryable)


class Connection:
    """The agent graph in use, and the tries to build one. One at a time.

    ``approval`` is the gate that every graph gets. ``sleep`` waits between the tries.
    """

    def __init__(
        self,
        controller: ChatController,
        approval: ApprovalGate | None,
        *,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        self._controller = controller
        self._approval = approval
        self._sleep = sleep
        self._services: Services | None = None
        self._factory: ServiceFactory | None = None
        self._number = 0  # which ``connect`` counts: the last one
        self._try: asyncio.Task[None] | None = None  # the one that runs, or the last one
        self._retries: asyncio.Task[None] | None = None  # it waits, and starts the next try
        self._running: set[asyncio.Task[None]] = set()  # every task of this object that is not done
        self._reasons: set[str] = set()  # why there is no connection, as logged since the last one
        self._reason = ""  # that of the last try
        self._closing: asyncio.Task[None] | None = None

    @property
    def services(self) -> Services | None:
        """The connected agent graph, if any."""
        return self._services

    @property
    def closing(self) -> asyncio.Task[None] | None:
        """After ``close``: the task that releases everything."""
        return self._closing

    def connect(self, factory: ServiceFactory) -> asyncio.Task[None]:
        """Build a new agent graph with ``factory``, replacing the current one. Returns the first try.

        If that one fails and a later one may not, the next ones run after it, in the background.
        """
        self._cancel_tries()
        ending = (self._controller.task, *self._running)  # the tries, and the graphs that are still closing
        self._controller.detach(CONNECTING)
        self._number += 1
        self._factory = factory
        self._reasons.clear()
        self._reason = ""
        # Its own task, so the old graph closes even if the try is cancelled before it first runs (a
        # newer ``connect``, or ``close``).
        old, self._services = self._services, None
        release = self._start(_release(ending, old))
        self._try = self._start(self._build(factory, self._number, release))
        return self._try

    def close(self) -> asyncio.Task[None]:
        """Stop the turn and the tries, and start closing the graph. Idempotent."""
        if self._closing is None:
            turn = self._controller.close()
            self._cancel_tries()
            services, self._services = self._services, None
            # The releases of replaced graphs are awaited, not cancelled.
            self._closing = asyncio.ensure_future(_release((turn, *self._running), services))
        return self._closing

    def _start(self, work: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
        task = asyncio.ensure_future(work)
        self._running.add(task)
        task.add_done_callback(self._running.discard)
        return task

    def _cancel_tries(self) -> None:
        """Cancel the try that runs and the next ones. They are in ``_running`` until they have ended."""
        tasks = (self._try, self._retries)
        self._try = self._retries = None
        for task in tasks:
            if task is not None:
                task.cancel()

    # Tries

    async def _build(
        self, factory: ServiceFactory, number: int, release: asyncio.Task[None] | None = None
    ) -> None:
        """One try, for the ``connect`` of this ``number``, after ``release`` has ended."""
        if release is not None:
            await asyncio.shield(release)
        try:
            services = await factory.build(self._approval)
        except LMChatError as exc:
            if self._counts(number):
                self._failed(str(exc), try_again=_waiting_can_help(exc))
            return
        except Exception:
            _LOG.exception("LM-Chat could not build its services")
            if self._counts(number):
                self._end_retries()
                self._controller.not_connected("Not connected: startup failed. See the log for details.")
            return
        if not self._counts(number):  # the app quit, or connected again, while the graph was being built
            await close_resources(services.resources)
            return
        self._end_retries()
        self._services = services
        if self._reasons:
            _LOG.info("LM-Chat is connected now: %s", flat_line(services.description))
        self._controller.attach(services.loop, services.description, services.stage_changes)
        if services.notice:
            self._controller.notify(services.notice)

    def _counts(self, number: int) -> bool:
        """Whether the result of a try for that ``connect`` is still wanted."""
        return number == self._number and self._closing is None

    def _failed(self, reason: str, *, try_again: bool) -> None:
        is_new = reason not in self._reasons and len(self._reasons) < _MAX_REASONS
        text = f"{reason.rstrip('.')}. LM Chat keeps trying." if try_again else reason
        if is_new or not try_again:
            self._reasons.add(reason)
            _LOG.warning("LM-Chat is not connected: %s", flat_line(text))
        if not try_again:
            self._end_retries()
            self._controller.not_connected(f"Not connected: {text}")
            return
        # One of them can come back: a server that was busy goes away again.
        show = reason != self._reason and reason in self._reasons
        self._reason = reason
        self._controller.not_connected(f"Not connected: {text}", self._try_now, show=show)
        if self._retries is None:
            self._retries = self._start(self._keep_trying())

    async def _keep_trying(self) -> None:
        """Try again and again, until ``_end_retries`` or ``_cancel_tries`` ends it."""
        wait_s = RETRY_WAIT_S
        while True:
            await self._sleep(wait_s)
            await self._try_now()
            wait_s = min(wait_s * 2, RETRY_WAIT_MAX_S)

    async def _try_now(self) -> None:
        """Wait for the try that runs, or for a new one. It goes on if the caller is cancelled."""
        if self._retries is None or self._factory is None:
            return  # the last try ended them just before a message that waited for the next one got here
        if self._try is None or self._try.done():
            self._try = self._start(self._build(self._factory, self._number))
        await asyncio.shield(self._try)

    def _end_retries(self) -> None:
        """No more tries: the last one connected, or failed in a way that waiting cannot change."""
        retries, self._retries = self._retries, None
        if retries is not None:
            retries.cancel()
