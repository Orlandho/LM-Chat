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
    stage, so nothing here sends it again, only the user (``ChatController.try_again``). The graph stays, and
    the next message makes a new request to a server that may be back.

    Each reason why there is no connection is a warning once, not at every try, and the status changes
    only when the reason does. Then one line says that it is connected.

"Ready" is true (LMCHAT-133)
    A profile that names its model gives a graph without a word from the server (``Services.unasked``). So
    this module asks it, once the graph is there: for its list of models, which costs nothing, for
    ``app.status.STATUS_TIMEOUT_S`` at most. Until then the status is "Connecting...", and a message is sent
    all the same. Any answer will do, also a refusal: some servers have no list, or keep it to themselves.
    If nobody answers, the status says so, and it is asked again and again as above, with the graph in place.
    It is the same after a turn that failed because nobody answered.

    A turn is the better witness: one that got an answer ends all of that at once. The command line does not
    ask first: its first message goes out at once, and tells.

What is wrong is told in a card too (``app.problems``): why there is no connection, and which MCP servers did
not start. "Try again" on it comes back to ``_try_again``. A server that is still starting is no problem yet:
the status says it after "Ready", until that start ends (LMCHAT-65).

Settings that change while the window is open (LMCHAT-126)
    ``ServiceFactory.in_use`` has the settings that a graph is built with, if they are those of the user.
    Before each message, ``Connection`` asks it what changed in the files, tells the user, and uses it: with
    the same connection for limits and approvals, and with a new one for another model or other MCP servers.
    The message then waits for that connection. ``app.settings_in_use`` has the rules: what allows more waits
    for the next start, or for ``apply_click`` and ``use_waiting``. Those two are what the settings panel of
    this window calls, and the only way to more permission while the window is open.

    A turn ends with the settings that it began with, but for one thing: a click that makes ``stage_changes``
    stricter, or turns Python off, counts in it at once (``SessionApproval.allow_less``).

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
from collections.abc import Callable, Coroutine, Sequence
from dataclasses import replace
from typing import Any, Protocol

from ..agent.approval import ApprovalGate
from ..domain.errors import LMChatError, ProviderError
from ..domain.events import StreamError
from ..tools._text import reveal_hidden
from .activity import flat_line
from .chat import CONNECTING, ChatController
from .compose import NoModelsError, Services, Sleep, close_resources
from .problems import ModelServer, Retry, connection_problem, mcp_problem, mcp_starting_text
from .settings import AppSettings, SettingsEdit, SettingsLoad, SettingsStore
from .settings_in_use import SettingsChange, SettingsInUse, Waiting
from .status import is_unreachable, never_got_there

__all__ = ["RETRY_WAIT_MAX_S", "RETRY_WAIT_S", "Connection", "ServiceFactory"]

_LOG = logging.getLogger(__name__)

RETRY_WAIT_S = 2.0
"""The first wait: a server that the user started together with the app needs a few seconds."""
RETRY_WAIT_MAX_S = 60.0
"""The longest wait: a server that is back is found within a minute, without a message."""
_MAX_REASONS = 5  # an error text can hold a time or a request number: each one would be new
_IN_A_TURN = (
    "An answer is running. Of the settings of the chat, stricter stage changes and Python off count in it "
    "from now on, and the others from your next message."
)
"""Not of all settings: the server for other AIs is turned on or off at once (``SettingsController``)."""


class ServiceFactory(Protocol):
    """Builds the agent graph around the host's approval gate."""

    @property
    def in_use(self) -> SettingsInUse | None:
        """The settings of the user that ``build`` takes, which can change later. None: they are fixed."""
        return None

    @property
    def server(self) -> ModelServer | None:
        """The server of the model that ``build`` connects to, for the texts about it. None: not known."""
        return None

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

    ``approval`` is the gate that every graph gets. ``sleep`` waits between the tries. ``on_mcp_servers`` is
    called when a graph is there, and when an MCP server of it that was not ready runs or has failed: for a
    host that shows how they are doing.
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
        self._answers = False  # the server of the model did, the last time that anybody heard of it
        self._heard = 0  # how many times a turn got an answer
        self._clicked_in_turn = False  # so the approvals may not be those of ``in_use``
        self._closing: asyncio.Task[None] | None = None
        self.on_mcp_servers: Callable[[], None] | None = None
        controller.before_message = self.follow_settings
        controller.on_ask_again = self._ask_again
        controller.after_turn = self._after_turn
        controller.on_try_again = self._try_again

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
        self._answers = False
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
            self.on_mcp_servers = None  # who set it may hold this object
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
                self._failed(exc, try_again=_waiting_can_help(exc))
            return
        except Exception as exc:
            _LOG.exception("LM-Chat could not build its services")
            if self._counts(number):
                self._end_retries()
                text = "Not connected: startup failed. See the log for details."
                self._controller.not_connected(text, problem=connection_problem(exc, text, self._server))
            return
        if not self._counts(number):  # the app quit, or connected again, while the graph was being built
            await close_resources(services.resources)
            return
        self._end_retries()
        if not services.unasked:  # it gave its list of models
            self._note_answer(services)
        if (in_use := factory.in_use) is not None and services.with_settings is not None:
            # A change that needs no other connection can have come while this try ran, also "Ask again".
            services = services.with_settings(in_use.settings)
        if services.status is not None:  # before "Ready", which says it too
            self._controller.show_mcp_starting(mcp_starting_text(services.status.mcp_servers))
        self._use(services)
        if services.notice:
            self._controller.notify(services.notice)
        if services.status is not None:
            self._controller.show_mcp_problem(mcp_problem(services.status.mcp_servers))
            services.status.on_late_start(self._mcp_server_started)
        self._tell_mcp_servers()
        self._follow()  # also for a message that waits: its turn has not begun
        if services.unasked and self._counts(number):
            await self._ask_before_ready(number)

    async def _ask_before_ready(self, number: int) -> None:
        """``_ask`` as a part of a try. A message that waits for the try does not wait for the answer too."""
        if self._controller.busy:
            self._try = self._start(self._ask(number))
        else:
            await self._ask(number)

    def _use(self, services: Services) -> None:
        self._services = services
        self._controller.attach(
            services.loop,
            services.description,
            services.stage_changes,
            server=replace(self._server, model=services.model),
            answers=self._answers,
        )

    @property
    def _server(self) -> ModelServer:
        return (None if self._factory is None else self._factory.server) or ModelServer()

    def _mcp_server_started(self, runs: bool) -> None:
        """One that was not ready when the graph was built runs at last, or its first start failed."""
        status = None if self._services is None else self._services.status
        if status is not None:
            self._controller.show_mcp_starting(mcp_starting_text(status.mcp_servers))
            self._controller.show_mcp_problem(mcp_problem(status.mcp_servers), is_news=not runs)
            self._tell_mcp_servers()

    def _tell_mcp_servers(self) -> None:
        if self.on_mcp_servers is not None:
            self.on_mcp_servers()

    async def _ask(self, number: int) -> None:
        """Ask the server of the model in use whether it is there, for the ``connect`` of this ``number``."""
        status = None if self._services is None else self._services.status
        heard = self._heard
        error: ProviderError | None = None
        try:
            if status is not None:
                error = await status.unreachable()
        except Exception:  # the message of the user finds out
            _LOG.exception("LM-Chat could not ask whether the server of the model is there")
        if not self._counts(number) or heard != self._heard:  # a turn got an answer meanwhile
            return
        if error is None:
            self._reachable()
        else:
            self._failed(error, try_again=error.retryable)

    def _reachable(self) -> None:
        """The server of the model in use answers."""
        self._end_retries()
        if self._services is not None:
            self._note_answer(self._services)
            self._controller.reachable()

    def _note_answer(self, services: Services) -> None:
        if self._reasons:
            _LOG.info("LM-Chat is connected now: %s", flat_line(services.description))
        self._reasons.clear()
        self._reason = ""
        self._answers = True

    def _after_turn(self, error: StreamError | None) -> None:
        """A turn ended, with the ``error`` of the server if it failed."""
        if error is not None and is_unreachable(error):
            lost = ProviderError(error.kind, error.message, status=error.status, retryable=error.retryable)
            self._failed(lost, try_again=error.retryable)
        elif error is None or not never_got_there(error):  # else nobody knows more than before
            self._heard += 1
            self._reachable()

    def _counts(self, number: int) -> bool:
        """Whether the result of a try for that ``connect`` is still wanted."""
        return number == self._number and self._closing is None

    def _failed(self, error: LMChatError, *, try_again: bool) -> None:
        """There is no connection, or, with a graph, nobody can reach the server of its model."""
        reason, server = reveal_hidden(str(error)), self._server
        if self._services is not None and server.host not in reason:
            reason = f"{server.host}: {reason}"
        is_new = reason not in self._reasons and len(self._reasons) < _MAX_REASONS
        text = f"{reason.rstrip('.')}. LM Chat keeps trying." if try_again else reason
        if is_new or not try_again:
            self._reasons.add(reason)
            _LOG.warning("LM-Chat is not connected: %s", flat_line(text))
        # One of them can come back: a server that was busy goes away again. Without a last one, the status
        # says "Connecting...", and any reason has to take its place.
        news = not self._reason or (reason != self._reason and reason in self._reasons)
        show = not try_again or news
        self._reason = reason
        self._answers = False
        if not try_again:
            self._end_retries()
        status = f"Not connected: {flat_line(text)}"  # one line: the next could pass for one of LM Chat
        problem = connection_problem(error, reason, server, keeps_trying=try_again)
        if self._services is None:
            connect_now = self._try_now if try_again else None
            self._controller.not_connected(status, connect_now, show=show, problem=problem)
        else:
            self._controller.unreachable(status, problem, show=show)
        if try_again and self._retries is None:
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
        await asyncio.shield(self._next_try(self._factory))

    def _next_try(self, factory: ServiceFactory) -> asyncio.Task[None]:
        """The try that runs, or a new one: to connect, or to reach the server if there is a graph."""
        if self._try is None or self._try.done():
            number = self._number
            work = self._build(factory, number) if self._services is None else self._ask(number)
            self._try = self._start(work)
        return self._try

    def _try_again(self, what: Retry) -> None:
        """The user clicked "Try again" on the card of a problem with the connection."""
        number = self._number
        self.follow_settings()
        if self._factory is None or self._number != number:
            return  # the settings changed, and it connects already
        if what is Retry.CONNECTION or self._retries is None:
            self._connect_again()
        else:
            self._reason = ""  # so that the status says it again if it is the same one
            self._controller.set_status(CONNECTING)
            self._next_try(self._factory)

    def refuses_temperature(self, profile: str, temperature: float) -> bool:
        """Whether the model in use refused that ``temperature`` of the profile with that name."""
        return self._services is not None and self._services.refuses_temperature(profile, temperature)

    # Settings that change

    @property
    def _in_use(self) -> SettingsInUse | None:
        return None if self._factory is None or self._closing is not None else self._factory.in_use

    def follow_settings(self) -> str:
        """Look whether the settings changed, tell the user, and use it as ``app.settings_in_use`` says.

        This happens before each message. The settings panel can also call it, when it opens or saved a key,
        so that ``waiting`` and the connection are those of now. It gives no permission. Nothing happens while
        a turn runs, and then this returns what to say to a user who has just saved something.
        """
        if not self._controller.busy:
            self._follow()
            return ""
        return "" if self._services is None else _IN_A_TURN

    def _follow(self) -> None:
        """As ``follow_settings``, for who knows that no turn runs."""
        in_use = self._in_use
        clicked, self._clicked_in_turn = self._clicked_in_turn, False
        if in_use is None:
            return
        change = in_use.look() or SettingsChange()
        for text in change.notices:
            self._controller.notify(text)
        services = self._services
        if change.reconnect:
            self._connect_again()
        elif (change.changed or clicked) and services is not None and services.with_settings is not None:
            self._use(services.with_settings(in_use.settings))
        # Without services, the next try to connect builds with them.

    def _connect_again(self) -> None:
        """``connect`` with the same factory. A message that is sent now waits for the first try."""
        if self._factory is not None:
            self.connect(self._factory)
            self._controller.not_connected(CONNECTING, self._first_try)

    async def _first_try(self) -> None:
        if self._try is not None:
            await asyncio.shield(self._try)

    def _ask_again(self) -> None:
        if (in_use := self._in_use) is not None:
            in_use.ask_again()

    @property
    def waiting(self) -> tuple[Waiting, ...]:
        """What the settings files say and this window does not use, for the settings panel to show.

        Each one has a sentence for the user. ``use_waiting`` takes one of them, unless its ``with_click`` is
        False. It is as of the last look (``follow_settings``).
        """
        return () if (in_use := self._in_use) is None else in_use.waiting

    def look_for_waiting(self) -> tuple[Waiting, ...]:
        """``waiting`` as of now, or as of the last look while a turn runs."""
        self.follow_settings()
        return self.waiting

    def apply_click(self, edit: SettingsEdit) -> SettingsLoad:
        """Write what the user applied in the settings panel of this window, and use all of it here.

        It takes the place of ``SettingsStore.change``: the same ``edit``, result and errors. What ``edit``
        allows more then counts in this window without a new start: ``stage_changes``, also after "Ask again",
        Python, an MCP server. That is all that the click gives, exactly as it is in ``edit``. What another
        program wrote into the file is not given by it, and still waits (``waiting``). Nor does an ``edit``
        that changes nothing in the file give anything: ``use_waiting`` is for what is there already.

        It counts at once, or from the next message if a turn runs: only a stricter ``stage_changes`` and
        Python off count in that turn. ``save_history`` counts from the next start, and a notice says so.
        Other programs that are open follow the rule for a change of the file.

        **Who may call it:** the settings panel, from the click of the user on Apply, after the second click
        for what takes protection away. Nothing else: no tool, no MCP message, no text of a model, no timer
        and no start. It is a way to more permission, so a caller that a model can reach would let the model
        approve its own calls. No tool gets this object, and a test checks who names this method.

        Raises:
            ConfigError: nothing was written, and nothing changed. The message is for the user.
        """
        in_use = self._in_use
        if in_use is None:  # nothing here uses the file, so there is nothing to allow
            return SettingsStore().change(edit)
        before: list[AppSettings] = []

        def noted(settings: AppSettings) -> AppSettings:
            before.append(settings)
            return edit(settings)

        load = in_use.apply_click(noted)
        now = load.settings
        self._controller.allow_less(
            now.stage_changes,
            chosen=now.stage_changes is not before[-1].stage_changes,  # ``edit`` can run more than once
            python_off=not (now.allow_python or now.allow_python_in_kit),
        )
        self._clicked()
        return load

    def use_waiting(self, waiting: Waiting) -> None:
        """Use one thing of ``waiting`` in this window, because the user clicked on it.

        For a permission that is in the file already, so that there is nothing to write: somebody edited the
        file by hand, another program changed it, or the user pressed "Ask again" here. The rules of
        ``apply_click`` count, also about who may call it.
        """
        if (in_use := self._in_use) is not None:
            in_use.use_waiting(waiting)
            self._clicked()

    def _clicked(self) -> None:
        if self._controller.busy:
            self._clicked_in_turn = True
        self._controller.approve_again()
        self.follow_settings()  # or before the next message, if a turn runs

    def _end_retries(self) -> None:
        """No more tries: the last one connected, or failed in a way that waiting cannot change."""
        retries, self._retries = self._retries, None
        if retries is not None:
            retries.cancel()
