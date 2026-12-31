# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The MCP server for the open stage, as the user has it: on or off, its state and its token. Kit-free.

``LiveController`` puts together that server (``live_server``), its settings (``app.settings``) and its token
(``app.live_token``). The user sees it in two places. The settings panel has the switch, the port, the token
and the lines to paste (``app.settings_panel``, tab MCP). A ``LiveView``, in Kit ``kit.live``, asks about each
change, and says in the header of the chat that the server is on. With no view the server can run too: other
AIs read the stage, and every change is refused, because there is nobody to ask.

    - Off by default. The choice is in the settings file, so the server starts with Omniverse from then on.
      The button of a question that turns it off writes it there too. If it cannot be saved, it holds for
      this time, and the panel says so.
    - The server follows the switch in one task, which looks again after each step. So clicks that come
      while it starts or closes are not lost, and there are never two servers.
    - A server that cannot start, for example because its port is taken, is a message in the panel, and in
      the chat. The header does not say then that the server is on (LMCHAT-167).
      Nothing of this module raises into the window, the chat or the start of the extension.
    - The token is shown only after the user asks for it. A new one closes the server and starts it again,
      which ends every connection.
    - The log has a line for each call of another AI, as for those of the chat (``app.activity``), because the
      panel shows only the last ones. The settings for it are read when the server starts.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ..agent.events import halfway_text
from ..agent.tool_executor import CallObserver, CallReport, OutcomeKind
from ..domain.errors import ConfigError
from ..domain.messages import ToolResult
from ..live_server.host import SceneHost
from ..live_server.limits import Limits
from ..live_server.port import Clock, LiveServerError, SystemClock
from ..live_server.questions import MAX_IN_A_ROW, PAUSE_SECONDS, Questions, QuestionView
from ..live_server.security import LOOPBACK
from ..live_server.server import PATH, LiveServer
from ..scene.gateway import SceneGateway
from ._files import NoHomeError
from .activity import OTHER_AI
from .compose import activity_record
from .environment import load_settings
from .live_setup import SetupLines, setup_lines
from .live_token import TOKEN_FILE, TokenStore
from .settings import LIVE_SERVER_PORT, ActivityLog, LiveServerSettings, SettingsStore, default_settings

__all__ = ["LiveController", "LiveState", "LiveView"]

_LOG = logging.getLogger(__name__)

_OFF = "Off. No other AI can reach the stage."
_PORT_IN_THE_WINDOW = "Choose another port: press the gear, and open the tab MCP."
_PORT_IN_THE_FILE = (
    'Choose another port in the settings file, "port" in "live_server", and start Omniverse again.'
)
_PAUSED = (
    f"The last {MAX_IN_A_ROW} questions brought no approval, so for {PAUSE_SECONDS / 60:g} minutes other AIs "
    "are refused without asking you."
)
_REFUSED_AI = (
    "A program on this computer asked for the open stage with a token that is not the one of LM Chat, such "
    "as an old one, and was refused. If it is an AI of yours, copy its lines again from the tab MCP of the "
    "settings."
)
_REMEMBERED = "A change that you said no to is refused without asking you again."


@dataclass(frozen=True, slots=True)
class LiveState:
    """What the settings panel shows. ``clients`` and ``calls`` have one line for each.

    ``refusals`` says why other AIs are refused without a question, next to a button for
    ``LiveController.ask_again``; empty when they are not. ``on`` is what the user chose, and ``failed``
    whether the server does not run all the same.
    """

    on: bool
    failed: bool
    status: str
    clients: tuple[str, ...]
    calls: tuple[str, ...]
    refusals: str
    setup: SetupLines
    token_is_shown: bool


class LiveView(QuestionView, Protocol):
    """What the controller tells the window. All calls happen on the main thread."""

    def show_live(self, state: LiveState) -> None:
        """Say whether other AIs can reach the stage. The settings panel shows the rest of ``state``."""
        ...


class LiveController:
    """The MCP server for the open stage, as the user turns it on and off."""

    def __init__(
        self,
        scene: SceneGateway,
        chat_is_busy: Callable[[], bool],
        *,
        settings_path: Path | None = None,
        clock: Clock | None = None,
        limits: Limits | None = None,
        windows: bool = sys.platform == "win32",
    ) -> None:
        """Take the parts. Nothing is read or written, and nothing listens, until ``start`` or ``switch``.

        ``settings_path`` None is the user's settings file. The token is always next to it.
        """
        self._settings_path = settings_path
        self._clock = clock or SystemClock()
        self._limits = limits
        self._windows = windows
        self._host = SceneHost(
            scene, chat_is_busy, clock=self._clock, on_change=self._show, on_call=self._call_ended
        )
        self._record: CallObserver | None = None  # writes the lines of the log, if the settings want them
        self._view: LiveView | None = None
        self._server: LiveServer | None = None
        self._task: asyncio.Task[None] | None = None
        self._on = False
        self._port = LIVE_SERVER_PORT
        self._restart = False  # the running server has an old token
        self._error = ""  # why the server is not running although it is on
        self._note = ""  # what else went wrong
        self._told_of_token = False  # since the server started
        self._token: str | None = None  # only while the user looks at it
        self._closed = False
        self.on_change: Callable[[], None] | None = None
        """Called when ``state`` may be another one, for the settings panel, which shows it too."""
        self.on_notice: Callable[[str], None] | None = None
        """Called with what the user has to know at once, for the chat."""

    # ------------------------------------------------------------------ for the window

    @property
    def questions(self) -> Questions:
        """The questions to the user. The window gives it the clicks."""
        return self._host.questions

    @property
    def url(self) -> str | None:
        """The address of the server while it runs."""
        return None if self._server is None else self._server.url

    @property
    def task(self) -> asyncio.Task[None] | None:
        """The task that starts or closes the server. Done when the server is as the switch says."""
        return self._task

    @property
    def state(self) -> LiveState:
        """What there is to show now."""
        address = self.url or f"http://{LOOPBACK}:{self._port}{PATH}"
        return LiveState(
            self._on,
            self._on and bool(self._error),
            "\n".join(line for line in (self._status(), self._note) if line),
            self._host.clients if self._server else (),
            self._host.calls,
            self._refusals(),
            setup_lines(address, self._token, windows=self._windows),
            token_is_shown=self._token is not None,
        )

    def bind_view(self, view: LiveView | None) -> None:
        """Show everything in ``view`` from now on. None: there is nobody to ask."""
        self._view = view
        self._host.questions.view = view
        self._show()

    def start(self) -> None:
        """At start-up: turn the server on if the settings say so."""
        try:
            settings = SettingsStore(self._settings_path).live_server()
        except NoHomeError:  # nobody can have turned it on
            return
        except ConfigError as error:
            self._note = f"The settings could not be read: {error}"
            self._show()
            return
        self._port = settings.port
        if settings.enabled:
            self._turn(on=True)

    def switch(self, *, on: bool) -> None:
        """The user turned the server on or off. The settings file remembers it."""
        if self._closed or on == self._on:
            return
        self._note = ""
        try:
            self._port = SettingsStore(self._settings_path).switch_live_server(on=on).port
        except ConfigError as error:
            _LOG.warning("LM Chat could not save that the MCP server is %s: %s", "on" if on else "off", error)
            self._note = f"This could not be saved, so the next Omniverse starts with the old choice: {error}"
        self._turn(on=on)

    def follow(self, wanted: LiveServerSettings) -> None:
        """The user turned the server on or off, or gave it another port, and the settings file has it.

        Only for a click of the user, as ``switch``. With another port, a server that runs starts again there,
        and every AI needs the new address.
        """
        if self._closed:
            return
        self._note = ""
        self._restart = self._restart or wanted.port != self._port
        self._port = wanted.port
        self._turn(on=wanted.enabled)

    def ask_again(self) -> None:
        """The user wants to be asked again about what they said no to."""
        self._host.ask_again()

    def show_token(self, *, shown: bool) -> None:
        """Put the token into the lines to paste, or take it out."""
        self._note = ""
        self._token = None
        if shown:
            try:
                self._token = self._tokens().read()
            except ConfigError as error:
                self._note = f"The token could not be read: {error}"
            else:
                if self._token is None:
                    self._note = "There is no token yet. Turn this on, or make a new token."
        self._show()

    def new_token(self) -> None:
        """Make a new token. Every AI loses its connection, and needs the new token to come back."""
        if self._closed:
            return
        self._note = ""
        self._token = None
        try:
            self._tokens().renew()
        except ConfigError as error:
            self._note = f"The token is still the old one: {error}"
            self._show()
            return
        self._restart = True
        self._error = ""
        self._follow()

    def close(self) -> asyncio.Task[None]:
        """Put away the question, tell the window nothing more, and close the server. The switch is kept.

        Returns the task that closes it, which takes ``4 * Limits.close_seconds`` at most.
        """
        self._closed = True
        self._host.questions.close()
        self._view = None
        self.on_change = self.on_notice = None
        self._token = None
        self._on = False
        return self._follow()

    # ------------------------------------------------------------------ the server

    def _turn(self, *, on: bool) -> None:
        self._on = on
        self._error = ""
        self._token = None
        if not on:
            self.questions.put_away()  # now, and not when the server has closed
        self._follow()

    def _follow(self) -> asyncio.Task[None]:
        """Have the server become what the switch says."""
        self._show()
        if self._task is None or self._task.done():
            self._task = asyncio.ensure_future(self._reach())
        return self._task

    async def _reach(self) -> None:
        """Close and start the server, one step after the other, until nothing is left to do."""
        while True:
            if self._server is not None and (self._restart or not self._on):
                try:
                    await self._server.aclose()
                finally:
                    self._server = None
            elif self._server is None and self._on and not self._error:
                await self._open()
            else:
                return
            self._show()

    async def _open(self) -> None:
        self._restart = False  # before the token is read: a newer one starts the server again
        self._host.forget()
        self._told_of_token = False
        try:
            self._record = self._new_record()
            token = self._tokens().read_or_make()
            server = LiveServer(
                self._host,
                token=token,
                port=self._port,
                limits=self._limits,
                clock=self._clock,
                on_wrong_token=self._wrong_token,
            )
            await server.start()
        except LiveServerError as error:
            hint = _PORT_IN_THE_FILE if self._view is None else _PORT_IN_THE_WINDOW
            self._error = f"{error} {hint}"
        except ConfigError as error:
            self._error = f"The token of the server: {error}"
        except Exception:
            _LOG.exception("the MCP server for the open stage could not start")
            self._error = "It could not start. The log of Omniverse tells more."
        else:
            self._server = server
            _LOG.info("LM Chat serves the open stage to other AIs at %s", server.url)
            return
        _LOG.warning("the MCP server for the open stage is not running: %s", self._error)
        self._notice(f"Other AIs cannot reach the open stage: their server is not running. {self._error}")

    def _new_record(self) -> CallObserver | None:
        """What writes the line of each call, as the settings and the environment say."""
        try:
            settings = load_settings(self._settings_path)
        except ConfigError:  # the chat says what is wrong with them
            settings = default_settings()
        return activity_record(settings, "", ActivityLog.TEXT, None, asked_by=OTHER_AI).on_call

    def _call_ended(self, report: CallReport) -> None:
        if self._record is not None:
            self._record(report)
        outcome = report.outcome
        result = ToolResult("", outcome.call.name, outcome.text, is_error=outcome.kind is not OutcomeKind.OK)
        if text := halfway_text(result):
            self._notice(f"Another AI: {text[:1].lower()}{text[1:]}")

    def _wrong_token(self) -> None:
        """A client was refused. Once is enough: it can try again all day, and any program can do it."""
        if not self._told_of_token:
            self._told_of_token = True
            self._notice(_REFUSED_AI)

    def _tokens(self) -> TokenStore:
        """The file of the token. Raises NoHomeError."""
        path = self._settings_path
        return TokenStore(None if path is None else path.with_name(TOKEN_FILE))

    # ------------------------------------------------------------------ what is shown

    def _status(self) -> str:
        if self._on and self._error:
            return f"Not running. {self._error}"
        if self._on:
            url = self.url
            return "Starting..." if url is None else f"On, at {url}, for this computer only."
        return _OFF if self._server is None else "Closing..."

    def _refusals(self) -> str:
        if not (self._on and self._host.refuses_without_asking):
            return ""
        return _PAUSED if self.questions.paused_for > 0 else _REMEMBERED

    def _notice(self, text: str) -> None:
        if self.on_notice is not None:
            self.on_notice(text)

    def _show(self) -> None:
        """Boundary of the window: what it cannot show must not end a call, or the start of LM Chat."""
        try:
            if self._view is not None:
                self._view.show_live(self.state)
            if self.on_change is not None:
                self.on_change()
        except Exception:
            _LOG.exception("LM Chat could not update the section for other AIs")
