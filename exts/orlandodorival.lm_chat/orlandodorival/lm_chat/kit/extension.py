# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Single ``IExt`` of LM-Chat v2. It supplies the Kit pieces; ``app.connection`` wires the rest.

Owner: work piece (d), kit and UI.

Startup:
    1. The approval gate, the chat controller and the window are created at once, so
       the window shows even when the agent cannot start. Its entry in Omniverse's menu Window (``kit.menu``)
       brings it back when the user closed it. In an app without an interface there
       is no window: see "Without a window" below.
    2. ``app.connection.Connection`` has a ``ServiceFactory`` build the agent graph in a task on Kit's
       loop, so MCP servers start without blocking the main thread.
       ``DefaultServiceFactory`` loads the settings (``app.environment``) and calls
       ``app.compose.build_services`` with Kit's scene gateway, Python executor and the
       approval gate from step 1: the window then runs the real
       ``ToolCallingAgentLoop``. The executor is used unless the user turned Python off in the
       settings (``allow_python``), and only with a gate. The setting ``stage_changes``
       reaches that gate through the ``SessionApproval`` of step 4, when the graph is attached to
       the controller. A failure is shown in the window status, not
       raised. If the server of the model is not there yet, ``Connection`` tries again by itself.
       Before each message it also looks whether the settings files changed (``app.settings_in_use``).

    The setting ``/exts/orlandodorival.lm_chat/connectOnStartup`` (default true) runs
    the default factory at startup. The Kit tests turn it off, so they never read the
    user's settings or start MCP servers, and call ``connect`` themselves, for example
    with ``DefaultServiceFactory(settings=..., provider_factory=...)`` and a scripted
    provider.

    3. Chat history (setting ``/exts/orlandodorival.lm_chat/saveHistory``, default
       true, and ``save_history`` of the settings file, true too: one of them is enough to turn it
       off): a ``SessionManager`` over ``HistoryStore()`` (``$LM_CHAT_STORAGE_PATH``,
       else ``~/.lm_chat/sessions``). A user with neither, as in a container, has no saved
       chats: the window says so and works as with the setting off. Right after step 1, the
       window shows the newest saved session; ``app.chat`` says when the controller saves
       the session. A bad file never stops startup: a corrupt one is moved to the quarantine
       folder, and the window shows a notice. The Kit tests turn the setting off, and the history tests
       turn it on with ``LM_CHAT_STORAGE_PATH`` set to a temporary folder.

    4. The gate and the controller share one ``SessionApproval``, whose stage is the one open
       in Kit. The extension observes the stage events OPENED and CLOSED only to refresh what
       the window says about it: the opt-in itself compares stages when it is used.

    5. ``app.live.LiveController``, the MCP server that lets another AI work on the open stage, and
       ``kit.live.LivePanel``, its questions to the user. It has its own gateway, and starts only if the
       settings say so. That is read with ``connectOnStartup`` too. It closes with the services.

    6. ``app.settings_panel.SettingsController``, what the gear of the window opens (``kit.settings`` draws
       it). It reads nothing until then. What the user applies there goes through ``Connection.apply_click``,
       and what the file allows and this window does not use, through ``Connection.use_waiting``: those two
       are for clicks of the user, and no other code of this module may name them.

Without a window (LMCHAT-104): the setting ``/exts/orlandodorival.lm_chat/window`` is ``auto``, ``on`` or
``off`` (``kit._window_setting``), and is read when the extension starts. By default there is a window if the
app has an interface. Without one, the agent works the same, and:

- ``kit.window``, ``kit.settings``, ``kit.approval``, ``kit.problems``, ``kit.menu`` and ``kit.live``, the
  modules that draw, are not imported. They are imported in ``_create_window`` and nowhere else, so this
  module never needs ``omni.ui`` (``tests/v2/test_import_boundaries.py`` checks it);
- there is nobody to ask, so the factory gets None as the approval gate, and the settings decide
  (``app.compose.build_services``): by default every change is refused;
- the controller tells ``app.log_view.LogView``, which logs the status and what goes wrong;
- the MCP server for the open stage works too, if the settings turn it on, but it has no ``LivePanel``:
  another AI can read, and every change it asks for is refused;
- code in the app sends messages with ``get_extension().controller.submit(text)``, and asks how the agent is
  doing with ``await get_extension().status()`` (``app.status``).

Kit's log has a line for each turn and each tool call, with a window too (``app.activity``), unless the
settings turn that off.

Shutdown (extension disabled): cancel the running turn, deny an open approval question,
close the window, then await ``McpHub.aclose`` and ``ChatProvider.aclose`` in a task on
Kit's loop (``LMChatExtension.closing``; ``Connection.close``), and unregister the Kit command of
``kit.scene_gateway``. No undo group can be open at that point: ``atomic_undo_group``
opens and closes its group within one synchronous call, with no ``await`` in between.
``ChatController.close`` comes first: it waits for the save of the last turn, if a thread is still
writing it, and saves a turn that is not saved yet (a provider error ended it, or its save failed),
but never over what another Kit app did to that chat.
The cancelled turn ends while the services close, and if it had run a call that can change
something it is saved then, with the same care. The application exit below does the same.

Application exit: Kit stops updating its loop, and ``omni.kit.async_engine`` cancels
every task left when it shuts down, which would cut ``aclose`` short and could leave MCP
servers running. So the extension observes ``GLOBAL_EVENT_POST_QUIT`` (only noted: a
quit can still be cancelled) and ``GLOBAL_EVENT_PRE_SHUTDOWN`` (also the hook when
``/app/fastShutdown`` skips ``on_shutdown``). At pre-shutdown, or in ``on_shutdown`` after a quit, it
runs the loop until the release finishes or ``EXIT_CLOSE_TIMEOUT_S`` passes, then kills
any MCP server still running by its PID and process handle (``tools.mcp.kill_all_now``),
never by process name. The loop is only driven from outside a running task.

Kit versions: nothing here asks which Kit this is. Kit itself says when an extension that
``config/extension.toml`` requires is missing. Anything else that a Kit version may lack is
looked for where it is used, and what does not need it goes on:

- an event above: ``_observe`` logs what is lost. Without the pre-shutdown event, turning the
  extension off also finishes the release at once, because it may be the exit. If Kit then exits
  without calling ``on_shutdown`` (``/app/fastShutdown``), the MCP servers are left to notice that
  their input closed;
- undo groups (``kit.undo``), a Kit command and the folders of the asset resolver
  (``kit.scene_gateway``): the tools that need them fail with a message that names what is missing.

Kit starts every ``IExt`` subclass it finds in the namespace of each python module the
extension lists, and does not deduplicate them. This module therefore defines exactly
one subclass and no alias, and ``kit/__init__`` imports nothing.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import logging
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar, cast

import carb.settings
import omni.ext
import omni.kit.app
import omni.usd

from ..agent.approval import ApprovalGate, SessionApproval
from ..app.activity import short_line
from ..app.chat import ChatController
from ..app.compose import (
    MCP_GRACE_S,
    SYSTEM_PROMPT,
    AsyncClosable,
    ProviderFactory,
    Services,
    build_services,
    close_resources,
)
from ..app.connection import Connection, ServiceFactory
from ..app.live import LiveController
from ..app.log_view import LogView
from ..app.problems import ModelServer
from ..app.sessions import open_saved_chats
from ..app.settings import ActivityLog, AppSettings
from ..app.settings_in_use import SettingsInUse
from ..app.settings_panel import SettingsController
from ..app.status import AgentStatus, ModelState
from ..app.window_approval import WindowApproval
from ..providers.presets import create_provider
from ..tools.mcp import McpServerState, kill_all_now
from ._playback import Playback
from ._transcript import PYTHON_TOOL
from ._window_setting import MAIN_WINDOW_EXTENSIONS, UI_EXTENSION, WINDOW_SETTING, plan_window
from .playback import make_playback
from .python_executor import KitPythonExecutor
from .scene_gateway import KitSceneGateway, unregister_commands

if TYPE_CHECKING:  # they import omni.ui, which an app without an interface does not have
    from .live import LivePanel
    from .menu import WindowMenu
    from .window import ChatWindow

__all__ = [
    "CONNECT_ON_STARTUP_SETTING",
    "EXIT_CLOSE_TIMEOUT_S",
    "SAVE_HISTORY_SETTING",
    "SYSTEM_PROMPT",
    "WINDOW_SETTING",
    "AsyncClosable",
    "DefaultServiceFactory",
    "LMChatExtension",
    "ServiceFactory",
    "Services",
    "close_resources",
    "get_extension",
    "running_count",
]

_LOG = logging.getLogger(__name__)
_Part = TypeVar("_Part")

CONNECT_ON_STARTUP_SETTING = "/exts/orlandodorival.lm_chat/connectOnStartup"
SAVE_HISTORY_SETTING = "/exts/orlandodorival.lm_chat/saveHistory"

# How long application exit waits for the graceful release before killing MCP servers,
# and the one deadline shared by all kills: exit takes at most about 3 + 2 seconds,
# however many servers run. A disk that does not answer adds ``app.chat.CLOSE_WAIT_S``, or twice
# that if a turn was running.
EXIT_CLOSE_TIMEOUT_S = 3.0
_KILL_TIMEOUT_S = 2.0


class DefaultServiceFactory(ServiceFactory):
    """Kit's scene gateway and Python executor plus ``app.compose.build_services``.

    ``build_services`` offers ``run_python`` only with a gate, and unless the settings turn it off.
    ``settings`` None reads the settings file (``settings_path``, default
    ``app.settings.default_settings_path``) and the environment variables that go over it
    (``app.environment``), when it builds for the first time. The next tries of a connection use the
    same ones: to read them again would repeat in the log, at each try, what is wrong in the file.
    ``Connection`` looks whether the files changed, before each message, with ``in_use``.
    ``provider_factory`` replaces the HTTP adapter, which is how the Kit tests run the real loop
    against a scripted provider. ``asks`` False: there is no window, so nobody to ask. ``playback`` plays the
    scene, and knows which programs of it the user approved.
    """

    def __init__(
        self,
        settings_path: Path | None = None,
        *,
        settings: AppSettings | None = None,
        provider_factory: ProviderFactory = create_provider,
        asks: bool = True,
        playback: Playback | None = None,
    ) -> None:
        self._given = settings
        self._in_use = SettingsInUse(settings_path, asks=asks, has_gear=asks)
        self._provider_factory = provider_factory
        self._server: ModelServer | None = None
        self._playback = playback

    @property
    def in_use(self) -> SettingsInUse | None:
        """See ``ServiceFactory.in_use``. None if the settings were given to the constructor."""
        return self._in_use if self._given is None else None

    @property
    def server(self) -> ModelServer | None:
        """See ``ServiceFactory.server``. That of the last ``build`` which could read its settings."""
        return self._server

    def load_settings(self) -> AppSettings:
        """The settings given to the constructor, else those in use of the user's file and environment."""
        return self._in_use.settings if self._given is None else self._given

    async def build(self, approval: ApprovalGate | None) -> Services:
        """See ``ServiceFactory.build``."""
        settings = self.load_settings()
        self._server = ModelServer.of(settings.profile())
        return await build_services(
            settings,
            approval=approval,
            scene=KitSceneGateway(),
            executor=KitPythonExecutor(),
            provider_factory=self._provider_factory,
            activity_log=ActivityLog.TEXT,
            # Without a window a script sends the messages, and it needs all the tools for the first one.
            mcp_grace_s=None if approval is None else MCP_GRACE_S,
            play=self._playback,
            approve_program=None if self._playback is None else self._playback.approved.add,
        )


def _unsaved_changes() -> bool | None:
    """Whether the open stage has changes that are not saved. None if none is open, or Kit cannot tell."""
    context = cast(object, omni.usd.get_context())
    ask = cast("Callable[[], object] | None", getattr(context, "has_pending_edit", None))
    if ask is None or cast(object, omni.usd.get_context().get_stage()) is None:
        return None
    return bool(ask())


def _flag(path: str) -> bool:
    """A boolean Kit setting; true when unset."""
    value = cast(object, carb.settings.get_settings().get(path))
    return True if value is None else bool(value)


def _enabled(extension: str) -> bool:
    """Whether ``extension``, a name without a version, is enabled in this app."""
    manager = omni.kit.app.get_app().get_extension_manager()
    return bool(cast(object, manager.is_extension_enabled(extension)))


def _can_draw() -> bool:
    """Whether ``omni.ui`` is enabled and can be imported."""
    if not _enabled(UI_EXTENSION):
        return False
    try:
        importlib.import_module(UI_EXTENSION)
    except ImportError:
        _LOG.warning("LM-Chat cannot import %s, although it is enabled", UI_EXTENSION, exc_info=True)
        return False
    return True


def _wants_window() -> bool:
    """Whether to create the window (``WINDOW_SETTING``). The log says why when there is none."""
    plan = plan_window(
        cast(object, carb.settings.get_settings().get(WINDOW_SETTING)),
        can_draw=_can_draw,
        has_main_window=lambda: any(map(_enabled, MAIN_WINDOW_EXTENSIONS)),
    )
    for level, text in plan.log:
        _LOG.log(level, "LM-Chat: %s", text)
    return plan.create


def _of_the_window(part: _Part | None, name: str) -> _Part:
    """``part``, or an error that says why it is missing."""
    if part is None:
        raise RuntimeError(f"LM Chat started without its window, so it has no {name} ({WINDOW_SETTING})")
    return part


_running: list[LMChatExtension] = []


def get_extension() -> LMChatExtension | None:
    """Return the running extension, or None. The Kit tests use it as their hook."""
    return _running[0] if _running else None


def running_count() -> int:
    """Number of started, not yet shut down, extension instances (1 when healthy)."""
    return len(_running)


def _stage_event_name(event: str) -> object:
    """The name under which Kit sends ``omni.usd.StageEventType.<event>``."""
    kinds = cast(object, omni.usd.StageEventType)
    return cast(object, omni.usd.get_context().stage_event_name(getattr(kinds, event)))


def _observe(name: Callable[[], object], on_event: Callable[[object], None], *, use: str) -> object | None:
    """Observe a Kit event for as long as the result is kept. None if this Kit version has no such event.

    ``name`` is called here, because looking it up can fail too. ``use`` says in the log what is lost.
    """
    try:
        from carb.eventdispatcher import get_eventdispatcher  # noqa: PLC0415 - may be missing

        return cast(
            object,
            get_eventdispatcher().observe_event(
                order=0, event_name=name(), on_event=on_event, observer_name=f"orlandodorival.lm_chat: {use}"
            ),
        )
    except Exception:
        _LOG.warning("LM-Chat cannot %s: this Kit version lacks the event", use, exc_info=True)
        return None


def _drive_until_done(task: asyncio.Task[None], timeout_s: float) -> bool:
    """Run the event loop until ``task`` is done or ``timeout_s`` passes; True when done.

    Only from outside a running task: Kit's patched ``run_until_complete`` stops the
    loop's current iteration first, which is safe between updates and at exit, but not
    re-entrantly from a coroutine.
    """
    if task.done():
        return True
    loop = task.get_loop()
    if loop.is_closed() or asyncio.current_task(loop) is not None:
        return False
    with contextlib.suppress(Exception, asyncio.CancelledError):
        loop.run_until_complete(asyncio.wait_for(asyncio.shield(task), timeout_s))
    return task.done()


async def _wait_for(*tasks: asyncio.Task[None] | None) -> None:
    await asyncio.gather(*(task for task in tasks if task is not None), return_exceptions=True)


class LMChatExtension(omni.ext.IExt):
    """Builds the object graph on startup and tears it down on shutdown or app exit."""

    def on_startup(self, ext_id: str) -> None:
        """Show the chat window, if the app has an interface, and start connecting."""
        self._ext_id = ext_id
        self._quitting = False
        self._exit_done = False
        self._closing: asyncio.Task[None] | None = None
        self._session_approval = SessionApproval(KitSceneGateway().stage_key)
        self._approval = WindowApproval(self._session_approval) if _wants_window() else None
        self._window: ChatWindow | None = None
        self._menu: WindowMenu | None = None
        sessions, notice = open_saved_chats(wanted=_flag(SAVE_HISTORY_SETTING))
        self._controller = ChatController(sessions, self._session_approval)
        self._live = LiveController(KitSceneGateway(), lambda: self._controller.busy)
        self._live_panel: LivePanel | None = None
        self._settings: SettingsController | None = None
        self._connection = Connection(self._controller, self._approval)
        if self._approval is not None:
            self._create_window(self._approval)
        else:
            self._controller.bind_view(LogView())
        self._playback = make_playback(
            gate=self._approval, no_python=self._no_python, notify=self._controller.notify
        )
        self._controller.restore_latest()
        if notice:
            self._controller.notify(notice)
        self._quit_sub = _observe(
            lambda: cast(object, omni.kit.app.GLOBAL_EVENT_POST_QUIT),
            self._on_post_quit,
            use="notice that Kit is closing",
        )
        self._pre_shutdown_sub = _observe(
            lambda: cast(object, omni.kit.app.GLOBAL_EVENT_PRE_SHUTDOWN),
            self._on_pre_shutdown,
            use="close its services before Kit exits",
        )
        # The window shows whether stage changes are approved for the session. Without it, they never are.
        self._stage_subs = tuple(
            _observe(
                partial(_stage_event_name, event),
                self._on_stage_event,
                use=f"refresh its window when a stage is {event.lower()}",
            )
            for event in ("OPENED", "CLOSED")
            if self._window is not None
        )
        _running.append(self)
        if _flag(CONNECT_ON_STARTUP_SETTING):
            playback = None if self._playback is None else self._playback.playback
            self.connect(DefaultServiceFactory(asks=self._approval is not None, playback=playback))
            self._live.start()

    def _create_window(self, approval: WindowApproval) -> None:
        """Import the modules that draw, and create the window, in which ``approval`` asks."""
        from .live import LivePanel  # noqa: PLC0415 - needs omni.ui
        from .menu import WindowMenu  # noqa: PLC0415 - needs omni.ui
        from .window import ChatWindow  # noqa: PLC0415 - needs omni.ui

        self._settings = SettingsController(
            live=self._live,
            mcp_servers=self._mcp_servers,
            change_settings=self._connection.apply_click,
            on_saved=self._connection.follow_settings,
            waiting=self._connection.look_for_waiting,
            use_waiting=self._connection.use_waiting,
            refuses_temperature=self._connection.refuses_temperature,
        )
        self._connection.on_mcp_servers = self._settings.mcp_servers_changed
        self._window = ChatWindow(self._controller, approval=approval, settings=self._settings)
        self._menu = WindowMenu(self._window)
        self._live_panel = LivePanel(self._live, self._window.show_other_ais)
        self._live.bind_view(self._live_panel)

    def _no_python(self) -> str:
        """Why no program of a scene may run now: they need the setting of ``run_python``. Empty: they may."""
        services = self._connection.services
        if services is None:  # so nobody has read what the settings say
            return "LM Chat is not connected to a model yet, and until then it runs no code"
        on = PYTHON_TOOL in services.tool_names and not self._session_approval.python_off
        return "" if on else "Python is off in the settings of LM Chat"

    def _mcp_servers(self) -> tuple[McpServerState, ...]:
        """How the MCP servers of the chat are doing now."""
        services = self._connection.services
        return () if services is None or services.status is None else services.status.mcp_servers

    def on_shutdown(self) -> None:
        """Release every resource created in ``on_startup``."""
        may_be_exit = self._quitting or self._pre_shutdown_sub is None
        self._quit_sub = None
        self._pre_shutdown_sub = None
        self._stage_subs = ()
        if self._playback is not None:
            self._playback.close()
        self._release_services()
        if may_be_exit:
            self._close_for_exit()
        if self._menu is not None:
            self._menu.destroy()
        if self._window is not None:
            self._window.destroy()
        if self._live_panel is not None:
            self._live_panel.destroy()
        self._menu = self._window = self._live_panel = None
        unregister_commands()
        if self in _running:
            _running.remove(self)

    def _release_services(self) -> asyncio.Task[None]:
        """Cancel the turn and the connection and start closing the services. Idempotent."""
        if self._closing is None:
            check = None if self._settings is None else self._settings.close()
            services, live = self._connection.close(), self._live.close()
            if self._approval is not None:
                self._approval.close()
            self._closing = asyncio.ensure_future(_wait_for(services, live, check))
        return self._closing

    def _close_for_exit(self) -> None:
        """At app exit: finish the release synchronously, then kill leftover MCP servers. Idempotent."""
        if self._exit_done:
            return
        self._exit_done = True
        closing = self._release_services()
        if not _drive_until_done(closing, EXIT_CLOSE_TIMEOUT_S):
            _LOG.warning("LM-Chat: services did not close within %.1fs at exit", EXIT_CLOSE_TIMEOUT_S)
        killed = kill_all_now(_KILL_TIMEOUT_S)  # all kills start, then one bounded wait
        if killed:
            _LOG.warning("LM-Chat: killed %d MCP server process(es) at exit", killed)

    def _on_post_quit(self, _event: object) -> None:
        # Only noted: a quit can still be cancelled (``try_cancel_shutdown``), so the
        # services stay up until pre-shutdown or ``on_shutdown``.
        self._quitting = True

    def _on_stage_event(self, _event: object) -> None:
        self._session_approval.check_stage()

    def _on_pre_shutdown(self, _event: object) -> None:
        self._quitting = True
        self._close_for_exit()

    @property
    def ext_id(self) -> str:
        """Id this instance was started with."""
        return self._ext_id

    @property
    def controller(self) -> ChatController:
        """Conversation and turn control."""
        return self._controller

    @property
    def window(self) -> ChatWindow:
        """The chat window.

        Raises:
            RuntimeError: the extension runs without it.
        """
        return _of_the_window(self._window, "chat window")

    @property
    def live(self) -> LiveController:
        """The MCP server for the open stage, for other AIs."""
        return self._live

    @property
    def playback(self) -> Playback | None:
        """What runs the logic of the scene. None where Kit has no timeline."""
        return None if self._playback is None else self._playback.playback

    @property
    def live_panel(self) -> LivePanel:
        """The questions of ``live`` to the user.

        Raises:
            RuntimeError: the extension runs without a window.
        """
        return _of_the_window(self._live_panel, "questions of other AIs")

    @property
    def settings(self) -> SettingsController:
        """What the gear of the window opens.

        Raises:
            RuntimeError: the extension runs without a window.
        """
        return _of_the_window(self._settings, "settings panel")

    @property
    def approval(self) -> WindowApproval:
        """The approval gate shared by every connection: the one that asks in the chat window.

        Raises:
            RuntimeError: the extension runs without a window, so there is nobody to ask.
        """
        return _of_the_window(self._approval, "approval gate")

    @property
    def services(self) -> Services | None:
        """The connected agent graph, if any."""
        return self._connection.services

    async def status(self) -> AgentStatus:
        """How the agent is doing now. It asks the server of the model, for a few seconds at most."""
        services = self._connection.services
        busy, unsaved = self._controller.busy, _unsaved_changes()
        if services is None or services.status is None:
            why = short_line(self._controller.status)  # connecting, or why it could not
            return AgentStatus(ModelState.NOT_CONNECTED, why, turn_running=busy, unsaved_changes=unsaved)
        return await services.status.ask(turn_running=busy, unsaved_changes=unsaved)

    @property
    def closing(self) -> asyncio.Task[None] | None:
        """After ``on_shutdown`` (or app exit): the task that releases the services."""
        return self._closing

    def connect(self, factory: ServiceFactory) -> asyncio.Task[None]:
        """Build a new agent graph with ``factory``, replacing the current one (``Connection.connect``)."""
        return self._connection.connect(factory)
