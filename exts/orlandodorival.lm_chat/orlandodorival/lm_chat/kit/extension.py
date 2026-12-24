# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Single ``IExt`` of LM-Chat v2. It supplies the Kit pieces; ``app.compose`` wires the rest.

Owner: work piece (d), kit and UI.

Startup:
    1. The approval gate, the chat controller and the window are created at once, so
       the window shows even when the agent cannot start. In an app without an interface there
       is no window: see "Without a window" below.
    2. A ``ServiceFactory`` builds the agent graph in a task on Kit's loop
       (``asyncio.ensure_future``), so MCP servers start without blocking the main
       thread. ``DefaultServiceFactory`` loads the settings (``app.environment``) and calls
       ``app.compose.build_services`` with Kit's scene gateway, Python executor and the
       approval gate from step 1: the window then runs the real
       ``ToolCallingAgentLoop``. The executor is used only when the user turned on
       ``allow_python_in_kit`` in the settings. A failure is shown in the window status, not
       raised.

    The setting ``/exts/orlandodorival.lm_chat/connectOnStartup`` (default true) runs
    the default factory at startup. The Kit tests turn it off, so they never read the
    user's settings or start MCP servers, and call ``connect`` themselves, for example
    with ``DefaultServiceFactory(settings=..., provider_factory=...)`` and a scripted
    provider.

    3. Chat history (setting ``/exts/orlandodorival.lm_chat/saveHistory``, default
       true): a ``SessionManager`` over ``HistoryStore()`` (``$LM_CHAT_STORAGE_PATH``,
       else ``~/.lm_chat/sessions``). A user with neither, as in a container, has no saved
       chats: the window says so and works as with the setting off. Right after step 1, the
       window shows the newest saved session; ``app.chat`` says when the controller saves
       the session. A bad file never stops startup: a corrupt one is moved to the quarantine
       folder, and the window shows a notice. The Kit tests turn the setting off, and the history tests
       turn it on with ``LM_CHAT_STORAGE_PATH`` set to a temporary folder.

    4. The gate and the controller share one ``SessionApproval``, whose stage is the one open
       in Kit. The extension observes the stage events OPENED and CLOSED only to refresh what
       the window says about it: the opt-in itself compares stages when it is used.

Without a window (LMCHAT-104): the setting ``/exts/orlandodorival.lm_chat/window`` is ``auto``, ``on`` or
``off`` (``kit._window_setting``), and is read when the extension starts. By default there is a window if the
app has an interface. Without one, the agent works the same, and:

- ``kit.window`` and ``kit.approval``, the modules that draw, are not imported. They are imported in
  ``_create_window`` and nowhere else, so this module never needs ``omni.ui``
  (``tests/v2/test_import_boundaries.py`` checks it);
- there is nobody to ask, so the factory gets None as the approval gate, and the settings decide
  (``app.compose.build_services``): by default every change is refused;
- the controller tells ``app.log_view.LogView``, which logs the status and what goes wrong;
- code in the app sends messages with ``get_extension().controller.submit(text)``, and asks how the agent is
  doing with ``await get_extension().status()`` (``app.status``).

Kit's log has a line for each turn and each tool call, with a window too (``app.activity``), unless the
settings turn that off.

Shutdown (extension disabled): cancel the running turn, deny any open approval prompt,
close the window, then await ``McpHub.aclose`` and ``ChatProvider.aclose`` in a task on
Kit's loop (``LMChatExtension.closing``), and unregister the Kit command of
``kit.scene_gateway``. No undo group can be open at that point: ``atomic_undo_group``
opens and closes its group within one synchronous call, with no ``await`` in between.
A turn that is not saved yet (a provider error ended it, or its save failed) is saved
first, in ``ChatController.close``, but never over what another Kit app did to that chat.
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
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypeVar, cast

import carb.settings
import omni.ext
import omni.kit.app
import omni.usd

from ..agent.approval import ApprovalGate, SessionApproval
from ..app.activity import short_line
from ..app.chat import ChatController
from ..app.compose import (
    SYSTEM_PROMPT,
    AsyncClosable,
    ProviderFactory,
    Services,
    build_services,
    close_resources,
)
from ..app.environment import load_settings
from ..app.log_view import LogView
from ..app.sessions import open_saved_chats
from ..app.settings import ActivityLog, AppSettings
from ..app.status import AgentStatus, Connection
from ..domain.errors import LMChatError
from ..providers.presets import create_provider
from ..tools.mcp import kill_all_now
from ._window_setting import MAIN_WINDOW_EXTENSIONS, UI_EXTENSION, WINDOW_SETTING, plan_window
from .python_executor import KitPythonExecutor
from .scene_gateway import KitSceneGateway, unregister_commands

if TYPE_CHECKING:  # they import omni.ui, which an app without an interface does not have
    from .approval import KitApprovalGate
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
# however many servers run.
EXIT_CLOSE_TIMEOUT_S = 3.0
_KILL_TIMEOUT_S = 2.0


class ServiceFactory(Protocol):
    """Builds the agent graph around the extension's approval gate."""

    async def build(self, approval: ApprovalGate | None) -> Services:
        """Build every service. On failure, release what was built and raise.

        ``approval`` None says that there is no window, so nobody to ask.

        Raises:
            LMChatError: a configuration or provider problem the user can fix.
        """
        ...


class DefaultServiceFactory(ServiceFactory):
    """Kit's scene gateway and Python executor plus ``app.compose.build_services``.

    ``build_services`` offers ``run_python`` only when the settings allow it.
    ``settings`` None reads the settings file (``settings_path``, default
    ``app.settings.default_settings_path``) and the environment variables that go over it
    (``app.environment``), when it builds. ``provider_factory`` replaces the HTTP adapter,
    which is how the Kit tests run the real loop against a scripted provider.
    """

    def __init__(
        self,
        settings_path: Path | None = None,
        *,
        settings: AppSettings | None = None,
        provider_factory: ProviderFactory = create_provider,
    ) -> None:
        self._settings_path = settings_path
        self._settings = settings
        self._provider_factory = provider_factory

    def load_settings(self) -> AppSettings:
        """The settings given to the constructor, else the user's settings file and environment."""
        if self._settings is not None:
            return self._settings
        return load_settings(self._settings_path)

    async def build(self, approval: ApprovalGate | None) -> Services:
        """See ``ServiceFactory.build``."""
        return await build_services(
            self.load_settings(),
            approval=approval,
            scene=KitSceneGateway(),
            executor=KitPythonExecutor(),
            provider_factory=self._provider_factory,
            activity_log=ActivityLog.TEXT,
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


async def _release(pending: Sequence[asyncio.Task[None]], resources: Sequence[AsyncClosable]) -> None:
    """Wait for cancelled tasks to finish, then close ``resources`` in order."""
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)
    await close_resources(resources)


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


class LMChatExtension(omni.ext.IExt):
    """Builds the object graph on startup and tears it down on shutdown or app exit."""

    def on_startup(self, ext_id: str) -> None:
        """Show the chat window, if the app has an interface, and start connecting."""
        self._ext_id = ext_id
        self._services: Services | None = None
        self._connect_task: asyncio.Task[None] | None = None
        self._closing: asyncio.Task[None] | None = None
        self._releases: list[asyncio.Task[None]] = []
        self._quitting = False
        self._exit_done = False
        self._session_approval = SessionApproval(KitSceneGateway().stage_key)
        self._approval: KitApprovalGate | None = None
        self._window: ChatWindow | None = None
        sessions, notice = open_saved_chats() if _flag(SAVE_HISTORY_SETTING) else (None, None)
        self._controller = ChatController(sessions, self._session_approval)
        if _wants_window():
            self._create_window()
        else:
            self._controller.bind_view(LogView())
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
            self.connect(DefaultServiceFactory())

    def _create_window(self) -> None:
        """Import the modules that draw, and create the approval gate and the window."""
        from .approval import KitApprovalGate  # noqa: PLC0415 - needs omni.ui
        from .window import ChatWindow  # noqa: PLC0415 - needs omni.ui

        self._approval = KitApprovalGate(self._session_approval)
        self._window = ChatWindow(self._controller)

    def on_shutdown(self) -> None:
        """Release every resource created in ``on_startup``."""
        may_be_exit = self._quitting or self._pre_shutdown_sub is None
        self._quit_sub = None
        self._pre_shutdown_sub = None
        self._stage_subs = ()
        self._release_services()
        if may_be_exit:
            self._close_for_exit()
        if self._window is not None:
            self._window.destroy()
        unregister_commands()
        if self in _running:
            _running.remove(self)

    def _release_services(self) -> asyncio.Task[None]:
        """Cancel the turn and the connection and start closing the services. Idempotent."""
        if self._closing is not None:
            return self._closing
        turn = self._controller.close()
        connecting = self._connect_task
        if connecting is not None:
            connecting.cancel()
        if self._approval is not None:
            self._approval.close()
        services, self._services = self._services, None
        # Releases of replaced graphs are awaited, not cancelled.
        pending = (*(task for task in (turn, connecting) if task is not None), *self._releases)
        resources = services.resources if services is not None else ()
        self._closing = asyncio.ensure_future(_release(pending, resources))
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
    def approval(self) -> KitApprovalGate:
        """The approval gate shared by every connection: the one that asks in a prompt window.

        Raises:
            RuntimeError: the extension runs without a window, so there is nobody to ask.
        """
        return _of_the_window(self._approval, "approval prompt")

    @property
    def services(self) -> Services | None:
        """The connected agent graph, if any."""
        return self._services

    async def status(self) -> AgentStatus:
        """How the agent is doing now. It asks the server of the model, for a few seconds at most."""
        services = self._services
        busy, unsaved = self._controller.busy, _unsaved_changes()
        if services is None or services.status is None:
            why = short_line(self._controller.status)  # connecting, or why it could not
            return AgentStatus(Connection.NOT_CONNECTED, why, turn_running=busy, unsaved_changes=unsaved)
        return await services.status.ask(turn_running=busy, unsaved_changes=unsaved)

    @property
    def closing(self) -> asyncio.Task[None] | None:
        """After ``on_shutdown`` (or app exit): the task that releases the services."""
        return self._closing

    def connect(self, factory: ServiceFactory) -> asyncio.Task[None]:
        """Build a new agent graph with ``factory``, replacing the current one."""
        if self._connect_task is not None:
            self._connect_task.cancel()
        previous_turn = self._controller.task
        self._controller.detach("Connecting...")
        old, self._services = self._services, None
        pending = (previous_turn,) if previous_turn is not None else ()
        resources = old.resources if old is not None else ()
        # Its own task, so the old graph closes even if the connect task is cancelled
        # before it first runs (a newer connect, or shutdown).
        release = asyncio.ensure_future(_release(pending, resources))
        self._releases.append(release)
        release.add_done_callback(self._releases.remove)
        self._connect_task = asyncio.ensure_future(self._connect(factory, release))
        return self._connect_task

    async def _connect(self, factory: ServiceFactory, release: asyncio.Task[None]) -> None:
        await asyncio.shield(release)
        try:
            services = await factory.build(self._approval)
        except LMChatError as exc:
            _LOG.warning("LM-Chat is not connected: %s", exc)
            self._controller.detach(f"Not connected: {exc}")
            return
        except Exception:
            _LOG.exception("LM-Chat could not build its services")
            self._controller.detach("Not connected: startup failed. See the log for details.")
            return
        if self._closing is not None:  # the app quit while the graph was being built
            await close_resources(services.resources)
            return
        self._services = services
        self._controller.attach(services.loop, services.description)
