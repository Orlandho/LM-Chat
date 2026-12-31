# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""How the user gets the chat window back: the entry "LM Chat" in Omniverse's menu Window (LMCHAT-137).

The entry has a mark while the window is visible, and a click shows or hides the window. To hide it there is
the same as its close button (``ChatWindow.hide``). ``ui.Workspace.show_window("LM Chat")`` does it too, which
is how the layouts of Omniverse open the windows that they need.

The menu is that of ``omni.kit.menu.utils``. An app can have a window and not that extension: then there is
no entry, and the rest works. The entry runs an action of ``omni.kit.actions.core``, because for the menu a
plain function is deprecated.

The menu also has to hear of each change (``refresh_menu_items``), or it keeps the mark that it had. One of
them is a question that brings the window back, so what the menu does wrong goes to the log, and no further.

``destroy`` lets go of the window. The menu and the registry of actions only know this object, so what they
may keep of the entry does not keep the window in memory.
"""

from __future__ import annotations

import logging
from collections.abc import Generator
from contextlib import contextmanager
from importlib import import_module
from typing import Any

from omni import ui

from .window import WINDOW_TITLE, ChatWindow

_LOG = logging.getLogger(__name__)

_MENU = "Window"
_ACTION = ("orlandodorival.lm_chat", "show_or_hide_window")


@contextmanager
def _logged(step: str) -> Generator[None]:
    try:
        yield
    except Exception:
        _LOG.warning("LM Chat could not %s the menu %s", step, _MENU, exc_info=True)


class WindowMenu:
    """The ways to show and hide ``window`` from the rest of Omniverse, until ``destroy``."""

    def __init__(self, window: ChatWindow) -> None:
        self._window: ChatWindow | None = window
        self._menus: Any = None  # omni has no stubs
        self._actions: Any = None
        self._entries: list[Any] = []  # the menu wants the same list again to take them away
        ui.Workspace.set_show_window_fn(WINDOW_TITLE, self._show)
        with _logged("add its entry to"):
            self._add()
        window.on_visibility(self._refresh)

    def destroy(self) -> None:
        """Take the entry away, and let go of the window."""
        ui.Workspace.set_show_window_fn(WINDOW_TITLE, None)
        if self._window is not None:
            self._window.on_visibility(None)
            self._window = None
        if self._menus is not None:
            with _logged("take its entry from"):
                self._actions.deregister_action(*_ACTION)
                self._menus.remove_menu_items(self._entries, _MENU)
            self._menus = None
        self._entries = []  # each refers to this object

    def _add(self) -> None:
        try:
            actions = import_module("omni.kit.actions.core")
            menus = import_module("omni.kit.menu.utils")
        except ImportError as error:
            _LOG.info("LM Chat has no entry in the menu %s, because this app does not: %s", _MENU, error)
            return
        self._actions, self._menus = actions.get_action_registry(), menus
        self._actions.register_action(*_ACTION, self._on_click, display_name=f"Show or hide {WINDOW_TITLE}")
        self._entries = [
            menus.MenuItemDescription(
                name=WINDOW_TITLE, ticked=True, ticked_fn=self._is_shown, onclick_action=_ACTION
            )
        ]
        menus.add_menu_items(self._entries, _MENU)

    def _refresh(self) -> None:
        if self._menus is not None:
            with _logged("refresh"):
                self._menus.refresh_menu_items(_MENU)

    def _is_shown(self) -> bool:
        return self._window is not None and self._window.shown()

    def _on_click(self) -> None:
        self._show(not self._is_shown())

    def _show(self, visible: bool) -> None:
        if self._window is None:
            return
        if visible:
            self._window.show()
        else:
            self._window.hide()
