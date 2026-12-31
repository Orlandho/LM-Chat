# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Kit tests of the entry "LM Chat" in Omniverse's menu Window (LMCHAT-137).

They run in a real Kit process (``scripts/run_kit_tests.ps1``), not in pytest. The window is the one of the
running extension. An app, and a Kit SDK too, can lack ``omni.kit.menu.utils``, so most of them give the
extension ``_Menu`` in its place, which does what NVIDIA's documentation says of it. One test uses the real
menu, and is skipped where Kit has no copy of it. The manifest does not ask for that extension, because then
the whole suite would not start there.

The process of the tests gets the real menu after its start, and then the menu Window that it draws did not
have the entry, which it has in an app. So that test looks at the entries that the menu lists.
"""

from __future__ import annotations

import asyncio
import gc
import os
import tempfile
import weakref
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypeVar, cast
from unittest.mock import Mock, patch

import omni.kit.app
import omni.kit.test
from omni import ui
from omni.kit import ui_test

from ...agent.approval import ApprovalDecision
from ...app.chat import ChatController
from ...app.panel_state import Tab
from ...app.settings import SETTINGS_PATH_VARIABLE
from ...domain.messages import ToolCall
from ...domain.tools import ToolEffect
from .. import menu as menu_module
from ..extension import LMChatExtension, get_extension, running_count
from ..menu import WindowMenu
from ..window import WINDOW_TITLE, ChatWindow
from .test_settings import field_text, in_settings
from .test_smoke import (
    FakeServiceFactory,
    RecordingTool,
    ScriptedProvider,
    _text_round,  # pyright: ignore[reportPrivateUsage]
    _tool_round,  # pyright: ignore[reportPrivateUsage]
    _wait_until,  # pyright: ignore[reportPrivateUsage]
    _window_visibility,  # pyright: ignore[reportPrivateUsage]
    kit_has,
    wait_until_ready,
)

_T = TypeVar("_T")

_MENUS = "omni.kit.menu.utils"
_OTHER_ENTRY = "LM Chat test, another entry"
_OTHER_ACTION = ("lm_chat.test", "nothing")
_TYPED = "placeholder-key-0002"


# Functions, and no exception as side_effect: a mock keeps that one, whose traceback keeps the window.
def _no_menu(_name: str) -> Any:  # noqa: ANN401 - in place of import_module
    raise ImportError("no menu")


def _another_menu(*_args: object) -> None:
    raise TypeError("this Kit has another menu")


def _visible() -> bool:
    return True in _window_visibility(WINDOW_TITLE)


def _real_entries(menus: Any, name: str) -> list[Any]:  # noqa: ANN401 - omni has no stubs
    """The entries with this name in the menu Window of ``omni.kit.menu.utils``."""
    window = cast("dict[str, Any]", menus.get_merged_menus()).get("Window") or {}
    return [entry for entry in window.get("items", ()) if entry.name == name]


def _require(value: _T | None, what: str) -> _T:
    if value is None:
        raise AssertionError(f"missing: {what}")
    return value


class _Menu:
    """In place of ``omni.kit.menu.utils`` and ``omni.kit.actions.core``. It keeps all that it ever got."""

    MenuItemDescription = SimpleNamespace

    def __init__(self) -> None:
        self.entries: list[tuple[str, Any]] = []
        self.actions: dict[tuple[str, str], Callable[[], None]] = {}
        self.kept: list[object] = []
        self.mark: bool | None = None

    def add_menu_items(self, items: list[Any], name: str) -> None:
        """Add the entries of one extension to a menu."""
        self.entries += [(name, item) for item in items]
        self.kept += items
        self.refresh_menu_items(name)

    def remove_menu_items(self, items: list[Any], name: str) -> None:
        """Take them away. One that is not there is an error."""
        for item in items:
            self.entries.remove((name, item))

    def refresh_menu_items(self, name: str) -> None:
        """The menu asks for the mark only now."""
        for menu, item in self.entries:
            if menu == name:
                self.mark = item.ticked and item.ticked_fn()

    def get_action_registry(self) -> _Menu:
        """The registry is this object too."""
        return self

    def register_action(self, extension: str, action: str, call: Callable[[], None], **_text: str) -> None:
        """Add an action. The first one with a name stays."""
        self.kept.append(call)
        self.actions.setdefault((extension, action), call)

    def deregister_action(self, extension: str, action: str) -> None:
        """Take an action away, if it is there."""
        self.actions.pop((extension, action), None)

    def click(self) -> None:
        """What the menu does when the user clicks the only entry."""
        ((_, item),) = self.entries
        self.actions[item.onclick_action]()


class TestMenuWindow(omni.kit.test.AsyncTestCase):
    """The window is closed, and comes back."""

    async def setUp(self) -> None:
        """Bring the window to the front."""
        self._extension: LMChatExtension = _require(get_extension(), "running extension")
        self._extension.window.show()
        await ui_test.human_delay()

    async def tearDown(self) -> None:
        """Leave the extension as it was, with no question, no turn and no entry of ``_Menu``."""
        self._extension.approval.answer(ApprovalDecision.DENIED)
        self._extension.controller.stop()
        if self._extension.controller.task is not None:
            await asyncio.gather(self._extension.controller.task, return_exceptions=True)
        await self._stop()
        self._start()
        await ui_test.human_delay()
        self.assertTrue(self._extension.window.shown())

    async def _stop(self) -> None:
        if running_count():
            self._extension.on_shutdown()
        await asyncio.wait_for(_require(self._extension.closing, "release task"), timeout=10)
        await ui_test.human_delay()

    def _start(self, import_module: Callable[[str], Any] | None = None) -> None:
        """Turn the extension on, with ``import_module`` to find the menu. None: the one of Python."""
        with patch.object(menu_module, "import_module", import_module or menu_module.import_module):
            self._extension.on_startup(self._extension.ext_id)
        self.assertEqual(running_count(), 1)

    async def _with(self, menu: _Menu) -> _Menu:
        await self._stop()
        self._start(Mock(return_value=menu))
        await ui_test.human_delay()
        return menu

    async def test_a_click_hides_the_window_and_the_next_one_shows_it(self) -> None:
        """The mark follows the window, also when it was not the entry that closed it."""
        menu = await self._with(_Menu())
        ((where, entry),) = menu.entries
        self.assertEqual((where, entry.name), ("Window", WINDOW_TITLE))
        self.assertIs(menu.mark, True)
        for shown in (False, True, False, True):
            menu.click()
            await ui_test.human_delay(10)
            self.assertIs(menu.mark, shown)
            self.assertIs(_visible(), shown)

        self._extension.window.hide()
        self.assertIs(menu.mark, False)
        self._extension.window.show()
        self.assertIs(menu.mark, True)

    async def test_to_hide_it_is_to_close_it(self) -> None:
        """An open question is denied, the window goes back to the chat, and a typed key is forgotten."""
        with (
            tempfile.TemporaryDirectory(prefix="lm_chat_menu_") as folder,  # never the settings of the user
            patch.dict(os.environ, {SETTINGS_PATH_VARIABLE: str(Path(folder, "settings.json"))}),
        ):
            await self._hide_with_a_question_and_a_key()

    async def _hide_with_a_question_and_a_key(self) -> None:
        menu = await self._with(_Menu())
        call = ToolCall("c1", "apply_scene_ops", "{}")
        tool = RecordingTool(call.name, ToolEffect.WRITE)
        provider = ScriptedProvider([_tool_round(call), _text_round("Not changed.")])
        await self._extension.connect(FakeServiceFactory(provider, [tool]))
        turn = _require(self._extension.controller.submit("Change it"), "turn")
        self.assertTrue(await _wait_until(lambda: self._extension.approval.pending is not None))
        await wait_until_ready(self._extension.window)
        self._extension.window.open_settings(Tab.MODEL)
        await ui_test.human_delay(10)
        ui_test.find(in_settings("StringField", "key")).widget.model.set_value(_TYPED)
        self.assertEqual(field_text("key"), _TYPED)

        menu.click()
        self.assertFalse(self._extension.window.settings_shown())
        await asyncio.wait_for(turn, timeout=10)
        self.assertEqual(tool.runs, [])
        self.assertFalse(_visible())

        menu.click()
        await ui_test.human_delay(10)
        self.assertTrue(_visible())
        self._extension.window.open_settings(Tab.MODEL)
        await ui_test.human_delay(10)
        self.assertEqual(field_text("key"), "")

    async def test_turning_the_extension_off_and_on_leaves_one_entry(self) -> None:
        """None while it is off. The entry is that of the window that is there."""
        menu = _Menu()
        for _ in range(3):
            await self._with(menu)
            self.assertEqual((len(menu.entries), len(menu.actions)), (1, 1))
            menu.click()
            self.assertFalse(self._extension.window.shown())
        await self._stop()
        self.assertEqual((menu.entries, menu.actions), ([], {}))

    async def test_omniverse_can_show_and_hide_the_window_by_its_name(self) -> None:
        """What a layout does. Omniverse forgets it when the extension is turned off."""
        self._extension.window.hide()
        await ui_test.human_delay(10)
        for shown in (True, False, True):
            ui.Workspace.show_window(WINDOW_TITLE, shown)
            await ui_test.human_delay(10)
            self.assertIs(_visible(), shown)

        window, workspace = Mock(), Mock()
        with patch.object(menu_module, "ui", workspace), patch.object(menu_module, "import_module", _no_menu):
            menu = WindowMenu(window)
            ((title, show),) = (call.args for call in workspace.Workspace.set_show_window_fn.call_args_list)
            show(True)
            show(False)
            menu.destroy()
        self.assertEqual(title, WINDOW_TITLE)
        window.show.assert_called_once_with()
        window.hide.assert_called_once_with()
        self.assertEqual(workspace.Workspace.set_show_window_fn.call_args.args, (WINDOW_TITLE, None))

    async def test_an_app_without_that_menu_has_the_window(self) -> None:
        """Nor does a menu that works in another way stop anything. The log says it."""
        broken = Mock()
        for name in ("add_menu_items", "remove_menu_items", "refresh_menu_items"):
            getattr(broken, name).side_effect = _another_menu
        for find in (_no_menu, Mock(return_value=broken)):
            await self._stop()
            with self.assertLogs(menu_module.__name__, "INFO"):
                self._start(find)
            await ui_test.human_delay()
            self.assertTrue(_visible())
            self._extension.window.hide()
            self._extension.window.show()
            await ui_test.human_delay(10)
            self.assertTrue(_visible())
        await self._stop()
        self.assertEqual(running_count(), 0)

    async def test_the_menu_does_not_keep_the_window_in_memory(self) -> None:
        """Not even one that never lets go of what it got."""
        await self._stop()
        menu = _Menu()
        window = ChatWindow(ChatController())
        with patch.object(menu_module, "import_module", Mock(return_value=menu)):
            entry = WindowMenu(window)
        menu.click()
        menu.click()
        entry.destroy()
        window.destroy()
        released = weakref.ref(window)
        del window
        await ui_test.human_delay(10)
        gc.collect()
        self.assertTrue(menu.kept)
        self.assertIsNone(released())

    async def test_the_real_menu_of_omniverse(self) -> None:
        """One entry, whose click hides and shows the window, and none while the extension is off."""
        if not kit_has(_MENUS):
            self.skipTest(f"this Kit has no {_MENUS}")
        manager: Any = omni.kit.app.get_app().get_extension_manager()
        manager.set_extension_enabled_immediate(_MENUS, True)
        menus = import_module(_MENUS)
        actions = import_module("omni.kit.actions.core").get_action_registry()

        def listed(name: str = WINDOW_TITLE) -> int:
            return len(_real_entries(menus, name))

        # What the menu does with an entry of somebody else. LM Chat adds its own in the same way.
        menus.rebuild_menus()
        actions.register_action(*_OTHER_ACTION, lambda: None, display_name=_OTHER_ENTRY)
        other = [menus.MenuItemDescription(name=_OTHER_ENTRY, onclick_action=_OTHER_ACTION)]
        menus.add_menu_items(other, "Window")
        comes = await _wait_until(lambda: listed(_OTHER_ENTRY) == 1)
        has = sorted(menus.get_merged_menus())
        menus.remove_menu_items(other, "Window")
        goes = await _wait_until(lambda: listed(_OTHER_ENTRY) == 0)
        actions.deregister_action(*_OTHER_ACTION)
        if not (comes and goes):
            self.skipTest(f"{_MENUS} does not follow what changes here: {comes}, {goes}, {has}")

        self._extension = _require(get_extension(), "running extension")
        for _ in range(2):
            await self._stop()
            self.assertTrue(await _wait_until(lambda: listed() == 0), f"{listed()} entries while it is off")
            self._start()
            self.assertTrue(await _wait_until(lambda: listed() == 1), f"{listed()} entries while it is on")
        for shown in (False, True):
            (entry,) = _real_entries(menus, WINDOW_TITLE)
            actions.execute_action(*entry.onclick_action)
            self.assertTrue(await _wait_until(lambda shown=shown: _visible() is shown), f"shown: {shown}")
