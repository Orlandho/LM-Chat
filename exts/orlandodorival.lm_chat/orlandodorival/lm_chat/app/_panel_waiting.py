# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What the settings file allows and this window does not use yet, in the settings panel (LMCHAT-129).

``app.settings_in_use`` says what waits, and why. Here each thing gets a row with a button, below the setting
that it is about. What takes protection away asks for a second click with its risk, as the setting itself: the
file can have it from any program, and the user may not have seen it before.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import partial

from ..tools.mcp import McpServerConfig
from ._panel_page import Asked, Page
from ._panel_servers import SERVER_RISK, command_line
from ._panel_settings import SETTINGS
from .panel_state import Button, Kind, Row
from .settings_in_use import Waiting


def add_waiting(
    page: Page,
    waiting: Iterable[Waiting],
    fields: tuple[str, ...],
    use: Callable[[Waiting], None],
    ask: Callable[[Asked], None],
) -> None:
    """A row for each of ``waiting`` that is about one of ``fields``. ``use`` is what its button does."""
    for number, item in enumerate(waiting):
        if item.field not in fields:
            continue
        key = f"waiting.{item.field}.{number}"
        risk, detail = _risk_of(item)
        buttons: tuple[Button, ...] = ()
        if item.with_click:
            now = partial(use, item)
            asked = partial(ask, Asked(key, risk, "Use it here", now, detail))
            buttons = (page.button(key, "Use it here now", asked if risk else now),)
        page.add(Row(key, Kind.NOTE, "Not in this window yet", item.text, risk=risk, buttons=buttons))


def _risk_of(item: Waiting) -> tuple[str, str]:
    """What it takes away, and a command line to see before. Empty if it takes no protection away."""
    if isinstance(item.value, McpServerConfig):
        return SERVER_RISK, command_line(item.value)
    for setting in SETTINGS:
        if item.field in (*setting.path, setting.older) and setting.risk and item.value == setting.risky:
            return setting.risk, ""
    return "", ""
