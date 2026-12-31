# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""A settings panel for the tests: the real controller and files, and stand-ins for omni.ui's widgets."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Self

from orlandodorival.lm_chat.app._settings_rebase import Path as FieldPath
from orlandodorival.lm_chat.app._settings_rebase import changed
from orlandodorival.lm_chat.app.live import LiveController
from orlandodorival.lm_chat.app.panel_state import Kind, PanelState, Row, Tab
from orlandodorival.lm_chat.app.provider_keys import KEYS_FILE
from orlandodorival.lm_chat.app.settings import AppSettings, SettingsEdit, SettingsLoad, SettingsStore
from orlandodorival.lm_chat.app.settings_panel import SettingsController, SettingsView
from orlandodorival.lm_chat.domain import JsonObject
from orlandodorival.lm_chat.live_server.port import Clock
from orlandodorival.lm_chat.tools.mcp import McpServerState


class Widgets(SettingsView):
    """What the window would show. As in omni.ui, a widget tells its value also when the window sets it."""

    def __init__(self) -> None:
        self.controller: SettingsController | None = None
        self.values: dict[str, str | bool] = {}
        self.states: list[PanelState] = []
        self.broken = False

    def show_settings(self, state: PanelState) -> None:
        if self.broken:
            raise TypeError("omni.ui refused")
        self.states.append(state)
        for row in state.rows:
            if row.kind is Kind.SECRET and row.typed:
                continue
            self.set(row.key, row.value)

    def set(self, key: str, value: str | bool) -> None:
        if self.values.get(key) != value:
            self.values[key] = value
            if self.controller is not None:
                self.controller.edit(key, value)


class NextClock(Clock):
    """A second goes by from one look at it to the next, so no click is a part of a double click."""

    def __init__(self) -> None:
        self._now = 0.0

    def time(self) -> float:
        self._now += 1
        return self._now

    async def sleep(self, seconds: float) -> None:
        raise NotImplementedError


class Panel:
    """The settings panel of a window whose settings file is in ``folder``, and its user."""

    def __init__(
        self,
        folder: Path,
        fields: JsonObject | None = None,
        *,
        environ: Mapping[str, str] | None = None,
        live: LiveController | None = None,
        running: tuple[McpServerState, ...] = (),
        on_saved: Callable[[], None] | None = None,
        is_open: bool = True,
        clock: Clock | None = None,
        refuses_temperature: Callable[[str, float], bool] | None = None,
    ) -> None:
        self.file = folder / "settings.json"
        self.keys_file = folder / KEYS_FILE
        self.clicked: list[set[FieldPath]] = []  # by Apply: what its edit gave to the settings of the file
        self.saves = 0
        if fields is not None:
            self.write(fields)
        self.view = Widgets()
        self.controller = SettingsController(
            settings_path=self.file,
            live=live,
            mcp_servers=lambda: running,
            change_settings=self._change,
            on_saved=on_saved or self._count,
            refuses_temperature=refuses_temperature,
            environ=environ or {},
            clock=clock or NextClock(),
        )
        self.view.controller = self.controller
        self.controller.bind_view(self.view)
        if is_open:
            self.controller.open()

    def _change(self, edit: SettingsEdit) -> SettingsLoad:
        def noted(now: AppSettings) -> AppSettings:
            after = edit(now)
            self.clicked.append(set(changed(now, after)))
            return after

        return SettingsStore(self.file).change(noted)

    def _count(self) -> None:
        self.saves += 1

    # The files, as another program sees them

    def write(self, fields: JsonObject) -> None:
        self.file.write_text(json.dumps(fields), encoding="utf-8")

    @property
    def saved(self) -> JsonObject:
        data: JsonObject = json.loads(self.file.read_text(encoding="utf-8"))
        return data

    @property
    def settings(self) -> AppSettings:
        return SettingsStore(self.file).load()

    @property
    def keys(self) -> JsonObject:
        if not self.keys_file.exists():
            return {}
        data: JsonObject = json.loads(self.keys_file.read_text(encoding="utf-8"))["keys"]
        return data

    # The user

    def go(self, tab: Tab) -> Self:
        self.controller.choose_tab(tab)
        return self

    def set(self, key: str, value: str | bool) -> None:
        """Type or choose ``value`` in the widget of a row."""
        assert self.row(key).enabled
        self.view.set(key, value)

    def press(self, button: str) -> None:
        """Press a button that is on the screen."""
        assert button in self.enabled, f"{button} is not one of {sorted(self.enabled)}"
        self.controller.press(button)

    def apply(self) -> str:
        """Press Apply, and read the message."""
        self.press("apply")
        return self.message

    # What is on the screen

    @property
    def state(self) -> PanelState:
        return self.controller.state

    @property
    def message(self) -> str:
        return self.state.message

    @property
    def rows(self) -> dict[str, Row]:
        return {row.key: row for row in self.state.rows}

    def row(self, key: str) -> Row:
        return self.rows[key]

    @property
    def enabled(self) -> set[str]:
        """The ids of the buttons that can be pressed."""
        buttons = [*self.state.buttons]
        for row in self.state.rows:
            buttons += row.buttons
            if row.question is not None:
                buttons += [row.question.cancel, row.question.confirm]
        return {button.id for button in buttons if button.enabled}

    @property
    def question(self) -> Row | None:
        """The row that asks for a second click."""
        return next((row for row in self.state.rows if row.question is not None), None)

    def everything_shown(self) -> str:
        """Every text of every state until now."""
        return json.dumps([asdict(state) for state in self.view.states], ensure_ascii=False)
