# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The rows of one state of the settings panel, together with what a click on each of them does.

``app.settings_panel`` makes a new ``Page`` for each state. So a click counts only for what is on the screen:
one that comes late, for a button that is gone or that waits, finds nothing and does nothing.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from ..tools._text import quote_line
from .panel_state import Button, Kind, Question, Row

CONFIRM = "confirm"
"""The id of the button of a second click."""

OnEdit = Callable[[str | bool], None]
_NAME_CHARS = 80


def quoted(name: str) -> str:
    """``name`` of the settings file inside a sentence: in quotes and on one line.

    Any program can have written it, so it must not look like a sentence of LM Chat.
    """
    return quote_line(name, _NAME_CHARS)


@dataclass(frozen=True, slots=True)
class Asked:
    """A click that waits for a second one, below the row ``key``. ``confirmed`` is what it then does."""

    key: str
    text: str
    label: str
    confirmed: Callable[[], None]
    detail: str = ""


class Page:
    """Rows and buttons, and their clicks."""

    def __init__(self, asked: Asked | None, dismiss: Callable[[], None]) -> None:
        self.rows: list[Row] = []
        self._edits: dict[str, OnEdit] = {}
        self._presses: dict[str, Callable[[], None]] = {}
        self._asked = asked
        self._dismiss = dismiss

    def add(self, row: Row, on_edit: OnEdit | None = None) -> None:
        """Put ``row`` at the end. ``on_edit`` gets what the user types or chooses in it."""
        if on_edit is not None and row.enabled:
            self._edits[row.key] = on_edit
        asked = self._asked
        if asked is not None and asked.key == row.key:
            cancel = self.button("cancel", "Cancel", self._dismiss)
            confirm = self.button(CONFIRM, asked.label, asked.confirmed)
            row = replace(row, question=Question(asked.text, asked.detail, cancel, confirm))
        self.rows.append(row)

    def heading(self, key: str, label: str) -> None:
        """A title."""
        self.add(Row(key, Kind.HEADING, label))

    def button(self, name: str, label: str, on_press: Callable[[], None], *, enabled: bool = True) -> Button:
        """A button for a row, or for below them."""
        if enabled:
            self._presses[name] = on_press
        return Button(name, label, enabled)

    def edit_of(self, key: str, value: str | bool) -> Callable[[], None] | None:
        """What typing or choosing ``value`` in the row ``key`` does. None if the row says that already.

        In omni.ui a widget tells its new value also when the window drew it, which is no click.
        """
        on_edit = self._edits.get(key)
        row = next((row for row in self.rows if row.key == key), None)
        if on_edit is None or row is None:
            return None
        says_it = not (value or row.typed) if row.kind is Kind.SECRET else row.value == value
        if says_it:
            return None
        return lambda: on_edit(value)

    def press_of(self, name: str) -> Callable[[], None] | None:
        """What the button ``name`` does. None if there is none that can be pressed now."""
        return self._presses.get(name)
