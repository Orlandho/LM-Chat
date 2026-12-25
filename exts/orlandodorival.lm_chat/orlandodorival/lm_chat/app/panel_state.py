# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What the settings panel shows, as plain data (LMCHAT-128). Kit-free, and with no logic.

``app.settings_panel.SettingsController`` makes a ``PanelState`` after each click, and whoever draws the panel
draws it from top to bottom: the tabs, the rows, the message and the buttons below. There is nothing to
decide: each text is ready, and a click goes back with the ``key`` of its row or the ``id`` of its button.
``layout`` says when the same widgets can stay.

Texts of the settings file can be in a state, and no ``repr`` of one shows them. A key never is.
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass, field
from enum import StrEnum


class Tab(StrEnum):
    """The tabs, in their order. The value is what the user reads."""

    MODEL = "Model"
    PERMISSIONS = "Permissions"
    MCP = "MCP"
    LIMITS = "Limits"
    GENERAL = "General"


class Kind(StrEnum):
    """How to draw a row. ``Row.label`` goes above, or next to a switch, and ``Row.help`` below it."""

    HEADING = "heading"
    """``label`` as a title."""
    NOTE = "note"
    """Only text: ``label``, if there is one, and ``help``."""
    ITEM = "item"
    """One of a list: ``label``, its state in ``help``, and the buttons next to them."""
    SWITCH = "switch"
    """``value`` is True or False. It can still be the old one after a click: see ``Row.question``."""
    CHOICE = "choice"
    """One of ``options``: a drop-down list, or one below the other if they have a ``help``."""
    TEXT = "text"
    """One line. With ``options``, the user can also take one of them."""
    NUMBER = "number"
    """As TEXT. ``value`` is what was typed, which may be no number."""
    LINES = "lines"
    """Several lines."""
    SECRET = "secret"  # noqa: S105 - the name of a kind of row
    """A field that hides what is typed. ``value`` is always empty: see ``Row.typed``."""
    COPY = "copy"
    """``value`` is a text to copy, which cannot be edited."""


class Tone(StrEnum):
    """What a text is about, for its color."""

    PLAIN = "plain"
    GOOD = "good"
    BAD = "bad"


@dataclass(frozen=True, slots=True)
class Option:
    """One value of a row. ``value`` is what ``SettingsController.edit`` gets."""

    value: str
    label: str
    help: str = ""


@dataclass(frozen=True, slots=True)
class Button:
    """``id`` is what ``SettingsController.press`` gets."""

    id: str
    label: str
    enabled: bool = True


@dataclass(frozen=True, slots=True)
class Question:
    """The second step of a click, in amber below its row: the risk, and two buttons.

    ``detail``, if there is one, is a command line, and has to be seen whole.
    """

    text: str
    detail: str = field(repr=False)
    cancel: Button
    confirm: Button


@dataclass(frozen=True, slots=True)
class Row:
    """One row of a tab.

    ``value`` is what the row shows: what the user typed or chose, saved or not. ``saved`` is what the
    settings file has, in the same form.
    ``valid`` says what can be typed, and ``problem`` is not empty while what was typed is not that.
    ``note`` is what else the user has to know about this row: a variable that wins over it, or that another
    program changed it.
    ``typed``, for SECRET: something is typed and not saved. While it is False, the field is empty.
    ``question``: the click waits for a second one, and ``value`` is as before it.
    """

    key: str
    kind: Kind
    label: str = ""
    help: str = field(default="", repr=False)
    value: str | bool = field(default="", repr=False)
    saved: str | bool = field(default="", repr=False)
    options: tuple[Option, ...] = field(default=(), repr=False)
    placeholder: str = ""
    valid: str = ""
    problem: str = ""
    note: str = field(default="", repr=False)
    risk: str = ""
    typed: bool = False
    enabled: bool = True
    tone: Tone = Tone.PLAIN
    buttons: tuple[Button, ...] = ()
    question: Question | None = None

    @property
    def layout(self) -> Hashable:
        """What needs other widgets when it changes. The rest are texts and values of the same widgets."""
        return self.key, self.kind, self.options, tuple(button.id for button in self.buttons), self.question


@dataclass(frozen=True, slots=True)
class PanelState:
    """All that the panel shows. ``message`` is the line next to ``buttons``, which are always in sight.

    ``typed`` has the ``key`` of each SECRET row, also of another tab, whose text is typed and not saved. The
    text of any other has to be gone from the window.
    """

    tab: Tab
    rows: tuple[Row, ...]
    message: str
    tone: Tone
    buttons: tuple[Button, ...]
    typed: tuple[str, ...] = ()

    @property
    def layout(self) -> Hashable:
        """The same for the whole panel: which rows there are.

        So typing in a field keeps its widget, and the cursor: the rows stay, and only the ``layout`` of
        another one can change, such as the list of providers while the user types a new name.
        """
        return self.tab, tuple((row.key, row.kind) for row in self.rows), tuple(b.id for b in self.buttons)
