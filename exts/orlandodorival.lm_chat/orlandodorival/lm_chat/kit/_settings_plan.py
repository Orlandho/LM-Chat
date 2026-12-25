# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Where things go on the settings page, for ``kit.settings``. No Kit import: pytest covers it (LMCHAT-129).

``app.panel_state.PanelState`` says what there is to show. Here is what its width decides: which buttons fit
next to a field and which go below it, how many lines the tabs take, and what a button says when its whole
text does not fit. The widths are estimates, on the safe side (``_display.CHARACTER_PX``).
"""

from __future__ import annotations

import re
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass

from ..app.panel_state import Button, Kind, PanelState, Question, Row, Tab, Tone
from ._display import displayable, fitted, text_width, wrapped_lines

GAP = 8
"""Between two buttons, and between a field and what is next to it."""
TAB_GAP = 2
ARROW_WIDTH = 24
"""Of the drop-down list next to a field, which shows only its arrow."""

_PADDING = 16  # what is not text in a button
_LINE = 18
_COPY_LINES = 8  # what a text to copy shows at once, at most
_COPY_LINE = 40  # a field of one line, with room for a scroll bar below
_BUTTONS_OF_A_QUESTION = 110  # with its title and what is around them
_DETAIL = 200  # the box with a command line
_NO_CHOICE = "Choose one"

TONES = {Tone.PLAIN: "help", Tone.GOOD: "good", Tone.BAD: "error"}
"""The name of the style of a text, for its ``Tone``."""


def identifier(*parts: str) -> str:
    """The identifier of a widget, for the tests: the key of its row, or the id of its button.

    Names of the settings file can be in it, so what is not a letter, a digit or "_" becomes "_". No text that
    is typed or shown is in it.
    """
    return "_".join(("lm_chat_settings", *(re.sub(r"[^A-Za-z0-9_]", "_", part) for part in parts)))


@dataclass(frozen=True, slots=True)
class PlacedButton:
    """A button with the ``text`` that fits. ``label`` is its whole text."""

    id: str
    text: str
    label: str
    width: float


@dataclass(frozen=True, slots=True)
class Buttons:
    """The buttons of a row. ``beside``: they go next to what the row shows, and then there is one line."""

    beside: bool
    lines: tuple[tuple[PlacedButton, ...], ...] = ()


def button_width(text: str) -> float:
    """How wide a button with ``text`` is, in points."""
    return text_width(text) + _PADDING


def _in_lines(widths: Sequence[float], room: float, gap: float) -> list[list[int]]:
    """Which of the things with ``widths`` go on each line of ``room`` points, in their order."""
    lines: list[list[int]] = []
    used = 0.0
    for index, width in enumerate(widths):
        if lines and used + gap + width <= room:
            lines[-1].append(index)
            used += gap + width
        else:
            lines.append([index])
            used = width
    return lines


def place_tabs(width: float) -> tuple[tuple[Tab, ...], ...]:
    """The tabs on each line of a window that has ``width`` points for them."""
    tabs = tuple(Tab)
    lines = _in_lines([button_width(tab.value) for tab in tabs], width, TAB_GAP)
    return tuple(tuple(tabs[index] for index in line) for line in lines)


def place_buttons(buttons: Iterable[Button], width: float, *, has_text: bool = True) -> Buttons:
    """Where ``buttons`` go in a row that is ``width`` points wide: next to the rest if that keeps one half.

    ``has_text`` False: the row shows nothing else. A label that is wider than the row loses its middle, not
    its end: it can be the name of a server, and the end of that says whose it is.
    """
    placed: list[PlacedButton] = []
    for button in buttons:
        label = displayable(button.label)
        text = fitted(label, width - _PADDING, keep_end=True)
        placed.append(PlacedButton(button.id, text, label, button_width(text)))
    if not placed:
        return Buttons(beside=False)
    if has_text and _together(placed) <= width / 2:
        return Buttons(beside=True, lines=(tuple(placed),))
    lines = _in_lines([button.width for button in placed], width, GAP)
    return Buttons(beside=False, lines=tuple(tuple(placed[index] for index in line) for line in lines))


def _together(line: Sequence[PlacedButton]) -> float:
    return sum(button.width for button in line) + GAP * (len(line) - 1)


def buttons_of(row: Row, width: float) -> Buttons:
    """Where the buttons of ``row`` go. Next to a field of several lines, or a list of options, never."""
    has_text = row.kind is not Kind.NOTE or bool(row.label or row.help)
    is_high = row.kind in (Kind.LINES, Kind.COPY) or is_a_list(row)
    return place_buttons(row.buttons, width, has_text=has_text and not is_high)


def placeholder_of(row: Row, width: float) -> str:
    """What its empty field says, on one line that fits in the field."""
    placed = buttons_of(row, width)
    room = width - _PADDING
    if placed.beside:
        room -= _together(placed.lines[0]) + GAP
    if row.options:
        room -= ARROW_WIDTH + GAP
    return fitted(displayable(row.placeholder), room)


def shape_of(row: Row, width: float) -> Hashable:
    """What needs other widgets when it changes. The rest are texts and values of the same ones.

    Nothing that is typed in the row is in it, so that typing keeps the cursor.
    """
    return row.layout, row.tone, row.enabled, buttons_of(row, width), _has_no_choice(row)


TEXTS = ("problem", "help", "risk", "note")
"""What each of ``texts_of`` is."""


def texts_of(row: Row) -> tuple[tuple[str, str], ...]:
    """The style and the text of each of ``TEXTS`` of ``row``. Always the same styles for a shape.

    A text that is empty now can come later. The risk is not there twice: while the row asks for a second
    click, the question has it.
    """
    return (
        ("error", displayable(row.problem)),
        (TONES[row.tone], displayable(row.help)),
        ("risk", "" if row.question is not None else displayable(row.risk)),
        ("note", displayable(row.note)),
    )


def _has_no_choice(row: Row) -> bool:
    """Whether its drop-down list needs a first item for a value that is not in it."""
    if row.kind in (Kind.TEXT, Kind.NUMBER):
        return True  # what is typed can be anything
    return row.kind is Kind.CHOICE and all(option.value != row.value for option in row.options)


def drop_down(row: Row) -> tuple[tuple[str, ...], tuple[str | None, ...]]:
    """The items of its drop-down list: what each says, and its value. None: it stands for no value.

    omni.ui can take "##" for the start of an id, and hide what comes after it.
    """
    labels = [" ".join(displayable(option.label).replace("##", "# #").split()) for option in row.options]
    values: list[str | None] = [option.value for option in row.options]
    if _has_no_choice(row):
        labels.insert(0, _NO_CHOICE)
        values.insert(0, None)
    return tuple(labels), tuple(values)


def chosen(values: Sequence[str | None], value: str | bool) -> int:
    """Which item of the drop-down list shows ``value``. The first one, if none does."""
    return next((index for index, one in enumerate(values) if one == value), 0)


def is_a_list(row: Row) -> bool:
    """Whether the options go one below the other, because they have an explanation."""
    return row.kind is Kind.CHOICE and any(option.help for option in row.options)


def copy_height(text: str) -> float:
    """How high the field with a text to copy is. It scrolls if the text is longer."""
    lines = min(text.count("\n") + 1, _COPY_LINES)
    return _COPY_LINE + (lines - 1) * _LINE


def question_height(question: Question, width: float) -> float:
    """How high the second step of a click is, about: to know whether it is in sight below its row."""
    detail = _DETAIL if question.detail else 0
    return wrapped_lines(question.text, width) * _LINE + detail + _BUTTONS_OF_A_QUESTION


def goes_to_the_top(before: PanelState, now: PanelState) -> bool:
    """Whether ``now`` is another page, to read from its start, and not the same with a row more or less."""
    first = [state.rows[0].key if state.rows else "" for state in (before, now)]
    return before.tab is not now.tab or first[0] != first[1]
