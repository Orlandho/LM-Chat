# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``kit._theme``: the colors of the window can be read, and its icon is there. It imports no Kit."""

from __future__ import annotations

import ast
from pathlib import Path
from xml.etree import ElementTree

import pytest

from orlandodorival.lm_chat.kit import _theme as theme
from orlandodorival.lm_chat.kit._theme import STYLE

from .package_scan import EXT_ROOT, PACKAGE_DIR

READABLE = 4.5  # WCAG 2.2, level AA, for text of this size
WINDOW_SOURCE = PACKAGE_DIR / "kit" / "window.py"


def _luminance(color: int) -> float:
    """Relative luminance of 0xAABBGGRR, as WCAG defines it."""
    assert color >> 24 == 0xFF, f"{color:#010x} lets what is behind it through"
    channels = [(color >> shift & 0xFF) / 255 for shift in (0, 8, 16)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return sum(weight * c for weight, c in zip((0.2126, 0.7152, 0.0722), linear, strict=True))


def _contrast(one: int, other: int) -> float:
    lighter, darker = sorted((_luminance(one), _luminance(other)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


def _color(selector: str, name: str = "color") -> int:
    value = STYLE[selector][name]
    assert isinstance(value, int)
    return value


# What is behind each text that is not on the plain window.
BEHIND = {
    "Label::title": theme.BAR,
    "Label::user": theme.USER_CARD,
    "Label::ask": theme.ASK_CARD,
    "Label::hint": _color("Rectangle::prompt", "background_color"),
}


def test_the_colors_are_those_of_the_drawing() -> None:
    assert _luminance(theme.rgb("#ffffff")) == pytest.approx(1)
    assert _contrast(theme.rgb("#ffffff"), theme.rgb("#000000")) == pytest.approx(21)
    assert theme.rgb("#2d5a63") == 0xFF635A2D == theme.USER_CARD
    assert theme.WINDOW == 0xFF2D2826
    assert theme.SEND == 0xFFC0B358


@pytest.mark.parametrize("label", [selector for selector in STYLE if selector.startswith("Label")])
def test_every_label_can_be_read(label: str) -> None:
    assert _contrast(_color(label), BEHIND.get(label, theme.WINDOW)) >= READABLE


@pytest.mark.parametrize("label", [selector for selector in STYLE if selector.startswith("Button.Label")])
def test_every_button_can_be_read_also_with_the_mouse_on_it(label: str) -> None:
    button = label.replace(".Label", "")
    for state in ("", ":hovered", ":pressed"):
        assert _contrast(_color(label), _color(button + state, "background_color")) >= READABLE, state


@pytest.mark.parametrize(
    ("text", "background"),
    [
        (theme.TEXT, theme.BAR),  # what is typed in a field, a tooltip, and the gear
        (theme.TEXT, theme.WINDOW),  # what is typed in the prompt
        (theme.SECONDARY, theme.WINDOW),  # a folded line
        (theme.SECONDARY, theme.PILL),  # with the mouse on it
    ],
)
def test_the_rest_can_be_read_too(text: int, background: int) -> None:
    assert _contrast(text, background) >= READABLE


def test_the_arrow_of_a_folded_line_has_the_color_of_its_text() -> None:
    """Left to Kit, it would be dark on dark in a light theme."""
    header = "CollapsableFrame.Header"
    assert _color(header, "background_color") == _color(header) == theme.SECONDARY


def test_errors_notices_and_answers_do_not_look_alike() -> None:
    kinds = ["Label", "Label::error", "Label::notice", "Label::tool", "Label::reasoning"]
    assert len({_color(kind) for kind in kinds}) == len(kinds)


def test_every_name_that_the_window_uses_has_a_style() -> None:
    """omni.ui says nothing when a name has none: the widget would have the look of Kit."""
    used: set[str] = set()
    for node in ast.walk(ast.parse(WINDOW_SOURCE.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Call) or not ast.unparse(node.func).startswith("ui."):
            continue
        kind = ast.unparse(node.func).removeprefix("ui.").replace("StringField", "Field")
        for option in node.keywords:
            if option.arg == "name" and isinstance(option.value, ast.Constant):
                used.add(f"{kind}::{option.value.value}")
    assert {"Label::hint", "Rectangle::user", "Button::send", "Field::prompt"} <= used
    assert used <= STYLE.keys(), sorted(used - STYLE.keys())


def test_the_gear_is_a_white_drawing_in_the_folder_that_the_extension_ships() -> None:
    """Kit reads it from ``data/``, which is in the ZIP, and not in the Python package."""
    icon = Path(theme.SETTINGS_ICON)
    assert icon == (EXT_ROOT / "data" / "settings.svg").resolve()
    assert "\\" not in theme.SETTINGS_ICON
    drawing = ElementTree.fromstring(icon.read_text(encoding="utf-8"))  # noqa: S314 - our own file
    assert drawing.tag == "{http://www.w3.org/2000/svg}svg"
    assert (drawing.get("stroke"), drawing.get("fill")) == ("#ffffff", "none")
