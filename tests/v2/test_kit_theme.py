# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``kit._theme``: the colors of the window can be read, and its icon is there. It imports no Kit."""

from __future__ import annotations

import ast
from pathlib import Path
from xml.etree import ElementTree

import pytest

from orlandodorival.lm_chat.kit import _theme as theme
from orlandodorival.lm_chat.kit._markdown import Look
from orlandodorival.lm_chat.kit._settings_plan import TONES
from orlandodorival.lm_chat.kit._theme import STYLE

from .package_scan import EXT_ROOT, PACKAGE_DIR

READABLE = 4.5  # WCAG 2.2, level AA, for text of this size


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
    "Label::code": _color("Rectangle::code", "background_color"),
    "Label::ask": theme.ASK_CARD,
    "Label::ask_title": theme.ASK_CARD,
    "Label::ask_warning": theme.ASK_CARD,
    "Label::ask_detail": _color("Rectangle::ask_box", "background_color"),
    "Label::waiting": theme.BAR,
    "Label::problem": theme.PROBLEM_CARD,
    "Label::problem_detail": theme.PROBLEM_CARD,
    "Label::hint": _color("Rectangle::prompt", "background_color"),
    "Label::placeholder": _color("Rectangle::field", "background_color"),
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
        (theme.ASK_TEXT, theme.BAR),  # the changes, in their box
        (theme.SECONDARY, theme.ASK_CARD),  # the folded arguments in the card
        (theme.SECONDARY, theme.PROBLEM_CARD),  # the folded details in the card
        (theme.SECONDARY, theme.BAR),  # with the mouse on them
        (theme.ASK_TEXT, _color("Button::deny:disabled", "background_color")),
        (theme.APPROVE_TEXT, _color("Button::approve:disabled", "background_color")),
        (theme.SEND_TEXT, _color("Button::send:disabled", "background_color")),
        (theme.TEXT, _color("Button:disabled", "background_color")),
        (_color("ComboBox"), _color("ComboBox", "background_color")),
        (_color("ComboBox", "secondary_selected_color"), _color("ComboBox", "selected_color")),
        *((_color(f"Label::{name}"), theme.BAR) for name in TONES.values()),  # the line next to Apply
        *((_color(f"Label::{name}"), theme.BAR) for name in ("row", "note")),  # an MCP server in the list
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
    of_a_row = ["Label::row", "Label::help", "Label::good", "Label::error", "Label::risk", "Label::note"]
    assert len({_color(kind) for kind in of_a_row}) == len(of_a_row)


@pytest.mark.parametrize(
    ("name", "some"),
    [
        ("window", {"Label::hint", "Rectangle::user", "Button::send", "Field::prompt", "Label::waiting"}),
        ("window", {"Rectangle::code"}),
        ("approval", {"Label::ask_title", "Label::ask_warning", "CheckBox::ask", "Button::approve"}),
        ("live", {"Label::ask_title", "Label::ask_warning", "Button::approve", "Button::deny"}),
        ("settings", {"Label::row", "Field::over", "CheckBox::option", "Button::tab", "Button::tab_open"}),
        ("problems", {"Label::problem", "Label::problem_detail", "Button::problem"}),
    ],
)
def test_every_name_that_is_drawn_has_a_style(name: str, some: set[str]) -> None:
    """omni.ui says nothing when a name has none: the widget would have the look of Kit."""
    used: set[str] = set()
    source = (PACKAGE_DIR / "kit" / f"{name}.py").read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        function = ast.unparse(node.func)
        if function == "_text" and isinstance(node.args[1], ast.Constant):  # of ``approval``: a label
            used.add(f"Label::{node.args[1].value}")
        if not function.startswith("ui."):
            continue
        kind = function.removeprefix("ui.").replace("StringField", "Field")
        for option in node.keywords:
            if option.arg == "name":  # also "one if ... else another"
                names = [node.value for node in ast.walk(option.value) if isinstance(node, ast.Constant)]
                used |= {f"{kind}::{one}" for one in names if one}
    assert some <= used
    assert used <= STYLE.keys(), sorted(used - STYLE.keys())


def test_a_text_to_approve_has_the_same_box_whether_it_scrolls_or_not() -> None:
    for look in ("background_color", "border_radius"):
        assert STYLE["Rectangle::ask_box"][look] == STYLE["ScrollingFrame::ask"][look]


def test_the_code_and_the_headings_of_an_answer_have_a_look_of_their_own() -> None:
    assert {f"Label::{look}" for look in Look if look is not Look.TEXT} <= STYLE.keys()
    assert STYLE["Rectangle::code"] == STYLE["Rectangle::ask_box"]
    assert STYLE["Label::heading"]["font_size"] > 14  # the usual size of omni.ui


def test_a_button_looks_different_while_no_click_counts() -> None:
    for button in ("Button::approve", "Button::deny", "Button::send", "Button"):
        assert _color(f"{button}:disabled", "background_color") != _color(button, "background_color")


def test_the_mark_of_what_was_copied_is_another_color_and_both_can_be_seen() -> None:
    images = [_color(f"Button.Image::copy{state}", "color") for state in ("", ":checked")]
    assert len(set(images)) == 2
    for background in (
        _color("Button::copy", "background_color"),
        _color("Button::copy:hovered", "background_color"),
    ):
        assert all(_contrast(image, background) >= 3 for image in images)  # WCAG 2.2, for a drawing


@pytest.mark.parametrize(("path", "name"), [(theme.SETTINGS_ICON, "settings"), (theme.COPY_ICON, "copy")])
def test_an_icon_is_a_white_drawing_in_the_folder_that_the_extension_ships(path: str, name: str) -> None:
    """Kit reads it from ``data/``, which is in the ZIP, and not in the Python package."""
    icon = Path(path)
    assert icon == (EXT_ROOT / "data" / f"{name}.svg").resolve()
    assert "\\" not in path
    drawing = ElementTree.fromstring(icon.read_text(encoding="utf-8"))  # noqa: S314 - our own file
    assert drawing.tag == "{http://www.w3.org/2000/svg}svg"
    assert (drawing.get("stroke"), drawing.get("fill")) == ("#ffffff", "none")
