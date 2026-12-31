# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The look of the window: its colors, its style sheet and its icons. No Kit import, so pytest covers it.

Colors are written as on a web page, ``#RRGGBB``, and ``rgb`` turns them around: omni.ui wants 0xAABBGGRR.
Every text has a contrast of at least 4.5 to 1 with what is behind it, as WCAG 2.2 asks at level AA.
``tests/v2/test_kit_theme.py`` calculates it, so a new pair of colors goes there too.

Each color of the window is set here, and none is left to Kit, because Kit has light themes too, and their
dark text would be lost on these backgrounds.
"""

from __future__ import annotations

from pathlib import Path


def rgb(color: str) -> int:
    """``#RRGGBB`` as omni.ui wants a color, opaque."""
    red, green, blue = bytes.fromhex(color.removeprefix("#"))
    return 0xFF000000 | blue << 16 | green << 8 | red


WINDOW = rgb("#26282d")
BAR = rgb("#1c1e22")
"""The header, and the strip with the prompt."""
TEXT = rgb("#e9eaec")
SECONDARY = rgb("#b4b8c0")
"""Text that is there for whoever looks for it: the status, folded lines, the hint in the prompt."""
PILL = rgb("#363940")
HOVER = rgb("#43474f")
BORDER = rgb("#3c4047")

USER_CARD = rgb("#2d5a63")
USER_TEXT = rgb("#f1f7f8")

ASK_CARD = rgb("#3d3524")
"""What waits for a decision of the user."""
ASK_TEXT = rgb("#f5ecd8")
DENY = rgb("#56503f")
DENY_HOVER = rgb("#625b48")
APPROVE = rgb("#e0b355")
APPROVE_HOVER = rgb("#ecc473")
APPROVE_TEXT = rgb("#241c08")
APPROVE_OFF = rgb("#a5854a")
"""Approve while no click counts yet: right after the question came up, or moved."""

PROBLEM_CARD = rgb("#40292c")
"""What went wrong, with what can be done about it."""
PROBLEM_BUTTON = rgb("#614348")
PROBLEM_BUTTON_HOVER = rgb("#6d4d52")

SEND = rgb("#58b3c0")
SEND_HOVER = rgb("#6fc3cf")
SEND_TEXT = rgb("#0c2529")
SEND_OFF = rgb("#6a8f95")
"""Apply while there is nothing to apply."""

GOOD = rgb("#8fd8a8")

NOTICE = rgb("#ffc040")
ERROR = rgb("#ff7a7a")
TOOL = rgb("#7fb2dd")
UNTRUSTED = rgb("#ffa040")

TRANSPARENT = 0

SETTINGS_ICON = (Path(__file__).resolve().parents[3] / "data" / "settings.svg").as_posix()
"""White, so that the style sheet gives it its color."""
COPY_ICON = (Path(__file__).resolve().parents[3] / "data" / "copy.svg").as_posix()

WINDOW_STYLE = {"Window": {"background_color": WINDOW}}
"""For the frame of a ``ui.Window``. omni.ui does not pass it on to what is inside."""

ASK_WINDOW_STYLE = {"Window": {"background_color": ASK_CARD}}
"""The same for a window that asks something."""


def _button(name: str, background: int, over: int, text: int, **more: float) -> dict[str, dict[str, float]]:
    """A kind of button. ``over`` is its background with the mouse on it."""
    return {
        f"Button{name}": {"background_color": background, "border_radius": 7, **more},
        f"Button{name}:hovered": {"background_color": over},
        f"Button{name}:pressed": {"background_color": over},
        f"Button.Label{name}": {"color": text},
    }


STYLE: dict[str, dict[str, float]] = {
    "Label": {"color": TEXT},
    "Label::title": {"color": TEXT, "font_size": 16},
    "Label::status": {"color": SECONDARY},
    "Label::reasoning": {"color": SECONDARY},
    "Label::hint": {"color": SECONDARY, "margin": 8},
    "Label::user": {"color": USER_TEXT, "margin_width": 12, "margin_height": 8},
    "Label::heading": {"color": TEXT, "font_size": 16},
    "Label::code": {"color": TEXT, "margin_width": 8, "margin_height": 6},
    "Label::tool": {"color": TOOL},
    "Label::error": {"color": ERROR},
    "Label::untrusted": {"color": UNTRUSTED},
    "Label::notice": {"color": NOTICE},
    "Label::row": {"color": TEXT},
    "Label::help": {"color": SECONDARY},
    "Label::good": {"color": GOOD},
    "Label::risk": {"color": NOTICE},
    "Label::note": {"color": TOOL},
    "Label::placeholder": {"color": SECONDARY, "margin_width": 8},
    "Label::ask": {"color": ASK_TEXT},
    "Label::ask_title": {"color": ASK_TEXT, "font_size": 16},
    "Label::ask_warning": {"color": NOTICE},
    "Label::ask_detail": {"color": TEXT, "margin_width": 8, "margin_height": 6},
    "Label::waiting": {"color": NOTICE, "font_size": 16},
    "Label::problem": {"color": TEXT},
    "Label::problem_detail": {"color": SECONDARY, "margin_width": 8, "margin_height": 6},
    "Rectangle::bar": {"background_color": BAR},
    "Rectangle::user": {"background_color": USER_CARD, "border_radius": 10},
    "Rectangle::code": {"background_color": BAR, "border_radius": 7},
    "Rectangle::ask": {"background_color": ASK_CARD, "border_radius": 10},
    "Rectangle::ask_box": {"background_color": BAR, "border_radius": 7},
    "Rectangle::problem": {"background_color": PROBLEM_CARD, "border_radius": 10},
    "Rectangle::prompt": {
        "background_color": WINDOW,
        "border_color": BORDER,
        "border_width": 1,
        "border_radius": 8,
    },
    "Rectangle::field": {
        "background_color": BAR,
        "border_color": BORDER,
        "border_width": 1,
        "border_radius": 7,
    },
    "Rectangle::item": {"background_color": BAR, "border_radius": 8},
    "Rectangle::line": {"background_color": BORDER},
    **_button("", PILL, HOVER, TEXT),
    "Button:disabled": {"background_color": WINDOW},
    **_button("::bar", BAR, PILL, SECONDARY, margin_height=4),
    "Button.Image::bar": {"color": TEXT},
    # "Copy", next to each message, as quiet as it can be. It is ``checked`` on the one that was copied last.
    **_button("::copy", WINDOW, PILL, SECONDARY, padding=4),
    "Button::copy:checked": {"background_color": WINDOW},
    "Button.Image::copy": {"color": SECONDARY},
    "Button.Image::copy:checked": {"color": GOOD},
    **_button("::tab", BAR, PILL, SECONDARY),
    **_button("::tab_open", PILL, HOVER, TEXT),
    **_button("::pill", PILL, HOVER, TEXT, margin_height=4),
    **_button("::send", SEND, SEND_HOVER, SEND_TEXT),
    "Button::send:disabled": {"background_color": SEND_OFF},
    **_button("::deny", DENY, DENY_HOVER, ASK_TEXT),
    "Button::deny:disabled": {"background_color": ASK_CARD},
    **_button("::approve", APPROVE, APPROVE_HOVER, APPROVE_TEXT),
    "Button::approve:disabled": {"background_color": APPROVE_OFF},
    "CheckBox": {"background_color": TEXT, "color": BAR, "border_radius": 3},
    "CheckBox::option": {"background_color": TEXT, "color": BAR, "border_radius": 10},
    **_button("::problem", PROBLEM_BUTTON, PROBLEM_BUTTON_HOVER, TEXT),
    "CheckBox::ask": {"background_color": ASK_TEXT, "color": APPROVE_TEXT, "border_radius": 3},
    "ComboBox": {
        "background_color": BAR,
        "color": TEXT,
        "secondary_color": PILL,
        "selected_color": HOVER,
        "secondary_selected_color": TEXT,
        "border_radius": 7,
    },
    "CollapsableFrame::ask": {"background_color": ASK_CARD, "secondary_color": ASK_CARD, "border_radius": 7},
    "CollapsableFrame::ask:hovered": {"secondary_color": BAR},
    "CollapsableFrame::ask:pressed": {"secondary_color": BAR},
    "CollapsableFrame::problem": {
        "background_color": PROBLEM_CARD,
        "secondary_color": PROBLEM_CARD,
        "border_radius": 7,
    },
    "CollapsableFrame::problem:hovered": {"secondary_color": BAR},
    "CollapsableFrame::problem:pressed": {"secondary_color": BAR},
    "ScrollingFrame::ask": {"background_color": BAR, "secondary_color": SECONDARY, "border_radius": 7},
    **_button("::current_session", USER_CARD, USER_CARD, USER_TEXT),
    "CollapsableFrame": {"background_color": WINDOW, "secondary_color": WINDOW, "border_radius": 7},
    "CollapsableFrame:hovered": {"secondary_color": PILL},
    "CollapsableFrame:pressed": {"secondary_color": PILL},
    # The arrow of a folded line has this name too. It is a ``ui.Triangle``, so its color is its background.
    "CollapsableFrame.Header": {"color": SECONDARY, "background_color": SECONDARY, "font_size": 14},
    "Field": {
        "background_color": BAR,
        "color": TEXT,
        "border_color": BORDER,
        "border_width": 1,
        "border_radius": 7,
    },
    # The hint is drawn behind the prompt, so the prompt lets it through. ``Rectangle::prompt`` is its look.
    "Field::prompt": {"background_color": TRANSPARENT, "color": TEXT, "border_width": 0, "padding": 8},
    "Field::prompt:hovered": {"background_color": TRANSPARENT},
    "Field::prompt:pressed": {"background_color": TRANSPARENT},
    # A field of the settings, with its hint behind it in the same way, on ``Rectangle::field``.
    "Field::over": {"background_color": TRANSPARENT, "color": TEXT, "border_width": 0},
    "Field::over:hovered": {"background_color": TRANSPARENT},
    "Field::over:pressed": {"background_color": TRANSPARENT},
    "ScrollingFrame": {"background_color": WINDOW, "secondary_color": BORDER},
    "Tooltip": {"background_color": BAR, "color": TEXT},
}
"""For everything inside the window. The ``name`` of a widget comes after ``::``."""
