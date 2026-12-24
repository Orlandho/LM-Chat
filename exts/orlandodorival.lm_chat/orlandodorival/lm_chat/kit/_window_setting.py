# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Whether the extension creates its window. No Kit import, so pytest covers it (LMCHAT-104).

The Kit setting ``WINDOW_SETTING`` is ``auto`` (default), ``on`` or ``off``. ``auto`` creates the window
in an app that has an interface: ``omni.ui`` can be used and the app has a main window. NVIDIA tells an
app with an interface from a headless one by the extension ``omni.kit.mainwindow``, and ``omni.kit.uiapp``
brings it. ``omni.ui`` alone is not enough, because other extensions of a headless app can bring it.

``kit --no-window`` hides the window of the app and keeps its interface, so there is still a chat window.
``off`` is for a server that runs such an app: nobody could answer the approval prompt there.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

WINDOW_SETTING = "/exts/orlandodorival.lm_chat/window"
UI_EXTENSION = "omni.ui"
MAIN_WINDOW_EXTENSIONS = ("omni.kit.uiapp", "omni.kit.mainwindow")


class WindowChoice(StrEnum):
    """The values of ``WINDOW_SETTING``."""

    AUTO = "auto"
    ON = "on"
    OFF = "off"


# The other settings of the extension are true or false, so these mean on and off here too.
_CHOICES = {
    "auto": WindowChoice.AUTO,
    "on": WindowChoice.ON,
    "true": WindowChoice.ON,
    "1": WindowChoice.ON,
    "off": WindowChoice.OFF,
    "false": WindowChoice.OFF,
    "0": WindowChoice.OFF,
}


@dataclass(frozen=True, slots=True)
class WindowPlan:
    """Whether to create the window, and what to log about it, each with its ``logging`` level."""

    create: bool
    log: tuple[tuple[int, str], ...] = ()


def plan_window(
    value: object, *, can_draw: Callable[[], bool], has_main_window: Callable[[], bool]
) -> WindowPlan:
    """What to do for ``value``, the setting as Kit gives it (None: not set).

    ``can_draw`` says whether ``omni.ui`` can be used, and ``has_main_window`` whether one of
    ``MAIN_WINDOW_EXTENSIONS`` is enabled. They are called only if the answer depends on them. A value
    that is not valid counts as ``auto``, with a warning.
    """
    choice = WindowChoice.AUTO if value is None else _CHOICES.get(str(value).strip().lower())
    log: list[tuple[int, str]] = []
    if choice is None:
        choice = WindowChoice.AUTO
        text = f"the setting {WINDOW_SETTING} is {value!r}, which is not auto, on or off: auto is used"
        log.append((logging.WARNING, text))
    if choice is WindowChoice.OFF:
        why = f"the setting {WINDOW_SETTING} turns it off"
    elif not can_draw():
        why = f"this app cannot use {UI_EXTENSION}"
        if choice is WindowChoice.ON:
            log.append((logging.WARNING, f"{WINDOW_SETTING} asks for the chat window, but {why}"))
    elif choice is WindowChoice.AUTO and not has_main_window():
        why = f"this app has no main window ({' or '.join(MAIN_WINDOW_EXTENSIONS)})"
    else:
        return WindowPlan(True, tuple(log))
    log.append((logging.INFO, f"started without the chat window: {why}"))
    return WindowPlan(False, tuple(log))
