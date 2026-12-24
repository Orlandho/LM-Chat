# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""A stand-in for ``omni.ui``, which only Omniverse has, so that CI runs the code behind the buttons.

It draws nothing. It keeps the widgets by their ``identifier``, and it calls the code of LM Chat as omni.ui
does: on the thread of the asyncio loop, but between two of its steps, when no loop is running
(``between_frames``). What needs a running loop there raises, in Omniverse and in a test.

An error in that code reaches the test. omni.ui writes it to the log and goes on, so in Omniverse the button
just does nothing.
"""

from __future__ import annotations

import asyncio
from asyncio import events
from collections.abc import Callable, Generator
from contextlib import contextmanager
from types import ModuleType
from typing import Any


@contextmanager
def between_frames() -> Generator[None]:
    """Omniverse runs its loop for one step in each frame, and calls the code of the widgets in between."""
    loop = asyncio.get_running_loop()
    events._set_running_loop(
        None
    )  # asyncio has it for programs that run a loop themselves, as Omniverse does
    try:
        yield
    finally:
        events._set_running_loop(loop)


class Model:
    """``SimpleBoolModel`` and ``SimpleStringModel``."""

    def __init__(self, value: bool | str) -> None:
        self._value = value
        self._changed: dict[int, Callable[[Model], object]] = {}

    def add_value_changed_fn(self, changed: Callable[[Model], object]) -> int:
        self._changed[len(self._changed)] = changed
        return len(self._changed) - 1

    def remove_value_changed_fn(self, number: int) -> None:
        del self._changed[number]

    def set_value(self, value: bool | str) -> None:
        if value != self._value:
            self._value = value
            for changed in list(self._changed.values()):
                changed(self)

    def get_value_as_bool(self) -> bool:
        return bool(self._value)

    def get_value_as_string(self) -> str:
        return str(self._value)


class Widget:
    """Any widget or container. Its options are its attributes."""

    screen: Screen

    def __init__(self, *arguments: Any, **options: Any) -> None:  # noqa: ANN401 - as omni.ui takes them
        self.visible = True
        self.text = arguments[0] if arguments else ""
        self.__dict__.update(options)
        if "identifier" in options:
            self.screen.widgets[options["identifier"]] = self

    def __enter__(self) -> Widget:
        return self

    def __exit__(self, *_error: object) -> None:
        pass


class Window:
    """``ui.Window``. Whoever sets ``visible`` hears of it before the next line runs, as in omni.ui."""

    screen: Screen

    def __init__(
        self, title: str, *, visibility_changed_fn: Callable[[bool], object], **_options: object
    ) -> None:
        self.frame = Widget()
        self._visible = True
        self._changed = visibility_changed_fn
        self._title = title
        self.screen.windows[title] = self

    @property
    def visible(self) -> bool:
        return self._visible

    @visible.setter
    def visible(self, visible: bool) -> None:
        if visible != self._visible:
            self._visible = visible
            self._changed(visible)

    def destroy(self) -> None:
        self._visible = False


class Screen:
    """What is drawn, and the user in front of it."""

    def __init__(self) -> None:
        self.widgets: dict[str, Widget] = {}
        self.windows: dict[str, Window] = {}

    def click(self, identifier: str) -> None:
        """Click a button."""
        button: Any = self.widgets[identifier]
        with between_frames():
            button.clicked_fn()

    def tick(self, identifier: str, *, on: bool) -> None:
        """Click a check box."""
        model = self.widgets[identifier].text
        assert isinstance(model, Model)
        with between_frames():
            model.set_value(on)

    def close(self, title: str) -> None:
        """Close a window with the button of its title bar."""
        with between_frames():
            self.windows[title].visible = False

    def shows(self, title: str) -> bool:
        return title in self.windows and self.windows[title].visible

    def text(self, identifier: str) -> str:
        """The text of a label, or the content of a field."""
        text = self.widgets[identifier].text
        return text.get_value_as_string() if isinstance(text, Model) else str(text)

    def module(self) -> ModuleType:
        """``omni.ui`` with this screen."""
        widget = type("Widget", (Widget,), {"screen": self})
        module = ModuleType("omni.ui")
        for name in ("CheckBox", "CollapsableFrame", "HStack", "Label", "ScrollingFrame", "Spacer", "VStack"):
            setattr(module, name, widget)
        module.__dict__.update(
            Button=widget,
            Pixel=float,
            ScrollBarPolicy=type("ScrollBarPolicy", (), {"SCROLLBAR_ALWAYS_OFF": 0}),
            SimpleBoolModel=Model,
            SimpleStringModel=Model,
            StringField=widget,
            WINDOW_FLAGS_NO_COLLAPSE=1,
            WINDOW_FLAGS_NO_DOCKING=2,
            Window=type("Window", (Window,), {"screen": self}),
        )
        return module
