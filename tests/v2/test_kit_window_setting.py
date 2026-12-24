# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``kit._window_setting``: when the extension has a window. It imports no Kit, so pytest can run it."""

from __future__ import annotations

import logging
import tomllib

import pytest

from orlandodorival.lm_chat.kit._window_setting import WINDOW_SETTING, WindowPlan, plan_window

from .package_scan import EXT_ROOT


class App:
    """What an app has. ``asked`` counts the questions about it."""

    def __init__(self, *, ui: bool, main_window: bool) -> None:
        self._ui = ui
        self._main_window = main_window
        self.asked = 0

    def plan(self, value: object) -> WindowPlan:
        return plan_window(value, can_draw=self._can_draw, has_main_window=self._has_main_window)

    def _can_draw(self) -> bool:
        self.asked += 1
        return self._ui

    def _has_main_window(self) -> bool:
        self.asked += 1
        return self._main_window


def levels(plan: WindowPlan) -> list[int]:
    return [level for level, _ in plan.log]


@pytest.mark.parametrize("value", ["auto", None, " Auto "])
@pytest.mark.parametrize(
    ("ui", "main_window", "create"),
    [(True, True, True), (True, False, False), (False, True, False), (False, False, False)],
)
def test_by_default_only_an_app_with_an_interface_gets_the_window(
    value: object, ui: bool, main_window: bool, create: bool
) -> None:
    plan = App(ui=ui, main_window=main_window).plan(value)
    assert plan.create is create
    assert levels(plan) == ([] if create else [logging.INFO])


@pytest.mark.parametrize("value", ["on", "ON", True, "true", 1])
def test_on_needs_only_omni_ui(value: object) -> None:
    assert App(ui=True, main_window=False).plan(value) == WindowPlan(True)


@pytest.mark.parametrize("value", ["on", True])
def test_on_without_omni_ui_goes_on_without_the_window_and_warns(value: object) -> None:
    plan = App(ui=False, main_window=True).plan(value)
    assert not plan.create
    assert levels(plan) == [logging.WARNING, logging.INFO]
    assert WINDOW_SETTING in plan.log[0][1]
    assert "omni.ui" in plan.log[0][1]


@pytest.mark.parametrize("value", ["off", False, "FALSE", 0])
def test_off_never_creates_the_window_nor_looks_for_an_interface(value: object) -> None:
    app = App(ui=True, main_window=True)
    plan = app.plan(value)
    assert not plan.create
    assert levels(plan) == [logging.INFO]
    assert app.asked == 0


@pytest.mark.parametrize("value", ["", "never", 2, ["on"]])
@pytest.mark.parametrize("interface", [True, False])
def test_a_value_that_is_not_valid_warns_and_counts_as_auto(value: object, interface: bool) -> None:
    app = App(ui=interface, main_window=interface)
    plan = app.plan(value)
    assert plan.create is interface
    assert plan.log[0][0] == logging.WARNING
    assert repr(value) in plan.log[0][1]
    assert plan.log[1:] == app.plan("auto").log


def test_the_manifest_sets_the_default() -> None:
    with (EXT_ROOT / "config" / "extension.toml").open("rb") as handle:
        settings = tomllib.load(handle)["settings"]["exts"]["orlandodorival.lm_chat"]
    extension, name = WINDOW_SETTING.rsplit("/", 1)
    assert extension == "/exts/orlandodorival.lm_chat"
    assert settings[name] == "auto"
