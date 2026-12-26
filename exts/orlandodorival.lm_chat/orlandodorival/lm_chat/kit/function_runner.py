# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``FunctionRunner`` with the official functions of Kit (LMCHAT-150, LMCHAT-152, LMCHAT-153).

- An action runs as its menu entry or hotkey runs it.
- A command runs by itself: what it runs in turn is a part of its step for Ctrl+Z. A setting changes with the
  command ``ChangeSetting``.
- None of them is in an undo group of LM Chat. An action can be Undo itself, and a group leaves a step also
  when nothing in it can be undone. A look at the undo stack tells whether there is a new one on top.
- Kit does not raise when a command fails. It writes to its log, and returns that it did not work.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Coroutine, Mapping, Sequence
from typing import cast

import omni.kit.commands

from ..domain.errors import ToolExecutionError
from ..domain.values import JsonObject, JsonValue
from ..tools.app_ports import FunctionRunner, RunReport
from .function_catalog import extension_manager, find_action
from .undo import undo_entries

_LOG = logging.getLogger(__name__)
_A_PART = "It may have done a part of its work"


class KitFunctionRunner(FunctionRunner):
    """Runs them in this Kit process (see the module docstring)."""

    def __init__(self) -> None:
        self._running: set[asyncio.Task[object]] = set()  # asyncio itself keeps only a weak reference

    def run_action(self, name: str, parameters: JsonObject) -> RunReport:
        """See ``FunctionRunner.run_action``."""
        action = find_action(name)
        if action is None:
            raise ToolExecutionError(f"the action {name} is not there any more. Nothing was run")
        before = undo_entries()
        try:
            result = cast("object", action.execute(**parameters))
        except Exception as error:  # it is code of any extension
            _LOG.warning("the action %s failed", name, exc_info=True)
            text = f"the action {name} failed: {type(error).__name__}: {error}"
            raise ToolExecutionError(f"{text}. {_A_PART}") from error
        if inspect.iscoroutine(result):
            self._go_on(cast("Coroutine[object, object, object]", result), name)
        if inspect.isawaitable(result):
            return RunReport(undo_step=None)
        return _report(result, before)

    def _go_on(self, work: Coroutine[object, object, object], name: str) -> None:
        def ended(task: asyncio.Task[object]) -> None:
            self._running.discard(task)
            if not task.cancelled() and task.exception() is not None:
                _LOG.warning("the action %s failed later", name, exc_info=task.exception())

        task = asyncio.ensure_future(work)
        self._running.add(task)
        task.add_done_callback(ended)

    def run_command(self, name: str, parameters: JsonObject) -> RunReport:
        """See ``FunctionRunner.run_command``."""
        before = undo_entries()
        return _report(_execute(name, parameters), before)

    def change_setting(self, path: str, value: JsonValue) -> RunReport:
        """See ``FunctionRunner.change_setting``."""
        before = undo_entries()
        _execute("ChangeSetting", {"path": path, "value": value})
        return _report(None, before)

    def turn_extension(self, name: str, *, on: bool) -> None:
        """See ``FunctionRunner.turn_extension``."""
        manager = extension_manager()
        manager.set_extension_enabled_immediate(name, on)
        if bool(manager.is_extension_enabled(name)) is not on:
            text = f"Omniverse did not turn {'on' if on else 'off'} the extension {name}"
            raise ToolExecutionError(f"{text}. The log of Omniverse says why")


def _report(result: object, before: Sequence[object]) -> RunReport:
    now = undo_entries()
    # After Undo, what is on top was there before.
    is_new = bool(now) and not any(now[-1] is entry for entry in before)
    return RunReport("" if result is None else str(result), is_new)


def _execute(name: str, parameters: Mapping[str, object]) -> object:
    try:
        worked, result = cast("tuple[bool, object]", omni.kit.commands.execute(name, **parameters))
    except Exception as error:  # it is code of any extension
        _LOG.warning("the command %s failed", name, exc_info=True)
        text = f"the command {name} failed: {type(error).__name__}: {error}"
        raise ToolExecutionError(f"{text}. {_A_PART}") from error
    if not worked:
        raise ToolExecutionError(f"the command {name} failed. {_A_PART}. The log of Omniverse says why")
    return result
