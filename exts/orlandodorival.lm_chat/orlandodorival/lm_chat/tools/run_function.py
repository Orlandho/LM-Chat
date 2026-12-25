# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``run_omniverse_function``: use what ``find_omniverse_functions`` found (LMCHAT-150, 152 and 153).

It runs an action or a command, changes a setting, or turns an extension on or off, with the functions that
Omniverse itself uses for its menus, buttons and preferences.

- The user approves every call, whatever they approved before (EXTERNAL): an action can do anything that its
  extension can. The question says what its author says that it does, what it gets, what a setting has now,
  and whether Ctrl+Z undoes it.
- Only what is in Omniverse's lists runs. For another name, the closest ones go to the model, and the user is
  not asked. Nor are they for parameters that it cannot take, or a value of another type.
- LM Chat does not touch itself this way, not even with a yes: the rules for the model are the user's to
  change, in the window of LM Chat. That is no wall against ``run_python``, whose code the user reads.
"""

from __future__ import annotations

import contextlib
import json
import math
from collections.abc import Iterable

from ..domain.app_functions import AppFunction, FunctionDetails, FunctionKind
from ..domain.errors import ToolArgumentError, ToolExecutionError
from ..domain.tools import ToolEffect, ToolSpec
from ..domain.values import JsonObject, JsonValue
from ._function_search import search
from ._text import one_line, quote_line, reveal_hidden
from .app_ports import FunctionCatalog, FunctionRunner, RunReport
from .base import Tool
from .omniverse_tools import (
    FIND_FUNCTIONS,
    MAX_QUERY,
    OWN_EXTENSION,
    check_fields,
    cut,
    described,
    is_offered,
    is_own,
    value_text,
)

RUN_FUNCTION = "run_omniverse_function"
MAX_PARAMETERS = 20_000
_MAX_RESULT = 2_000
_CLOSEST = 5

_SCHEMA: JsonObject = {
    "type": "object",
    "properties": {
        # "kind" and "name" sort first: some chat templates (gemma) sort the fields by name.
        "kind": {"type": "string", "enum": [kind.value for kind in FunctionKind]},
        "name": {"type": "string", "description": f"The exact name, as {FIND_FUNCTIONS} gives it."},
        "parameters": {
            "type": "object",
            "description": "For an action or a command: its parameters by name.",
        },
        "value": {
            "description": "For a setting: the new value. For an extension: true turns it on, false off.",
            "type": ["boolean", "number", "string", "array"],
            "items": {},
        },
    },
    "required": ["kind", "name"],
    "additionalProperties": False,
}
_DESCRIPTION = (
    "Do in Omniverse what a menu, a button or the preferences do: run an action or a command {kind, name, "
    "parameters?}, change a setting or turn an extension on or off {kind, name, value}. Find the exact name "
    f"with {FIND_FUNCTIONS} first. The user approves every call. For prims, prefer the scene tools."
)

_OWN_TEXT = (
    "LM Chat does not change itself, and the user was not asked. Tell them that they can do it in the "
    "settings of the LM Chat window"
)
_SETTING_COMMANDS = frozenset({"ChangeSetting", "ChangeDraggableSetting"})
_NOTES: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("/app/extensions/", "/app/exts/", "/exts/omni.kit.registry"),
        "It decides where Omniverse gets extensions.",
    ),
    (
        ("/app/livestream/", "/exts/omni.services", "/exts/omni.kit.livestream", "/exts/omni.kit.streamsdk"),
        "It can let other computers reach this Omniverse.",
    ),
    (
        ("/crashreporter/", "/telemetry/", "/structuredLog/", "/privacy/"),
        "It decides what Omniverse reports.",
    ),
    (("/app/exec/", "/app/python/"), "It can make Omniverse run a program."),
    (("/persistent/",), "Omniverse remembers it after it closes."),
)
"""What the user has to know about some settings, by how their path starts."""


def _spec() -> ToolSpec:
    schema = json.dumps(_SCHEMA, separators=(",", ":"))
    return ToolSpec(RUN_FUNCTION, _DESCRIPTION, schema, ToolEffect.EXTERNAL, on_stage=True)


def _shown(value: JsonValue) -> str:
    """``value`` as JSON for the user, whole and with nothing hidden in it."""
    return reveal_hidden(json.dumps(value, ensure_ascii=False, indent=2))


def _as_type_of(old: JsonValue, new: JsonValue) -> JsonValue:
    """``new`` with the type of ``old``. Small models write a number or a boolean as text.

    Raises:
        ValueError: it cannot have that type. The message says which one it needs.
    """
    if isinstance(new, str) and not isinstance(old, str):
        with contextlib.suppress(ValueError, RecursionError):
            new = json.loads(new)
    if isinstance(old, bool):
        if isinstance(new, bool):
            return new
        raise ValueError("true or false")
    if isinstance(old, int | float):
        if isinstance(new, int | float) and not isinstance(new, bool) and math.isfinite(new):
            if isinstance(old, float):
                return float(new)
            if new == int(new):
                return int(new)
            raise ValueError("a whole number")
        raise ValueError("a number")
    if isinstance(old, str):
        if isinstance(new, str):
            return new
        raise ValueError("a text")
    if isinstance(old, list):
        if isinstance(new, list) and len(new) == len(old):
            return [_as_type_of(*pair) for pair in zip(old, new, strict=True)]
        raise ValueError(f"a list of {len(old)}")
    raise ValueError("another tool, because this setting has no value of its own")


class _Call:
    """A call that can run: ``function`` is in the list, and it can take what it gets."""

    def __init__(self, function: AppFunction, details: FunctionDetails, arguments: JsonObject) -> None:
        self.function = function
        self.details = details
        parameters = arguments.get("parameters")
        self.parameters: JsonObject = parameters if isinstance(parameters, dict) else {}
        self.value = arguments.get("value")
        self.old: JsonValue = None if details.value_json is None else json.loads(details.value_json)


class RunFunctionTool(Tool):
    """EXTERNAL tool ``run_omniverse_function`` (see the module docstring)."""

    def __init__(self, catalog: FunctionCatalog, runner: FunctionRunner) -> None:
        self._catalog = catalog
        self._runner = runner
        self._spec = _spec()

    @property
    def spec(self) -> ToolSpec:
        """See ``Tool.spec``."""
        return self._spec

    def preview(self, arguments: JsonObject) -> str:
        """See ``Tool.preview``. All that the call says, and what Omniverse says about it."""
        call = self._checked(arguments)
        function, name = call.function, one_line(call.function.name)
        words = described(function)
        about = [f"Its author says: {words}"] if words else []
        match function.kind:
            case FunctionKind.ACTION | FunctionKind.COMMAND:
                lines = [f"Run the {function.kind.value} {name} of Omniverse.", *about]
                lines.append(f"With: {_shown(call.parameters)}" if call.parameters else "Without parameters.")
                if call.details.undoable is None:
                    lines.append("Omniverse does not say whether Ctrl+Z undoes it.")
                else:
                    lines.append(f"Ctrl+Z {'undoes' if call.details.undoable else 'does not undo'} it.")
            case FunctionKind.SETTING:
                lines = [
                    f"Change the setting {name} of Omniverse.",
                    f"From: {value_text(function.name, call.details.value_json or '')}",
                    f"To: {_shown(call.value)}",
                    *(note for starts, note in _NOTES if function.name.startswith(starts)),
                    "Ctrl+Z undoes it.",
                ]
            case FunctionKind.EXTENSION:
                lines = [f"Turn {'on' if call.value else 'off'} the extension {name} of Omniverse.", *about]
                lines.append(
                    "It turns on the extensions that this one needs too, and can download them. An extension "
                    "runs code of its author."
                    if call.value
                    else "It turns off the extensions that need this one too, which can be LM Chat itself."
                )
                lines.append("Ctrl+Z does not undo it.")
        return "\n".join(lines)

    async def run(self, arguments: JsonObject) -> str:
        """See ``Tool.run``. It never waits, so a scene that it opens is the one of the turn from then on."""
        call = self._checked(arguments)
        name = call.function.name
        match call.function.kind:
            case FunctionKind.ACTION:
                return self._told(f"Ran the action {name}.", self._runner.run_action(name, call.parameters))
            case FunctionKind.COMMAND:
                return self._told(f"Ran the command {name}.", self._runner.run_command(name, call.parameters))
            case FunctionKind.SETTING:
                report = self._runner.change_setting(name, call.value)
                old, new = (
                    call.details.value_json or "",
                    self._catalog.details(call.function).value_json or "",
                )
                return self._told(f"{name} was {value_text(name, old)}, now {value_text(name, new)}.", report)
            case FunctionKind.EXTENSION:
                self._runner.turn_extension(name, on=bool(call.value))
                return f"{name} is now {'on' if call.value else 'off'}. Ctrl+Z does not undo it."

    @staticmethod
    def _told(done: str, report: RunReport) -> str:
        undo = "Ctrl+Z undoes it." if report.undo_steps else "It left nothing for Ctrl+Z."
        result = f" It returned: {cut(reveal_hidden(report.result), _MAX_RESULT)}" if report.result else ""
        return f"{done} {undo}{result}"

    # ------------------------------------------------------------------ the checks

    def _checked(self, arguments: JsonObject) -> _Call:
        kind, name = self._parse(arguments)
        text = json.dumps([name, arguments.get("parameters"), arguments.get("value")], ensure_ascii=False)
        if is_own(name) or OWN_EXTENSION in text.casefold():
            raise ToolExecutionError(f"{RUN_FUNCTION}: {_OWN_TEXT}")
        if kind is FunctionKind.COMMAND and name in _SETTING_COMMANDS:
            raise ToolArgumentError(
                f"{RUN_FUNCTION}: to change a setting, use the kind 'setting' with its path"
            )
        function = next((entry for entry in self._catalog.functions(kind) if entry.name == name), None)
        if function is None:
            raise ToolArgumentError(self._no_such(kind, name))
        call = _Call(function, self._catalog.details(function), arguments)
        if kind in (FunctionKind.ACTION, FunctionKind.COMMAND):
            if fault := self._catalog.fault(function, call.parameters):
                takes = one_line(", ".join(call.details.parameters)) or "nothing"
                raise ToolArgumentError(
                    f"{RUN_FUNCTION}: {quote_line(name, MAX_QUERY)} cannot take these parameters: "
                    f"{cut(one_line(fault), 200)}. It takes {cut(takes, 400)}"
                )
        else:
            old = call.old if kind is FunctionKind.SETTING else bool(call.old)
            try:
                call.value = _as_type_of(old, call.value)
            except ValueError as fault:
                raise ToolArgumentError(
                    f"{RUN_FUNCTION}: 'value' of {one_line(name)} must be {fault}"
                ) from None
            if call.value == old:
                now = value_text(name, json.dumps(old, ensure_ascii=False))
                raise ToolExecutionError(f"{RUN_FUNCTION}: nothing to do, {one_line(name)} is already {now}")
        return call

    def _parse(self, arguments: JsonObject) -> tuple[FunctionKind, str]:
        check_fields(RUN_FUNCTION, arguments, _SCHEMA)
        kind_name, name, parameters = (
            arguments.get("kind"),
            arguments.get("name"),
            arguments.get("parameters"),
        )
        try:
            kind = FunctionKind(str(kind_name))
        except ValueError:
            names = ", ".join(FunctionKind)
            raise ToolArgumentError(f"{RUN_FUNCTION}: 'kind' must be one of {names}") from None
        if not isinstance(name, str) or not name.strip():
            raise ToolArgumentError(f"{RUN_FUNCTION}: 'name' must be the name of the {kind.value}")
        if parameters is not None and not isinstance(parameters, dict):
            raise ToolArgumentError(
                f"{RUN_FUNCTION}: 'parameters' must be an object, with each one by its name"
            )
        if len(json.dumps(parameters)) > MAX_PARAMETERS:
            raise ToolArgumentError(
                f"{RUN_FUNCTION}: 'parameters' is longer than {MAX_PARAMETERS} characters"
            )
        if kind in (FunctionKind.SETTING, FunctionKind.EXTENSION):
            if parameters:
                raise ToolArgumentError(f"{RUN_FUNCTION}: a {kind.value} takes 'value', not 'parameters'")
            if arguments.get("value") is None:
                raise ToolArgumentError(f"{RUN_FUNCTION}: a {kind.value} needs 'value'")
        elif arguments.get("value") is not None:
            raise ToolArgumentError(f"{RUN_FUNCTION}: the {kind.value} takes 'parameters', not 'value'")
        name = name.strip()
        return kind, name.removesuffix("Command") or name if kind is FunctionKind.COMMAND else name

    def _no_such(self, kind: FunctionKind, name: str) -> str:
        offered: Iterable[AppFunction] = filter(is_offered, self._catalog.functions(kind))
        closest = ", ".join(
            one_line(function.name) for function in search(offered, name[:MAX_QUERY])[:_CLOSEST]
        )
        hint = f"The closest: {closest}" if closest else f"Look for it with {FIND_FUNCTIONS}"
        return f"{RUN_FUNCTION}: this Omniverse has no {kind.value} {quote_line(name, MAX_QUERY)}. {hint}"
