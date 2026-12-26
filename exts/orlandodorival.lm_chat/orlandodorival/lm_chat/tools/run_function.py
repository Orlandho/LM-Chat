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
- An action often works on what is selected, and the model can select without asking. So the question says
  what is selected. If that is another thing when the user answers, the call does not run.
- LM Chat does not touch itself this way, not even with a yes: the rules for the model are the user's to
  change, in the window of LM Chat. That is no wall against ``run_python``, whose code the user reads.
"""

from __future__ import annotations

import contextlib
import json
import math
import re
from collections.abc import Iterable, Iterator

from ..domain.app_functions import AppFunction, FunctionDetails, FunctionKind
from ..domain.errors import ToolArgumentError, ToolExecutionError
from ..domain.tools import ToolEffect, ToolSpec
from ..domain.values import JsonObject, JsonValue
from ..scene.host_names import names_host
from ._function_search import search, words_of
from ._setting_text import value_text, without_secrets
from ._text import one_line, quote_line, reveal_hidden
from .app_ports import FunctionCatalog, FunctionRunner, RunReport, SceneView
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
    name_text,
    paths_text,
)

RUN_FUNCTION = "run_omniverse_function"
MAX_PARAMETERS = 20_000
_MAX_RESULT = 2_000
_MAX_READ = 20_000
"""What is looked at of a result, which can be of any size."""
_CLOSEST = 5
_PRECISION = 1e-6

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
_RUNS_PROGRAMS = "it can let a program run, such as the scripts inside a scene, without a question"
_REACHED = "it can let other computers reach this Omniverse"
_LOOK_CLOSELY: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("/app/extensions/", "/app/exts/", "/exts/omni.kit.registry"),
        "it decides which extensions Omniverse runs",
    ),
    (
        ("/app/scripting/", "/app/omni.graph.scriptnode/", "/app/exec/", "/app/python/"),
        _RUNS_PROGRAMS,
    ),
    (
        (
            "/app/livestream/",
            "/exts/omni.kit.debug",
            "/exts/omni.kit.livestream",
            "/exts/omni.kit.streamsdk",
            "/exts/omni.services",
        ),
        _REACHED,
    ),
    (("/crashreporter/", "/telemetry/", "/structuredLog/", "/privacy/"), "it decides what Omniverse reports"),
)
"""What the user has to know about some settings, by how their path starts, also after ``/persistent``."""
_PERSISTENT = "/persistent"
_CODE_WORDS = frozenset({"script", "scripts", "scripting", "scriptnode", "python", "code"})
_CODE = re.compile(r"\b(?:import|from)\s+\w|\b(?:exec|eval|open|system|__import__)\s*\(")
_SERVER = re.compile(r"[\w-]+(?:\.[\w-]+)+:\d{1,5}(?:/.*)?")
_ANY_ADDRESS = frozenset({"0.0.0.0", "::", "[::]"})  # noqa: S104 - what to warn of, not where to listen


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
        if isinstance(new, bool) or not isinstance(new, int | float) or not math.isfinite(new):
            raise ValueError("a number")
        # A whole number may stand for any: Omniverse keeps the type of what was written last.
        return float(new) if isinstance(old, float) or new != int(new) else int(new)
    if isinstance(old, str):
        if isinstance(new, str):
            return new
        raise ValueError("a text")
    if isinstance(old, list):
        if isinstance(new, list) and len(new) == len(old):
            return [_as_type_of(*pair) for pair in zip(old, new, strict=True)]
        raise ValueError(f"a list of {len(old)}")
    raise ValueError("another tool, because this setting has no value of its own")


def _texts_in(value: JsonValue) -> Iterator[str]:
    """Every text in ``value``, with the names of its fields."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for name, inner in value.items():
            yield name
            yield from _texts_in(inner)
    elif isinstance(value, list):
        for inner in value:
            yield from _texts_in(inner)


def _same_value(one: JsonValue, other: JsonValue) -> bool:
    """Whether they are the same but for the precision with which Omniverse keeps a number."""
    if isinstance(one, list) and isinstance(other, list):
        return len(one) == len(other) and all(map(_same_value, one, other))
    if isinstance(one, int | float) and isinstance(other, int | float):
        return abs(one - other) <= _PRECISION * max(1.0, abs(one), abs(other))
    return one == other


def _told(done: str, report: RunReport) -> str:
    if report.undo_step is None:
        undo = "It is still at work, so what it leaves for Ctrl+Z is not known yet."
    else:
        undo = "It left a step for Ctrl+Z." if report.undo_step else "It left nothing for Ctrl+Z so far."
    if not report.result:
        return f"{done} {undo}"
    result = without_secrets(report.result[:_MAX_READ])
    return f"{done} {undo} It returned: {cut(reveal_hidden(result), _MAX_RESULT)}"


class _Call:
    """A call that can run: ``function`` is in the list, and it can take what it gets."""

    def __init__(self, function: AppFunction, details: FunctionDetails, arguments: JsonObject) -> None:
        self.function = function
        self.details = details
        parameters = arguments.get("parameters")
        self.parameters: JsonObject = parameters if isinstance(parameters, dict) else {}
        self.value = arguments.get("value")
        self.old: JsonValue = None if details.value_json is None else json.loads(details.value_json)

    def old_text(self, *, for_model: bool) -> str:
        """What the setting has now."""
        return value_text(self.function.name, self.details.value_json or "null", for_model=for_model)


class RunFunctionTool(Tool):
    """EXTERNAL tool ``run_omniverse_function`` (see the module docstring)."""

    def __init__(self, catalog: FunctionCatalog, runner: FunctionRunner, view: SceneView) -> None:
        self._catalog = catalog
        self._runner = runner
        self._view = view
        self._asked: tuple[JsonObject, tuple[str, ...]] | None = None  # the call and the selection
        self._spec = _spec()

    @property
    def spec(self) -> ToolSpec:
        """See ``Tool.spec``."""
        return self._spec

    def preview(self, arguments: JsonObject) -> str:
        """See ``Tool.preview``. All that the call says, and what Omniverse says about it."""
        call = self._checked(arguments)
        function, name = call.function, name_text(call.function.name)
        words = described(function)
        about = [f"Its author says: {words}"] if words else []
        selected = self._selected_for(function)
        self._asked = arguments, selected
        match function.kind:
            case FunctionKind.ACTION | FunctionKind.COMMAND:
                lines = [f"Run the {function.kind.value} {name} of Omniverse.", *about]
                lines.append(f"With: {_shown(call.parameters)}" if call.parameters else "Without parameters.")
                lines.append(f"Selected now: {paths_text(selected, for_model=False)}.")
                if call.details.undoable is None:
                    lines.append("Omniverse does not say whether Ctrl+Z undoes it.")
                else:
                    lines.append(f"Ctrl+Z {'undoes' if call.details.undoable else 'does not undo'} it.")
            case FunctionKind.SETTING:
                lines = [
                    f"Change the setting {name} of Omniverse.",
                    f"From: {call.old_text(for_model=False)}",
                    f"To: {_shown(call.value)}",
                ]
                if function.name.startswith(_PERSISTENT):
                    lines.append("Omniverse remembers it after it closes.")
                lines.append("Ctrl+Z undoes it.")
            case FunctionKind.EXTENSION:
                lines = [f"Turn {'on' if call.value else 'off'} the extension {name} of Omniverse.", *about]
                lines.append(
                    "It turns on the extensions that this one needs too, and can download them. Omniverse "
                    "can stand still meanwhile. An extension runs code of its author."
                    if call.value
                    else "It turns off the extensions that need this one too, which can be LM Chat itself."
                )
                lines.append("Ctrl+Z does not undo it.")
        return "\n".join(lines)

    def must_ask(self, arguments: JsonObject) -> str:
        """See ``Tool.must_ask``. The user is asked in any case: this is what they have to look at."""
        call = self._checked(arguments)
        texts = [call.function.name, *_texts_in([call.parameters, call.value])]
        paths = [text.removeprefix(_PERSISTENT) for text in texts]
        reasons = [
            reason for starts, reason in _LOOK_CLOSELY if any(path.startswith(starts) for path in paths)
        ]
        if _REACHED not in reasons and not _ANY_ADDRESS.isdisjoint(texts):
            reasons.append(_REACHED)
        if any(names_host(text) or _SERVER.fullmatch(text) for text in texts):
            reasons.append("it names another machine")
        if _RUNS_PROGRAMS not in reasons and any(map(_is_about_code, texts)):
            reasons.append("it has to do with code that runs")
        return "; ".join(reasons)

    async def run(self, arguments: JsonObject) -> str:
        """See ``Tool.run``. It never waits, so a scene that it opens is the one of the turn from then on."""
        asked, self._asked = self._asked, None  # a yes is for one run
        call = self._checked(arguments)
        name, kind = call.function.name, call.function.kind
        if asked != (arguments, self._selected_for(call.function)):
            raise ToolExecutionError(
                f"{RUN_FUNCTION}: not run, because the selection changed after the user was asked. Send it "
                "again if it is still right"
            )
        try:
            return self._run(call, name, kind)
        except ToolExecutionError as error:  # it can quote anything that an extension says
            raise ToolExecutionError(cut(without_secrets(str(error)[:_MAX_READ]), _MAX_RESULT)) from error

    def _run(self, call: _Call, name: str, kind: FunctionKind) -> str:
        if kind is FunctionKind.EXTENSION:
            self._runner.turn_extension(name, on=bool(call.value))
            return f"{name} is now {'on' if call.value else 'off'}. Ctrl+Z does not undo it."
        if kind is FunctionKind.SETTING:
            return self._change(call)
        use = self._runner.run_action if kind is FunctionKind.ACTION else self._runner.run_command
        return _told(f"Ran the {kind.value} {name}.", use(name, call.parameters))

    def _selected_for(self, function: AppFunction) -> tuple[str, ...]:
        """What is selected, if it can matter to ``function``."""
        works_on_it = function.kind in (FunctionKind.ACTION, FunctionKind.COMMAND)
        return self._view.state().selection if works_on_it else ()

    def _change(self, call: _Call) -> str:
        name = call.function.name
        report = self._runner.change_setting(name, call.value)
        value_json = self._catalog.details(call.function).value_json or "null"
        now = value_text(name, value_json)
        if not _same_value(json.loads(value_json), call.value):
            raise ToolExecutionError(
                f"{RUN_FUNCTION}: Omniverse did not keep that value. {name} is {now} now"
            )
        return _told(f"{name} was {call.old_text(for_model=True)}, now {now}.", report)

    # ------------------------------------------------------------------ the checks

    def _checked(self, arguments: JsonObject) -> _Call:
        kind, name = self._parse(arguments)
        if is_own(name) or _is_about_lm_chat([name, arguments.get("parameters"), arguments.get("value")]):
            raise ToolExecutionError(f"{RUN_FUNCTION}: {_OWN_TEXT}")
        if kind is FunctionKind.COMMAND and name in _SETTING_COMMANDS:
            raise ToolArgumentError(
                f"{RUN_FUNCTION}: to change a setting, use the kind 'setting' with its path"
            )
        function = next((entry for entry in self._catalog.functions(kind) if entry.name == name), None)
        if function is None or not is_offered(function):
            raise ToolArgumentError(self._no_such(kind, name))
        call = _Call(function, self._catalog.details(function), arguments)
        if kind in (FunctionKind.ACTION, FunctionKind.COMMAND):
            if fault := self._catalog.fault(function, call.parameters):
                takes = one_line(", ".join(call.details.parameters)) or "nothing"
                raise ToolArgumentError(
                    f"{RUN_FUNCTION}: {quote_line(name, MAX_QUERY)} cannot take these parameters: "
                    f"{cut(one_line(fault), 200)}. It takes {cut(takes, 400)}"
                )
            return call
        if _is_about_lm_chat(call.old):  # a list that LM Chat is in, such as the extensions that start
            raise ToolExecutionError(f"{RUN_FUNCTION}: {_OWN_TEXT}")
        old = call.old if kind is FunctionKind.SETTING else bool(call.old)
        try:
            call.value = _as_type_of(old, call.value)
        except ValueError as fault:
            raise ToolArgumentError(f"{RUN_FUNCTION}: 'value' of {name_text(name)} must be {fault}") from None
        if call.value == old:
            state = call.old_text(for_model=True)
            raise ToolExecutionError(f"{RUN_FUNCTION}: nothing to do, {name_text(name)} is already {state}")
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
        for field in ("parameters", "value"):
            if len(json.dumps(arguments.get(field))) > MAX_PARAMETERS:
                raise ToolArgumentError(
                    f"{RUN_FUNCTION}: '{field}' is longer than {MAX_PARAMETERS} characters"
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
        found = search(offered, name[:MAX_QUERY])[:_CLOSEST]
        closest = ", ".join(name_text(function.name) for function in found)
        hint = f"The closest: {closest}" if closest else f"Look for it with {FIND_FUNCTIONS}"
        return f"{RUN_FUNCTION}: this Omniverse has no {kind.value} {quote_line(name, MAX_QUERY)}. {hint}"


def _is_about_code(text: str) -> bool:
    return not _CODE_WORDS.isdisjoint(words_of(text)) or _CODE.search(text) is not None


def _is_about_lm_chat(value: JsonValue) -> bool:
    return OWN_EXTENSION in json.dumps(value, ensure_ascii=False).casefold()
