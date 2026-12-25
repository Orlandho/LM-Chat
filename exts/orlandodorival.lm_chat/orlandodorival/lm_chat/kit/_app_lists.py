# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Read what Omniverse's lists give (``kit.function_catalog``). Kit-free, so CI tests it."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import cast

from ..domain.values import JsonValue

_COMMAND_SUFFIX = "Command"
_MAX_DEPTH = 32
_PRECISION = 1e-6
_COPIES = ("/rtx-defaults", "/rtx-defaults-transient")
"""What the settings of the renderer had at the start. To change them does nothing that the user sees."""


def _parameter_text(name: str, parameter: object) -> str:
    """``parameter`` as in the source, such as ``path: str`` or ``delay = 0``."""
    if not isinstance(parameter, inspect.Parameter):
        return name
    text = name
    if parameter.annotation is not inspect.Parameter.empty:
        annotation: object = parameter.annotation
        kind = annotation if isinstance(annotation, str) else inspect.formatannotation(annotation)
        text += f": {kind.removeprefix('typing.')}"
    if parameter.default is not inspect.Parameter.empty:
        text += f" = {parameter.default!r}"
    return text


def parameter_texts(parameters: Mapping[str, object]) -> tuple[str, ...]:
    """A text for each of ``parameters``, those of a signature. ``*args`` and ``**kwargs`` say nothing."""
    return tuple(
        _parameter_text(name, parameter)
        for name, parameter in parameters.items()
        if getattr(parameter, "kind", None)
        not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    )


def command_name(command: type) -> str:
    """The name with which Omniverse runs ``command``: that of its class, without the suffix."""
    return command.__name__.removesuffix(_COMMAND_SUFFIX) or command.__name__


def first_paragraph(text: str | None) -> str:
    """The first paragraph of a docstring, on one line."""
    return " ".join((text or "").strip().split("\n\n", 1)[0].split())


def setting_paths(settings: Mapping[str, object]) -> Iterator[str]:
    """The path of every value in ``settings``, the tree that has them all."""
    for name, value in settings.items():
        if f"/{name}" not in _COPIES:
            yield from _paths_under(f"/{name}", value, _MAX_DEPTH)


def _paths_under(path: str, value: object, depth: int) -> Iterator[str]:
    if not isinstance(value, Mapping):
        yield path
    elif depth:
        for name, inner in cast("Mapping[object, object]", value).items():
            yield from _paths_under(f"{path}/{name}", inner, depth - 1)


def as_json(value: object) -> JsonValue:
    """``value`` of a setting as JSON has it. What JSON does not have is its text."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, Mapping):
        return {str(name): as_json(inner) for name, inner in cast("Mapping[object, object]", value).items()}
    if isinstance(value, list | tuple):
        return [as_json(inner) for inner in cast("Iterable[object]", value)]
    return str(value)


def parameters_fault(parameters: Mapping[str, object], given: Mapping[str, object]) -> str:
    """Why ``given`` does not fit ``parameters``, those of a signature. Empty if it does."""
    known = list(parameters.values())
    if not all(isinstance(parameter, inspect.Parameter) for parameter in known):
        return ""
    try:
        inspect.Signature(cast("list[inspect.Parameter]", known)).bind(**given)
    except (TypeError, ValueError) as error:
        return str(error)
    return ""


def signature_of(command: type) -> Mapping[str, object]:
    """The parameters with which to make a ``command``. Empty, if it does not tell."""
    try:
        return inspect.signature(cast("Callable[..., object]", command)).parameters
    except (TypeError, ValueError):
        return {}


def same_value(one: JsonValue, other: JsonValue) -> bool:
    """Whether they are the same but for the precision with which Omniverse keeps a number."""
    if isinstance(one, list) and isinstance(other, list):
        return len(one) == len(other) and all(map(same_value, one, other))
    if isinstance(one, int | float) and isinstance(other, int | float):
        return abs(one - other) <= _PRECISION * max(1.0, abs(one), abs(other))
    return one == other
