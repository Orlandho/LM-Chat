# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""A small JSON Schema validator, enough for scenario files and tool arguments.

Supported keywords: ``type`` (name or list), ``properties``, ``required``,
``additionalProperties`` (boolean), ``items``, ``minItems``, ``maxItems``, ``enum``,
``const``, ``minimum``, ``maximum``, ``minLength``, ``pattern``, ``anyOf``, ``oneOf`` and
local ``$ref`` (``#/$defs/...``). Annotations are ignored. Any other keyword raises
``UnsupportedSchemaError``: a silently ignored constraint would inflate the
"valid tool calls" metric.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import cast

from orlandodorival.lm_chat.domain.values import JsonObject, JsonValue

_ANNOTATIONS = frozenset({"$schema", "$id", "$defs", "title", "description", "default", "examples"})

_TYPES: dict[str, Callable[[JsonValue], bool]] = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
    "number": lambda v: isinstance(v, int | float) and not isinstance(v, bool),
    "integer": lambda v: (
        (isinstance(v, int) and not isinstance(v, bool)) or (isinstance(v, float) and v.is_integer())
    ),
}


class UnsupportedSchemaError(ValueError):
    """The schema uses a keyword this validator does not implement."""


def validate(value: JsonValue, schema: JsonObject) -> list[str]:
    """Return every violation of ``schema`` in ``value``, as ``"<where>: <problem>"``. Empty means valid."""
    return _check(value, schema, schema, "$")


def _check(value: JsonValue, schema: JsonObject, root: JsonObject, where: str) -> list[str]:
    errors: list[str] = []
    for keyword, rule in schema.items():
        if keyword in _ANNOTATIONS:
            continue
        check = _KEYWORDS.get(keyword)
        if check is None:
            raise UnsupportedSchemaError(f"unsupported JSON Schema keyword: {keyword}")
        errors.extend(check(value, rule, schema, root, where))
    return errors


def _ref(value: JsonValue, rule: JsonValue, _s: JsonObject, root: JsonObject, where: str) -> list[str]:
    node: JsonValue = root
    if not isinstance(rule, str) or not rule.startswith("#/"):
        raise UnsupportedSchemaError(f"only local $ref is supported: {rule!r}")
    for part in rule[2:].split("/"):
        if not isinstance(node, dict) or part not in node:
            raise UnsupportedSchemaError(f"$ref not found: {rule}")
        node = node[part]
    return _check(value, cast("JsonObject", node), root, where)


def _type(value: JsonValue, rule: JsonValue, _s: JsonObject, _r: JsonObject, where: str) -> list[str]:
    names = [str(n) for n in rule] if isinstance(rule, list) else [str(rule)]
    unknown = [n for n in names if n not in _TYPES]
    if unknown:
        raise UnsupportedSchemaError(f"unknown type: {unknown[0]}")
    return [] if any(_TYPES[n](value) for n in names) else [f"{where}: expected {' or '.join(names)}"]


def _properties(value: JsonValue, rule: JsonValue, _s: JsonObject, root: JsonObject, where: str) -> list[str]:
    if not isinstance(value, dict):
        return []
    rules = cast("dict[str, JsonObject]", rule)
    return [e for k, sub in rules.items() if k in value for e in _check(value[k], sub, root, f"{where}.{k}")]


def _required(value: JsonValue, rule: JsonValue, _s: JsonObject, _r: JsonObject, where: str) -> list[str]:
    if not isinstance(value, dict):
        return []
    return [f"{where}: missing '{name}'" for name in cast("list[str]", rule) if name not in value]


def _additional(value: JsonValue, rule: JsonValue, s: JsonObject, _r: JsonObject, where: str) -> list[str]:
    if not isinstance(rule, bool):
        raise UnsupportedSchemaError("additionalProperties must be true or false")
    if rule or not isinstance(value, dict):
        return []
    known = cast("JsonObject", s.get("properties", {}))
    return [f"{where}: unknown field '{name}'" for name in value if name not in known]


def _items(value: JsonValue, rule: JsonValue, _s: JsonObject, root: JsonObject, where: str) -> list[str]:
    if not isinstance(value, list):
        return []
    sub = cast("JsonObject", rule)
    return [e for i, item in enumerate(value) for e in _check(item, sub, root, f"{where}[{i}]")]


def _one_of(value: JsonValue, rule: JsonValue, _s: JsonObject, root: JsonObject, where: str) -> list[str]:
    results = [_check(value, sub, root, where) for sub in cast("list[JsonObject]", rule)]
    matches = sum(not errors for errors in results)
    if matches == 1:
        return []
    if matches > 1:
        return [f"{where}: matches {matches} alternatives, expected one"]
    return _closest(results)


def _any_of(value: JsonValue, rule: JsonValue, _s: JsonObject, root: JsonObject, where: str) -> list[str]:
    results = [_check(value, sub, root, where) for sub in cast("list[JsonObject]", rule)]
    return [] if any(not errors for errors in results) else _closest(results)


def _closest(results: list[list[str]]) -> list[str]:
    """The errors of the alternative that was meant: a failed "const" or "enum" means another one."""
    tags = ("must be exactly", "must be one of")
    return min(results, key=lambda errors: (any(tag in e for e in errors for tag in tags), len(errors)))


def _enum(value: JsonValue, rule: JsonValue, _s: JsonObject, _r: JsonObject, where: str) -> list[str]:
    options = cast("list[JsonValue]", rule)
    return [] if value in options else [f"{where}: must be one of {', '.join(map(str, options))}"]


def _const(value: JsonValue, rule: JsonValue, _s: JsonObject, _r: JsonObject, where: str) -> list[str]:
    return [] if value == rule else [f"{where}: must be exactly {rule!r}"]


def _pattern(value: JsonValue, rule: JsonValue, _s: JsonObject, _r: JsonObject, where: str) -> list[str]:
    if not isinstance(value, str) or re.search(str(rule), value):
        return []
    return [f"{where}: does not match {rule}"]


_Keyword = Callable[[JsonValue, JsonValue, JsonObject, JsonObject, str], list[str]]


def _bound(measure: Callable[[JsonValue], float | None], sign: int, text: str) -> _Keyword:
    """A limit on ``measure(value)``: a minimum with ``sign`` 1, a maximum with -1."""

    def check(value: JsonValue, rule: JsonValue, _s: JsonObject, _r: JsonObject, where: str) -> list[str]:
        size = measure(value)
        limit = cast("float", rule)
        if size is None or (size - limit) * sign >= 0:
            return []
        return [f"{where}: {text} {'>=' if sign > 0 else '<='} {limit}"]

    return check


def _number(value: JsonValue) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def _array_size(value: JsonValue) -> float | None:
    return float(len(value)) if isinstance(value, list) else None


def _text_size(value: JsonValue) -> float | None:
    return float(len(value)) if isinstance(value, str) else None


_KEYWORDS: dict[str, _Keyword] = {
    "$ref": _ref,
    "type": _type,
    "properties": _properties,
    "required": _required,
    "additionalProperties": _additional,
    "items": _items,
    "anyOf": _any_of,
    "oneOf": _one_of,
    "enum": _enum,
    "const": _const,
    "pattern": _pattern,
    "minimum": _bound(_number, 1, "must be"),
    "maximum": _bound(_number, -1, "must be"),
    "minItems": _bound(_array_size, 1, "number of items must be"),
    "maxItems": _bound(_array_size, -1, "number of items must be"),
    "minLength": _bound(_text_size, 1, "length must be"),
}
