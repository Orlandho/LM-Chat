# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Structured results for the scene tools, without a second copy of their logic.

A scene tool returns text. MCP results also carry structured content, so the tools run
over ``RecordingGateway``, which passes every call on and keeps the typed value the real
gateway returned. The server reads that value after the tool has run. Parsing, limits
and formatting stay in the tools, and both forms of a result come from one read.

It is in ``tools/`` because both MCP servers need it: ``mcp_server/``, which Kit does not load, and
``live_server/``, which runs inside Kit.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import TypeAlias, cast

from ..domain.scene import (
    ApplyResult,
    AssetAuditLimits,
    LayerStackReport,
    MissingAssetsReport,
    PrimDetail,
    PrimQuery,
    ProgramTrial,
    SceneOp,
    SceneSnapshot,
    SnapshotLimits,
    ValuesBefore,
)
from ..domain.values import JsonObject, JsonValue
from ..scene.gateway import SceneGateway


class RecordingGateway(SceneGateway):
    """Delegates to ``inner`` and remembers the last result as JSON data."""

    def __init__(self, inner: SceneGateway) -> None:
        self._inner = inner
        self._last: JsonObject | None = None

    def take(self) -> JsonObject | None:
        """Return the last result as JSON data and forget it. None when there is none."""
        last, self._last = self._last, None
        return last

    def stage_key(self) -> object:
        """See ``SceneGateway.stage_key``. No tool returns it, so it is not remembered."""
        return self._inner.stage_key()

    def snapshot(self, limits: SnapshotLimits) -> SceneSnapshot:
        """See ``SceneGateway.snapshot``."""
        result = self._inner.snapshot(limits)
        self._last = _to_object(asdict(result))
        return result

    def describe_prim(self, path: str) -> PrimDetail:
        """See ``SceneGateway.describe_prim``."""
        result = self._inner.describe_prim(path)
        self._last = _to_object(asdict(result))
        return result

    def find_prims(self, query: PrimQuery) -> tuple[str, ...]:
        """See ``SceneGateway.find_prims``."""
        result = self._inner.find_prims(query)
        self._last = {"paths": list(result), "limit_reached": len(result) >= query.limit}
        return result

    def audit_missing_assets(self, limits: AssetAuditLimits) -> MissingAssetsReport:
        """See ``SceneGateway.audit_missing_assets``."""
        result = self._inner.audit_missing_assets(limits)
        self._last = _to_object({**asdict(result), "complete": result.complete})
        return result

    def layer_stack(self) -> LayerStackReport:
        """See ``SceneGateway.layer_stack``."""
        result = self._inner.layer_stack()
        self._last = _to_object(asdict(result))
        return result

    def values_before(self, ops: Sequence[SceneOp]) -> tuple[ValuesBefore, ...]:
        """See ``SceneGateway.values_before``. It is for the user, and no tool returns it: not remembered."""
        return self._inner.values_before(ops)

    def try_program(self, path: str) -> ProgramTrial | None:
        """See ``SceneGateway.try_program``. No MCP server offers the tool that calls it: not remembered."""
        return self._inner.try_program(path)

    def apply(self, ops: Sequence[SceneOp]) -> ApplyResult:
        """See ``SceneGateway.apply``."""
        result = self._inner.apply(ops)
        self._last = _to_object(asdict(result))
        # Most are rare, and not in the output schema, which allows them.
        only_with_a_value = (
            "stale_layers",
            "stale_layer_count",
            "followers",
            "follower_count",
            "nested_default_prim",
            "motion",
            "motion_warnings",
        )
        for name in only_with_a_value:
            if not self._last[name]:
                del self._last[name]
        return result


def _to_object(value: Mapping[str, object]) -> JsonObject:
    return {key: _to_json(item) for key, item in value.items()}


def _to_json(value: object) -> JsonValue:
    """Tuples become lists; NaN and infinity, which JSON cannot hold, become null."""
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return _to_object(cast("Mapping[str, object]", value))
    if isinstance(value, Sequence):
        return [_to_json(item) for item in cast("Sequence[object]", value)]
    return str(value)


# --------------------------------------------------------------------------- output schemas

_Schema: TypeAlias = JsonObject

_STRING: _Schema = {"type": "string"}
_OPTIONAL_STRING: _Schema = {"type": ["string", "null"]}
_INTEGER: _Schema = {"type": "integer"}
_BOOLEAN: _Schema = {"type": "boolean"}
_STRINGS: _Schema = {"type": "array", "items": {"type": "string"}}
_VEC3: _Schema = {"type": "array", "items": {"type": ["number", "null"]}, "minItems": 3, "maxItems": 3}
_OPTIONAL_VEC3: _Schema = {"anyOf": [_VEC3, {"type": "null"}]}


def _object(properties: dict[str, JsonValue], optional: dict[str, JsonValue] | None = None) -> _Schema:
    return {
        "type": "object",
        "properties": {**properties, **(optional or {})},
        "required": list(properties),
    }


_ASSET: dict[str, JsonValue] = {
    "kind": _STRING,
    "asset_path": _STRING,
    "layer": _STRING,
    "spec_path": _STRING,
}


_DATA_SCHEMAS: dict[str, _Schema] = {
    "scene_snapshot": _object(
        {
            "root_layer": _STRING,
            "up_axis": _STRING,
            "meters_per_unit": {"type": ["number", "null"]},
            "default_prim": _OPTIONAL_STRING,
            "prims": {
                "type": "array",
                "items": _object(
                    {
                        "path": _STRING,
                        "type_name": _STRING,
                        "child_count": _INTEGER,
                        "translate": _OPTIONAL_VEC3,
                    }
                ),
            },
            "truncated": _BOOLEAN,
            "selection": _STRINGS,
        }
    ),
    "describe_prim": _object(
        {
            "path": _STRING,
            "type_name": _STRING,
            "attributes": {
                "type": "array",
                "items": _object({"name": _STRING, "type_name": _STRING, "value_repr": _STRING}),
            },
            "children": _STRINGS,
            "material_binding": _OPTIONAL_STRING,
            "world_bbox": {
                "anyOf": [
                    {"type": "array", "items": _VEC3, "minItems": 2, "maxItems": 2},
                    {"type": "null"},
                ]
            },
            "motion": {**_STRINGS, "description": "What makes the prim move: keys, physics, joint, logic."},
        }
    ),
    "find_prims": _object({"paths": _STRINGS, "limit_reached": _BOOLEAN}),
    "audit_missing_assets": _object(
        {
            "missing": {"type": "array", "items": _object(_ASSET)},
            "layers_scanned": _INTEGER,
            "layers_total": _INTEGER,
            "specs_checked": _INTEGER,
            "paths_checked": _INTEGER,
            "modules_skipped": _INTEGER,
            "stopped": _OPTIONAL_STRING,
            "network_unchecked": _INTEGER,
            "expressions_unchecked": _INTEGER,
            "unchecked_examples": {"type": "array", "items": _object({"reason": _STRING, **_ASSET})},
            "layers_muted": _INTEGER,
            "layers_not_open": _INTEGER,
            "prims_with_clips": _INTEGER,
            "complete": {
                "type": "boolean",
                "description": "Nothing was left out. Asset paths in metadata are never checked.",
            },
        }
    ),
    "get_layer_stack": _object(
        {
            "layers": {
                "type": "array",
                "items": _object(
                    {
                        "identifier": _STRING,
                        "depth": _INTEGER,
                        "session": _BOOLEAN,
                        "anonymous": _BOOLEAN,
                        "dirty": _BOOLEAN,
                        "muted": _BOOLEAN,
                        "missing": _BOOLEAN,
                        "edit_target": _BOOLEAN,
                    }
                ),
            },
            "edit_target": _OPTIONAL_STRING,
            "truncated": _BOOLEAN,
        }
    ),
    "apply_scene_ops": _object({"applied": _INTEGER, "created_paths": _STRINGS}),
    "apply_motion_ops": _object(
        {"applied": _INTEGER, "created_paths": _STRINGS},
        {
            "motion": {**_STRINGS, "description": "What moves now, one line for each prim."},
            "motion_warnings": {**_STRINGS, "description": "Why something may not move as asked."},
        },
    ),
    "undo_last": _object({"undone": _BOOLEAN, "remaining_steps": _INTEGER}),
    "save_stage": _object({"path": _STRING}),
}


def output_schema(tool_name: str) -> JsonObject:
    """The schema of a tool's structured content: ``{"notice", "data"}``.

    ``data`` is null when the result is too large to repeat as structured content. A
    registry tool this module does not know yet gets an open ``data`` object.
    """
    data = _DATA_SCHEMAS.get(tool_name, {"type": "object"})
    return _object({"notice": _STRING, "data": {"anyOf": [data, {"type": "null"}]}})
