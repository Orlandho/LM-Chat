# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Typed scene tools: the main path for scene changes.

READ tools (``scene_snapshot``, ``describe_prim``, ``find_prims``,
``audit_missing_assets``, ``get_layer_stack``) never ask for approval. The WRITE tool
``apply_scene_ops`` takes one batch of typed operations, which the gateway applies all
or nothing as one undo step. Every op is validated by its domain constructor before
anything touches the stage, so ``preview`` (shown in the approval dialog) and ``run``
see exactly the same batch.

Scene text (prim names, attribute values, asset paths, layer identifiers) comes from
the stage and its files and may carry text aimed at the model. These tools report it
as data; the control against prompt injection is the approval of WRITE and EXTERNAL
calls, not this formatting. Free-form file text in the asset and layer tools (asset
paths, layer identifiers, spec paths) is written as JSON strings cut at
``MAX_FILE_TEXT`` characters, with control, format and line-separator characters
escaped (``quote_file_text``), so it cannot add lines of its own to the output or hide
characters in it.

Owner: work piece (c), agent and tools.
"""

from __future__ import annotations

import json
import math
import unicodedata
from collections.abc import Callable, Sequence

from ..domain.errors import (
    PrimNotFoundError,
    SceneApplyError,
    SceneUnavailableError,
    ToolArgumentError,
    ToolExecutionError,
)
from ..domain.scene import (
    AssetAuditLimits,
    AttrValue,
    AuditStop,
    BindMaterial,
    CreatePrim,
    DeletePrims,
    GroupPrims,
    LayerInfo,
    LayerStackReport,
    MissingAsset,
    MissingAssetsReport,
    MovePrim,
    PrimDetail,
    PrimQuery,
    SceneOp,
    SceneSnapshot,
    SetAttribute,
    SetTransform,
    SnapshotLimits,
)
from ..domain.tools import ToolEffect, ToolSpec
from ..domain.values import JsonObject, JsonValue, Vec3
from ..scene.gateway import SceneGateway
from .base import Tool

MAX_OPS_PER_BATCH = 64
MAX_SNAPSHOT_PRIMS = 1000
MAX_SNAPSHOT_DEPTH = 32
MAX_FIND_LIMIT = 500
MAX_AUDIT_RESULTS = 500
MAX_FILE_TEXT = 300
_VEC3_LEN = 3
_ESCAPED_CATEGORIES = frozenset({"Cc", "Cf", "Co", "Cs", "Zl", "Zp"})

_OP_NAMES = (
    "create_prim",
    "delete_prims",
    "set_transform",
    "set_attribute",
    "bind_material",
    "group_prims",
    "move_prim",
)

_VEC3_SCHEMA: JsonObject = {
    "type": "array",
    "items": {"type": "number"},
    "minItems": 3,
    "maxItems": 3,
}

_SNAPSHOT_SCHEMA: JsonObject = {
    "type": "object",
    "properties": {
        "root": {"type": "string", "description": "Prim path to start from. Default '/'."},
        "max_prims": {"type": "integer", "minimum": 1, "maximum": MAX_SNAPSHOT_PRIMS},
        "max_depth": {"type": "integer", "minimum": 1, "maximum": MAX_SNAPSHOT_DEPTH},
    },
    "additionalProperties": False,
}

_DESCRIBE_SCHEMA: JsonObject = {
    "type": "object",
    "properties": {"path": {"type": "string", "description": "Absolute prim path, e.g. /World/Cube."}},
    "required": ["path"],
    "additionalProperties": False,
}

_FIND_SCHEMA: JsonObject = {
    "type": "object",
    "properties": {
        "root": {"type": "string", "description": "Prim path to search under. Default '/'."},
        "type_name": {"type": "string", "description": "USD type name, e.g. Mesh or Xform."},
        "name_contains": {"type": "string", "description": "Case-insensitive substring of the prim name."},
        "limit": {"type": "integer", "minimum": 1, "maximum": MAX_FIND_LIMIT},
    },
    "additionalProperties": False,
}

_AUDIT_SCHEMA: JsonObject = {
    "type": "object",
    "properties": {
        "max_results": {
            "type": "integer",
            "minimum": 1,
            "maximum": MAX_AUDIT_RESULTS,
            "description": "Most missing asset paths to list. Default 100.",
        }
    },
    "additionalProperties": False,
}

_NO_ARGUMENTS_SCHEMA: JsonObject = {"type": "object", "properties": {}, "additionalProperties": False}

_APPLY_SCHEMA: JsonObject = {
    "type": "object",
    "properties": {
        "ops": {
            "type": "array",
            "minItems": 1,
            "maxItems": MAX_OPS_PER_BATCH,
            "items": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": list(_OP_NAMES)},
                    "path": {"type": "string"},
                    "paths": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    "prim_type": {"type": "string"},
                    "translate": _VEC3_SCHEMA,
                    "rotate_xyz_deg": _VEC3_SCHEMA,
                    "scale": _VEC3_SCHEMA,
                    "name": {"type": "string"},
                    "value": {
                        "description": "bool, number, string or array of numbers",
                        "type": ["boolean", "number", "string", "array"],
                        "items": {"type": "number"},
                    },
                    "material_path": {"type": "string"},
                    "new_path": {"type": "string"},
                },
                "required": ["op"],
            },
        }
    },
    "required": ["ops"],
    "additionalProperties": False,
}

_APPLY_DESCRIPTION = (
    "Change the USD stage with a batch of typed operations, applied in order, all or "
    "nothing, as one undo step. The user approves each batch. Operations: "
    "create_prim {path, prim_type}; delete_prims {paths}; "
    "set_transform {path, translate?, rotate_xyz_deg?, scale?} (local, XYZ Euler degrees); "
    "set_attribute {path, name, value}; bind_material {path, material_path}; "
    "group_prims {paths} (new Xform group); move_prim {path, new_path}. "
    "Paths are absolute, e.g. /World/Cube."
)


def make_scene_tools(scene: SceneGateway) -> tuple[Tool, ...]:
    """Build the scene tool set over ``scene``.

    READ: ``scene_snapshot``, ``describe_prim``, ``find_prims``, ``audit_missing_assets``,
    ``get_layer_stack``.
    WRITE: ``apply_scene_ops`` (one batch of typed ops, one undo step).
    """
    return (
        _SnapshotTool(scene),
        _DescribePrimTool(scene),
        _FindPrimsTool(scene),
        _AuditMissingAssetsTool(scene),
        _LayerStackTool(scene),
        _ApplySceneOpsTool(scene),
    )


# --------------------------------------------------------------------------- formatting


def format_snapshot(snapshot: SceneSnapshot) -> str:
    """Render a snapshot as compact text for the model, one prim per line."""
    lines = [
        f"root_layer: {snapshot.root_layer}",
        f"up_axis: {snapshot.up_axis}; meters_per_unit: {snapshot.meters_per_unit:g}; "
        f"default_prim: {snapshot.default_prim or '-'}",
    ]
    if snapshot.selection:
        lines.append("selection: " + ", ".join(snapshot.selection))
    lines.append("prims (path | type | children | translate):")
    for prim in snapshot.prims:
        row = f"{prim.path} | {prim.type_name or '-'} | {prim.child_count}"
        if prim.translate is not None:
            row += " | " + _format_vec(prim.translate)
        lines.append(row)
    if not snapshot.prims:
        lines.append("(no prims)")
    if snapshot.truncated:
        lines.append("[truncated: limits reached; use find_prims, or scene_snapshot with a deeper root]")
    return "\n".join(lines)


def _format_prim_detail(detail: PrimDetail) -> str:
    lines = [f"path: {detail.path}", f"type: {detail.type_name or '-'}"]
    lines.append(f"material_binding: {detail.material_binding or '-'}")
    bbox = detail.world_bbox
    lines.append(
        f"world_bbox: min={_format_vec(bbox[0])} max={_format_vec(bbox[1])}" if bbox else "world_bbox: -"
    )
    lines.append(f"children ({len(detail.children)}): " + (", ".join(detail.children) or "-"))
    lines.append(f"attributes ({len(detail.attributes)}):")
    lines.extend(f"  {a.name} ({a.type_name}) = {a.value_repr}" for a in detail.attributes)
    return "\n".join(lines)


def quote_file_text(text: str, limit: int = MAX_FILE_TEXT) -> str:
    """Return text read from a scene file as one JSON string, cut at ``limit`` characters.

    Besides JSON's own escapes, every control, format, private-use, surrogate, line or
    paragraph separator character (Unicode categories Cc, Cf, Co, Cs, Zl, Zp) is written
    as a ``\\uXXXX`` escape, so the text can neither break the line nor hide or reorder
    what is around it (bidirectional overrides, zero-width characters).
    """
    cut = text if len(text) <= limit else text[: limit - 1] + "…"
    return "".join(_json_escape(char) for char in json.dumps(cut, ensure_ascii=False))


def _json_escape(char: str) -> str:
    if unicodedata.category(char) not in _ESCAPED_CATEGORIES:
        return char
    data = char.encode("utf-16-be", "surrogatepass")
    return "".join(f"\\u{int.from_bytes(data[i : i + 2], 'big'):04x}" for i in range(0, len(data), 2))


_STOP_TEXT = {
    AuditStop.MAX_MISSING: "after {missing} missing paths",
    AuditStop.MAX_SPECS: "after reading {specs} specs",
    AuditStop.MAX_PATHS: "after resolving {paths} distinct paths",
    AuditStop.TIME_BUDGET: "at its time budget",
}


def format_missing_assets(report: MissingAssetsReport) -> str:
    """Render an asset audit for the model, grouped by the layer that authors each path."""
    count = f"{len(report.missing)}{'+' if report.truncated else ''}"
    lines = [
        f"scanned {report.layers_scanned} of {report.layers_total} layer(s), {report.specs_checked} "
        f"spec(s), {report.paths_checked} distinct asset path(s); {count} do not resolve"
    ]
    by_layer: dict[str, list[MissingAsset]] = {}
    for missing in report.missing:
        by_layer.setdefault(missing.layer, []).append(missing)
    for layer, entries in by_layer.items():
        lines.append(f"layer {quote_file_text(layer)}:")
        lines.extend(
            f"  {entry.kind} {quote_file_text(entry.asset_path)}"
            + (f" at {quote_file_text(entry.spec_path)}" if entry.spec_path else "")
            for entry in entries
        )
    if report.modules_skipped:
        lines.append(
            f"[{report.modules_skipped} material module path(s) (info:*:sourceAsset search paths such "
            "as OmniPBR.mdl) not checked: the renderer finds them on its own module search paths.]"
        )
    if report.stopped is not None:
        where = _STOP_TEXT[report.stopped].format(
            missing=len(report.missing), specs=report.specs_checked, paths=report.paths_checked
        )
        advice = (
            f"Call again with a larger max_results (up to {MAX_AUDIT_RESULTS})."
            if report.stopped is AuditStop.MAX_MISSING
            else "The stage is too large to audit in one call; the rest was not checked."
        )
        lines.append(
            f"[truncated: the audit stopped {where} ({report.stopped}); the last layer was scanned "
            f"only in part and later layers not at all. {advice}]"
        )
    return "\n".join(lines)


def format_layer_stack(report: LayerStackReport) -> str:
    """Render a layer stack for the model, strongest layer first, sublayers indented."""
    lines = [
        f"edit_target: {quote_file_text(report.edit_target)}",
        "layers, strongest first (* = edit target; sublayers indented under their parent):",
    ]
    lines.extend(_format_layer(layer) for layer in report.layers)
    if report.truncated:
        lines.append(f"[truncated: only the first {len(report.layers)} layers are listed]")
    return "\n".join(lines)


def _format_layer(layer: LayerInfo) -> str:
    flags = [
        label
        for label, on in (
            ("session", layer.session),
            ("anonymous", layer.anonymous),
            ("dirty: unsaved changes", layer.dirty),
            ("muted", layer.muted),
            ("missing: could not be opened", layer.missing),
        )
        if on
    ]
    marker = "* " if layer.edit_target else "  "
    suffix = f" [{', '.join(flags)}]" if flags else ""
    return f"{marker}{'  ' * layer.depth}{quote_file_text(layer.identifier)}{suffix}"


def _format_vec(vec: Sequence[float]) -> str:
    return "(" + ", ".join(f"{v:g}" for v in vec) + ")"


def describe_op(op: SceneOp) -> str:  # noqa: PLR0911 - one return per SceneOp kind
    """Return a one-line, human-readable form of ``op`` for the approval dialog."""
    match op:
        case CreatePrim():
            return f"create_prim {op.path} ({op.prim_type})"
        case DeletePrims():
            return "delete_prims " + ", ".join(op.paths)
        case SetTransform():
            parts = [
                f"{label}={_format_vec(v)}"
                for label, v in (
                    ("translate", op.translate),
                    ("rotate_xyz_deg", op.rotate_xyz_deg),
                    ("scale", op.scale),
                )
                if v is not None
            ]
            return f"set_transform {op.path} " + " ".join(parts)
        case SetAttribute():
            return f"set_attribute {op.path}.{op.name} = {op.value!r}"
        case BindMaterial():
            return f"bind_material {op.path} <- {op.material_path}"
        case GroupPrims():
            return "group_prims " + ", ".join(op.paths)
        case MovePrim():
            return f"move_prim {op.path} -> {op.new_path}"


# --------------------------------------------------------------------------- argument parsing


def _check_keys(arguments: JsonObject, allowed: frozenset[str], where: str) -> None:
    unknown = sorted(set(arguments) - allowed)
    if unknown:
        raise ToolArgumentError(f"{where}: unknown field(s) {', '.join(unknown)}")


def _req_str(obj: JsonObject, key: str, where: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value:
        raise ToolArgumentError(f"{where}: '{key}' must be a non-empty string")
    return value


def _opt_str(obj: JsonObject, key: str, where: str) -> str | None:
    value = obj.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ToolArgumentError(f"{where}: '{key}' must be a string")
    return value


def _opt_int(obj: JsonObject, key: str, where: str, low: int, high: int) -> int | None:
    value = obj.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ToolArgumentError(f"{where}: '{key}' must be an integer from {low} to {high}")
    return value


def _number(value: JsonValue, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ToolArgumentError(f"{where}: expected a finite number, got {json.dumps(value)}")
    return float(value)


def _opt_vec3(obj: JsonObject, key: str, where: str) -> Vec3 | None:
    value = obj.get(key)
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != _VEC3_LEN:
        raise ToolArgumentError(f"{where}: '{key}' must be an array of 3 numbers")
    x, y, z = (_number(v, f"{where}.{key}") for v in value)
    return (x, y, z)


def _paths(obj: JsonObject, where: str) -> tuple[str, ...]:
    value = obj.get("paths")
    if not isinstance(value, list) or not value:
        raise ToolArgumentError(f"{where}: 'paths' must be a non-empty array of strings")
    paths: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ToolArgumentError(f"{where}: 'paths' must be a non-empty array of strings")
        paths.append(item)
    return tuple(paths)


def _attr_value(obj: JsonObject, where: str) -> AttrValue:
    if "value" not in obj:
        raise ToolArgumentError(f"{where}: 'value' is required")
    value = obj["value"]
    if isinstance(value, bool | str | int):  # bool before the number check: True is an int
        return value
    if isinstance(value, float):
        return _number(value, f"{where}.value")
    if isinstance(value, list) and value:
        return tuple(_number(v, f"{where}.value") for v in value)
    raise ToolArgumentError(f"{where}: 'value' must be a bool, number, string or non-empty number array")


_OP_FIELDS: dict[str, frozenset[str]] = {
    "create_prim": frozenset({"op", "path", "prim_type"}),
    "delete_prims": frozenset({"op", "paths"}),
    "set_transform": frozenset({"op", "path", "translate", "rotate_xyz_deg", "scale"}),
    "set_attribute": frozenset({"op", "path", "name", "value"}),
    "bind_material": frozenset({"op", "path", "material_path"}),
    "group_prims": frozenset({"op", "paths"}),
    "move_prim": frozenset({"op", "path", "new_path"}),
}

_OP_BUILDERS: dict[str, Callable[[JsonObject, str], SceneOp]] = {
    "create_prim": lambda o, w: CreatePrim(_req_str(o, "path", w), _req_str(o, "prim_type", w)),
    "delete_prims": lambda o, w: DeletePrims(_paths(o, w)),
    "set_transform": lambda o, w: SetTransform(
        _req_str(o, "path", w),
        translate=_opt_vec3(o, "translate", w),
        rotate_xyz_deg=_opt_vec3(o, "rotate_xyz_deg", w),
        scale=_opt_vec3(o, "scale", w),
    ),
    "set_attribute": lambda o, w: SetAttribute(
        _req_str(o, "path", w), _req_str(o, "name", w), _attr_value(o, w)
    ),
    "bind_material": lambda o, w: BindMaterial(_req_str(o, "path", w), _req_str(o, "material_path", w)),
    "group_prims": lambda o, w: GroupPrims(_paths(o, w)),
    "move_prim": lambda o, w: MovePrim(_req_str(o, "path", w), _req_str(o, "new_path", w)),
}


def parse_scene_ops(arguments: JsonObject) -> tuple[SceneOp, ...]:
    """Map ``{"ops": [{"op": ...}, ...]}`` to validated ``SceneOp`` values.

    Raises:
        ToolArgumentError: a field is missing, unknown, of the wrong type, or
            rejected by the op constructor. The message names the op index.
    """
    _check_keys(arguments, frozenset({"ops"}), "apply_scene_ops")
    raw_ops = arguments.get("ops")
    if not isinstance(raw_ops, list) or not raw_ops:
        raise ToolArgumentError("apply_scene_ops: 'ops' must be a non-empty array")
    if len(raw_ops) > MAX_OPS_PER_BATCH:
        raise ToolArgumentError(f"apply_scene_ops: at most {MAX_OPS_PER_BATCH} ops per batch")
    ops: list[SceneOp] = []
    for index, raw in enumerate(raw_ops):
        where = f"ops[{index}]"
        if not isinstance(raw, dict):
            raise ToolArgumentError(f"{where}: must be an object")
        kind = raw.get("op")
        if not isinstance(kind, str) or kind not in _OP_BUILDERS:
            raise ToolArgumentError(f"{where}: 'op' must be one of {', '.join(_OP_NAMES)}")
        _check_keys(raw, _OP_FIELDS[kind], where)
        try:
            ops.append(_OP_BUILDERS[kind](raw, where))
        except ValueError as exc:  # the domain constructors validate paths and fields
            raise ToolArgumentError(f"{where} ({kind}): {exc}") from exc
    return tuple(ops)


# --------------------------------------------------------------------------- tools


def _spec(name: str, description: str, schema: JsonObject, effect: ToolEffect) -> ToolSpec:
    return ToolSpec(name, description, json.dumps(schema, separators=(",", ":")), effect)


class _SceneTool(Tool):
    """Shared plumbing: a fixed spec over one gateway, scene errors mapped to tool errors."""

    _SPEC: ToolSpec

    def __init__(self, scene: SceneGateway) -> None:
        self._scene = scene

    @property
    def spec(self) -> ToolSpec:
        """See ``Tool.spec``."""
        return self._SPEC

    def preview(self, arguments: JsonObject) -> str:
        """See ``Tool.preview``."""
        return f"{self._SPEC.name} {json.dumps(arguments, sort_keys=True)}"

    async def run(self, arguments: JsonObject) -> str:
        """See ``Tool.run``. The gateway is synchronous and runs on the caller's thread."""
        try:
            return self._run(arguments)
        except SceneUnavailableError as exc:
            raise ToolExecutionError(f"no USD stage is available: {exc}") from exc
        except PrimNotFoundError as exc:
            raise ToolExecutionError(str(exc)) from exc

    def _run(self, arguments: JsonObject) -> str:
        raise NotImplementedError


class _SnapshotTool(_SceneTool):
    _SPEC = _spec(
        "scene_snapshot",
        "Return a bounded, depth-first list of prims (path, type, child count, translate) of the "
        "open USD stage, plus stage metadata and the current selection.",
        _SNAPSHOT_SCHEMA,
        ToolEffect.READ,
    )

    def _run(self, arguments: JsonObject) -> str:
        where = "scene_snapshot"
        _check_keys(arguments, frozenset({"root", "max_prims", "max_depth"}), where)
        defaults = SnapshotLimits()
        try:
            limits = SnapshotLimits(
                root=_opt_str(arguments, "root", where) or defaults.root,
                max_prims=_opt_int(arguments, "max_prims", where, 1, MAX_SNAPSHOT_PRIMS)
                or defaults.max_prims,
                max_depth=_opt_int(arguments, "max_depth", where, 1, MAX_SNAPSHOT_DEPTH)
                or defaults.max_depth,
            )
        except ValueError as exc:
            raise ToolArgumentError(f"{where}: {exc}") from exc
        return format_snapshot(self._scene.snapshot(limits))


class _DescribePrimTool(_SceneTool):
    _SPEC = _spec(
        "describe_prim",
        "Return the type, authored attributes, children, material binding and world-space "
        "bounding box (min/max) of one prim.",
        _DESCRIBE_SCHEMA,
        ToolEffect.READ,
    )

    def _run(self, arguments: JsonObject) -> str:
        _check_keys(arguments, frozenset({"path"}), "describe_prim")
        path = _req_str(arguments, "path", "describe_prim")
        if not path.startswith("/"):
            raise ToolArgumentError(f"describe_prim: not an absolute prim path: {path!r}")
        return _format_prim_detail(self._scene.describe_prim(path))


class _FindPrimsTool(_SceneTool):
    _SPEC = _spec(
        "find_prims",
        "Find prim paths by USD type and/or name substring, depth-first, under a root.",
        _FIND_SCHEMA,
        ToolEffect.READ,
    )

    def _run(self, arguments: JsonObject) -> str:
        where = "find_prims"
        _check_keys(arguments, frozenset({"root", "type_name", "name_contains", "limit"}), where)
        defaults = PrimQuery()
        try:
            query = PrimQuery(
                root=_opt_str(arguments, "root", where) or defaults.root,
                type_name=_opt_str(arguments, "type_name", where) or None,
                name_contains=_opt_str(arguments, "name_contains", where) or None,
                limit=_opt_int(arguments, "limit", where, 1, MAX_FIND_LIMIT) or defaults.limit,
            )
        except ValueError as exc:
            raise ToolArgumentError(f"{where}: {exc}") from exc
        paths = self._scene.find_prims(query)
        if not paths:
            return "no matching prims"
        suffix = f"\n[limit of {query.limit} reached]" if len(paths) >= query.limit else ""
        return f"{len(paths)} prim(s):\n" + "\n".join(paths) + suffix


class _AuditMissingAssetsTool(_SceneTool):
    _SPEC = _spec(
        "audit_missing_assets",
        "List asset paths in the open USD stage that do not resolve: sublayers, references, "
        "payloads and asset-valued attributes such as textures, each with the layer and the prim "
        "or attribute that authors it. Scans every layer the stage uses, unselected variants "
        "included; muted layers and payloads that are not loaded are not scanned. Material "
        "modules found on the renderer's search paths (info:*:sourceAsset such as OmniPBR.mdl) "
        "are not checked. The audit has a small time and work budget, so on a large stage it "
        "covers only part of it and says so. Read-only.",
        _AUDIT_SCHEMA,
        ToolEffect.READ,
    )

    def _run(self, arguments: JsonObject) -> str:
        where = "audit_missing_assets"
        _check_keys(arguments, frozenset({"max_results"}), where)
        max_results = _opt_int(arguments, "max_results", where, 1, MAX_AUDIT_RESULTS)
        limits = AssetAuditLimits(max_results) if max_results is not None else AssetAuditLimits()
        return format_missing_assets(self._scene.audit_missing_assets(limits))


class _LayerStackTool(_SceneTool):
    _SPEC = _spec(
        "get_layer_stack",
        "Return the layer stack of the open USD stage in strength order (strongest first): the "
        "session layer and its sublayers, then the root layer and its sublayers, with anonymous, "
        "dirty (unsaved), muted and missing flags, and which layer is the edit target (where "
        "changes are written). Read-only.",
        _NO_ARGUMENTS_SCHEMA,
        ToolEffect.READ,
    )

    def _run(self, arguments: JsonObject) -> str:
        _check_keys(arguments, frozenset(), "get_layer_stack")
        return format_layer_stack(self._scene.layer_stack())


class _ApplySceneOpsTool(_SceneTool):
    _SPEC = _spec("apply_scene_ops", _APPLY_DESCRIPTION, _APPLY_SCHEMA, ToolEffect.WRITE)

    def preview(self, arguments: JsonObject) -> str:
        """List the ops one per line, after full validation."""
        ops = parse_scene_ops(arguments)
        lines = [f"{len(ops)} scene op(s), applied all or nothing as one undo step:"]
        lines.extend(f"{i + 1}. {describe_op(op)}" for i, op in enumerate(ops))
        return "\n".join(lines)

    def _run(self, arguments: JsonObject) -> str:
        ops = parse_scene_ops(arguments)
        try:
            result = self._scene.apply(ops)
        except SceneApplyError as exc:
            in_range = 0 <= exc.failed_index < len(ops)
            label = describe_op(ops[exc.failed_index]) if in_range else "unknown op"
            if exc.rolled_back:
                state = "the ops before it were rolled back, so the stage is unchanged"
            else:
                state = "the rollback FAILED, so the stage may be partly changed; ask the user to check it"
            raise ToolExecutionError(
                f"op #{exc.failed_index} ({label}) failed: {exc.reason}; {state}"
            ) from exc
        text = f"applied {result.applied} op(s) as one undo step"
        if result.created_paths:
            text += "; created: " + ", ".join(result.created_paths)
        return text
