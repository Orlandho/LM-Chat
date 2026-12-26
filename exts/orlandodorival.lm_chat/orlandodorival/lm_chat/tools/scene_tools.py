# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Typed scene tools: the main path for scene changes.

READ tools (``scene_snapshot``, ``describe_prim``, ``find_prims``,
``audit_missing_assets``, ``get_layer_stack``) never ask for approval. The WRITE tools
``apply_scene_ops`` and ``apply_motion_ops`` take one batch of typed operations each, which
the gateway applies all or nothing as one undo step. The first one builds the scene, and the
second one makes it move. ``scene_ops`` reads the operations of both. Every op is validated by
its domain constructor before anything touches the stage, so ``preview`` (shown in the approval
dialog) and ``run`` see exactly the same batch.

Scene text (prim names, attribute values, asset paths, layer identifiers) comes from
the stage and its files and may carry text aimed at the model. These tools report it
as data; the control against prompt injection is the approval of WRITE and EXTERNAL
calls, not this formatting. Free-form file text in the asset and layer tools (asset
paths, layer identifiers, spec paths) is quoted, cut at ``MAX_FILE_TEXT`` characters
and has its line breaks and hidden characters (``_text.HIDDEN_RANGES``) escaped
(``quote_file_text``), so it cannot add lines to the output.

Owner: work piece (c), agent and tools.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence

from ..domain.errors import (
    PrimNotFoundError,
    SceneApplyError,
    SceneError,
    SceneUnavailableError,
    SceneUnsupportedError,
    ToolArgumentError,
    ToolExecutionError,
)
from ..domain.scene import (
    AXES,
    ApplyResult,
    AssetAuditLimits,
    AuditStop,
    DeletePrims,
    JointKind,
    LayerInfo,
    LayerStackReport,
    MissingAsset,
    MissingAssetsReport,
    PhysicsBody,
    PrimDetail,
    PrimQuery,
    SceneOp,
    SceneSnapshot,
    SnapshotLimits,
    UncheckedAsset,
    UncheckedReason,
    ValuesBefore,
)
from ..domain.tools import ToolEffect, ToolSpec
from ..domain.values import JsonObject
from ..scene.gateway import SceneGateway
from ._text import reveal_hidden
from .base import Tool
from .scene_ops import (
    ACTION,
    ATTRIBUTE,
    MAX_OPS_PER_BATCH,
    MOTION_ACTIONS,
    MOTION_TOOL,
    SCENE_ACTIONS,
    SCENE_TOOL,
    check_keys,
    clean_fault,
    clean_op,
    describe_change,
    describe_op,
    hint_for,
    json_escaped,
    must_ask_reasons,
    opt_int,
    opt_str,
    parse_scene_ops,
    req_str,
)

_LOG = logging.getLogger(__name__)

MAX_SNAPSHOT_PRIMS = 1000
MAX_SNAPSHOT_DEPTH = 32
MAX_FIND_LIMIT = 500
MAX_AUDIT_RESULTS = 500
MAX_FILE_TEXT = 300

_VEC3_SCHEMA: JsonObject = {
    "type": "array",
    "items": {"type": "number"},
    "minItems": 3,
    "maxItems": 3,
}

_VALUE_SCHEMA: JsonObject = {
    "description": "bool, number, string or array of numbers",
    "type": ["boolean", "number", "string", "array"],
    "items": {"type": "number"},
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
                    ACTION: {"type": "string", "enum": list(SCENE_ACTIONS)},
                    "path": {"type": "string"},
                    "paths": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    "prim_type": {"type": "string"},
                    "translate": _VEC3_SCHEMA,
                    "rotate_xyz_deg": _VEC3_SCHEMA,
                    "scale": _VEC3_SCHEMA,
                    ATTRIBUTE: {"type": "string"},
                    "value": _VALUE_SCHEMA,
                    "material_path": {"type": "string"},
                    "new_path": {"type": "string"},
                },
                "required": [ACTION],
            },
        }
    },
    "required": ["ops"],
    "additionalProperties": False,
}

_MOTION_SCHEMA: JsonObject = {
    "type": "object",
    "properties": {
        "ops": {
            "type": "array",
            "minItems": 1,
            "maxItems": MAX_OPS_PER_BATCH,
            "items": {
                "type": "object",
                "properties": {
                    ACTION: {"type": "string", "enum": list(MOTION_ACTIONS)},
                    "path": {"type": "string"},
                    "body": {"type": "string", "enum": [body.value for body in PhysicsBody]},
                    "mass": {"type": "number", "description": "Kilograms."},
                    "friction": {"type": "number"},
                    "bounce": {"type": "number", "description": "0 to 1."},
                    ATTRIBUTE: {
                        "type": "string",
                        "description": "translate, rotate_xyz_deg, scale or an attribute name",
                    },
                    "keys": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"time": {"type": "number"}, "value": _VALUE_SCHEMA},
                            "required": ["time", "value"],
                        },
                    },
                    "watch": {"type": "string", "description": "Path of the prim that comes near."},
                    "distance": {"type": "number"},
                    "value": _VALUE_SCHEMA,
                    "near": {"type": "string", "description": "Path of another prim to come near to."},
                    "key": {"type": "string", "description": "A letter, a digit or an arrow such as UP."},
                    "click": {"type": "string", "description": "Path of the prim to click."},
                    "follow": {"type": "string", "description": "Path of another prim that reacts."},
                    "seconds": {"type": "number"},
                    "joint": {"type": "string", "enum": [kind.value for kind in JointKind]},
                    "body0": {"type": "string", "description": "Path. Without it: the world."},
                    "body1": {"type": "string", "description": "Path of the body that moves."},
                    "axis": {"type": "string", "enum": list(AXES)},
                    "anchor": _VEC3_SCHEMA,
                    "lower": {"type": "number"},
                    "upper": {"type": "number"},
                    "motor_speed": {"type": "number"},
                    "motor_target": {"type": "number"},
                },
                "required": [ACTION],
            },
        }
    },
    "required": ["ops"],
    "additionalProperties": False,
}

_MOTION_DESCRIPTION = (
    "Make prims that exist move, fall, collide and react while the scene plays. One batch of typed "
    "operations, all or nothing, one undo step, approved by the user. Operations: "
    "set_physics {path, body, mass?, friction?, bounce?}: body dynamic falls and is pushed, static holds "
    "others (every floor, wall and ramp needs it), kinematic is moved by animate or react and pushes others, "
    "none takes physics off; gravity is added by itself. "
    f"animate {{path, {ATTRIBUTE}, keys: [{{time, value}}]}}: {ATTRIBUTE} is translate, rotate_xyz_deg, "
    "scale or an attribute, time is in seconds. "
    f"react {{path, {ATTRIBUTE}, value, seconds?, and one trigger}}: {ATTRIBUTE} of path goes to value, and "
    "back later. value is where it ends, not how far: a door at [5,0,0] that rises 3 goes to [5,0,3]. "
    "Triggers: watch with distance (while the prim watch is that near to path, or to near), key (each press "
    "of that key, such as E), click (each click on that prim), follow (while that prim has reacted). "
    "add_joint {path, joint, body1, body0?, axis?, anchor?, lower?, upper?, motor_speed? or motor_target?}: "
    "joint is fixed, hinge, slider or ball; body1 is dynamic already; anchor is the point in the world that "
    "it turns about, for a door its edge; limits and motor count from how it is now, a hinge in degrees. "
    "set_length {seconds}: how long the scene is; keys and physics make it longer by themselves. "
    'Example: {"ops":[{"action":"set_physics","path":"/World/Ball","body":"dynamic"},'
    '{"action":"set_physics","path":"/World/Floor","body":"static"},'
    '{"action":"animate","path":"/World/Fan","name":"rotate_xyz_deg",'
    '"keys":[{"time":0,"value":[0,0,0]},{"time":4,"value":[0,0,360]}]}]}'
)

_APPLY_DESCRIPTION = (
    "Change the USD stage with a batch of typed operations, applied in order, all or "
    "nothing, as one undo step. The user approves each batch. Operations: "
    "create_prim {path, prim_type}; delete_prims {paths}; "
    "set_transform {path, translate?, rotate_xyz_deg?, scale?} (local, XYZ Euler degrees); "
    f"set_attribute {{path, {ATTRIBUTE}, value}}; "
    "bind_material {path, material_path}; "
    "group_prims {paths} (new Xform group); move_prim {path, new_path}. "
    "Paths are absolute, e.g. /World/Cube. A new Cube, Sphere, Cylinder or Cone is 2 units wide and high, "
    "around its center."
)


def make_scene_tools(scene: SceneGateway) -> tuple[Tool, ...]:
    """Build the scene tool set over ``scene``.

    READ: ``scene_snapshot``, ``describe_prim``, ``find_prims``, ``audit_missing_assets``,
    ``get_layer_stack``.
    WRITE: ``apply_scene_ops`` and ``apply_motion_ops`` (one batch of typed ops, one undo step).
    """
    return (
        _SnapshotTool(scene),
        _DescribePrimTool(scene),
        _FindPrimsTool(scene),
        _AuditMissingAssetsTool(scene),
        _LayerStackTool(scene),
        _ApplySceneOpsTool(scene),
        _ApplyMotionOpsTool(scene),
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
    lines.extend(map(clean_fault, detail.motion))  # a fault in it can quote any text of the file
    lines.append(f"attributes ({len(detail.attributes)}):")
    lines.extend(f"  {a.name} ({a.type_name}) = {a.value_repr}" for a in detail.attributes)
    return "\n".join(lines)


def quote_file_text(text: str, limit: int = MAX_FILE_TEXT) -> str:
    """Return text read from a scene file as one quoted line, cut at ``limit`` characters.

    JSON escapes quotes, backslashes and line breaks; ``reveal_hidden`` escapes the
    other hidden characters (line separators, bidirectional overrides, zero-width
    characters). The cut comes first, so an escape is never split.
    """
    cut = text if len(text) <= limit else text[: limit - 1] + "…"
    return reveal_hidden(json.dumps(cut, ensure_ascii=False))


_STOP_TEXT = {
    AuditStop.MAX_MISSING: "after {missing} missing paths",
    AuditStop.MAX_SPECS: "after reading {specs} specs",
    AuditStop.MAX_PATHS: "after resolving {paths} distinct paths",
    AuditStop.TIME_BUDGET: "at its time budget",
}


_STOP_ADVICE = {
    AuditStop.MAX_MISSING: f"Call again with a larger max_results (up to {MAX_AUDIT_RESULTS}).",
    AuditStop.MAX_SPECS: "This is a fixed work limit, so calling again gives the same result.",
    AuditStop.MAX_PATHS: "This is a fixed work limit, so calling again gives the same result.",
    AuditStop.TIME_BUDGET: "The stage may be large, or its files slow to look up.",
}

_UNCHECKED_TEXT = {
    UncheckedReason.NETWORK: (
        "path(s) not checked (network): they lead to another machine, which this tool never contacts, "
        "so they may or may not exist"
    ),
    UncheckedReason.EXPRESSION: (
        "variable expression(s) not checked: they cannot be evaluated here, so the files they name may or "
        "may not exist"
    ),
}


def format_missing_assets(report: MissingAssetsReport) -> str:
    """Render an asset audit for the model, grouped by the layer that authors each path.

    The notes on what was not checked come before the list, because the callers cut long
    results at the end.
    """
    count = f"{len(report.missing)}{'+' if report.truncated else ''}"
    lines = [
        f"scanned {report.layers_scanned} of {report.layers_total} layer(s), {report.specs_checked} "
        f"spec(s), {report.paths_checked} distinct asset path(s); {count} do not resolve"
        + (f", {report.unchecked} not checked" if report.unchecked else "")
        + " (asset paths in metadata, such as customData, are never checked)"
    ]
    if not report.missing and not report.complete:
        lines.append("[incomplete: no missing path was found, but not everything was checked.]")
    lines.extend(_audit_notes(report))
    by_layer: dict[str, list[MissingAsset]] = {}
    for missing in report.missing:
        by_layer.setdefault(missing.layer, []).append(missing)
    for layer, entries in by_layer.items():
        lines.append(f"layer {quote_file_text(layer)}:")
        lines.extend(f"  {_format_asset(entry)}" for entry in entries)
    return "\n".join(lines)


def _audit_notes(report: MissingAssetsReport) -> list[str]:
    """What the audit did not check, and why, with a few examples of each kind."""
    notes: list[str] = []
    if report.stopped is not None:
        where = _STOP_TEXT[report.stopped].format(
            missing=len(report.missing), specs=report.specs_checked, paths=report.paths_checked
        )
        notes.append(
            f"[truncated: the audit stopped {where} ({report.stopped}); the last layer was scanned "
            f"only in part and later layers not at all. {_STOP_ADVICE[report.stopped]}]"
        )
    for reason, count in (
        (UncheckedReason.NETWORK, report.network_unchecked),
        (UncheckedReason.EXPRESSION, report.expressions_unchecked),
    ):
        if count:
            notes.append(f"[{count} {_UNCHECKED_TEXT[reason]}. Examples:")
            notes.extend(
                f"  {_format_asset(example)} in layer {quote_file_text(example.layer)}"
                for example in report.unchecked_examples
                if example.reason is reason
            )
            notes[-1] += "]"
    if report.modules_skipped:
        notes.append(
            f"[{report.modules_skipped} material module path(s) (info:*:sourceAsset search paths such "
            "as OmniPBR.mdl) not checked: the renderer finds them on its own module search paths.]"
        )
    if report.layers_muted:
        notes.append(f"[{report.layers_muted} muted layer(s) not scanned.]")
    if report.layers_not_open:
        notes.append(
            f"[{report.layers_not_open} file(s) exist but were not scanned, because the stage has not "
            "opened them (unselected variant, unloaded payload or below an inactive prim): paths inside "
            "them may be missing.]"
        )
    if report.prims_with_clips:
        notes.append(f"[{report.prims_with_clips} prim(s) with value clips: the clip files are not checked.]")
    return notes


def _format_asset(asset: MissingAsset | UncheckedAsset) -> str:
    where = f" at {quote_file_text(asset.spec_path)}" if asset.spec_path else ""
    return f"{asset.kind} {quote_file_text(asset.asset_path)}{where}"


def format_layer_stack(report: LayerStackReport) -> str:
    """Render a layer stack for the model, strongest layer first, sublayers indented."""
    if report.edit_target is None:
        target = "none (the layer that was the edit target is no longer open)"
    else:
        target = quote_file_text(report.edit_target)
    lines = [f"edit_target: {target}"]
    if report.truncated:
        lines.append(f"[truncated: only the first {len(report.layers)} layers are listed]")
    lines.append("layers, strongest first (* = edit target; sublayers indented under their parent):")
    lines.extend(_format_layer(layer) for layer in report.layers)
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
            raise ToolExecutionError(clean_fault(f"no USD stage is available: {exc}")) from exc
        except (PrimNotFoundError, SceneUnsupportedError) as exc:
            raise ToolExecutionError(clean_fault(str(exc))) from exc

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
        check_keys(arguments, frozenset({"root", "max_prims", "max_depth"}), where)
        defaults = SnapshotLimits()
        try:
            limits = SnapshotLimits(
                root=opt_str(arguments, "root", where) or defaults.root,
                max_prims=opt_int(arguments, "max_prims", where, 1, MAX_SNAPSHOT_PRIMS) or defaults.max_prims,
                max_depth=opt_int(arguments, "max_depth", where, 1, MAX_SNAPSHOT_DEPTH) or defaults.max_depth,
            )
        except ValueError as exc:
            raise ToolArgumentError(clean_fault(f"{where}: {exc}")) from exc
        return format_snapshot(self._scene.snapshot(limits))


class _DescribePrimTool(_SceneTool):
    _SPEC = _spec(
        "describe_prim",
        "Return the type, authored attributes, children, material binding and world-space "
        "bounding box (min/max) of one prim, and what makes it move: physics, joints, keys, reactions.",
        _DESCRIBE_SCHEMA,
        ToolEffect.READ,
    )

    def _run(self, arguments: JsonObject) -> str:
        check_keys(arguments, frozenset({"path"}), "describe_prim")
        path = req_str(arguments, "path", "describe_prim")
        if not path.startswith("/"):
            raise ToolArgumentError(clean_fault(f"describe_prim: not an absolute prim path: {path!r}"))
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
        check_keys(arguments, frozenset({"root", "type_name", "name_contains", "limit"}), where)
        defaults = PrimQuery()
        try:
            query = PrimQuery(
                root=opt_str(arguments, "root", where) or defaults.root,
                type_name=opt_str(arguments, "type_name", where) or None,
                name_contains=opt_str(arguments, "name_contains", where) or None,
                limit=opt_int(arguments, "limit", where, 1, MAX_FIND_LIMIT) or defaults.limit,
            )
        except ValueError as exc:
            raise ToolArgumentError(clean_fault(f"{where}: {exc}")) from exc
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
        "or attribute that authors it. Scans every layer the stage has open and uses. It opens no "
        "file: the paths written in an unselected variant are checked, but not the paths inside the "
        "files they name, and the same goes for payloads that are not loaded and prims below an "
        "inactive one. "
        "Those files, muted layers and prims with value clips are only counted; asset paths in "
        "metadata are never checked. Counted as not checked, with a few examples: paths that lead "
        "to another machine (UNC paths, any scheme:// such as omniverse:// or https://, and paths "
        "relative to a layer there), because this tool never contacts one, and variable "
        "expressions it cannot evaluate. Material modules found on the renderer's search paths "
        "(info:*:sourceAsset such as OmniPBR.mdl) are only counted. The audit has a small time "
        "and work budget and says when it stopped early. Nothing is missing only if the report "
        "has no missing path and no note. Read-only.",
        _AUDIT_SCHEMA,
        ToolEffect.READ,
    )

    def _run(self, arguments: JsonObject) -> str:
        where = "audit_missing_assets"
        check_keys(arguments, frozenset({"max_results"}), where)
        max_results = opt_int(arguments, "max_results", where, 1, MAX_AUDIT_RESULTS)
        limits = AssetAuditLimits(max_results) if max_results is not None else AssetAuditLimits()
        return format_missing_assets(self._scene.audit_missing_assets(limits))


class _LayerStackTool(_SceneTool):
    _SPEC = _spec(
        "get_layer_stack",
        "Return the layer stack of the open USD stage in strength order (strongest first): the "
        "session layer and its sublayers, then the root layer and its sublayers, with anonymous, "
        "dirty (unsaved), muted and missing flags, and which layer is the edit target (where "
        "changes are written). Opens no layer and contacts no other machine. Read-only.",
        _NO_ARGUMENTS_SCHEMA,
        ToolEffect.READ,
    )

    def _run(self, arguments: JsonObject) -> str:
        check_keys(arguments, frozenset(), "get_layer_stack")
        return format_layer_stack(self._scene.layer_stack())


class _ApplyOpsTool(_SceneTool):
    """A tool that takes one batch of operations. The two that there are show the model other actions."""

    def preview(self, arguments: JsonObject) -> str:
        """List the ops one per line, after full validation.

        A prompt shows the first ones, and the user has to scroll for the others. So deletions among them are
        named at the top.
        """
        ops = self._ops(arguments)
        deletions = [str(number) for number, op in enumerate(ops, start=1) if isinstance(op, DeletePrims)]
        named = f" with deletions (op {', '.join(deletions)})" if 0 < len(deletions) < len(ops) else ""
        lines = [f"{len(ops)} scene op(s){named}, applied all or nothing as one undo step:"]
        lines.extend(f"{i + 1}. {describe_op(op)}" for i, op in enumerate(ops))
        return "\n".join(lines)

    def changes(self, arguments: JsonObject) -> tuple[str, ...]:
        """See ``Tool.changes``. A value that cannot be read is left out: the change is what counts."""
        ops = self._ops(arguments)
        before: Sequence[ValuesBefore] = ()
        try:
            before = self._scene.values_before(ops)
        except SceneError:  # no stage is open, for example: running it will say so
            pass
        except Exception:
            _LOG.warning("could not read the values that a change replaces", exc_info=True)
        if len(before) != len(ops):  # the gateway cannot tell
            return tuple(map(describe_change, ops))
        return tuple(map(describe_change, ops, before))

    def must_ask(self, arguments: JsonObject) -> str:
        """See ``Tool.must_ask``. Names the ops by their number in ``preview``."""
        found: dict[str, list[str]] = {}
        for number, op in enumerate(self._ops(arguments), start=1):
            for reason in must_ask_reasons(op):
                found.setdefault(reason, []).append(str(number))
        return "; ".join(f"it {reason} (op {', '.join(numbers)})" for reason, numbers in found.items())

    def _run(self, arguments: JsonObject) -> str:
        ops = self._ops(arguments)
        try:
            result = self._scene.apply(ops)
        except SceneApplyError as exc:
            raise ToolExecutionError(failed_batch(ops, exc)) from exc
        text = f"applied {result.applied} op(s) as one undo step"
        if result.created_paths:
            # A prim name can hold hidden characters, such as a Hangul filler, but no "<".
            text += "; created: " + json_escaped(", ".join(result.created_paths))
        if result.stale_layers:
            layers = [quote_file_text(layer) for layer in result.stale_layers]
            text += "; WARNING: these layers were not edited and still point to an old path: "
            text += _name_some(layers, result.stale_layer_count)
        if result.followers:
            text += "; WARNING: these prims reference a moved prim and may have moved with it: "
            text += json_escaped(_name_some(result.followers, result.follower_count))
        if result.nested_default_prim:
            text += f"; WARNING: the default prim is now {json_escaped(result.nested_default_prim)}, below "
            text += "another prim, where USD before 24.08 (such as in Kit 107.3.7) does not find it: there, "
            text += "a reference to this file must name the prim"
        return text + motion_text(result)

    def _ops(self, arguments: JsonObject) -> tuple[SceneOp, ...]:
        return parse_scene_ops(arguments, self._SPEC.name)


class _ApplySceneOpsTool(_ApplyOpsTool):
    _SPEC = _spec(SCENE_TOOL, _APPLY_DESCRIPTION, _APPLY_SCHEMA, ToolEffect.WRITE)


class _ApplyMotionOpsTool(_ApplyOpsTool):
    _SPEC = _spec(MOTION_TOOL, _MOTION_DESCRIPTION, _MOTION_SCHEMA, ToolEffect.WRITE)


def failed_batch(ops: Sequence[SceneOp], error: SceneApplyError) -> str:
    """Why a batch failed, and how the stage is now, for the model."""
    in_range = 0 <= error.failed_index < len(ops)
    # Cleaned apart, so that a long op cannot push out the reason or the state.
    label = clean_op(ops[error.failed_index]) if in_range else "unknown op"
    reason = clean_fault(error.reason)
    if error.rolled_back:
        state = "the ops before it were rolled back, so the stage is unchanged"
    else:
        state = "the rollback FAILED, so the stage may be partly changed; ask the user to check it"
    hint = hint_for(ops[error.failed_index], error.reason) if in_range else ""
    if hint:
        reason = f"{reason}; {hint}"
    return f"op #{error.failed_index} ({label}) failed: {reason}; {state}"


def motion_text(result: ApplyResult) -> str:
    """What a batch left ready to move, and what is missing. Empty if it made nothing move.

    A small model says that a scene is ready when it is not. This is what it can compare with (LMCHAT-144).
    """
    if not result.motion and not result.motion_warnings:
        return ""
    lines = ["", *(json_escaped(line) for line in result.motion)]
    lines.extend(f"WARNING: {json_escaped(line)}" for line in result.motion_warnings)
    if result.motion:
        lines.append("All of this counts only while the scene plays, and Stop puts everything back.")
    return "\n".join(lines)


def _name_some(names: Sequence[str], total: int) -> str:
    more = total - len(names)
    return ", ".join(names) + (f" and {more} more" if more > 0 else "")
