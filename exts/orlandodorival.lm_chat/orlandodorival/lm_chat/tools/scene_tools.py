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
paths, layer identifiers, spec paths) is quoted, cut at ``MAX_FILE_TEXT`` characters
and has its line breaks and hidden characters (``_text.HIDDEN_RANGES``) escaped
(``quote_file_text``), so it cannot add lines to the output.

Owner: work piece (c), agent and tools.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Callable, Sequence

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
    OldValue,
    PrimDetail,
    PrimQuery,
    SceneOp,
    SceneSnapshot,
    SetAttribute,
    SetTransform,
    SnapshotLimits,
    UncheckedAsset,
    UncheckedReason,
    ValuesBefore,
)
from ..domain.tools import ToolEffect, ToolSpec
from ..domain.values import JsonObject, JsonValue, Vec3
from ..scene.gateway import SceneGateway
from ..scene.host_names import names_host
from ._text import one_line, quote_line, reveal_hidden
from .base import Tool

_LOG = logging.getLogger(__name__)

MAX_OPS_PER_BATCH = 64
MAX_REPORTED_OPS = 8
_MAX_SHOWN_KEYS = 8
_MAX_SHOWN_KEY = 40
_MAX_FAULT = 800  # above the longest fault that quotes no path or value, so those are never cut
_PLAIN_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# The only characters that NFKC folds to "<" (see agent/untrusted.py).
_LESS_THAN_ESCAPES = str.maketrans(
    {char: f"\\u{ord(char):04x}" for char in "<\N{SMALL LESS-THAN SIGN}\N{FULLWIDTH LESS-THAN SIGN}"}
)
_SEND_OPS = (
    ". Nothing was applied: send {\"ops\": [...]}, with each operation as an object inside the 'ops' list."
)
MAX_SNAPSHOT_PRIMS = 1000
MAX_SNAPSHOT_DEPTH = 32
MAX_FIND_LIMIT = 500
MAX_AUDIT_RESULTS = 500
MAX_FILE_TEXT = 300
_VEC3_LEN = 3
# Field names of an op that the schema, the parser and the error texts share. The name of
# the operation must sort before every required field: some chat templates (gemma) sort the
# fields by name, and the model then skipped the ones that came before it.
_ACTION = "action"
_OLD_ACTION = "op"  # its name in old saved chats, which can teach it to the model
_ATTRIBUTE = "name"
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
                    _ACTION: {"type": "string", "enum": list(_OP_NAMES)},
                    "path": {"type": "string"},
                    "paths": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    "prim_type": {"type": "string"},
                    "translate": _VEC3_SCHEMA,
                    "rotate_xyz_deg": _VEC3_SCHEMA,
                    "scale": _VEC3_SCHEMA,
                    _ATTRIBUTE: {"type": "string"},
                    "value": {
                        "description": "bool, number, string or array of numbers",
                        "type": ["boolean", "number", "string", "array"],
                        "items": {"type": "number"},
                    },
                    "material_path": {"type": "string"},
                    "new_path": {"type": "string"},
                },
                "required": [_ACTION],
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
    f"set_attribute {{path, {_ATTRIBUTE}, value}}; "
    "bind_material {path, material_path}; "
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


def _exact_vec(vec: Sequence[float]) -> str:
    """Every digit of the numbers: ``_format_vec`` rounds, and the user approves what will be applied."""
    return "(" + ", ".join(repr(float(v)).removesuffix(".0") for v in vec) + ")"


def describe_op(op: SceneOp) -> str:
    """Return a one-line, human-readable form of ``op`` for the approval dialog.

    Hidden characters and line breaks in paths, names and values are shown as escapes, so
    an op cannot pass for another op of the list (LMCHAT-47).
    """
    return one_line(_op_text(op))


def _op_text(op: SceneOp) -> str:  # noqa: PLR0911 - one return per SceneOp kind
    match op:
        case CreatePrim():
            return f"create_prim {op.path} ({op.prim_type})"
        case DeletePrims():
            return "delete_prims " + ", ".join(op.paths)
        case SetTransform():
            parts = [
                f"{label}={_exact_vec(v)}"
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


# In ASCII, and not U+2192. Nobody has seen yet whether Omniverse's font has that one, and what a font lacks
# is drawn as "?". And between two texts in Hebrew or Arabic, a terminal that writes them from right to left
# turns this arrow around too, but not that one, which would point from the new value to the old one.
_BECOMES = "->"


def describe_change(op: SceneOp, before: ValuesBefore | None = None) -> str:
    """What ``op`` does, in words, for the question in which the user approves it.

    It has all that ``describe_op`` has. What happens comes before the paths, so a long one cannot push it out
    of sight. ``before`` is what the op takes the place of (``SceneGateway.values_before``), as far as that is
    known. Only that can be cut, and then it says so: the new values are whole.
    """
    return one_line(_change_text(op, before or {}))


def _change_text(op: SceneOp, before: ValuesBefore) -> str:  # noqa: PLR0911 - one return per SceneOp kind
    match op:
        case CreatePrim():
            return f"Create {op.path} ({op.prim_type})"
        case DeletePrims():
            return f"Delete, with everything inside: {', '.join(op.paths)}"
        case SetTransform():
            parts = [
                _replaced(label, before.get(field), _shown(v) + unit)
                for label, field, v, unit in (
                    ("translate", "translate", op.translate, ""),
                    ("rotate", "rotate_xyz_deg", op.rotate_xyz_deg, " degrees"),
                    ("scale", "scale", op.scale, ""),
                )
                if v is not None
            ]
            return f"Set {op.path}: {', '.join(parts)}{_what_is_missing(before)}"
        case SetAttribute():
            change = _replaced(op.name, before.get("value"), _shown(op.value))
            return f"Set {op.path}: {change}{_what_is_missing(before)}"
        case BindMaterial():
            material = before.get("material_path")
            if material is not None and isinstance(material.value, str):
                old = f"{material.value}{_cut_note(material)}"
                return f"Set {op.path}: material {old} {_BECOMES} {op.material_path}"
            own = " (it has none of its own now)" if material is not None else ""
            return f"Give {op.path} the material {op.material_path}{own}{_what_is_missing(before)}"
        case GroupPrims():
            return f"Group under a new Xform: {', '.join(op.paths)}"
        case MovePrim():
            return f"Move or rename {op.path} {_BECOMES} {op.new_path}{_what_is_missing(before)}"


def _replaced(label: str, old: OldValue | None, new: str) -> str:
    """``label`` with the value of now, if it is known, and the new one."""
    if old is None:
        return f"{label} to {new}"
    if old.value is None:
        return f"{label} to {new} (no value now)"
    return f"{label} {_shown(old.value, old)} {_BECOMES} {new}"


def _shown(value: AttrValue, cut: OldValue | None = None) -> str:
    """``value`` with every digit. A text is in quotes, so nothing in it passes for what comes after them."""
    if isinstance(value, str):
        return repr(value) + (_cut_note(cut) if cut else "")
    if not isinstance(value, tuple):
        return _digits(value)
    if not value:
        return "(empty)"
    more = f", ... {cut.length} numbers in all" if cut and cut.length else ""
    return f"({', '.join(map(_digits, value))}{more})"


def _cut_note(old: OldValue) -> str:
    return f"... (cut: {old.length} characters in all)" if old.length else ""


def _digits(number: float) -> str:
    """Every digit of ``number``, which can be True or False."""
    return repr(number).removesuffix(".0")


def _what_is_missing(before: ValuesBefore) -> str:
    if "path" in before:
        return " (there is no such prim now)"
    return " (there is no such attribute now)" if "name" in before else ""


# --------------------------------------------------------------------------- always ask

# Attributes of OmniGraph's Script Node that hold its code or choose it, in lower case, and the
# type of a node, which can turn one into a Script Node. The parts of a name are a cautious
# guess for other nodes: a false match only asks once more.
_CODE_ATTRIBUTES = frozenset({"inputs:script", "inputs:scriptpath", "inputs:usepath", "node:type"})
_CODE_NAME_PARTS = ("script", "code")
# "description" contains "script". Only as a word of its own: "nodeScriptIOName" contains it too.
_DESCRIPTION = re.compile(r"(?:(?<![A-Za-z])d|D)escriptions?(?![a-z])")
_CODE_REASON = "sets an attribute that may hold code or choose which code runs"
_HOST_REASON = "sets a value that names another machine"
_EXPRESSION_REASON = "sets a USD variable expression, which can stand for any path"


def _must_ask_reasons(op: SceneOp) -> list[str]:
    """Why ``op`` needs the user's own look: it can run code, or make USD contact another machine."""
    if not isinstance(op, SetAttribute):
        return []
    reasons: list[str] = []
    last = _DESCRIPTION.sub(" ", op.name.rpartition(":")[2]).casefold()
    if op.name.casefold() in _CODE_ATTRIBUTES or any(part in last for part in _CODE_NAME_PARTS):
        reasons.append(_CODE_REASON)
    if isinstance(op.value, str):
        if names_host(op.value):
            reasons.append(_HOST_REASON)
        if op.value.startswith("`"):
            reasons.append(_EXPRESSION_REASON)
    return reasons


# --------------------------------------------------------------------------- argument parsing


def _clean_fault(text: str) -> str:
    """``text`` on one line for an error message, which the model reads as trusted text.

    Faults quote what the model sent, and that can come from an injected instruction.
    Hidden characters and line breaks are shown as escapes, and so is ``<``, which could
    imitate a tag of the untrusted-data envelope. At most ``_MAX_FAULT`` characters are
    shown (an escape is never split); a cut is stated.
    """
    shown = ""
    for char in text:
        piece = one_line(char).translate(_LESS_THAN_ESCAPES)
        if len(shown) + len(piece) > _MAX_FAULT:
            return f"{shown}... (cut: {len(text)} characters in all)"
        shown += piece
    return shown


def _clean_op(op: SceneOp) -> str:
    """``op`` as in ``describe_op``, cleaned for an error message."""
    if isinstance(op, BindMaterial):  # the arrow is ours: only the paths are escaped
        return f"bind_material {_clean_fault(op.path)} <- {_clean_fault(op.material_path)}"
    return _clean_fault(_op_text(op))


def _json_escaped(text: str) -> str:
    """``text`` with hidden characters as JSON escapes, so that the model can send a path back."""
    return "".join(char if one_line(char) == char else json.dumps(char)[1:-1] for char in text)


def _field_names(names: Sequence[str]) -> str:
    """Field names the model made up: at most ``_MAX_SHOWN_KEYS``, quoted unless plain identifiers."""
    shown = [
        name
        if len(name) <= _MAX_SHOWN_KEY and _PLAIN_NAME.fullmatch(name)
        else quote_line(name, _MAX_SHOWN_KEY)
        for name in names[:_MAX_SHOWN_KEYS]
    ]
    more = len(names) - len(shown)
    return ", ".join(shown) + (f" and {more} more" if more else "")


def _check_keys(arguments: JsonObject, allowed: frozenset[str], where: str, ending: str = "") -> None:
    unknown = sorted(set(arguments) - allowed)
    if unknown:
        raise ToolArgumentError(_clean_fault(f"{where}: unknown field(s) {_field_names(unknown)}") + ending)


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
    if isinstance(value, int | float) and not isinstance(value, bool):
        try:
            number = float(value)
        except OverflowError:  # an integer beyond the range of a float, such as 10**400
            number = math.inf
        if math.isfinite(number):
            return number
    raise ToolArgumentError(f"{where}: expected a finite number, got {json.dumps(value)}")


def _opt_vec3(obj: JsonObject, key: str, where: str) -> Vec3 | None:
    value = obj.get(key)
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != _VEC3_LEN:
        raise ToolArgumentError(f"{where}: '{key}' must be an array of 3 numbers")
    x, y, z = (_number(v, f"{where}: '{key}'") for v in value)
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
    value = obj.get("value")
    if isinstance(value, bool | str | int):  # bool before the number check: True is an int
        return value
    if isinstance(value, float):
        return _number(value, f"{where}: 'value'")
    if isinstance(value, list) and value:
        return tuple(_number(v, f"{where}: 'value'") for v in value)
    raise ToolArgumentError(f"{where}: 'value' must be a bool, number, string or non-empty number array")


# The fields of each op besides _ACTION: the required ones, then the optional ones.
_OP_FIELDS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "create_prim": (("path", "prim_type"), ()),
    "delete_prims": (("paths",), ()),
    "set_transform": (("path",), ("translate", "rotate_xyz_deg", "scale")),
    "set_attribute": (("path", _ATTRIBUTE, "value"), ()),
    "bind_material": (("path", "material_path"), ()),
    "group_prims": (("paths",), ()),
    "move_prim": (("path", "new_path"), ()),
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
        _req_str(o, "path", w), _req_str(o, _ATTRIBUTE, w), _attr_value(o, w)
    ),
    "bind_material": lambda o, w: BindMaterial(_req_str(o, "path", w), _req_str(o, "material_path", w)),
    "group_prims": lambda o, w: GroupPrims(_paths(o, w)),
    "move_prim": lambda o, w: MovePrim(_req_str(o, "path", w), _req_str(o, "new_path", w)),
}


def _check_op_fields(raw: JsonObject, kind: str, where: str) -> None:
    """Raise with the fields ``kind`` accepts and which are missing or unknown in ``raw``."""
    required, optional = _OP_FIELDS[kind]
    missing = [key for key in required if key not in raw]
    unknown = sorted(set(raw) - {_ACTION, *required, *optional})
    if not missing and not unknown:
        return
    parts = [f"{where} accepts {', '.join([*required, *(f'{key}?' for key in optional)])}"]
    if missing:
        parts.append(f"missing {', '.join(missing)}")
    if unknown:
        parts.append(f"unknown {_field_names(unknown)}")
    raise ToolArgumentError("; ".join(parts))


def _old_action_fault(raw: JsonObject, index: int, where: str) -> str:
    """The fault of an op that sends ``_OLD_ACTION``, followed by the error it would get with ``_ACTION``."""
    fault = f"{where}: use '{_ACTION}' instead of '{_OLD_ACTION}'"
    renamed = {_ACTION: raw[_OLD_ACTION], **raw}  # an _ACTION that was sent too wins
    del renamed[_OLD_ACTION]
    try:
        _parse_op(renamed, index)
    except ToolArgumentError as exc:
        return f"{fault}. {exc}"
    return fault


def _parse_op(raw: JsonValue, index: int) -> SceneOp:
    where = f"ops[{index}]"
    if not isinstance(raw, dict):
        raise ToolArgumentError(f"{where}: must be an object")
    if _OLD_ACTION in raw:
        raise ToolArgumentError(_old_action_fault(raw, index, where))
    kind = raw.get(_ACTION)
    if not isinstance(kind, str) or kind not in _OP_BUILDERS:
        raise ToolArgumentError(f"{where}: '{_ACTION}' must be one of {', '.join(_OP_NAMES)}")
    where = f"{where} ({kind})"
    _check_op_fields(raw, kind, where)
    try:
        return _OP_BUILDERS[kind](raw, where)
    except ValueError as exc:  # the domain constructors validate paths and fields
        raise ToolArgumentError(f"{where}: {exc}") from exc


def parse_scene_ops(arguments: JsonObject) -> tuple[SceneOp, ...]:
    """Map ``{"ops": [{"action": ...}, ...]}`` to validated ``SceneOp`` values.

    Raises:
        ToolArgumentError: a field is missing, unknown, of the wrong type, or
            rejected by the op constructor. The message has one line per faulty op (at
            most ``MAX_REPORTED_OPS``), so one more round can fix them all, and says
            that nothing was applied: models have told the user otherwise. What it quotes
            from the arguments is cleaned and cut (``_clean_fault``).
    """
    _check_keys(arguments, frozenset({"ops"}), "apply_scene_ops", _SEND_OPS)
    raw_ops = arguments.get("ops")
    if not isinstance(raw_ops, list) or not raw_ops:
        raise ToolArgumentError(f"apply_scene_ops: 'ops' must be a non-empty array{_SEND_OPS}")
    if len(raw_ops) > MAX_OPS_PER_BATCH:
        raise ToolArgumentError(f"apply_scene_ops: at most {MAX_OPS_PER_BATCH} ops per batch{_SEND_OPS}")
    ops: list[SceneOp] = []
    faults: list[str] = []
    for index, raw in enumerate(raw_ops):
        try:
            ops.append(_parse_op(raw, index))
        except ToolArgumentError as exc:
            faults.append(str(exc))
    if faults:
        more = len(faults) - MAX_REPORTED_OPS
        lines = [f"{_clean_fault(fault)}." for fault in faults[:MAX_REPORTED_OPS]] + (
            [f"{more} more faulty op(s) not listed."] if more > 0 else []
        )
        lines[-1] += " Nothing in this batch was applied: fix it and send the whole batch again."
        raise ToolArgumentError("\n".join(lines))
    return tuple(ops)


# --------------------------------------------------------------------------- tools


def _spec(name: str, description: str, schema: JsonObject, effect: ToolEffect) -> ToolSpec:
    return ToolSpec(name, description, json.dumps(schema, separators=(",", ":")), effect)


def _no_stage(error: SceneUnavailableError) -> ToolExecutionError:
    return ToolExecutionError(_clean_fault(f"no USD stage is available: {error}"))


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
            raise _no_stage(exc) from exc
        except (PrimNotFoundError, SceneUnsupportedError) as exc:
            raise ToolExecutionError(_clean_fault(str(exc))) from exc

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
            raise ToolArgumentError(_clean_fault(f"{where}: {exc}")) from exc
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
            raise ToolArgumentError(_clean_fault(f"describe_prim: not an absolute prim path: {path!r}"))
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
            raise ToolArgumentError(_clean_fault(f"{where}: {exc}")) from exc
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
        "changes are written). Opens no layer and contacts no other machine. Read-only.",
        _NO_ARGUMENTS_SCHEMA,
        ToolEffect.READ,
    )

    def _run(self, arguments: JsonObject) -> str:
        _check_keys(arguments, frozenset(), "get_layer_stack")
        return format_layer_stack(self._scene.layer_stack())


class _ApplySceneOpsTool(_SceneTool):
    _SPEC = _spec("apply_scene_ops", _APPLY_DESCRIPTION, _APPLY_SCHEMA, ToolEffect.WRITE)

    def preview(self, arguments: JsonObject) -> str:
        """List the ops one per line, after full validation.

        A prompt shows the first ones, and the user has to scroll for the others. So deletions among them are
        named at the top.

        Raises:
            ToolArgumentError: an op is not valid.
            ToolExecutionError: no stage is open.
        """
        ops = parse_scene_ops(arguments)
        try:
            self._scene.values_before(())
        except SceneUnavailableError as exc:  # else the user is asked about what cannot be done
            raise _no_stage(exc) from exc
        deletions = [str(number) for number, op in enumerate(ops, start=1) if isinstance(op, DeletePrims)]
        named = f" with deletions (op {', '.join(deletions)})" if 0 < len(deletions) < len(ops) else ""
        lines = [f"{len(ops)} scene op(s){named}, applied all or nothing as one undo step:"]
        lines.extend(f"{i + 1}. {describe_op(op)}" for i, op in enumerate(ops))
        return "\n".join(lines)

    def changes(self, arguments: JsonObject) -> tuple[str, ...]:
        """See ``Tool.changes``. A value that cannot be read is left out: the change is what counts."""
        ops = parse_scene_ops(arguments)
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
        for number, op in enumerate(parse_scene_ops(arguments), start=1):
            for reason in _must_ask_reasons(op):
                found.setdefault(reason, []).append(str(number))
        return "; ".join(f"it {reason} (op {', '.join(numbers)})" for reason, numbers in found.items())

    def _run(self, arguments: JsonObject) -> str:
        ops = parse_scene_ops(arguments)
        try:
            result = self._scene.apply(ops)
        except SceneApplyError as exc:
            in_range = 0 <= exc.failed_index < len(ops)
            # Cleaned apart, so that a long op cannot push out the reason or the state.
            label = _clean_op(ops[exc.failed_index]) if in_range else "unknown op"
            reason = _clean_fault(exc.reason)
            if exc.rolled_back:
                state = "the ops before it were rolled back, so the stage is unchanged"
            else:
                state = "the rollback FAILED, so the stage may be partly changed; ask the user to check it"
            raise ToolExecutionError(f"op #{exc.failed_index} ({label}) failed: {reason}; {state}") from exc
        text = f"applied {result.applied} op(s) as one undo step"
        if result.created_paths:
            # A prim name can hold hidden characters, such as a Hangul filler, but no "<".
            text += "; created: " + _json_escaped(", ".join(result.created_paths))
        if result.stale_layers:
            layers = [quote_file_text(layer) for layer in result.stale_layers]
            text += "; WARNING: these layers were not edited and still point to an old path: "
            text += _name_some(layers, result.stale_layer_count)
        if result.followers:
            text += "; WARNING: these prims reference a moved prim and may have moved with it: "
            text += _json_escaped(_name_some(result.followers, result.follower_count))
        if result.nested_default_prim:
            text += f"; WARNING: the default prim is now {_json_escaped(result.nested_default_prim)}, below "
            text += "another prim, where USD before 24.08 (such as in Kit 107.3.7) does not find it: there, "
            text += "a reference to this file must name the prim"
        return text


def _name_some(names: Sequence[str], total: int) -> str:
    more = total - len(names)
    return ", ".join(names) + (f" and {more} more" if more > 0 else "")
