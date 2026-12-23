# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Move prims in one layer: keep their world transforms, and what points to them.

Kit's ``MovePrim`` and ``GroupPrims`` commands do both; this is for plain usd-core.
``Usd.NamespaceEditor`` (usd-core 26.11) is not used: it also edits sublayers, which the
batch rollback and saving do not cover, skips variants that are not selected, and does
not keep world transforms.

World transform: each ``Xformable`` in a moved subtree keeps its local-to-world matrix at
the default time. The topmost ones get a new local matrix; those below keep theirs, which is
checked at the end, because a prim that references a moved prim takes its new ops.

- Nothing is authored when the old and the new parent transform alike, or when the prim
  has ``!resetXformStack!`` (its parents do not matter).
- Otherwise the translate, rotateXYZ and scale ops change, only those that must, each in
  its own type, and a pivot is kept. When they cannot express the result (shear, another
  op order, too little precision), one ``xformOp:transform`` replaces the prim's ops.
- ``ValueError`` when the position cannot be kept: the prim, or a parent on one side only,
  is animated, the new parent is singular (a zero scale), or the prim is inside an instance.
- ``ValueError`` when the move makes a prim reference itself, for example under a prim that
  references the moved one, when the new parent is inactive or in an instance, and when a
  moved prim would lose what it takes from another layer or from a prim that moves elsewhere:
  a child, its type, another field of its metadata, or a property, with its value and targets.
- A prim with a nan or infinite local matrix has no position to keep: its ops stay as they are.
- A prim that is not ``Xformable``, such as a Scope or a Material, has no transform.

What points to a moved prim: ``_retarget`` and ``_retarget_metadata`` list the kinds of path
that follow it, each a field that USD itself reads as a prim path. These do not follow:

- text that only an application reads as a path: string and token attributes, ``customData``,
  ``customLayerData`` (such as Kit's bound camera) and ``assetInfo``;
- a pattern that reaches the prim through a wildcard (``/World/Ch*``) or through a predicate
  on the prim or on one above it (``/World/Chair{isa:Cube}``), but ``/World/Chair//{isa:Mesh}``
  follows;
- an entry of ``reorder nameChildren``, which holds a name;
- other files: one that names the prim by its path, and a reference that names this file.

Limits: a prim outside the moved subtrees that references a moved prim takes its new ops, so
it may move too (``followers`` names the direct ones), and one that references a parent of the
moved prim loses that part. USD does not compose the children of an inactive prim or the
variants that are not selected, so the first keep their local transform and a cycle in the
second is not found.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from pxr import Gf, Pcp, Sdf, Usd, UsdGeom

from .usd_values import from_vec3, set_common_ops

_NOW = Usd.TimeCode.Default()
_START, _END = Usd.TimeCode.EarliestTime(), Usd.TimeCode(1e300)
# Relative tolerances for the 3x3 part and for the translation of a matrix.
_SAME = (1e-12, 1e-12)  # only the rounding of 64-bit floats: nothing to write
# What an op may lose when it is written: a 32-bit rotate or scale, and a 32-bit translate
# (up to 6e-8), but not a 16-bit one, which becomes a matrix unless it holds the value.
_CLOSE = (1e-6, 1e-7)
_KEEP_OP = 1e-9  # a rotate or scale this close is noise of the decomposition
_PIVOT = "xformOp:translate:pivot"
_COMMON_OPS = {"xformOp:translate", _PIVOT, "xformOp:rotateXYZ", "xformOp:scale", f"!invert!{_PIVOT}"}
_ARCS = ("inheritPathList", "specializesList", "referenceList", "payloadList")
_TARGETS = ("targetPathList", "connectionPathList")
_EXPRESSIONS = (Sdf.ValueTypeNames.PathExpression, Sdf.ValueTypeNames.PathExpressionArray)
_RENDER_SETTINGS = "renderSettingsPrimPath"

_Moves = Mapping[Sdf.Path, Sdf.Path]


class PrimMover:
    """Moves prims in ``layer``, the current edit target, for one batch of ops."""

    def __init__(self, stage: Usd.Stage, layer: Sdf.Layer) -> None:
        self._stage = stage
        self._layer = layer
        self._steps: list[_Moves] = []
        self._followers: list[tuple[int, Sdf.Path]] = []  # how many steps were done, and the path then
        self._old_default = layer.GetDefaultPrimAsPath()

    def move(self, moves: Mapping[str, str]) -> None:
        """Move prims from old to new path.

        Raises:
            ValueError: the layer cannot move them, or a world position cannot be kept.
                The layer may be partly changed: the caller restores it.
        """
        paths = {Sdf.Path(source): Sdf.Path(target) for source, target in moves.items()}
        wanted: dict[Sdf.Path, Gf.Matrix4d] = {}
        old_cycles: set[Sdf.Path] = set()
        subtrees: dict[Sdf.Path, dict[str, Any]] = {}  # every moved prim, and what it could lose
        for source, target in paths.items():
            parent = self._stage.GetPrimAtPath(target.GetParentPath())
            if not parent.IsActive():
                raise ValueError(f"cannot move {source}: the new parent {parent.GetPath()} is inactive")
            if parent.IsInstance() or parent.IsInstanceProxy():
                raise ValueError(
                    f"cannot move {source}: the new parent {parent.GetPath()} is an instance or inside one"
                )
            wanted.update(_new_locals(self._stage, source, target))
            old_cycles |= _cycles(self._stage, source, target)
            for prim in _subtree(self._stage, source):
                takes = any(
                    spec.layer == self._layer and not spec.path.HasPrefix(source)
                    for spec in prim.GetPrimStack()
                )
                subtrees[prim.GetPath()] = _content(prim, [paths]) if takes else {}
        edit = Sdf.BatchNamespaceEdit()
        for source, target in paths.items():
            edit.Add(source, target)
        with Sdf.ChangeBlock():  # the stage never sees an internal reference to an old path
            if not self._layer.CanApply(edit) or not self._layer.Apply(edit):
                raise ValueError(f"cannot move {', '.join(moves)} in the root layer")
            found = _retarget(self._layer, [paths], write=True)
            _retarget_metadata(self._layer, paths)
        self._steps.append(paths)
        for target in paths.values():
            for path in _cycles(self._stage, target, target) - {_moved(old, [paths]) for old in old_cycles}:
                raise ValueError(f"cannot move {', '.join(moves)}: {path} would reference itself")
        lost = next((old for old in subtrees if not self._stage.GetPrimAtPath(_moved(old, [paths]))), None)
        if lost is not None:
            raise ValueError(
                f"cannot move {', '.join(moves)}: {lost} would disappear, because it comes from another "
                "layer, or, through a reference or a similar arc, from a prim that is moved too"
            )
        for old, content in subtrees.items():
            now = _content(self._stage.GetPrimAtPath(_moved(old, [paths])), []) if content else {}
            for name, value in content.items():
                if now.get(name) != value and str(now.get(name)) != str(value):  # a nan is not itself
                    raise ValueError(
                        f"cannot move {', '.join(moves)}: {old} would not keep its {name}, which it takes "
                        "through a reference, a variant or a similar arc"
                    )
        written = self._keep_locals(wanted)
        self._followers += [
            (len(self._steps), owner)
            for name, owner, target in found
            if name in _ARCS
            and not any(owner.HasPrefix(moved) for moved in paths.values())
            and any(path.HasPrefix(target) for path in written)
        ]

    def _keep_locals(self, wanted: Mapping[Sdf.Path, Gf.Matrix4d]) -> set[Sdf.Path]:
        """Give each prim its local matrix. Returns those that had to be written.

        A prim may reference another one and take its new ops: repeat until none changes.
        """
        written: set[Sdf.Path] = set()
        now = dict(wanted)  # after a write, what the ops hold: 32-bit floats round it
        for _ in range(len(wanted) + 1):
            prims = {path: UsdGeom.Xformable(self._stage.GetPrimAtPath(path)) for path in now}
            wrong = [
                path
                for path, xformable in prims.items()
                if not _is_close(xformable.GetLocalTransformation(_NOW), now[path], _SAME)
            ]
            if not wrong:
                return written
            for path in wrong:
                now[path] = _set_local(prims[path], wanted[path])
            written.update(wrong)
        raise ValueError("cannot keep world positions: the moved prims change each other")

    def followers(self) -> tuple[str, ...]:
        """Prims, not moved themselves, that reference a moved prim whose ops changed."""
        paths = [str(_moved(path, self._steps[done:])) for done, path in self._followers]
        return tuple(path for path in dict.fromkeys(paths) if self._stage.GetPrimAtPath(path))

    def nested_default_prim(self) -> str | None:
        """The path of the default prim, if a move put it below another prim."""
        path = self._layer.GetDefaultPrimAsPath()
        if path == self._old_default or path.IsRootPrimPath() or not self._stage.GetPrimAtPath(path):
            return None
        return str(path)

    def stale_layers(self) -> tuple[str, ...]:
        """Identifiers of the other local layers that point to a path a prim no longer has."""
        layers = self._stage.GetLayerStack(includeSessionLayers=True) if self._steps else []
        others = [layer for layer in layers if layer != self._layer]
        return tuple(str(other.identifier) for other in others if _retarget(other, self._steps, write=False))


# ----------------------------------------------------------------------- world transform


def _subtree(stage: Usd.Stage, path: Sdf.Path) -> Usd.PrimRange:
    return Usd.PrimRange(stage.GetPrimAtPath(path), Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate))


def _is_finite(matrix: Gf.Matrix4d) -> bool:
    return all(math.isfinite(matrix[row][column]) for row in range(4) for column in range(4))


def _new_locals(stage: Usd.Stage, source: Sdf.Path, target: Sdf.Path) -> dict[Sdf.Path, Gf.Matrix4d]:
    """The local matrix each xformable at or below ``source`` needs under ``target``."""
    found: dict[Sdf.Path, Gf.Matrix4d] = {}
    topmost = Sdf.Path.emptyPath
    for prim in _subtree(stage, source):
        xformable = UsdGeom.Xformable(prim)
        if not xformable:
            continue
        path = prim.GetPath()
        current = xformable.GetLocalTransformation(_NOW)
        finite = _is_finite(current)
        if finite:
            found[path.ReplacePrefix(source, target)] = current
        if path.HasPrefix(topmost):
            continue
        topmost = path
        if not finite or xformable.GetResetXformStack():
            continue
        # Prims between ``path`` and ``source`` are not xformable: they add nothing.
        old, new = _parent_matrices(stage, source.GetParentPath(), target.GetParentPath())
        if _is_close(old, new, _SAME):
            continue
        if prim.IsInstanceProxy():
            raise ValueError(f"cannot keep the world position of {path}: it is inside an instance")
        if _is_animated(xformable):
            raise ValueError(f"cannot keep the world position of {path}: its transform is animated")
        world = current * old
        local = world * new.GetInverse()
        if not _is_close(local * new, world, _CLOSE):
            raise ValueError(
                f"cannot keep the world position of {path}: a parent of {target} has a singular "
                "transform, such as a zero scale"
                if _is_finite(world)
                else f"{path} has no world position to keep: a parent of it has a nan or infinite transform"
            )
        found[path.ReplacePrefix(source, target)] = local
    return found


def _parent_matrices(
    stage: Usd.Stage, old_parent: Sdf.Path, new_parent: Sdf.Path
) -> tuple[Gf.Matrix4d, Gf.Matrix4d]:
    """What each parent does to its children.

    Relative to the closest common ancestor, whose own transform, animated or not, does
    not matter. In world space when a side resets the transform stack.
    """
    common = old_parent.GetCommonPrefix(new_parent)
    old, old_resets = _accumulate(stage, old_parent, common)
    new, new_resets = _accumulate(stage, new_parent, common)
    if old_resets != new_resets:
        above = _accumulate(stage, common, Sdf.Path.absoluteRootPath)[0]
        old, new = (old, new * above) if old_resets else (old * above, new)
    return old, new


def _accumulate(stage: Usd.Stage, path: Sdf.Path, stop: Sdf.Path) -> tuple[Gf.Matrix4d, bool]:
    """The matrix from ``path`` up to, not including, ``stop``, and whether a prim resets the stack."""
    total = Gf.Matrix4d(1.0)
    while path != stop:
        xformable = UsdGeom.Xformable(stage.GetPrimAtPath(path))
        if xformable:
            if _is_animated(xformable):
                raise ValueError(f"cannot keep world positions: the transform of {path} is animated")
            total *= xformable.GetLocalTransformation(_NOW)
            if xformable.GetResetXformStack():
                return total, True
        path = path.GetParentPath()
    return total, False


def _is_animated(xformable: UsdGeom.Xformable) -> bool:
    attributes = [op.GetAttr() for op in xformable.GetOrderedXformOps()]
    return any(a.ValueMightBeTimeVarying() or a.GetNumTimeSamples() for a in attributes)


def _set_local(xformable: UsdGeom.Xformable, local: Gf.Matrix4d) -> Gf.Matrix4d:
    """Author ``local``: see the module docstring for how. Returns what the ops hold."""
    prim = xformable.GetPrim()
    if prim.IsInstanceProxy() or _is_animated(xformable):
        raise ValueError(
            f"cannot keep the world position of {prim.GetPath()}: it references a moved prim, and it is "
            "animated or inside an instance"
        )
    _set_common(prim, local)
    if not _is_close(xformable.GetLocalTransformation(_NOW), local, _CLOSE):
        old_ops = [op.GetName() for op in xformable.GetOrderedXformOps()]
        resets = xformable.GetResetXformStack()
        matrix_op = xformable.MakeMatrixXform()
        if not matrix_op or not matrix_op.Set(local) or not xformable.SetResetXformStack(resets):
            raise ValueError(f"could not set the transform of {prim.GetPath()}")
        for name in old_ops:
            if name != matrix_op.GetName() and prim.HasAttribute(name):
                prim.RemoveProperty(name)
    result = xformable.GetLocalTransformation(_NOW)
    if not _is_close(result, local, _CLOSE):
        raise ValueError(f"cannot keep the world position of {prim.GetPath()}: another layer sets it")
    return result


def _set_common(prim: Usd.Prim, local: Gf.Matrix4d) -> None:
    """Try to express ``local`` with translate, rotateXYZ, scale and the prim's pivot."""
    # Not XformCommonAPI.GetXformVectors: it reads a double3 rotate or a float3 translate as 0.
    ops = {str(op.GetOpName()): from_vec3(op.Get()) for op in UsdGeom.Xformable(prim).GetOrderedXformOps()}
    if not ops.keys() <= _COMMON_OPS:
        return
    zero = (0.0, 0.0, 0.0)
    rotate = Gf.Vec3d(*(ops.get("xformOp:rotateXYZ") or zero))
    scale = Gf.Vec3d(*(ops.get("xformOp:scale") or (1.0, 1.0, 1.0)))
    linear = Gf.Matrix4d(local).SetTranslateOnly(Gf.Vec3d(0.0))
    if not _is_close(_linear(rotate, scale), linear, _SAME):
        parts = Gf.Transform(local)
        z, y, x = parts.GetRotation().Decompose(Gf.Vec3d.ZAxis(), Gf.Vec3d.YAxis(), Gf.Vec3d.XAxis())
        new_rotate, new_scale = Gf.Vec3d(x, y, z), parts.GetScale()
        if not _is_close(_linear(new_rotate, new_scale), linear, _CLOSE):
            return
        set_common_ops(
            prim,
            rotate_xyz=None if Gf.IsClose(new_rotate, rotate, _KEEP_OP) else from_vec3(new_rotate),
            scale=None if Gf.IsClose(new_scale, scale, _KEEP_OP) else from_vec3(new_scale),
        )
    center = Gf.Vec3d(*(ops.get(_PIVOT) or zero))
    # Around the pivot, with the rotation and scale that the ops hold, which may be rounded.
    turned = UsdGeom.Xformable(prim).GetLocalTransformation(_NOW).TransformDir(center)
    translate = local.ExtractTranslation() - center + turned
    if translate != Gf.Vec3d(*(ops.get("xformOp:translate") or zero)):
        set_common_ops(prim, from_vec3(translate))


def _linear(rotate: Gf.Vec3d, scale: Gf.Vec3d) -> Gf.Matrix4d:
    result = Gf.Matrix4d().SetScale(scale)
    for axis, angle in zip((Gf.Vec3d.XAxis(), Gf.Vec3d.YAxis(), Gf.Vec3d.ZAxis()), rotate, strict=True):
        result *= Gf.Matrix4d().SetRotate(Gf.Rotation(axis, angle))
    return result


def _is_close(first: Gf.Matrix4d, second: Gf.Matrix4d, tolerance: tuple[float, float]) -> bool:
    """Compare each row relative to its size; the translation, to at least one unit."""
    linear, translation = tolerance
    for row, (least, limit) in enumerate(((0.0, linear), (0.0, linear), (0.0, linear), (1.0, translation))):
        pairs = [(first[row][column], second[row][column]) for column in range(3)]
        size = max(least, *(abs(value) for pair in pairs for value in pair))
        if not all(abs(a - b) <= limit * size for a, b in pairs):  # also false for nan
            return False
    return True


def _cycles(stage: Usd.Stage, path: Sdf.Path, target: Sdf.Path) -> set[Sdf.Path]:
    """Prims at or below ``path``, or above ``target``, with an arc that leads back to themselves."""
    prims = list(Usd.PrimRange.AllPrims(stage.GetPrimAtPath(path)))
    prims += [stage.GetPrimAtPath(parent) for parent in target.GetParentPath().GetPrefixes()]
    return {
        prim.GetPath()
        for prim in prims
        if any(isinstance(error, Pcp.ErrorArcCycle) for error in prim.GetPrimIndex().localErrors)
    }


def _content(prim: Usd.Prim, steps: Sequence[_Moves]) -> dict[str, Any]:
    """What ``prim`` has from all its opinions, with the paths in it as they are after ``steps``.

    Each field of its metadata, and each property with its own metadata, targets and values.
    Of an animated attribute, the values at the default time, at the start and at the end.
    Without the ops of a transform that ``PrimMover`` keeps, because it writes them again.
    """
    found: dict[str, Any] = {"type": prim.GetTypeName(), **prim.GetAllAuthoredMetadata()}
    xformable = UsdGeom.Xformable(prim)
    is_kept = xformable and not xformable.GetResetXformStack() and not _is_animated(xformable)
    is_kept = is_kept and _is_finite(xformable.GetLocalTransformation(_NOW))
    for item in prim.GetAuthoredProperties():
        if is_kept and item.GetName().startswith("xformOp"):  # also xformOpOrder
            continue
        if isinstance(item, Usd.Relationship):
            targets, values = item.GetTargets(), []
        else:
            targets = item.GetConnections()
            values = [_moved_value(item.Get(time), steps) for time in (_NOW, _START, _END)]
            values.append(item.GetTimeSamples())
        found[f"property {item.GetName()}"] = (
            item.GetAllAuthoredMetadata(),
            [_moved(target, steps) for target in targets],
            values,
        )
    return found


# ------------------------------------------------------------------ what points to the prims


def _moved(path: Sdf.Path, steps: Sequence[_Moves]) -> Sdf.Path:
    """Where ``path`` is after ``steps``."""
    for moves in steps:
        source = next((source for source in moves if path.HasPrefix(source)), None)
        if source is not None:
            path = path.ReplacePrefix(source, moves[source])
    return path


def _retarget(
    layer: Sdf.Layer, steps: Sequence[_Moves], *, write: bool
) -> list[tuple[str, Sdf.Path, Sdf.Path]]:
    """Find what points to a moved prim or below it; ``write``: point it to the new path.

    Covers relationship targets, attribute connections, inherits, specializes, internal
    references and payloads, and path expressions, in every variant, and the layer's
    relocates. Returns, for each one, the name of its list, the prim that has it and the new
    path (empty for an attribute with path expressions, which can hold several).
    """

    def new_item(item: Any) -> Any:  # noqa: ANN401 - Sdf.Path, Sdf.Reference or Sdf.Payload
        if isinstance(item, Sdf.Path):
            return _moved(item, steps)
        if item.assetPath or _moved(item.primPath, steps) == item.primPath:
            return item
        if isinstance(item, Sdf.Reference):
            return Sdf.Reference("", _moved(item.primPath, steps), item.layerOffset, item.customData)
        return Sdf.Payload("", _moved(item.primPath, steps), item.layerOffset)

    specs: list[Sdf.Path] = []
    layer.Traverse(Sdf.Path.absoluteRootPath, specs.append)
    found: list[tuple[str, Sdf.Path, Sdf.Path]] = []
    for spec_path in specs:
        spec = layer.GetObjectAtPath(spec_path)
        owner = spec_path.StripAllVariantSelections().GetPrimPath()
        if isinstance(spec, Sdf.VariantSpec):  # its prim spec has the arcs authored on the variant
            spec = spec.primSpec
        if (
            isinstance(spec, Sdf.AttributeSpec)
            and spec.typeName in _EXPRESSIONS
            and _retarget_expressions(layer, spec, steps, write=write)
        ):
            found.append(("pathExpression", owner, Sdf.Path.emptyPath))
        for name in _ARCS + _TARGETS:
            edits = getattr(spec, name, None)
            if edits is None:
                continue
            groups = ("explicit", "added", "prepended", "appended", "deleted", "ordered")
            items = [item for group in groups for item in getattr(edits, f"{group}Items")]
            changed = [new for new, item in ((new_item(item), item) for item in items) if new != item]
            if changed and write:
                edits.ModifyItemEdits(new_item)
            found += [(name, owner, new if isinstance(new, Sdf.Path) else new.primPath) for new in changed]
    relocates = [(old, new) for old, new in layer.relocates]
    changed = [(_moved(old, steps), _moved(new, steps)) for old, new in relocates]
    if changed != relocates:
        if write:
            layer.relocates = changed
        found += [("relocates", Sdf.Path.absoluteRootPath, new) for _, new in changed]
    return found


def _moved_value(value: Any, steps: Sequence[_Moves]) -> Any:  # noqa: ANN401 - any attribute value
    """``value`` after ``steps``: only path expressions, one or an array of them, hold paths."""
    if isinstance(value, Sdf.PathExpressionArray):
        return Sdf.PathExpressionArray([_moved_value(item, steps) for item in value])
    if isinstance(value, Sdf.PathExpression):
        for source, target in (move for moves in steps for move in moves.items()):
            value = value.ReplacePrefix(source, target)
    return value


def _retarget_expressions(
    layer: Sdf.Layer, spec: Sdf.AttributeSpec, steps: Sequence[_Moves], *, write: bool
) -> bool:
    """``_retarget`` for the default and the time samples of one attribute. True if one changes.

    USD stores an expression with absolute paths, also one written as relative.
    """
    default = _moved_value(spec.default, steps)
    changed = default != spec.default
    if changed and write:
        spec.default = default
    for time in layer.ListTimeSamplesForPath(spec.path):
        old = layer.QueryTimeSample(spec.path, time)
        new = _moved_value(old, steps)
        if new != old:
            changed = True
            if write:
                layer.SetTimeSample(spec.path, time, new)
    return changed


def _retarget_metadata(layer: Sdf.Layer, moves: _Moves) -> None:
    """Point the default prim and the render settings prim of the edited ``layer`` to the new paths.

    A default prim that is no longer a root prim is written as a path. USD reads that since
    24.08; an older one, such as Kit 107.3.7's, finds no default prim then.
    """
    default = layer.GetDefaultPrimAsPath()
    if _moved(default, [moves]) != default:
        layer.defaultPrim = Sdf.Layer.ConvertDefaultPrimPathToToken(_moved(default, [moves]))
    root = layer.pseudoRoot
    settings = str(root.GetInfo(_RENDER_SETTINGS)) if root.HasInfo(_RENDER_SETTINGS) else ""
    if Sdf.Path.IsValidPathString(settings)[0]:
        moved = str(_moved(Sdf.Path(settings), [moves]))
        if moved != settings:
            root.SetInfo(_RENDER_SETTINGS, moved)
