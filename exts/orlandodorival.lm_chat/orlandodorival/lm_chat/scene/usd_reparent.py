# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Move prims in one layer: keep their world transforms, and what points to them.

Kit's ``MovePrim`` and ``GroupPrims`` commands do both; this is for plain usd-core.
``Usd.NamespaceEditor`` (usd-core 26.11) is not used: it also edits sublayers, which the
batch rollback and saving do not cover, skips variants that are not selected, and does
not keep world transforms.

World transform: each topmost ``Xformable`` in a moved subtree keeps its local-to-world
matrix at the default time.

- Nothing is authored when the old and the new parent transform alike, or when the prim
  has ``!resetXformStack!`` (its parents do not matter).
- Otherwise the translate, rotateXYZ and scale ops change, only those that must, and a
  pivot is kept. When they cannot express the result (shear, another op order), one
  ``xformOp:transform`` replaces the prim's ops.
- ``ValueError`` when no single value can keep the position: the prim, or a parent on one
  side only, is animated, or the new parent is singular (a zero scale).
- A prim that is not ``Xformable``, such as a Scope or a Material, has no transform.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pxr import Gf, Sdf, Usd, UsdGeom

_NOW = Usd.TimeCode.Default()
_SAME = 1e-9  # relative: the parents transform alike
_CLOSE = 1e-6  # relative: rotate and scale ops hold 32-bit floats


def move_prims(stage: Usd.Stage, layer: Sdf.Layer, moves: Mapping[str, str]) -> tuple[str, ...]:
    """Move prims, from old to new path, in ``layer``, the current edit target.

    Returns the identifiers of the other local layers that still point to an old path.

    Raises:
        ValueError: ``layer`` cannot move them, or a world position cannot be kept.
            ``layer`` may be partly changed: the caller restores it.
    """
    paths = {Sdf.Path(source): Sdf.Path(target) for source, target in moves.items()}
    pinned: dict[Sdf.Path, Gf.Matrix4d] = {}
    for source, target in paths.items():
        pinned.update(_new_locals(stage, source, target))
    edit = Sdf.BatchNamespaceEdit()
    for source, target in paths.items():
        edit.Add(source, target)
    with Sdf.ChangeBlock():  # the stage never sees an internal reference to an old path
        if not layer.CanApply(edit) or not layer.Apply(edit):
            raise ValueError(f"cannot move {', '.join(moves)} in the root layer")
        _retarget(layer, paths, write=True)
    for path, local in pinned.items():
        _set_local(stage.GetPrimAtPath(path), local)
    others = (other for other in stage.GetLayerStack(includeSessionLayers=True) if other != layer)
    return tuple(str(other.identifier) for other in others if _retarget(other, paths, write=False))


# ----------------------------------------------------------------------- world transform


def _new_locals(stage: Usd.Stage, source: Sdf.Path, target: Sdf.Path) -> dict[Sdf.Path, Gf.Matrix4d]:
    """The local matrix each topmost xformable at or below ``source`` needs under ``target``."""
    found: dict[Sdf.Path, Gf.Matrix4d] = {}
    prims = iter(Usd.PrimRange.AllPrims(stage.GetPrimAtPath(source)))
    for prim in prims:
        xformable = UsdGeom.Xformable(prim)
        if not xformable:
            continue
        prims.PruneChildren()
        if xformable.GetResetXformStack():
            continue
        path = prim.GetPath()
        # Prims between ``path`` and ``source`` are not xformable: they add nothing.
        old, new = _parent_matrices(stage, source.GetParentPath(), target.GetParentPath())
        if _is_close(old, new, _SAME):
            continue
        if _is_animated(xformable):
            raise ValueError(f"cannot keep the world position of {path}: its transform is animated")
        world = xformable.GetLocalTransformation(_NOW) * old
        local = world * new.GetInverse()
        if not _is_close(local * new, world, _CLOSE):
            raise ValueError(
                f"cannot keep the world position of {path}: a parent of {target} has a singular "
                "transform, such as a zero scale"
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


def _set_local(prim: Usd.Prim, local: Gf.Matrix4d) -> None:
    """Author ``local`` on ``prim``: see the module docstring for how."""
    xformable = UsdGeom.Xformable(prim)
    if not _set_common(prim, local):
        old_ops = [op.GetName() for op in xformable.GetOrderedXformOps()]
        matrix_op = xformable.MakeMatrixXform()
        if not matrix_op or not matrix_op.Set(local):
            raise ValueError(f"could not set the transform of {prim.GetPath()}")
        for name in old_ops:
            if name != matrix_op.GetName() and prim.HasAttribute(name):
                prim.RemoveProperty(name)
    if not _is_close(xformable.GetLocalTransformation(_NOW), local, _CLOSE):
        raise ValueError(f"cannot keep the world position of {prim.GetPath()}: another layer sets it")


def _set_common(prim: Usd.Prim, local: Gf.Matrix4d) -> bool:
    """Express ``local`` with translate, rotateXYZ, scale and the prim's pivot. False: it cannot."""
    api = UsdGeom.XformCommonAPI(prim)
    if not api:
        return False
    translate, rotate, scale, pivot, order = api.GetXformVectors(_NOW)
    if order != UsdGeom.XformCommonAPI.RotationOrderXYZ:
        return False
    if not _is_close(_linear(rotate, scale), _without_translate(local), _CLOSE):
        parts = Gf.Transform(local)
        z, y, x = parts.GetRotation().Decompose(Gf.Vec3d.ZAxis(), Gf.Vec3d.YAxis(), Gf.Vec3d.XAxis())
        new_rotate, new_scale = Gf.Vec3f(x, y, z), Gf.Vec3f(parts.GetScale())
        if not _is_close(_linear(new_rotate, new_scale), _without_translate(local), _CLOSE):
            return False
        if not Gf.IsClose(new_rotate, rotate, _CLOSE):
            api.SetRotate(new_rotate, order)
        if not Gf.IsClose(new_scale, scale, _CLOSE):
            api.SetScale(new_scale)
        rotate, scale = new_rotate, new_scale
    center = Gf.Vec3d(pivot)
    moved = local.ExtractTranslation() - center + _linear(rotate, scale).TransformDir(center)
    if not Gf.IsClose(moved, translate, _SAME):
        api.SetTranslate(moved)
    return True


def _linear(rotate: Gf.Vec3f, scale: Gf.Vec3f) -> Gf.Matrix4d:
    result = Gf.Matrix4d().SetScale(Gf.Vec3d(scale))
    for axis, angle in zip((Gf.Vec3d.XAxis(), Gf.Vec3d.YAxis(), Gf.Vec3d.ZAxis()), rotate, strict=True):
        result *= Gf.Matrix4d().SetRotate(Gf.Rotation(axis, angle))
    return result


def _without_translate(matrix: Gf.Matrix4d) -> Gf.Matrix4d:
    return Gf.Matrix4d(matrix).SetTranslateOnly(Gf.Vec3d(0.0))


def _is_close(first: Gf.Matrix4d, second: Gf.Matrix4d, tolerance: float) -> bool:
    """Compare each row relative to its size; the translation, to at least one unit."""
    for row, least in enumerate((0.0, 0.0, 0.0, 1.0)):
        pairs = [(first[row][column], second[row][column]) for column in range(3)]
        size = max(least, *(abs(value) for pair in pairs for value in pair))
        if not all(abs(a - b) <= tolerance * size for a, b in pairs):  # also false for nan
            return False
    return True


# ------------------------------------------------------------------ what points to the prims


def _retarget(layer: Sdf.Layer, paths: Mapping[Sdf.Path, Sdf.Path], *, write: bool) -> bool:
    """Whether ``layer`` points to a moved prim or below it; ``write``: point to the new path.

    Covers relationship targets, attribute connections, inherits, specializes and internal
    references and payloads, in every variant.
    """

    def new_path(path: Sdf.Path) -> Sdf.Path:
        for source, target in paths.items():
            if path.HasPrefix(source):
                return path.ReplacePrefix(source, target)
        return path

    def new_arc(arc: Any) -> Any:  # noqa: ANN401 - Sdf.Reference or Sdf.Payload
        if arc.assetPath or new_path(arc.primPath) == arc.primPath:
            return arc
        if isinstance(arc, Sdf.Reference):
            return Sdf.Reference("", new_path(arc.primPath), arc.layerOffset, arc.customData)
        return Sdf.Payload("", new_path(arc.primPath), arc.layerOffset)

    specs: list[Sdf.Path] = []
    layer.Traverse(Sdf.Path.absoluteRootPath, specs.append)
    found = False
    for spec_path in specs:
        spec = layer.GetObjectAtPath(spec_path)
        for name, change in (
            ("targetPathList", new_path),
            ("connectionPathList", new_path),
            ("inheritPathList", new_path),
            ("specializesList", new_path),
            ("referenceList", new_arc),
            ("payloadList", new_arc),
        ):
            edits = getattr(spec, name, None)
            if edits is None:
                continue
            groups = ("explicit", "added", "prepended", "appended", "deleted", "ordered")
            items = [item for group in groups for item in getattr(edits, f"{group}Items")]
            if any(change(item) != item for item in items):
                found = True
                if write:
                    edits.ModifyItemEdits(change)
    return found
