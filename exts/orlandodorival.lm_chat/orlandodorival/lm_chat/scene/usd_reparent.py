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
- Otherwise the translate, rotateXYZ and scale ops change, only those that must, each in
  its own type, and a pivot is kept. When they cannot express the result (shear, another
  op order, too little precision), one ``xformOp:transform`` replaces the prim's ops.
- ``ValueError`` when the position cannot be kept: the prim, or a parent on one side only,
  is animated, the new parent is singular (a zero scale), or the prim is inside an instance.
- A prim that is not ``Xformable``, such as a Scope or a Material, has no transform.

Limits: a prim that references a moved prim takes its new ops, so it may move too
(``followers`` names the direct ones), and the children of an inactive prim, which USD does
not compose, keep their local transform.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pxr import Gf, Sdf, Usd, UsdGeom

from .usd_values import from_vec3, set_common_ops

_NOW = Usd.TimeCode.Default()
_SAME = 1e-9  # relative: the parents transform alike
_CLOSE = 1e-6  # relative: rotate and scale ops usually hold 32-bit floats
_PIVOT = "xformOp:translate:pivot"
_COMMON_OPS = {"xformOp:translate", _PIVOT, "xformOp:rotateXYZ", "xformOp:scale", f"!invert!{_PIVOT}"}
_ARCS = ("inheritPathList", "specializesList", "referenceList", "payloadList")
_TARGETS = ("targetPathList", "connectionPathList")

_Moves = Mapping[Sdf.Path, Sdf.Path]


class PrimMover:
    """Moves prims in ``layer``, the current edit target, for one batch of ops."""

    def __init__(self, stage: Usd.Stage, layer: Sdf.Layer) -> None:
        self._stage = stage
        self._layer = layer
        self._steps: list[_Moves] = []
        self._followers: list[tuple[int, Sdf.Path]] = []  # how many steps were done, and the path then

    def move(self, moves: Mapping[str, str]) -> None:
        """Move prims from old to new path.

        Raises:
            ValueError: the layer cannot move them, or a world position cannot be kept.
                The layer may be partly changed: the caller restores it.
        """
        paths = {Sdf.Path(source): Sdf.Path(target) for source, target in moves.items()}
        pinned: dict[Sdf.Path, Gf.Matrix4d] = {}
        for source, target in paths.items():
            pinned.update(_new_locals(self._stage, source, target))
        edit = Sdf.BatchNamespaceEdit()
        for source, target in paths.items():
            edit.Add(source, target)
        with Sdf.ChangeBlock():  # the stage never sees an internal reference to an old path
            if not self._layer.CanApply(edit) or not self._layer.Apply(edit):
                raise ValueError(f"cannot move {', '.join(moves)} in the root layer")
            found = _retarget(self._layer, [paths], write=True)
        self._steps.append(paths)
        prims = [(self._stage.GetPrimAtPath(path), local) for path, local in pinned.items()]
        for _ in prims:  # one may reference another and take its new ops: repeat until all are right
            if not [prim for prim, local in prims if _set_local(prim, local)]:
                break
        self._followers += [
            (len(self._steps), owner)
            for name, owner, target in found
            if name in _ARCS and owner not in pinned and any(path.HasPrefix(target) for path in pinned)
        ]

    def followers(self) -> tuple[str, ...]:
        """Prims, not moved themselves, that reference a moved prim whose ops changed."""
        paths = [str(_moved(path, self._steps[done:])) for done, path in self._followers]
        return tuple(path for path in dict.fromkeys(paths) if self._stage.GetPrimAtPath(path))

    def stale_layers(self) -> tuple[str, ...]:
        """Identifiers of the other local layers that point to a path a prim no longer has."""
        layers = self._stage.GetLayerStack(includeSessionLayers=True) if self._steps else []
        others = [layer for layer in layers if layer != self._layer]
        return tuple(str(other.identifier) for other in others if _retarget(other, self._steps, write=False))


# ----------------------------------------------------------------------- world transform


def _new_locals(stage: Usd.Stage, source: Sdf.Path, target: Sdf.Path) -> dict[Sdf.Path, Gf.Matrix4d]:
    """The local matrix each topmost xformable at or below ``source`` needs under ``target``."""
    found: dict[Sdf.Path, Gf.Matrix4d] = {}
    everything = Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)
    prims = iter(Usd.PrimRange(stage.GetPrimAtPath(source), everything))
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
        if prim.IsInstanceProxy():
            raise ValueError(f"cannot keep the world position of {path}: it is inside an instance")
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


def _set_local(prim: Usd.Prim, local: Gf.Matrix4d) -> bool:
    """Author ``local`` on ``prim``: see the module docstring for how. False: it already has it."""
    xformable = UsdGeom.Xformable(prim)
    if _is_close(xformable.GetLocalTransformation(_NOW), local, _CLOSE):
        return False
    _set_common(prim, local)
    if not _is_close(xformable.GetLocalTransformation(_NOW), local, _CLOSE):
        old_ops = [op.GetName() for op in xformable.GetOrderedXformOps()]
        matrix_op = xformable.MakeMatrixXform()
        if not matrix_op or not matrix_op.Set(local):
            raise ValueError(f"could not set the transform of {prim.GetPath()}")
        for name in old_ops:
            if name != matrix_op.GetName() and prim.HasAttribute(name):
                prim.RemoveProperty(name)
    if not _is_close(xformable.GetLocalTransformation(_NOW), local, _CLOSE):
        raise ValueError(f"cannot keep the world position of {prim.GetPath()}: another layer sets it")
    return True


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
    if not _is_close(_linear(rotate, scale), linear, _CLOSE):
        parts = Gf.Transform(local)
        z, y, x = parts.GetRotation().Decompose(Gf.Vec3d.ZAxis(), Gf.Vec3d.YAxis(), Gf.Vec3d.XAxis())
        new_rotate, new_scale = Gf.Vec3d(x, y, z), parts.GetScale()
        if not _is_close(_linear(new_rotate, new_scale), linear, _CLOSE):
            return
        set_common_ops(
            prim,
            rotate_xyz=None if Gf.IsClose(new_rotate, rotate, _CLOSE) else from_vec3(new_rotate),
            scale=None if Gf.IsClose(new_scale, scale, _CLOSE) else from_vec3(new_scale),
        )
    center = Gf.Vec3d(*(ops.get(_PIVOT) or zero))
    translate = local.ExtractTranslation() - center + linear.TransformDir(center)
    if not Gf.IsClose(translate, Gf.Vec3d(*(ops.get("xformOp:translate") or zero)), _SAME):
        set_common_ops(prim, from_vec3(translate))


def _linear(rotate: Gf.Vec3d, scale: Gf.Vec3d) -> Gf.Matrix4d:
    result = Gf.Matrix4d().SetScale(scale)
    for axis, angle in zip((Gf.Vec3d.XAxis(), Gf.Vec3d.YAxis(), Gf.Vec3d.ZAxis()), rotate, strict=True):
        result *= Gf.Matrix4d().SetRotate(Gf.Rotation(axis, angle))
    return result


def _is_close(first: Gf.Matrix4d, second: Gf.Matrix4d, tolerance: float) -> bool:
    """Compare each row relative to its size; the translation, to at least one unit."""
    for row, least in enumerate((0.0, 0.0, 0.0, 1.0)):
        pairs = [(first[row][column], second[row][column]) for column in range(3)]
        size = max(least, *(abs(value) for pair in pairs for value in pair))
        if not all(abs(a - b) <= tolerance * size for a, b in pairs):  # also false for nan
            return False
    return True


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

    Covers relationship targets, attribute connections, inherits, specializes and internal
    references and payloads, in every variant. Returns, for each one, the name of its list,
    the prim that has it and the new path.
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
        if isinstance(spec, Sdf.VariantSpec):  # its prim spec has the arcs authored on the variant
            spec = spec.primSpec
        for name in _ARCS + _TARGETS:
            edits = getattr(spec, name, None)
            if edits is None:
                continue
            groups = ("explicit", "added", "prepended", "appended", "deleted", "ordered")
            items = [item for group in groups for item in getattr(edits, f"{group}Items")]
            changed = [new for new, item in ((new_item(item), item) for item in items) if new != item]
            if changed and write:
                edits.ModifyItemEdits(new_item)
            owner = spec_path.StripAllVariantSelections().GetPrimPath()
            found += [(name, owner, new if isinstance(new, Sdf.Path) else new.primPath) for new in changed]
    return found
