# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What a batch of operations would take the place of, for the user who approves it (LMCHAT-132).

``values_before`` reads the stage and changes nothing. A person decides on what it says, so it leaves out
whatever it is not sure of. It says nothing about:

- a value that is not the one of the default time, which is what an operation sets: one that is animated, or
  that comes through a connection;
- a transform that is not made of a translate, a rotate about three axes and a scale, such as a matrix;
- a binding that USD does not use, because the prim does not have the API of material bindings;
- the values of a prim that an earlier operation of the batch creates, moves or deletes, or that gets values
  from such a prim, or from one that the batch edits, through a reference inside the stage or a class;
- what is left when the time is over (``TIME_BUDGET_S``). This runs on Kit's main thread.

If an earlier operation of the batch sets the same field, the value before is what that one sets, unless a
stronger layer than the one that is edited has a value: then the edit does not show.

An asset path is read from the layer and not through the attribute, because ``Usd.Attribute.Get`` looks the
file up, and that can contact another machine.

Pure pxr: no omni imports.
"""

from __future__ import annotations

import contextlib
import itertools
import logging
import math
import struct
import time
from collections.abc import Callable, Sequence
from typing import Any, TypeAlias, cast

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from ..domain.scene import (
    AddJoint,
    Animate,
    AttrValue,
    BindMaterial,
    CreatePrim,
    DeletePrims,
    GroupPrims,
    MotionOp,
    MovePrim,
    OldValue,
    React,
    SceneOp,
    SetAttribute,
    SetLength,
    SetPhysics,
    SetScript,
    SetTransform,
    ValuesBefore,
)
from .usd_read import path_fault
from .usd_values import coerce_attribute_value, rotation_as_xyz

_LOGGER = logging.getLogger(__name__)

TIME_BUDGET_S = 0.25
"""As the audit of missing assets, which also runs on Kit's main thread."""
MAX_TEXT = 120
MAX_NUMBERS = 16  # a whole matrix

_NOTHING = OldValue(None)
_TRANSFORM = "xformOp"  # how the names of the transform attributes start, and that of their order
_QUATERNIONS = (Gf.Quatd, Gf.Quatf, Gf.Quath)
_MATRICES = (Gf.Matrix2d, Gf.Matrix3d, Gf.Matrix4d)
_VECTORS = tuple(getattr(Gf, f"Vec{size}{kind}") for size in (2, 3, 4) for kind in "dfhi")
# A prim, the kind of the operation that sets something on it, and the name of the field or the attribute.
_Field: TypeAlias = tuple[Sdf.Path, type[SceneOp], str]
_FLOAT_DIGITS = 9  # enough to write any 32-bit float
_EXACT_INTEGERS = 2**24  # up to here, a 32-bit float is the very integer that it was set to


def values_before(
    stage: Usd.Stage,
    ops: Sequence[SceneOp],
    layer: Sdf.Layer | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> tuple[ValuesBefore, ...]:
    """See ``SceneGateway.values_before``.

    ``layer`` is the one that the operations edit, if it is not that of the stage's edit target.
    """
    deadline = clock() + TIME_BUDGET_S
    batch = _Batch(stage, layer)
    found: list[ValuesBefore] = []
    for op in ops:
        if clock() > deadline:
            break
        try:
            found.append(batch.before(op))
        except Exception:  # an odd prim costs its own line the value, and not the others
            _LOGGER.debug("could not read what an operation replaces", exc_info=True)
            found.append({})
        batch.note(op)
    return (*found, *itertools.repeat({}, len(ops) - len(found)))


class _Batch:
    """The stage as it is, and what the operations noted so far would do to it."""

    def __init__(self, stage: Usd.Stage, layer: Sdf.Layer | None) -> None:
        self._stage = stage
        self._layers = list(stage.GetLayerStack(includeSessionLayers=True))
        self._stronger = _stronger_layers(stage, self._layers, layer)
        self._rebuilt: set[Sdf.Path] = set()  # the prims that are created, moved or deleted
        self._edited: set[Sdf.Path] = set()  # the prims with a new value
        self._transformed: set[Sdf.Path] = set()  # those of them that SetTransform edits
        self._raw_transforms: set[Sdf.Path] = set()  # and those where SetAttribute edits the transform
        self._set: dict[_Field, AttrValue] = {}

    # ------------------------------------------------------------------ what an operation does

    def note(self, op: SceneOp) -> None:
        """Take ``op`` as done, for the ones that come after it."""
        match op:
            case CreatePrim(path=path):
                self._rebuild(path)
            case DeletePrims(paths=paths) | GroupPrims(paths=paths):
                self._rebuild(*paths)
            case MovePrim(path=path, new_path=new_path):
                self._rebuild(path, new_path)
            case SetTransform(path=path):
                for field, value in _transform_fields(op).items():
                    self._edit(op, field, value)
                if prim_path := _prim_path(path):
                    self._transformed.add(prim_path)
            case SetAttribute(path=path, name=name, value=value):
                self._edit(op, name, value)
                if name.startswith(_TRANSFORM) and (prim_path := _prim_path(path)):
                    self._raw_transforms.add(prim_path)
            case BindMaterial(material_path=material_path):
                self._edit(op, "material_path", material_path)
            case Animate(path=path) | SetPhysics(path=path) | AddJoint(path=path):
                self._rebuild(path)  # more than one value of the prim: say nothing of it from here on
            case React(path=path) | SetScript(path=path):
                self._rebuild(path)
            case SetLength():
                pass

    def _rebuild(self, *paths: str) -> None:
        self._rebuilt.update(prim_path for path in paths if (prim_path := _prim_path(path)))

    def _edit(self, op: SetTransform | SetAttribute | BindMaterial, field: str, value: AttrValue) -> None:
        if prim_path := _prim_path(op.path):
            self._edited.add(prim_path)
            self._set[prim_path, type(op), field] = value

    # ------------------------------------------------------------------ what there is before it

    def before(self, op: SceneOp) -> ValuesBefore:
        """What ``op`` takes the place of, as far as that is certain."""
        if isinstance(op, CreatePrim | DeletePrims | GroupPrims | MotionOp | SetScript):
            return {}  # they say it themselves
        path = _prim_path(op.path)
        if path is None or self._is_rebuilt(path):
            return {}
        prim = self._stage.GetPrimAtPath(path)
        if not prim:
            return {} if self._rebuilt else {"path": _NOTHING}
        if isinstance(op, MovePrim) or self._gets_values_from_the_batch(prim):
            return {}  # the old path of what moves is in the operation
        if isinstance(op, SetTransform):
            return self._transform(prim, op)
        return self._attribute(prim, op.name) if isinstance(op, SetAttribute) else self._material(prim)

    def _is_rebuilt(self, path: Sdf.Path) -> bool:
        return bool(self._rebuilt) and any(prefix in self._rebuilt for prefix in path.GetPrefixes())

    def _gets_values_from_the_batch(self, prim: Usd.Prim) -> bool:
        """Whether ``prim`` is composed from another place in the stage that an earlier operation changes."""
        if not self._edited and not self._rebuilt:
            return False
        own_path = prim.GetPath()
        # In a variable, because its nodes go away with it, and USD would crash.
        query = Usd.PrimCompositionQuery(prim)
        for arc in query.GetCompositionArcs():
            site = arc.GetTargetPrimPath().StripAllVariantSelections()
            if site == own_path or not (site in self._edited or self._is_rebuilt(site)):
                continue
            # The same path in the file that is referenced is another prim, unless both use a layer.
            if any(layer in self._layers for layer in arc.GetTargetNode().layerStack.layers):
                return True
        return False

    def _transform(self, prim: Usd.Prim, op: SetTransform) -> ValuesBefore:
        path = prim.GetPath()
        if path in self._raw_transforms:
            return {}
        found: dict[str, OldValue] = {}
        fields = _transform_fields(op)
        for field, old in _transform_of(prim).items():
            key = (path, SetTransform, field)
            if field not in fields:
                continue
            if key in self._set:
                parts = prim.GetAuthoredPropertiesInNamespace(_TRANSFORM)
                if self._is_hidden(*parts, prim.GetAttribute(UsdGeom.Tokens.xformOpOrder)):
                    return {}
                found[field] = _cut(self._set[key])
            elif old.value is not None or path not in self._transformed:  # Kit adds the three parts together
                found[field] = old
        return found

    def _attribute(self, prim: Usd.Prim, name: str) -> ValuesBefore:
        path = prim.GetPath()
        if name.startswith(_TRANSFORM) and path in self._transformed:
            return {}
        attribute = prim.GetAttribute(name) if Sdf.Path.IsValidNamespacedIdentifier(name) else None
        if not attribute:
            return {"name": _NOTHING}
        old, key = _value_of(attribute), (path, SetAttribute, name)
        if old is not None and key in self._set:
            old = None if self._is_hidden(attribute) else _after_setting(attribute, self._set[key])
        return {} if old is None else {"value": old}

    def _material(self, prim: Usd.Prim) -> ValuesBefore:
        """The material that is bound to ``prim`` itself, which is what ``BindMaterial`` changes."""
        key = (prim.GetPath(), BindMaterial, "material_path")
        binding = UsdShade.MaterialBindingAPI(prim).GetDirectBinding()
        relationship = binding.GetBindingRel()
        material = str(binding.GetMaterialPath())
        old: OldValue | None = None
        if not relationship or not relationship.GetTargets():
            old = _NOTHING
        elif material and prim.HasAPI(UsdShade.MaterialBindingAPI):
            old = _cut(material)
        if old is not None and key in self._set:
            material = str(self._set[key])
            old = None if self._is_hidden(relationship) else _cut(material)
        # What moves or deletes a material changes the bindings to it.
        target = _prim_path(material) if material else None
        if old is None or (target and self._is_rebuilt(target)):
            return {}
        return {"material_path": old}

    def _is_hidden(self, *properties: Usd.Property) -> bool:
        """Whether a stronger layer has a value for one of them: then what an operation sets does not show."""
        stacks = [prop.GetPropertyStack(Usd.TimeCode.Default()) for prop in properties if prop]
        return any(stack and stack[0].layer in self._stronger for stack in stacks)


def _stronger_layers(
    stage: Usd.Stage, layers: Sequence[Sdf.Layer], layer: Sdf.Layer | None
) -> Sequence[Sdf.Layer]:
    """The layers of the stage that hide what is set in the edited one. All, if it is an unusual place."""
    if layer is None:
        target = stage.GetEditTarget()
        layer = target.GetLayer()
        if target.GetMapFunction() and not target.GetMapFunction().isIdentity:  # into a variant, for example
            return layers
    return layers[: layers.index(layer)] if layer in layers else layers


def _prim_path(path: str) -> Sdf.Path | None:
    """``path`` for USD, or None if it cannot be the path of a prim: then the batch fails."""
    try:
        if path_fault(path):
            return None
    except UnicodeEncodeError:  # half a character, which a model can send
        return None
    found = Sdf.Path(path)
    return found if found.IsPrimPath() else None


def _transform_fields(op: SetTransform) -> dict[str, AttrValue]:
    """The parts of the transform that ``op`` sets."""
    parts = {"translate": op.translate, "rotate_xyz_deg": op.rotate_xyz_deg, "scale": op.scale}
    return {field: value for field, value in parts.items() if value is not None}


# --------------------------------------------------------------------------- one value


def _transform_of(prim: Usd.Prim) -> dict[str, OldValue]:
    """The parts of the prim's local transform, as ``SetTransform`` takes them, without what is not clear."""
    if not UsdGeom.Xformable(prim):
        return {}
    parts: dict[str, list[UsdGeom.XformOp]] = {"translate": [], "rotate_xyz_deg": [], "scale": []}
    for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
        kind, name = str(UsdGeom.XformOp.GetOpTypeToken(op.GetOpType())), str(op.GetOpName())
        # Kit adds the unitsResolve ops to a reference in other units. No operation changes them, nor a pivot.
        if name.endswith((":unitsResolve", ":translate:pivot")):
            continue
        if kind.startswith("translate"):
            parts["translate"].append(op)
        elif kind.startswith(("rotate", "orient")):
            parts["rotate_xyz_deg"].append(op)
        elif kind.startswith("scale"):
            parts["scale"].append(op)
        else:
            return {}  # a matrix has all three in one
    found: dict[str, OldValue] = {}
    for field, ops in parts.items():
        old = _NOTHING if not ops else _vector_of(prim, field, ops)
        if old is not None:
            found[field] = old
    return found


def _vector_of(prim: Usd.Prim, field: str, ops: Sequence[UsdGeom.XformOp]) -> OldValue | None:
    """The numbers of the one op that ``SetTransform`` changes, or None if it is not a plain one."""
    if len(ops) != 1:
        return None
    [op] = ops
    name, kind = str(op.GetOpName()), str(UsdGeom.XformOp.GetOpTypeToken(op.GetOpType()))
    three_axes = ("rotateXYZ", "rotateXZY", "rotateYXZ", "rotateYZX", "rotateZXY", "rotateZYX")
    if name != f"xformOp:{kind}" or kind not in (*three_axes, "translate", "scale"):
        return None
    old = _value_of(op.GetAttr())
    if old is None or old.value is None or field != "rotate_xyz_deg" or kind == "rotateXYZ":
        return old
    # The same rotation, about the axes in the order of the operation. Computed, so its last digits are noise.
    angles = rotation_as_xyz(prim, name, op.GetAttr().Get(Usd.TimeCode.Default()))
    return None if angles is None else OldValue(tuple(round(angle, 4) + 0.0 for angle in angles))


def _value_of(attribute: Usd.Attribute) -> OldValue | None:
    """The value of ``attribute`` as ``SetAttribute`` takes it, or None if it is not known."""
    if attribute.HasAuthoredConnections():
        return None
    source = attribute.GetResolveInfo().GetSource()
    if source == Usd.ResolveInfoSourceNone:
        return _NOTHING
    if source not in (Usd.ResolveInfoSourceDefault, Usd.ResolveInfoSourceFallback):
        return None
    if attribute.GetTypeName().scalarType == Sdf.ValueTypeNames.Asset:
        return _asset_path_of(attribute)
    return _as_the_operation_takes_it(attribute.GetTypeName(), attribute.Get(Usd.TimeCode.Default()))


def _after_setting(attribute: Usd.Attribute, value: AttrValue) -> OldValue | None:
    """What ``_value_of`` would say once an operation has set ``value``."""
    type_name = attribute.GetTypeName()
    if type_name.isArray and isinstance(value, tuple):  # without converting all of it
        old = _cut(value)
        shown = old.value if isinstance(old.value, tuple) else ()
        return OldValue(tuple(_shortest(number, type_name.scalarType) for number in shown), old.length)
    path, name = str(attribute.GetPrim().GetPath()), str(attribute.GetName())
    return _as_the_operation_takes_it(
        type_name, coerce_attribute_value(attribute.GetStage(), path, name, value)
    )


def _as_the_operation_takes_it(type_name: Sdf.ValueTypeName, value: object) -> OldValue | None:
    """``value``, of an attribute of this type, as ``SetAttribute`` has it. None if it cannot have it."""
    if type_name.isArray:
        return _numbers_of_items(type_name, cast("Any", value))
    if isinstance(value, Sdf.AssetPath):
        return _cut(str(value.path))
    if isinstance(value, bool | int | str):
        return _cut(value)
    numbers = _numbers(value)
    if numbers is None:
        return None
    exact = tuple(_shortest(number, type_name) for number in numbers)
    return OldValue(exact[0] if isinstance(value, float) else exact)


def _asset_path_of(attribute: Usd.Attribute) -> OldValue | None:
    """The path as it is written in the strongest layer that has one. Nothing looks the file up."""
    for spec in attribute.GetPropertyStack(Usd.TimeCode.Default()):
        if spec.HasInfo("default"):
            value: object = spec.default
            return _as_the_operation_takes_it(attribute.GetTypeName(), value)
    return None


def _numbers_of_items(type_name: Sdf.ValueTypeName, items: Sequence[object]) -> OldValue | None:
    """The first numbers of an array, item by item. It can have millions, so they are not all read."""
    shown: list[float] = []
    size = 0
    for index in range(len(items)):
        numbers = _numbers(items[index])
        if numbers is None:
            return None  # an operation sets numbers only
        size = len(numbers)
        shown.extend(_shortest(number, type_name.scalarType) for number in numbers)
        if len(shown) >= MAX_NUMBERS:
            break
    total = size * len(items)
    return OldValue(tuple(shown[:MAX_NUMBERS]), total if total > MAX_NUMBERS else 0)


def _numbers(value: object) -> list[float] | None:
    """The numbers that make ``value``, in the order in which its type takes them. None if it has others."""
    if isinstance(value, bool):
        return [int(value)]
    if isinstance(value, int | float):
        return [value]
    item = cast("Any", value)
    if isinstance(value, _QUATERNIONS):
        return [item.GetReal(), *(item.GetImaginary()[axis] for axis in range(3))]
    if isinstance(value, _MATRICES):
        rows, columns = item.dimension
        return [item[row][column] for row in range(rows) for column in range(columns)]
    return [item[index] for index in range(len(item))] if isinstance(value, _VECTORS) else None


def _shortest(number: float, type_name: Sdf.ValueTypeName) -> float:
    """``number``, or the one with the fewest digits that the type stores as the same number.

    A 32-bit float that was set to 0.1 is read as 0.10000000149011612.
    """
    cpp_name = str(type_name.cppTypeName)  # as in ``usd_values``
    if not math.isfinite(number) or (number == int(number) and abs(number) <= _EXACT_INTEGERS):
        return number
    if cpp_name.endswith(("h", "half", "Half")):
        code = "e"
    elif cpp_name.endswith(("f", "float")):
        code = "f"
    else:
        return number
    stored = struct.pack(code, number)
    for digits in range(1, _FLOAT_DIGITS + 1):
        short = float(f"{number:.{digits}g}")
        with contextlib.suppress(OverflowError):  # rounded up, above the largest one
            if struct.pack(code, short) == stored:
                return short
    return number


def _cut(value: AttrValue) -> OldValue:
    """``value``, or its start if it is long."""
    limit = MAX_TEXT if isinstance(value, str) else MAX_NUMBERS
    if isinstance(value, str | tuple) and len(value) > limit:
        return OldValue(value[:limit], len(value))
    return OldValue(value)
