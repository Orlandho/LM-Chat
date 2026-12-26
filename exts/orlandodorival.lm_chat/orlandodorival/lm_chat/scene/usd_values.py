# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Conversions between domain values and pxr values.

``kit/`` does not import pxr; it calls these helpers when a Kit command needs pxr
arguments. Owner: work piece (b), scene.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Sequence
from typing import Any, cast

from pxr import Gf, Sdf, Tf, Usd, UsdGeom

from ..domain.errors import PrimNotFoundError
from ..domain.scene import AttrValue
from ..domain.values import Vec3

# Scalar USD value type names, grouped by the Python value they accept.
_BOOL_TYPES = frozenset({"bool"})
_INT_TYPES = frozenset({"int", "uint", "int64", "uint64", "uchar"})
_UNSIGNED_TYPES = frozenset({"uint", "uint64", "uchar"})
_FLOAT_TYPES = frozenset({"half", "float", "double"})
_NUMERIC_TYPES = _BOOL_TYPES | _INT_TYPES | _FLOAT_TYPES
_TEXT_TYPES = frozenset({"string", "token"})
_ASSET_TYPES = frozenset({"asset"})
_UCHAR_MAX = 255
_HALF_MAX = 65504
_VEC3_SIZE = 3
_AXES = "XYZ"


def to_vec3d(value: Vec3) -> Gf.Vec3d:
    """Convert a domain ``Vec3`` to ``Gf.Vec3d``."""
    return Gf.Vec3d(float(value[0]), float(value[1]), float(value[2]))


def from_vec3(value: object) -> Vec3 | None:
    """Convert a 3-component pxr vector (``Gf.Vec3d``, ``Gf.Vec3f``...) to a ``Vec3``.

    Gf vectors support ``len`` and indexing but not ``iter``, so they are read by
    index. Returns None when ``value`` is not a 3-component numeric sequence.
    """
    vector = cast("Any", value)
    try:
        if len(vector) != _VEC3_SIZE:
            return None
        return (float(vector[0]), float(vector[1]), float(vector[2]))
    except (TypeError, ValueError, IndexError):
        return None


def _rotation_order(prim: Usd.Prim) -> str:
    """The axis order of the prim's rotate op, such as "YXZ".

    "XYZ" when it has none, or when its first one is a quaternion or turns about one axis.
    """
    for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
        kind = str(UsdGeom.XformOp.GetOpTypeToken(op.GetOpType()))
        # Kit adds the unitsResolve ops to a reference in other units: they are not the prim's rotation.
        if kind.startswith(("rotate", "orient")) and not str(op.GetOpName()).endswith(":unitsResolve"):
            order = kind.removeprefix("rotate")
            return order if len(order) == _VEC3_SIZE else _AXES
    return _AXES


def _reorder(angles: Vec3, order: str, new_order: str) -> Vec3:
    """The angles, also by axis, that turn an op with ``new_order`` as ``angles`` turn one with ``order``."""
    used = [axis for axis in order if angles[_AXES.index(axis)]]
    if used == sorted(used, key=new_order.index):  # the same turns, in the same order: keep the exact numbers
        return angles
    rotation = Gf.Rotation(Gf.Vec3d.XAxis(), 0)
    for axis in map(_AXES.index, order):
        rotation *= Gf.Rotation(Gf.Vec3d.Axis(axis), angles[axis])
    axes = [_AXES.index(axis) for axis in reversed(new_order)]
    turns = rotation.Decompose(*(Gf.Vec3d.Axis(axis) for axis in axes))
    by_axis = {axis: float(turns[index]) for index, axis in enumerate(axes)}
    return (by_axis[0], by_axis[1], by_axis[2])


def rotation_as_xyz(prim: Usd.Prim, name: str, value: object) -> Vec3 | None:
    """The angles that ``SetTransform`` takes for the rotation that the attribute ``name`` holds.

    None unless ``name`` is the rotate op of ``prim`` and its axis order is another one than XYZ.
    """
    if not name.startswith("xformOp:rotate") or not UsdGeom.Xformable(prim):
        return None
    order, angles = _rotation_order(prim), from_vec3(value)
    if order == _AXES or name != f"xformOp:rotate{order}":
        return None
    if angles is None or not all(math.isfinite(angle) for angle in angles):
        return None
    x, y, z = (round(angle, 9) + 0.0 for angle in _reorder(angles, order, _AXES))  # 0, not -1e-15 or -0
    return (x, y, z)


def kit_rotation(
    stage: Usd.Stage, path: str, rotate_xyz: Vec3 | None
) -> tuple[Gf.Vec3d | None, Gf.Vec3i | None]:
    """``new_rotation_euler`` and ``new_rotation_order`` of Kit's ``TransformPrimSRT``; None keeps the value.

    The order is always given: without it, Kit reads the angles in the order of the prim's
    rotate op, or, when it has none, in the one of a user preference (YXZ for cameras).
    """
    if rotate_xyz is None:
        return None, None
    order = _rotation_order(stage.GetPrimAtPath(path))
    return to_vec3d(_reorder(rotate_xyz, _AXES, order)), Gf.Vec3i(*(_AXES.index(axis) for axis in order))


def set_common_ops(
    prim: Usd.Prim, translate: Vec3 | None = None, rotate_xyz: Vec3 | None = None, scale: Vec3 | None = None
) -> bool:
    """Set the given ops of ``prim``, each in the type it already has, adding those that are missing.

    A rotate op with another axis order keeps it and gets the angles of the same rotation.
    The setters of ``UsdGeom.XformCommonAPI`` only take double3 translate and float3 rotate
    and scale ops, but Kit writes double3 for the three. Returns False when the op stack is
    not one the common API can edit or a value does not fit the type; some ops may be set.
    """
    common = UsdGeom.XformCommonAPI
    api = common(prim)
    if not api:
        return False
    axes = _rotation_order(prim)
    values = (translate, None, None if rotate_xyz is None else _reorder(rotate_xyz, _AXES, axes), scale)
    kinds = (common.OpTranslate, common.OpPivot, common.OpRotate, common.OpScale)
    for index, (value, kind) in enumerate(zip(values, kinds, strict=True)):
        if value is None:
            continue
        order = (getattr(common, f"RotationOrder{axes}"),) if kind == common.OpRotate else ()
        # USD raises when the attribute has another type and is not in the op order, but adds it.
        with contextlib.suppress(Tf.ErrorException):
            api.CreateXformOps(*order, kind)
        op = api.CreateXformOps(*order, kind)[index]
        if not op:
            return False
        typed = op.GetAttr().GetTypeName().type.pythonClass(*value)
        if not all(math.isfinite(typed[axis]) for axis in range(_VEC3_SIZE)) or not op.Set(typed):
            return False
    return True


def rotation_values(prim: Usd.Prim, rotate_xyz: Vec3) -> Vec3:
    """The angles, by axis, that the rotate op of ``prim`` needs for the rotation ``rotate_xyz``."""
    return _reorder(rotate_xyz, _AXES, _rotation_order(prim))


def turn_in_xyz(prim: Usd.Prim, keys: Sequence[Vec3]) -> None:
    """Give ``prim`` a rotate op with the axis order XYZ, if its own cannot turn it from key to key.

    Each single rotation has angles in any order. What is between two of them is right in another order only
    when all the keys turn about one axis: (10, 0, 0) to (10, 360, 0) is a full turn in the order XYZ, and
    nothing at all with the angles that a ZYX op has for the same two rotations.
    """
    order = _rotation_order(prim)
    used = {axis for angles in keys for axis, angle in enumerate(angles) if angle}
    if order == _AXES or len(used) < 2:  # noqa: PLR2004 - two axes have an order
        return
    xform = UsdGeom.Xformable(prim)
    ops = xform.GetOrderedXformOps()
    old = next(op for op in ops if str(op.GetOpName()) == f"xformOp:rotate{order}")
    there = prim.GetAttribute(f"xformOp:rotate{_AXES}")
    new = UsdGeom.XformOp(there) if there else xform.AddRotateXYZOp(old.GetPrecision())
    xform.SetXformOpOrder([new if op == old else op for op in ops], xform.GetResetXformStack())


def transform_attribute(prim: Usd.Prim, field: str) -> Usd.Attribute | None:
    """The attribute that has a part of the transform, named as in ``SetTransform``. None if there is none."""
    name = f"rotate{_rotation_order(prim)}" if field == "rotate_xyz_deg" else field
    attribute = prim.GetAttribute(f"xformOp:{name}")
    return attribute if attribute else None


TRANSFORM_AT_REST: dict[str, Vec3] = {
    "translate": (0, 0, 0),
    "rotate_xyz_deg": (0, 0, 0),
    "scale": (1, 1, 1),
}


def transform_value(prim: Usd.Prim, field: str, time: Usd.TimeCode) -> Vec3:
    """A part of the transform at ``time``, as ``SetTransform`` takes it."""
    attribute = transform_attribute(prim, field)
    value = attribute.Get(time) if attribute is not None else None
    if attribute is None or value is None:
        return TRANSFORM_AT_REST[field]
    return (
        rotation_as_xyz(prim, str(attribute.GetName()), value) or from_vec3(value) or TRANSFORM_AT_REST[field]
    )


def check_transform_fits(
    prim: Usd.Prim, translate: Vec3 | None, rotate_xyz: Vec3 | None, scale: Vec3 | None
) -> None:
    """Raise ValueError if a value is too large for the type of the op ``prim`` already has for it."""
    rotate = f"rotate{_rotation_order(prim)}"
    for name, value in (("translate", translate), (rotate, rotate_xyz), ("scale", scale)):
        attribute = prim.GetAttribute(f"xformOp:{name}")
        if value is not None and attribute:
            _check_fits(attribute.GetTypeName(), value)


def _check_fits(type_name: Sdf.ValueTypeName, numbers: tuple[float, ...]) -> None:
    """Raise ValueError if a finite number is too large for the type: pxr would store infinity."""
    large = [number for number in numbers if abs(number) > _HALF_MAX and math.isfinite(number)]
    if not large:  # checked first: long arrays come here once per item
        return
    # Not the USD name, which does not always tell: PointFloat is a GfVec3f.
    cpp_name = str(type_name.cppTypeName)
    if cpp_name.endswith(("h", "half", "Half")):  # GfVec3h, GfQuath, GfHalf
        narrow, kind, largest = Gf.Vec2h, "half", f"{_HALF_MAX}"
    elif cpp_name.endswith(("f", "float")):  # GfVec3f, GfQuatf, float
        narrow, kind, largest = Gf.Vec2f, "float", "3.4e+38"
    else:
        return
    for number in large:
        if not math.isfinite(narrow(number, 0)[0]):
            raise ValueError(f"{number:g} does not fit in {type_name}: the largest {kind} is {largest}")


def coerce_attribute_value(stage: Usd.Stage, path: str, name: str, value: AttrValue) -> object:
    """Convert ``value`` to the Python/pxr type of attribute ``path.name``.

    Supported: bool, integer, floating point, string, token and asset scalars; Gf
    vectors, matrices and quaternions from a flat tuple of numbers; arrays of those
    from a flat tuple (``(1, 0, 0)`` is a one-element ``color3f[]``). Integer types
    also take integral floats (``2.0``), and ``bool[]`` takes 0 and 1, because number
    arrays arrive as floats. A token is checked against the attribute's
    ``allowedTokens`` when it declares them.

    Raises:
        PrimNotFoundError: the prim does not exist.
        ValueError: the attribute does not exist, or ``value`` cannot be converted or is
            too large for the type.
    """
    prim = stage.GetPrimAtPath(path)
    if not prim:
        raise PrimNotFoundError(path)
    attribute = prim.GetAttribute(name)
    if not attribute:
        raise ValueError(f"attribute not found: {path}.{name}")
    type_name = attribute.GetTypeName()
    if type_name.isArray:
        return _convert_array(type_name, value)
    converted = _convert_scalar(type_name, value)
    _check_allowed_tokens(attribute, converted)
    return converted


def _convert_scalar(type_name: Sdf.ValueTypeName, value: AttrValue) -> object:
    key = str(type_name)
    if key in _BOOL_TYPES:
        if isinstance(value, bool):
            return value
    elif key in _INT_TYPES:
        number = _as_int(value)
        if number is not None:
            _check_int_range(key, number)
            return number
    elif key in _FLOAT_TYPES:
        if isinstance(value, int | float) and not isinstance(value, bool):
            _check_fits(type_name, (value,))
            return float(value)
    elif key in _TEXT_TYPES:
        if isinstance(value, str):
            return value
    elif key in _ASSET_TYPES:
        if isinstance(value, str):
            return Sdf.AssetPath(value)
    else:
        return _convert_gf(type_name, value)
    raise ValueError(f"expected a {key} value, got {type(value).__name__}")


def _convert_gf(type_name: Sdf.ValueTypeName, value: AttrValue) -> object:
    python_class = type_name.type.pythonClass
    if python_class is None:
        raise ValueError(f"attribute type {type_name} is not supported")
    numbers = _numbers(type_name, value)
    _check_fits(type_name, numbers)
    try:
        return python_class(*numbers)
    except (TypeError, ValueError) as error:  # Boost.Python.ArgumentError is a TypeError
        raise ValueError(f"cannot build a {type_name} value from {len(numbers)} numbers") from error


def _convert_array(type_name: Sdf.ValueTypeName, value: AttrValue) -> object:
    array_class = type_name.type.pythonClass
    element_type = type_name.scalarType
    if array_class is None:
        raise ValueError(f"attribute type {type_name} is not supported")
    numbers = _numbers(type_name, value)
    if str(element_type) in _BOOL_TYPES:
        # Arrays are number tuples in the domain (AttrValue), so bool[] takes 0 and 1.
        if any(item not in (0, 1) for item in numbers):
            raise ValueError(f"{type_name} needs 0 or 1 for each item")
        elements: list[object] = [bool(item) for item in numbers]
    elif str(element_type) in _NUMERIC_TYPES:
        elements = [_convert_scalar(element_type, item) for item in numbers]
    else:
        element_class = element_type.type.pythonClass
        if element_class is None:
            raise ValueError(f"attribute type {type_name} is not supported")
        size = len(element_class())
        if size == 0 or len(numbers) % size:
            raise ValueError(f"{type_name} needs a multiple of {size} numbers, got {len(numbers)}")
        elements = [
            _convert_gf(element_type, numbers[start : start + size]) for start in range(0, len(numbers), size)
        ]
    try:
        return array_class(elements)
    except (TypeError, ValueError) as error:
        raise ValueError(f"cannot build a {type_name} value") from error


def _numbers(type_name: Sdf.ValueTypeName, value: AttrValue) -> tuple[float, ...]:
    if not isinstance(value, tuple) or any(isinstance(item, bool) for item in value):
        raise ValueError(f"expected a tuple of numbers for {type_name}")
    return value


def _as_int(value: AttrValue) -> int | None:
    """Return ``value`` as an int when it is one, or a float with an integral value.

    Number arrays reach the gateway as floats (``AttrValue`` holds ``tuple[float, ...]``)
    and JSON does not tell ``2`` from ``2.0``, so ``2.0`` is accepted; ``2.5`` is not.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _check_int_range(key: str, value: int) -> None:
    if key in _UNSIGNED_TYPES and value < 0:
        raise ValueError(f"{key} must not be negative")
    if key == "uchar" and value > _UCHAR_MAX:
        raise ValueError(f"uchar must be at most {_UCHAR_MAX}")


def _check_allowed_tokens(attribute: Usd.Attribute, value: object) -> None:
    if str(attribute.GetTypeName()) != "token":
        return
    allowed = [str(token) for token in attribute.GetMetadata("allowedTokens") or ()]
    if allowed and value not in allowed:
        raise ValueError(f"{value!r} is not an allowed token; expected one of {allowed}")
