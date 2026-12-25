# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Keys over time for one value of a prim: the operation ``Animate`` (LMCHAT-140).

The keys are plain time samples, which every program that reads USD plays. The seconds of the operation
start at the first time code of the stage. If the scene ends before the last key, its last time code moves
there; it never becomes shorter.

Pure pxr: no omni imports.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from pxr import Sdf, Usd, UsdGeom

from ..domain.scene import TRANSFORM_FIELDS, Animate
from .layer_history import Edits
from .usd_author import Plan, as_vec3, check_free_to_move, check_transformable, make_room, prim_to_edit
from .usd_values import (
    check_transform_fits,
    coerce_attribute_value,
    rotation_values,
    set_common_ops,
    transform_attribute,
    turn_in_xyz,
)

TRANSFORM_PREFIX = "xformOp"
_CODE_DIGITS = 6  # a time code from seconds, without the noise of the product
_CODE_NOISE = 1e-6


def plan_animation(stage: Usd.Stage, op: Animate) -> Plan:
    """Check ``op`` and say what it would change. See ``Plan``.

    Raises:
        PrimNotFoundError: the prim does not exist.
        ValueError: the value cannot have keys, or a value does not fit it.
    """
    prim = prim_to_edit(stage, op.path)
    edits = Edits()
    codes = _time_codes(stage, op.times)
    if op.name in TRANSFORM_FIELDS or op.name.startswith(TRANSFORM_PREFIX):
        check_free_to_move(prim, op.name)
    if op.name in TRANSFORM_FIELDS:
        check_transformable(prim)
        vectors = [as_vec3(op.name, value) for value in op.values]
        for vector in vectors:
            check_transform_fits(prim, **{**dict.fromkeys(_ARGUMENTS.values()), _ARGUMENTS[op.name]: vector})
        edits.prim(op.path, TRANSFORM_PREFIX)
    else:
        attribute = prim.GetAttribute(op.name)
        for value in op.values:
            coerce_attribute_value(stage, op.path, op.name, value)
        if not attribute:
            raise ValueError(f"attribute not found: {op.path}.{op.name}")
        if attribute.GetVariability() == Sdf.VariabilityUniform:
            raise ValueError(f"{op.path}.{op.name} cannot change over time")
        edits.prim(op.path, op.name)
    if not op.times and not _has_keys(prim, op.name):
        raise ValueError(f"{op.path} has no keys for {op.name}, so there is nothing to stop")

    def write() -> None:
        attribute = _attribute_to_key(prim, op)
        if not op.times:
            _stop(attribute)
            return
        values = _values(stage, prim, op, attribute)
        attribute.Clear()
        attribute.Set(values[0])
        for code, value in zip(codes, values, strict=True):
            attribute.Set(value, code)
        if not _same_codes(attribute.GetTimeSamples(), codes):
            raise ValueError(f"another layer hides the keys of {op.path}.{attribute.GetName()}")
        make_room(stage, codes[-1])

    return Plan(edits, write, stage_metadata=bool(op.times))


_ARGUMENTS = {"translate": "translate", "rotate_xyz_deg": "rotate_xyz", "scale": "scale"}


def _time_codes(stage: Usd.Stage, seconds: Sequence[float]) -> list[float]:
    start, rate = stage.GetStartTimeCode(), stage.GetTimeCodesPerSecond()
    codes = [round(start + second * rate, _CODE_DIGITS) for second in seconds]
    if len(set(codes)) != len(codes):
        raise ValueError(f"two times are too close to each other for {rate:g} time codes per second")
    return codes


def _same_codes(found: Sequence[float], codes: Sequence[float]) -> bool:
    """A layer with an offset, or with another number of time codes per second, gives them back with noise."""
    return len(found) == len(codes) and all(
        math.isclose(one, other, rel_tol=1e-9, abs_tol=_CODE_NOISE)
        for one, other in zip(found, codes, strict=True)
    )


def _attribute_to_key(prim: Usd.Prim, op: Animate) -> Usd.Attribute:
    """The attribute that gets the keys. A part of the transform that is missing is added."""
    if op.name not in TRANSFORM_FIELDS:
        return prim.GetAttribute(op.name)
    if op.values:
        vectors = [as_vec3(op.name, value) for value in op.values]
        if op.name == "rotate_xyz_deg":
            turn_in_xyz(prim, vectors)
        if not set_common_ops(prim, **{_ARGUMENTS[op.name]: vectors[0]}):
            raise ValueError(f"could not set the transform of {op.path}")
    attribute = transform_attribute(prim, op.name)
    if attribute is None:
        raise ValueError(f"{op.path} has no {op.name}")
    return attribute


def _values(stage: Usd.Stage, prim: Usd.Prim, op: Animate, attribute: Usd.Attribute) -> list[object]:
    if op.name not in TRANSFORM_FIELDS:
        return [coerce_attribute_value(stage, op.path, op.name, value) for value in op.values]
    vectors = [as_vec3(op.name, value) for value in op.values]
    if op.name == "rotate_xyz_deg":
        vectors = [rotation_values(prim, vector) for vector in vectors]
    kind = attribute.GetTypeName().type.pythonClass
    return [kind(*vector) for vector in vectors]


def _has_keys(prim: Usd.Prim, name: str) -> bool:
    attribute = transform_attribute(prim, name) if name in TRANSFORM_FIELDS else prim.GetAttribute(name)
    return bool(attribute) and attribute.GetNumTimeSamples() > 0


def _stop(attribute: Usd.Attribute) -> None:
    first = attribute.Get(Usd.TimeCode.EarliestTime())
    attribute.Clear()
    attribute.Set(first)
    if (
        attribute.GetNumTimeSamples()
        and attribute.GetResolveInfo().GetSource() != Usd.ResolveInfoSourceDefault
    ):
        raise ValueError(f"another layer has the keys of {attribute.GetPath()}")


def keyed_attributes(prim: Usd.Prim) -> list[tuple[Usd.Attribute, list[float]]]:
    """The attributes of ``prim`` that have keys, with the time codes of the keys."""
    found: list[tuple[Usd.Attribute, list[float]]] = []
    for attribute in prim.GetAuthoredAttributes():
        if attribute.GetNumTimeSamples() > 1:
            found.append((attribute, [float(code) for code in attribute.GetTimeSamples()]))
    return found


def has_keys(stage: Usd.Stage) -> bool:
    """Whether anything in the scene has keys. To ask each prim of a large scene takes much longer."""
    return any(layer.ListAllTimeSamples() for layer in stage.GetUsedLayers())


def moves_by_keys(prim: Usd.Prim) -> bool:
    """Whether keys move ``prim`` itself: its translate, its rotation or its scale."""
    return bool(prim.IsA(UsdGeom.Xformable)) and UsdGeom.Xformable(prim).TransformMightBeTimeVarying()
