# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Reads the final stage with pxr directly, independently of the gateway under test.

The only part of ``evals`` that imports ``pxr`` (usd-core ships no type stubs, so
``pyrightconfig.json`` relaxes the "unknown type" rules for this folder only).

``StageProbe`` compares values and prims. ``playing`` plays the stage and looks at where things are.
``physics`` reads what a simulation would find. ``domino_run`` and ``door`` look for the whole scene that
a request asked for, whatever the names and the number of its prims.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypeAlias

from pxr import Sdf, Usd, UsdGeom, UsdShade

Stage: TypeAlias = Any
"""A ``pxr.Usd.Stage``, for the callers outside of this folder: ``pxr`` has no type stubs."""
Value: TypeAlias = "bool | float | str | tuple[float, ...] | None"
_NOT_SETTINGS = frozenset({"primChildren", "primOrder"})  # the prims: the fingerprint has them
_IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
_SAME_LINEAR = 1e-4


@dataclass(frozen=True, slots=True)
class PrimState:
    """What the scenarios compare of a prim.

    ``properties`` maps each authored attribute and relationship to a text form of its
    type, value, keys over time and targets, except a ``visibility`` that only repeats its default.
    ``linear`` is the 3x3 rotation and scale part of the local transform, row by row; None when the
    prim cannot have a transform. ``turns``: keys change that part.
    """

    type_name: str
    active: bool
    schemas: tuple[str, ...]
    properties: dict[str, str]
    linear: tuple[float, ...] | None
    turns: bool = False

    def blank(self) -> PrimState:
        """A new prim of the same type, with nothing authored on it."""
        return PrimState(self.type_name, True, (), {}, None if self.linear is None else _IDENTITY)


Fingerprint: TypeAlias = "dict[str, PrimState]"


class StageProbe:
    """Read-only view of a ``pxr.Usd.Stage`` for the scene checks."""

    def __init__(self, stage: object) -> None:
        if not isinstance(stage, Usd.Stage):
            raise TypeError("expected a pxr.Usd.Stage")
        self._stage = stage

    def copy_to_play(self) -> Stage:
        """Another stage over the same file, to play it: what is changed for that does not show in this one.

        It has a session layer of its own, and only that one may be edited. The root layer is shared.
        """
        return Usd.Stage.Open(self._stage.GetRootLayer(), Sdf.Layer.CreateAnonymous("evals-play"))

    def settings(self) -> dict[str, str]:
        """The metadata of the stage itself, by name: its units, its up axis, how long it plays."""
        root = self._stage.GetRootLayer().pseudoRoot
        return {str(key): repr(root.GetInfo(key)) for key in root.ListInfoKeys() if key not in _NOT_SETTINGS}

    def prim_type(self, path: str) -> str | None:
        """The type name of the prim ("" when typeless), or None when it does not exist."""
        prim = self._stage.GetPrimAtPath(path)
        return str(prim.GetTypeName()) if prim else None

    def attribute(self, path: str, name: str) -> Value:
        """The attribute's default-time value as plain Python, or None when it has none."""
        prim = self._stage.GetPrimAtPath(path)
        attribute = prim.GetAttribute(name) if prim else None
        value = attribute.Get(Usd.TimeCode.Default()) if attribute else None
        if value is None or isinstance(value, bool | str):
            return value
        if isinstance(value, int | float):
            return float(value)
        try:
            return tuple(float(item) for item in value)
        except TypeError:
            return str(value)

    def world_position(self, path: str) -> tuple[float, ...] | None:
        """World-space position of the prim's origin, or None when it has no transform."""
        prim = self._stage.GetPrimAtPath(path)
        if not prim or not prim.IsA(UsdGeom.Xformable):
            return None
        matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        return tuple(float(v) for v in matrix.ExtractTranslation())

    def bound_material(self, path: str) -> str | None:
        """Path of the material the prim is drawn with, inherited bindings included, or None."""
        prim = self._stage.GetPrimAtPath(path)
        material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0] if prim else None
        return str(material.GetPath()) if material else None

    def fingerprint(self) -> Fingerprint:
        """The state of every prim, by path, to compare two moments."""
        return {str(prim.GetPath()): _state(prim) for prim in self._stage.TraverseAll()}


def _says_nothing(attribute: Usd.Attribute) -> bool:
    """Whether it is a ``visibility`` written out as its default, the same as not written."""
    if attribute.GetName() != UsdGeom.Tokens.visibility or attribute.GetNumTimeSamples():
        return False
    return attribute.Get() == UsdGeom.Tokens.inherited


def _state(prim: Usd.Prim) -> PrimState:
    properties = {
        str(a.GetName()): f"{a.GetTypeName()} {a.Get()!r} {a.GetConnections()!r}{_keys(a)}"
        for a in prim.GetAuthoredAttributes()
        if not _says_nothing(a)
    }
    for relationship in prim.GetAuthoredRelationships():
        properties[str(relationship.GetName())] = repr(relationship.GetTargets())
    linear, turns = None, False
    if prim.IsA(UsdGeom.Xformable):
        xformable = UsdGeom.Xformable(prim)
        linear = _linear(xformable, Usd.TimeCode.Default())
        turns = any(not _same(linear, _linear(xformable, code)) for code in xformable.GetTimeSamples())
    schemas = tuple(str(name) for name in prim.GetAppliedSchemas())
    return PrimState(str(prim.GetTypeName()), bool(prim.IsActive()), schemas, properties, linear, turns)


def _keys(attribute: Usd.Attribute) -> str:
    """The keys of ``attribute`` with their values. A new first key can repeat the value that was there."""
    keys = [(code, attribute.Get(code)) for code in attribute.GetTimeSamples()]
    return f" {keys!r}" if keys else ""


def _linear(xformable: UsdGeom.Xformable, time: Usd.TimeCode | float) -> tuple[float, ...]:
    matrix = xformable.GetLocalTransformation(time)
    return tuple(float(matrix[row][column]) for row in range(3) for column in range(3))


def _same(first: tuple[float, ...], second: tuple[float, ...]) -> bool:
    return all(abs(a - b) <= _SAME_LINEAR for a, b in zip(first, second, strict=True))
