# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Reads the final stage with pxr directly, independently of the gateway under test.

The only part of ``evals`` that imports ``pxr`` (usd-core ships no type stubs, so
``pyrightconfig.json`` relaxes the "unknown type" rules for this folder only).
"""

from __future__ import annotations

from typing import TypeAlias

from pxr import Usd, UsdGeom

Value: TypeAlias = "bool | float | str | tuple[float, ...] | None"
Fingerprint: TypeAlias = "dict[str, tuple[str, tuple[tuple[str, str], ...]]]"


class StageProbe:
    """Read-only view of a ``pxr.Usd.Stage`` for the scene checks."""

    def __init__(self, stage: object) -> None:
        if not isinstance(stage, Usd.Stage):
            raise TypeError("expected a pxr.Usd.Stage")
        self._stage = stage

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

    def fingerprint(self) -> Fingerprint:
        """Type and authored properties of every prim, by path, to compare two states."""
        state: Fingerprint = {}
        for prim in self._stage.TraverseAll():
            properties = [
                (str(a.GetName()), f"{a.GetTypeName()} {a.Get()!r} {a.GetConnections()!r}")
                for a in prim.GetAuthoredAttributes()
            ]
            properties += [
                (str(r.GetName()), repr([str(t) for t in r.GetTargets()]))
                for r in prim.GetAuthoredRelationships()
            ]
            properties.append(("", f"active={prim.IsActive()} schemas={prim.GetAppliedSchemas()!r}"))
            state[str(prim.GetPath())] = (str(prim.GetTypeName()), tuple(sorted(properties)))
        return state
