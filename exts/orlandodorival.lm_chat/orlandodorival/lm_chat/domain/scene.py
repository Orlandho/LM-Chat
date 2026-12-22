# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Typed scene operations and read models. No USD types: paths are strings."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import TypeAlias

from .values import Vec3

AttrValue: TypeAlias = bool | int | float | str | tuple[float, ...]


def _check_prim_path(path: str) -> None:
    if not path.startswith("/") or path == "/" or path.endswith("/"):
        raise ValueError(f"not an absolute prim path: {path!r}")
    if has_control_characters(path):
        raise ValueError(f"control characters are not allowed in a prim path: {path!r}")


def has_control_characters(path: str) -> bool:
    """True if ``path`` has a control character, such as a newline.

    USD ignores everything after a newline in a path, so the text a caller passed and
    the prim USD used would differ.
    """
    return any(unicodedata.category(character) == "Cc" for character in path)


def _check_paths(paths: tuple[str, ...]) -> None:
    if not paths:
        raise ValueError("at least one prim path is required")
    for path in paths:
        _check_prim_path(path)


@dataclass(frozen=True, slots=True)
class CreatePrim:
    """Create a prim. ``prim_type`` is a USD schema type name such as "Xform" or "Cube"."""

    path: str
    prim_type: str

    def __post_init__(self) -> None:
        _check_prim_path(self.path)
        if not self.prim_type:
            raise ValueError("prim_type is required")


@dataclass(frozen=True, slots=True)
class DeletePrims:
    """Delete prims and their descendants."""

    paths: tuple[str, ...]

    def __post_init__(self) -> None:
        _check_paths(self.paths)


@dataclass(frozen=True, slots=True)
class SetTransform:
    """Set local translate, rotate (XYZ Euler, degrees) and scale. None keeps the value."""

    path: str
    translate: Vec3 | None = None
    rotate_xyz_deg: Vec3 | None = None
    scale: Vec3 | None = None

    def __post_init__(self) -> None:
        _check_prim_path(self.path)
        if self.translate is None and self.rotate_xyz_deg is None and self.scale is None:
            raise ValueError("SetTransform needs translate, rotate_xyz_deg or scale")


@dataclass(frozen=True, slots=True)
class SetAttribute:
    """Set the default-time value of an attribute on a prim."""

    path: str
    name: str
    value: AttrValue

    def __post_init__(self) -> None:
        _check_prim_path(self.path)
        if not self.name:
            raise ValueError("attribute name is required")


@dataclass(frozen=True, slots=True)
class BindMaterial:
    """Bind an existing material prim to a prim."""

    path: str
    material_path: str

    def __post_init__(self) -> None:
        _check_prim_path(self.path)
        _check_prim_path(self.material_path)


@dataclass(frozen=True, slots=True)
class GroupPrims:
    """Group prims under a new Xform. The new path is reported in ``ApplyResult``."""

    paths: tuple[str, ...]

    def __post_init__(self) -> None:
        _check_paths(self.paths)


@dataclass(frozen=True, slots=True)
class MovePrim:
    """Move or rename a prim."""

    path: str
    new_path: str

    def __post_init__(self) -> None:
        _check_prim_path(self.path)
        _check_prim_path(self.new_path)


SceneOp: TypeAlias = (
    CreatePrim | DeletePrims | SetTransform | SetAttribute | BindMaterial | GroupPrims | MovePrim
)


@dataclass(frozen=True, slots=True)
class ApplyResult:
    """Outcome of a successful ``SceneGateway.apply`` call.

    ``created_paths`` lists prims that exist after the batch and did not before
    (CreatePrim, GroupPrims, MovePrim destinations), in op order.
    """

    applied: int
    created_paths: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SnapshotLimits:
    """Bounds for ``SceneGateway.snapshot``."""

    root: str = "/"
    max_prims: int = 200
    max_depth: int = 6

    def __post_init__(self) -> None:
        if self.root != "/":
            _check_prim_path(self.root)
        if self.max_prims < 1 or self.max_depth < 1:
            raise ValueError("max_prims and max_depth must be >= 1")


@dataclass(frozen=True, slots=True)
class PrimSummary:
    """One prim in a snapshot. ``type_name`` is empty for typeless prims."""

    path: str
    type_name: str
    child_count: int
    translate: Vec3 | None = None


@dataclass(frozen=True, slots=True)
class SceneSnapshot:
    """Bounded, depth-first view of the stage.

    ``truncated`` is True when ``SnapshotLimits`` cut the traversal.
    ``selection`` is empty when the adapter has no selection concept.
    """

    root_layer: str
    up_axis: str
    meters_per_unit: float
    default_prim: str | None
    prims: tuple[PrimSummary, ...]
    truncated: bool
    selection: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AttributeInfo:
    """An authored attribute. ``value_repr`` is a short, possibly truncated, text form."""

    name: str
    type_name: str
    value_repr: str


@dataclass(frozen=True, slots=True)
class PrimDetail:
    """Detailed view of one prim.

    ``world_bbox`` is the world-space axis-aligned bounds ``(min, max)`` of the prim
    and its descendants (default purpose, default time), or None when they are empty
    or the gateway cannot compute them.
    """

    path: str
    type_name: str
    attributes: tuple[AttributeInfo, ...]
    children: tuple[str, ...]
    material_binding: str | None = None
    world_bbox: tuple[Vec3, Vec3] | None = None


@dataclass(frozen=True, slots=True)
class PrimQuery:
    """Filter for ``SceneGateway.find_prims``. Unset filters match everything."""

    root: str = "/"
    type_name: str | None = None
    name_contains: str | None = None
    limit: int = 100

    def __post_init__(self) -> None:
        if self.root != "/":
            _check_prim_path(self.root)
        if self.limit < 1:
            raise ValueError("limit must be >= 1")
