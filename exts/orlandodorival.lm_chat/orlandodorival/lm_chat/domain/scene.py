# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Typed scene operations and read models. No USD types: paths are strings."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TypeAlias

from .values import Vec3

AttrValue: TypeAlias = bool | int | float | str | tuple[float, ...]


def _check_prim_path(path: str) -> None:
    if not path.startswith("/") or path == "/" or path.endswith("/"):
        raise ValueError(f"not an absolute prim path: {path!r}")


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


class AssetRefKind(StrEnum):
    """Where an asset path is authored.

    SUBLAYER: an entry of a layer's ``subLayerPaths``.
    REFERENCE: a reference on a prim spec (internal references have no asset path).
    PAYLOAD: a payload on a prim spec.
    ATTRIBUTE: the value of an ``asset`` or ``asset[]`` attribute, such as a texture file.
    """

    SUBLAYER = "sublayer"
    REFERENCE = "reference"
    PAYLOAD = "payload"
    ATTRIBUTE = "attribute"


@dataclass(frozen=True, slots=True)
class MissingAsset:
    """An authored asset path that does not resolve.

    ``asset_path`` is the path as authored. ``layer`` is the identifier of the layer
    that authors it. ``spec_path`` is where in that layer: the prim spec path for a
    reference or payload (with any variant selection, e.g. ``/World/Car{lod=high}Body``),
    the attribute path for an attribute (``/World/Looks/Mat/Tex.inputs:file``), and
    empty for a sublayer. Every field except ``kind`` is text read from scene files.
    """

    kind: AssetRefKind
    asset_path: str
    layer: str
    spec_path: str = ""


@dataclass(frozen=True, slots=True)
class AssetAuditLimits:
    """Bounds for ``SceneGateway.audit_missing_assets``."""

    max_missing: int = 100

    def __post_init__(self) -> None:
        if self.max_missing < 1:
            raise ValueError("max_missing must be >= 1")


@dataclass(frozen=True, slots=True)
class MissingAssetsReport:
    """Result of ``SceneGateway.audit_missing_assets``.

    ``missing`` is in scan order: the stage's layer stack (strongest first), then the
    other layers the stage uses. ``truncated`` is True when ``AssetAuditLimits`` cut the
    scan, so more paths may be missing. ``layers_scanned`` and ``paths_checked``
    (distinct asset paths per layer) count what was scanned before any cut.
    """

    missing: tuple[MissingAsset, ...]
    truncated: bool
    layers_scanned: int
    paths_checked: int


@dataclass(frozen=True, slots=True)
class LayerInfo:
    """One layer of a stage's layer stack.

    ``depth`` is 0 for the session and root layers and grows by one per sublayer level.
    ``session`` marks the session layer and its sublayers. ``dirty`` means unsaved
    changes. ``muted`` layers are listed but not used by the stage. ``missing`` means
    the sublayer path is authored but no layer could be opened for it. A muted or
    missing layer that is not open reports ``anonymous`` and ``dirty`` as False, and
    its own sublayers are not listed. ``identifier`` is text read from scene files.
    """

    identifier: str
    depth: int
    session: bool = False
    anonymous: bool = False
    dirty: bool = False
    muted: bool = False
    missing: bool = False
    edit_target: bool = False


@dataclass(frozen=True, slots=True)
class LayerStackReport:
    """Result of ``SceneGateway.layer_stack``.

    ``layers`` are in strength order, strongest first: the session layer and its
    sublayers, then the root layer and its sublayers, each sublayer tree depth-first.
    ``edit_target`` is the identifier of the layer that receives edits. ``truncated``
    is True when the stack had more layers than were listed.
    """

    layers: tuple[LayerInfo, ...]
    edit_target: str
    truncated: bool = False
