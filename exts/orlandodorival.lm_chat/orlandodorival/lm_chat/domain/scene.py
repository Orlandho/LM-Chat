# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Typed scene operations and read models. No USD types: paths are strings."""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import TypeAlias

from .values import Vec3

AttrValue: TypeAlias = bool | int | float | str | tuple[float, ...]

MAX_PATH_LEVELS = 128
"""The deepest prim path of an operation, or of the root of a read.

USD makes every prim on the way to a new one, and each level costs more than the one before: 10,000 levels
hold Omniverse for tens of seconds, and 60,000 end it (LMCHAT-81). A full batch at this depth takes about a
second. It is four times what ``scene_snapshot`` can show below its root.
"""


def _check_prim_path(path: str) -> None:
    if not path.startswith("/") or path == "/" or path.endswith("/"):
        raise ValueError(f"not an absolute prim path: {path!r}")
    levels = path.count("/")
    if levels > MAX_PATH_LEVELS:  # without the path, which is long
        raise ValueError(f"the prim path has {levels} levels, and at most {MAX_PATH_LEVELS} are allowed")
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
        # USD ignores everything after a NUL: the user would approve another name than the one set.
        if has_control_characters(self.name):
            raise ValueError(f"control characters are not allowed in an attribute name: {self.name!r}")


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
    """Move or rename a prim. Its world transform and what points to it are kept."""

    path: str
    new_path: str

    def __post_init__(self) -> None:
        _check_prim_path(self.path)
        _check_prim_path(self.new_path)


SceneOp: TypeAlias = (
    CreatePrim | DeletePrims | SetTransform | SetAttribute | BindMaterial | GroupPrims | MovePrim
)


@dataclass(frozen=True, slots=True)
class OldValue:
    """What is there now, in the place of one field of an operation.

    ``value`` has the form that the operation takes, so the two can be compared. It is None when there is
    nothing. A long text or list is cut: ``value`` is its start, and ``length`` how many characters or numbers
    there are in all. ``length`` is 0 when ``value`` is whole.
    """

    value: AttrValue | None
    length: int = 0


ValuesBefore: TypeAlias = Mapping[str, OldValue]
"""What one operation takes the place of, by the name of its field: ``translate``, ``rotate_xyz_deg``,
``scale``, ``value`` or ``material_path``. ``path`` and ``name`` are there, with None, only when there is no
such prim or attribute. A field that is not there is not known: say nothing about it.
"""


@dataclass(frozen=True, slots=True)
class ApplyResult:
    """Outcome of a successful ``SceneGateway.apply`` call.

    ``created_paths`` lists prims that exist after the batch and did not before
    (CreatePrim, GroupPrims, MovePrim destinations), in op order. ``stale_layers`` names
    the layers the gateway does not edit that still point to the old path of a moved prim
    (relationships, connections, references). Their identifiers are text from scene files.
    ``followers`` are prims that reference a moved prim and take its new transform ops, so
    they may have moved too. Both list the first ones only; the counts are the totals.
    ``nested_default_prim`` is the new path of the default prim when the batch moved it below
    another prim, where USD before 24.08 does not find it.
    """

    applied: int
    created_paths: tuple[str, ...] = ()
    stale_layers: tuple[str, ...] = ()
    stale_layer_count: int = 0
    followers: tuple[str, ...] = ()
    follower_count: int = 0
    nested_default_prim: str | None = None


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


class UncheckedReason(StrEnum):
    """Why an asset audit did not look an asset path up.

    NETWORK: the lookup could contact another machine (a UNC path, any ``scheme://``
    path, or a path relative to a layer or searched in a folder on one). The audit never
    does that, so it cannot tell whether the file exists.
    EXPRESSION: an Sdf variable expression that could not be evaluated: it is invalid, or
    a referenced layer authors it and its value depends on variables of that layer.
    """

    NETWORK = "network"
    EXPRESSION = "expression"


@dataclass(frozen=True, slots=True)
class UncheckedAsset:
    """An authored asset path an audit did not look up. The fields are as in ``MissingAsset``."""

    reason: UncheckedReason
    kind: AssetRefKind
    asset_path: str
    layer: str
    spec_path: str = ""


class AuditStop(StrEnum):
    """Which ``AssetAuditLimits`` bound stopped an asset audit before it scanned everything.

    MAX_MISSING: ``max_missing`` paths were listed and one more was found.
    MAX_SPECS: ``max_specs`` prim and property specs were read.
    MAX_PATHS: ``max_paths`` distinct paths were resolved.
    TIME_BUDGET: the audit ran for ``time_budget_s`` seconds.
    """

    MAX_MISSING = "max_missing"
    MAX_SPECS = "max_specs"
    MAX_PATHS = "max_paths"
    TIME_BUDGET = "time_budget"


@dataclass(frozen=True, slots=True)
class AssetAuditLimits:
    """Bounds for ``SceneGateway.audit_missing_assets``.

    ``max_missing`` bounds the output. ``max_specs``, ``max_paths`` and
    ``time_budget_s`` bound the work, which runs on Kit's main thread: specs read,
    distinct paths resolved and wall-clock seconds. The first bound reached stops the
    audit (``MissingAssetsReport.stopped``).
    """

    max_missing: int = 100
    max_specs: int = 200_000
    max_paths: int = 5_000
    time_budget_s: float = 0.25

    def __post_init__(self) -> None:
        for name in ("max_missing", "max_specs", "max_paths"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        if not 0 < self.time_budget_s < math.inf:
            raise ValueError("time_budget_s must be a positive finite number")


@dataclass(frozen=True, slots=True)
class MissingAssetsReport:
    """Result of ``SceneGateway.audit_missing_assets``.

    ``missing`` is in scan order: the stage's layer stack (strongest first), then the
    other layers the stage uses. ``layers_scanned`` of ``layers_total`` layers were
    scanned (the last one partly when the audit stopped early). ``specs_checked``
    counts prim and property specs read and ``paths_checked`` the distinct paths
    resolved. ``modules_skipped`` counts distinct material modules that were not
    checked: ``info:*:sourceAsset`` search paths such as ``OmniPBR.mdl``, which the
    renderer finds on its own module search paths, not through ``Ar``.

    ``network_unchecked`` and ``expressions_unchecked`` count the paths that were not
    looked up for each ``UncheckedReason``, once per layer that authors them.
    ``unchecked_examples`` holds the first few of each. ``stopped`` names the bound that
    cut the audit, or is None when no bound did.

    Files that exist but were not scanned, because the audit opens nothing:
    ``layers_muted`` counts the layers muted on the stage, and ``layers_not_open`` the
    distinct files that a sublayer, reference or payload names and the stage has not
    opened (in an unselected variant, an unloaded payload, or below an inactive prim).
    ``prims_with_clips`` counts the prim specs with value clips, whose files are never
    checked.

    An empty ``missing`` means that nothing is missing only when ``complete`` is True,
    and even then it says nothing about asset paths in metadata (such as ``customData``
    and ``assetInfo``), which an audit never checks or counts.
    """

    missing: tuple[MissingAsset, ...]
    layers_scanned: int
    layers_total: int
    specs_checked: int
    paths_checked: int
    modules_skipped: int = 0
    stopped: AuditStop | None = None
    network_unchecked: int = 0
    expressions_unchecked: int = 0
    unchecked_examples: tuple[UncheckedAsset, ...] = ()
    layers_muted: int = 0
    layers_not_open: int = 0
    prims_with_clips: int = 0

    @property
    def truncated(self) -> bool:
        """True when a bound stopped the audit, so more paths may be missing."""
        return self.stopped is not None

    @property
    def unchecked(self) -> int:
        """How many paths were read but not looked up, material modules included."""
        return self.network_unchecked + self.expressions_unchecked + self.modules_skipped

    @property
    def complete(self) -> bool:
        """True when the audit left out nothing that it knows of.

        No bound stopped it, every path it read was looked up or matched with an open
        layer, no layer is muted, the stage has open every file its sublayers, references
        and payloads name, and no prim has value clips. Asset paths in metadata are never
        checked and do not make this False.
        """
        left_out = self.unchecked + self.layers_muted + self.layers_not_open + self.prims_with_clips
        return not self.truncated and not left_out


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
    ``edit_target`` is the identifier of the layer that receives edits, or None when that
    layer is no longer open. ``truncated`` is True when the stack had more layers than
    were listed.
    """

    layers: tuple[LayerInfo, ...]
    edit_target: str | None
    truncated: bool = False
