# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Typed scene operations and read models. No USD types: paths are strings."""

from __future__ import annotations

import itertools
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


def _check_name(name: str) -> None:
    if not name:
        raise ValueError("attribute name is required")
    # USD ignores everything after a NUL: the user would approve another name than the one set.
    if has_control_characters(name):
        raise ValueError(f"control characters are not allowed in an attribute name: {name!r}")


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
        _check_name(self.name)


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


TRANSFORM_FIELDS = ("translate", "rotate_xyz_deg", "scale")
"""The parts of a local transform. ``Animate`` and ``React`` take them as a name, as that of an attribute."""

MAX_KEYS = 1000
"""The most keys of one ``Animate``."""


@dataclass(frozen=True, slots=True)
class Animate:
    """Give one value of a prim keys over time, in place of the ones it has. It moves while the scene plays.

    ``name`` is one of ``TRANSFORM_FIELDS`` or an attribute. ``times`` are in seconds from the start of the
    scene, each one later than the one before, and ``values`` has the value at each of them, in the form that
    ``SetTransform`` or ``SetAttribute`` takes. Without any, the value stops moving and keeps its first one.
    """

    path: str
    name: str
    times: tuple[float, ...]
    values: tuple[AttrValue, ...]

    def __post_init__(self) -> None:
        _check_prim_path(self.path)
        _check_name(self.name)
        if len(self.times) != len(self.values):
            raise ValueError(
                f"times has {len(self.times)} items and values has {len(self.values)}: "
                "there must be one value for each time"
            )
        if len(self.times) > MAX_KEYS:
            raise ValueError(f"at most {MAX_KEYS} keys are allowed, not {len(self.times)}")
        if any(time < 0 for time in self.times):
            raise ValueError("times are seconds from the start of the scene, so none can be negative")
        if any(later <= earlier for earlier, later in itertools.pairwise(self.times)):
            raise ValueError("each time must be later than the one before")


class PhysicsBody(StrEnum):
    """How an object takes part in the simulation."""

    DYNAMIC = "dynamic"
    """It falls, rolls, and is pushed by the others."""
    STATIC = "static"
    """It stays where it is, and the others hit it: a floor, a wall, a ramp."""
    KINEMATIC = "kinematic"
    """It moves only as an animation or a reaction says, and pushes the others: a door, a lift."""
    NONE = "none"
    """No physics: the others go through it."""


@dataclass(frozen=True, slots=True)
class SetPhysics:
    """Give a prim, with all the shapes inside it, a part in the simulation. None keeps the value.

    ``mass`` is in kilograms. ``friction`` is 0 for ice and about 1 for rubber. ``bounce`` goes from 0, which
    does not bounce, to 1.
    """

    path: str
    body: PhysicsBody
    mass: float | None = None
    friction: float | None = None
    bounce: float | None = None

    def __post_init__(self) -> None:
        _check_prim_path(self.path)
        if self.mass is not None and self.mass <= 0:
            raise ValueError("mass must be more than 0")
        if self.mass is not None and self.body is not PhysicsBody.DYNAMIC:
            raise ValueError(f"mass is for a dynamic body, not for a {self.body} one")
        if self.friction is not None and self.friction < 0:
            raise ValueError("friction must not be negative")
        if self.bounce is not None and not 0 <= self.bounce <= 1:
            raise ValueError("bounce must be from 0 to 1")
        if self.body is PhysicsBody.NONE and (self.friction is not None or self.bounce is not None):
            raise ValueError("an object without physics has no friction or bounce")


class JointKind(StrEnum):
    """What a joint lets its two bodies do."""

    FIXED = "fixed"
    """Nothing: they move as one."""
    HINGE = "hinge"
    """Turn about the axis: a door, a wheel, a pendulum."""
    SLIDER = "slider"
    """Slide along the axis: a drawer, a lift."""
    BALL = "ball"
    """Turn about any axis, around one point."""


AXES = ("x", "y", "z")

MAX_HINGE_LIMIT = 359.0
"""In degrees. The simulation takes no limit of a full turn or more, and then the joint has none."""


@dataclass(frozen=True, slots=True)
class AddJoint:
    """Join ``body1`` to ``body0``, or to the world, at a new prim. It takes the place of a joint there.

    ``axis`` is one of the world, by default the one that points up, and ``anchor`` a point in it, by default
    the one where ``body1`` is. The rest is for a HINGE, in degrees, and for a SLIDER, in the units of the
    stage, and 0 is how the two are now: ``lower`` and ``upper`` are how far it can go. ``motor_speed`` keeps
    it moving, by the second, and ``motor_target`` takes it to a place and holds it there.
    """

    path: str
    kind: JointKind
    body1: str
    body0: str | None = None
    axis: str | None = None
    anchor: Vec3 | None = None
    lower: float | None = None
    upper: float | None = None
    motor_speed: float | None = None
    motor_target: float | None = None

    def __post_init__(self) -> None:
        _check_prim_path(self.path)
        _check_prim_path(self.body1)
        if self.body0 is not None:
            _check_prim_path(self.body0)
            if self.body0 == self.body1:
                raise ValueError("body0 and body1 must be two objects")
        if self.axis is not None and self.axis not in AXES:
            raise ValueError(f"axis must be one of {', '.join(AXES)}")
        for_axis = (self.lower, self.upper, self.motor_speed, self.motor_target)
        has_axis = self.kind in (JointKind.HINGE, JointKind.SLIDER)
        if not has_axis and any(value is not None for value in for_axis):
            raise ValueError(
                f"lower, upper and a motor are for a hinge or a slider, not for a {self.kind} joint"
            )
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            raise ValueError("lower must not be more than upper")
        limits = [limit for limit in (self.lower, self.upper) if limit is not None]
        if self.kind is JointKind.HINGE and any(abs(limit) > MAX_HINGE_LIMIT for limit in limits):
            raise ValueError(
                f"the limits of a hinge go from {-MAX_HINGE_LIMIT:g} to {MAX_HINGE_LIMIT:g} degrees; "
                "without limits it turns freely"
            )
        if self.motor_speed is not None and self.motor_target is not None:
            raise ValueError("give the motor a speed or a target, not both")


MAX_REACTION_SECONDS = 3600.0
_NAMED_KEYS = ("UP", "DOWN", "LEFT", "RIGHT", "ENTER")
REACTION_KEYS = (*"ABCDEFGHIJKLMNOPQRSTUVWXYZ", *"0123456789", *_NAMED_KEYS)
"""The keys that a scene can listen to. Not the space bar, which plays and pauses the scene in Omniverse."""


@dataclass(frozen=True, slots=True)
class React:
    """While the scene plays, a prim has two states: as it is, and with ``value`` for ``name``.

    ``name`` and ``value`` are as in ``Animate``, and the change takes ``seconds``, there and back. One of
    these says which of the two states it has:

    - ``watch`` with ``distance``: the second one while the prim ``watch`` is near. It is near when it is not
      farther than ``distance``, in the units of the stage, from ``near``: another prim, or, by default, the
      place that ``path`` has when the scene starts;
    - ``key``: each press of that key of the keyboard (``REACTION_KEYS``) goes to the other state;
    - ``click``: each click of the user on that prim does;
    - ``follow``: the state that the reactions of that prim have, so one thing leads to another.

    A prim has one reaction for each name: another one takes its place.
    """

    path: str
    watch: str | None
    distance: float | None
    name: str
    value: AttrValue
    near: str | None = None
    seconds: float = 1.0
    key: str | None = None
    click: str | None = None
    follow: str | None = None

    def __post_init__(self) -> None:
        _check_prim_path(self.path)
        _check_name(self.name)
        for other in (self.watch, self.near, self.click, self.follow):
            if other is not None:
                _check_prim_path(other)
        if sum(one is not None for one in (self.watch, self.key, self.click, self.follow)) != 1:
            raise ValueError("say one of: watch with distance, key, click or follow")
        if self.watch is not None:
            if self.distance is None:
                raise ValueError("watch needs a distance: how near is near")
            if self.distance <= 0:
                raise ValueError("distance must be more than 0")
            if self.watch == (self.near or self.path):
                raise ValueError("watch must be another prim than the one that it comes near to")
        elif self.distance is not None or self.near is not None:
            raise ValueError("distance and near go with watch")
        if self.key is not None and self.key not in REACTION_KEYS:
            raise ValueError(f"key must be a letter, a digit or one of {', '.join(_NAMED_KEYS)}")
        if self.follow == self.path:
            raise ValueError("follow must be another prim, which has a reaction of its own")
        if not 0 <= self.seconds <= MAX_REACTION_SECONDS:
            raise ValueError(f"seconds must be from 0 to {MAX_REACTION_SECONDS:g}")


MAX_SCRIPT_CHARS = 100_000


MAX_LENGTH_S = 86_400.0


@dataclass(frozen=True, slots=True)
class SetLength:
    """The scene lasts ``seconds`` from its start. What Play does at its end is up to the host."""

    seconds: float

    def __post_init__(self) -> None:
        if not 0 < self.seconds <= MAX_LENGTH_S:
            raise ValueError(f"seconds must be more than 0, and at most {MAX_LENGTH_S:g}")


@dataclass(frozen=True, slots=True)
class SetScript:
    """Keep a Python program in the scene, at a prim of its own. LM Chat runs it while the scene plays.

    It takes the place of a program that is there already. What a program is: ``scene.scene_player``.
    """

    path: str
    code: str

    def __post_init__(self) -> None:
        _check_prim_path(self.path)
        if not self.code.strip():
            raise ValueError("the code is empty")
        if len(self.code) > MAX_SCRIPT_CHARS:
            raise ValueError(f"the code is longer than {MAX_SCRIPT_CHARS} characters")
        if "\0" in self.code:  # USD ends a text there: another program would run than the approved one
            raise ValueError("the code has a NUL character")


MotionOp: TypeAlias = Animate | SetPhysics | AddJoint | React | SetLength
"""The operations that make a scene move by itself, from data only: none of them runs code."""

SceneOp: TypeAlias = (
    CreatePrim
    | DeletePrims
    | SetTransform
    | SetAttribute
    | BindMaterial
    | GroupPrims
    | MovePrim
    | MotionOp
    | SetScript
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
    ``motion`` says what the batch left moving, one line for each prim, and ``motion_warnings`` why
    something may not move as asked. Their paths are text from the scene.
    """

    applied: int
    created_paths: tuple[str, ...] = ()
    stale_layers: tuple[str, ...] = ()
    stale_layer_count: int = 0
    followers: tuple[str, ...] = ()
    follower_count: int = 0
    nested_default_prim: str | None = None
    motion: tuple[str, ...] = ()
    motion_warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ProgramTrial:
    """What a program of the scene did in the second in which it was tried (``SceneGateway.try_program``).

    ``fault`` is empty if nothing went wrong. ``changed`` are the paths of the properties that it changed, and
    ``printed`` is what it printed, cut. ``inputs``: see ``PlayReport``.
    """

    fault: str
    changed: tuple[str, ...] = ()
    printed: str = ""
    inputs: tuple[str, ...] = ()


class PlayAction(StrEnum):
    """What the buttons of the timeline do.

    ``TEST`` is Play, a look at what moves, and Stop. ``STEP`` plays one frame, and pauses.
    """

    TEST = "test"
    START = "start"
    PAUSE = "pause"
    STEP = "step"
    STOP = "stop"


@dataclass(frozen=True, slots=True)
class PlayReport:
    """What happened while the scene played for ``seconds``.

    ``moved`` and ``still`` have a line for each object that can move, and ``changed`` the paths of the other
    properties that its logic changed. ``problems`` says what could not run. ``inputs`` has a line for each
    key that was pressed and each object that was clicked in place of the user, to see what that does.
    """

    seconds: float
    moved: tuple[str, ...] = ()
    still: tuple[str, ...] = ()
    changed: tuple[str, ...] = ()
    problems: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()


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
    or the gateway cannot compute them. ``motion`` says what makes the prim move: its keys,
    physics, joint, reactions or program, one line for each.
    """

    path: str
    type_name: str
    attributes: tuple[AttributeInfo, ...]
    children: tuple[str, ...]
    material_binding: str | None = None
    world_bbox: tuple[Vec3, Vec3] | None = None
    motion: tuple[str, ...] = ()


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
