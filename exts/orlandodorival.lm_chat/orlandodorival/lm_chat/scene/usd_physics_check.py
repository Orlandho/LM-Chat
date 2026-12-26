# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What is wrong with the physics of a scene before it plays, from its shapes alone (LMCHAT-144).

A model does not see the scene, and a small one takes a new Cube, which is 2 units wide, for one of 1. Then
half of each domino stands in the floor, and the simulation throws them out of it when the scene starts. Or it
makes the ball and the floor collide, and forgets the ramp. Nothing fails, so a warning after the batch says
it.

``starts_inside`` only looks at shapes that are full: a mesh can be hollow, as a room is.

Pure pxr: no omni imports.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from .usd_author import rigid_body, simulated_body
from .usd_physics import SHAPES

_FULL = frozenset({"Cube", "Sphere", "Cylinder", "Cylinder_1", "Capsule", "Capsule_1"})
_MAX_FULL = 300  # with more of them, nobody looks: it is on Kit's main thread
_DEEP = 0.25  # of the size of the smaller one: with less, the simulation only nudges it
_MAX_NAMED = 4
_FLAT = 1e-9


def check_physics(stage: Usd.Stage, changed: Sequence[Usd.Prim]) -> list[str]:
    """Why the bodies of ``stage`` may not do what is expected, once ``changed`` got their physics."""
    if not any(prim.HasAPI(UsdPhysics.RigidBodyAPI) and simulated_body(prim) for prim in stage.Traverse()):
        return []
    warnings: list[str] = []
    if inside := _starts_inside(stage, changed):
        warnings.append(
            f"these start inside something, and the simulation throws them out: {_named(inside)}. Move them, "
            "or make them smaller: a new Cube is 2 units wide"
        )
    if left := _without_physics(stage):
        warnings.append(
            f"these have no physics, so the bodies go through them: {_named(left)}. Give body static to what "
            "must hold or stop them"
        )
    return warnings


def _named(lines: Sequence[str]) -> str:
    return ", ".join(lines[:_MAX_NAMED]) + (" and more" if len(lines) > _MAX_NAMED else "")


def _without_physics(stage: Usd.Stage) -> list[str]:
    """The first shapes that show and that nobody gave physics. A scene can have thousands."""
    found = (
        str(prim.GetPath())
        for prim in stage.Traverse()
        if str(prim.GetTypeName()) in SHAPES
        and not prim.HasAPI(UsdPhysics.CollisionAPI)
        and rigid_body(prim) is None  # else it is a part that only shows, of a body that collides
        and UsdGeom.Imageable(prim).ComputePurpose() != UsdGeom.Tokens.guide
        and UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible
    )
    return list(itertools.islice(found, _MAX_NAMED + 1))


@dataclass(frozen=True, slots=True)
class _Full:
    """A shape in the world: its middle, and half of each side with its direction.

    ``body`` is what it moves with, or itself.
    """

    path: Sdf.Path
    body: Sdf.Path
    falls: bool
    is_ball: bool
    middle: Gf.Vec3d
    sides: tuple[Gf.Vec3d, ...]

    def reach(self, way: Gf.Vec3d) -> float:
        """How far it goes from its middle in the direction ``way``."""
        parts = [abs(Gf.Dot(side, way)) for side in self.sides]
        return math.hypot(*parts) if self.is_ball else sum(parts)


def _starts_inside(stage: Usd.Stage, changed: Sequence[Usd.Prim]) -> list[str]:
    """The bodies that start deep inside something else, each with how deep and in what.

    One of the two is in ``changed``: the others were told before.
    """
    shapes = _full_shapes(stage)
    paths = [prim.GetPath() for prim in changed]
    joined = _joined(stage)
    found: dict[frozenset[Sdf.Path], str] = {}
    for one in shapes if len(shapes) <= _MAX_FULL else ():
        if not any(one.path.HasPrefix(path) for path in paths):
            continue
        for other in shapes:
            pair = frozenset((one.body, other.body))
            if len(pair) == 1 or pair in found or pair in joined or not (one.falls or other.falls):
                continue
            depth = _depth(one, other)
            if depth > 0:
                falls, there = (one, other) if one.falls else (other, one)
                found[pair] = f"{falls.body} ({depth:.3g} in {there.body})"
    return list(found.values())


def _full_shapes(stage: Usd.Stage) -> list[_Full]:
    time = Usd.TimeCode(stage.GetStartTimeCode())
    places = UsdGeom.XformCache(time)
    found: list[_Full] = []
    for prim in stage.Traverse():
        if str(prim.GetTypeName()) not in _FULL or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        extent = UsdGeom.Boundable.ComputeExtentFromPlugins(UsdGeom.Boundable(prim), time)
        if not extent:
            continue
        low, high = (Gf.Vec3d(corner) for corner in extent)
        pose = places.GetLocalToWorldTransform(prim)
        sides = [pose.TransformDir(Gf.Vec3d.Axis(axis)) * (high[axis] - low[axis]) / 2 for axis in range(3)]
        body = rigid_body(prim)
        owner = prim if body is None else body
        falls = simulated_body(prim) is not None
        is_ball = prim.GetTypeName() == "Sphere"
        middle = pose.Transform((low + high) / 2)
        found.append(_Full(prim.GetPath(), owner.GetPath(), falls, is_ball, middle, tuple(sides)))
    return found


def _depth(one: _Full, other: _Full) -> float:
    """How far one of them has to move to be out of the other. 0 if that is little for its size."""
    between = other.middle - one.middle
    if between.GetLength() > sum(side.GetLength() for side in (*one.sides, *other.sides)):
        return 0.0  # most of them: far apart
    ways = [side.GetNormalized() for side in (*one.sides, *other.sides)]
    ways += [Gf.Cross(first, second).GetNormalized() for first in ways[:3] for second in ways[3:]]
    least, share = math.inf, 0.0
    for way in ways:
        if way.GetLength() < _FLAT:  # two sides in the same direction
            continue
        reaches = one.reach(way), other.reach(way)
        depth = sum(reaches) - abs(Gf.Dot(between, way))
        if depth < least:
            falling = [reach for reach, shape in zip(reaches, (one, other), strict=True) if shape.falls]
            least, share = depth, depth / max(2 * min(falling), _FLAT)
    return least if share > _DEEP else 0.0


def _joined(stage: Usd.Stage) -> set[frozenset[Sdf.Path]]:
    """The pairs that a joint holds: a door may be inside its post, and the two do not collide."""
    found: set[frozenset[Sdf.Path]] = set()
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            ends = [end.GetTargets() for end in (joint.GetBody0Rel(), joint.GetBody1Rel())]
            found.add(frozenset(target for targets in ends for target in targets))
    return found
