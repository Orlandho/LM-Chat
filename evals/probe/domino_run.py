# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Finds a ball, a ramp and a row of dominoes in a stage, whatever their names, and says what is wrong.

Nothing simulates here, so this is not a proof that the dominoes fall. It looks for what they need to:

- the **ball** is a dynamic body with a sphere, and its middle is above the surface of a ramp;
- a **ramp** collides, does not move, and is tilted there; one of them goes down towards the row;
- a **domino** is another dynamic body that collides and stands: upright, and clearly higher than thick;
- the **row** is at least three of them, or as many as asked for. Each one can fall on the next: it is in
  front of its flat side, apart from it, and not farther away than the domino is high. None is inside another;
- something that collides and does not move is **under each** domino.

The tolerances are wide, because a simulation forgives as much: a domino may start a little inside the floor
or fall on it from its own height, and a row may curve.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from pxr import Gf, Usd, UsdGeom

from . import Stage
from .bounds import bounds_at, own_bound
from .physics import DYNAMIC, body_of, colliders_in, kind_of, start_of, up_of

RAMP_TILT_DEG = 3.0
UPRIGHT_DEG = 10.0
HIGHER_THAN_THICK = 1.5
WIDER_THAN_THICK = 0.8  # the flat side falls on the next one: below this, the domino falls the other way
INTO_THE_FLOOR = 0.25  # of the height of the domino
ABOVE_THE_FLOOR = 1.0  # the same
_FAR = 1e6  # a Plane has no end in the simulation
_FLAT = 1e-9
# The corners of a box, as Gf.Range3d counts them, for each of its sides.
_SIDES = ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5))


@dataclass(frozen=True, slots=True)
class _Block:
    """The box around a body, in the world: its middle, and half of each side with its direction."""

    path: str
    middle: Gf.Vec3d
    sides: tuple[Gf.Vec3d, ...]

    def reach(self, way: Gf.Vec3d) -> float:
        """How far it goes from its middle in the direction ``way``."""
        return sum(abs(Gf.Dot(side, way)) for side in self.sides)


@dataclass(frozen=True, slots=True)
class _Surface:
    """A point on something that collides and does not move, right below or above another point."""

    path: str
    height: float
    normal: Gf.Vec3d


def why_no_domino_run(stage: Stage, count: int = 3) -> str | None:
    """Why ``stage`` has no ball that rolls down a ramp to a row of ``count`` dominoes, or None."""
    return _Room(stage).fault(count)


class _Room:
    def __init__(self, stage: Usd.Stage) -> None:
        self._time = start_of(stage)
        self._up = up_of(stage)
        self._places = UsdGeom.XformCache(self._time)
        self._bounds = bounds_at(self._time)
        shapes = [prim for prim in stage.Traverse() if prim.IsA(UsdGeom.Gprim) and colliders_in(prim)]
        bodies = {body.GetPath(): body for shape in shapes if (body := body_of(shape)) is not None}
        dynamic = [body for body in bodies.values() if kind_of(body) == DYNAMIC]
        self._balls = [body for body in dynamic if _has_sphere(body)]
        self._others = [self._block(body) for body in dynamic if not _has_sphere(body)]
        self._holds = [(shape, list(self._triangles(shape))) for shape in shapes if self._stays(shape)]

    def fault(self, count: int) -> str | None:
        dominoes = [block for block in self._others if self._stands(block)]
        if len(dominoes) < count:
            return (
                f"{len(dominoes)} of {len(self._others)} dynamic bodies that are no ball stand upright and "
                f"are higher than thick: at least {count} dominoes are needed"
            )
        row = self._longest_row(dominoes)
        if len(row) < count:
            return (
                f"only {len(row)} of {len(dominoes)} dominoes stand in a row in which each one can fall on "
                f"the next: at least {count} are needed"
            )
        for number, one in enumerate(row):
            inside = next((other for other in row[number + 1 :] if self._overlap(one, other)), None)
            if inside is not None:
                return f"the dominoes {one.path} and {inside.path} are inside each other"
            if not self._is_held(one):
                return f"nothing that collides and does not move is right under the domino {one.path}"
        return self._ball_fault(row)

    def _ball_fault(self, row: Sequence[_Block]) -> str | None:
        if not self._balls:
            return "there is no dynamic ball with collisions"
        ramps = [ramp for ball in self._balls for ramp in self._ramps_at(self._block(ball).middle)]
        if not ramps:
            return f"the ball {self._balls[0].GetPath()} is not above a tilted ramp that stays where it is"
        middle = sum((one.middle for one in row), Gf.Vec3d(0)) / len(row)
        # Also the other ramps: the first one of a zigzag goes the other way.
        for shape, triangles in self._holds:
            place = self._block(shape).middle
            for surface in self._surfaces(shape, triangles, place):
                if self._is_tilted(surface) and Gf.Dot(self._flat(surface.normal), middle - place) > 0:
                    return None
        return f"the ramp {ramps[0].path} goes down away from the dominoes"

    # ------------------------------------------------------------------ dominoes

    def _block(self, prim: Usd.Prim) -> _Block:
        bound = own_bound(self._bounds, prim)
        pose, half = self._places.GetLocalToWorldTransform(prim), bound.GetSize() / 2
        sides = [pose.TransformDir(Gf.Vec3d.Axis(axis)) * half[axis] for axis in range(3)]
        return _Block(str(prim.GetPath()), pose.Transform(bound.GetMidpoint()), tuple(sides))

    def _split(self, block: _Block) -> tuple[Gf.Vec3d, Gf.Vec3d, Gf.Vec3d]:
        """The side of ``block`` that points up the most, and the thinner and the wider one of the others."""
        rises = [abs(Gf.Dot(side.GetNormalized(), self._up)) for side in block.sides]
        tall = rises.index(max(rises))
        one, other = (block.sides[(tall + step) % 3] for step in (1, 2))
        thin, wide = (one, other) if one.GetLength() <= other.GetLength() else (other, one)
        return block.sides[tall], thin, wide

    def _stands(self, block: _Block) -> bool:
        if min(side.GetLength() for side in block.sides) < _FLAT:
            return False
        tall, thin, _ = self._split(block)
        upright = abs(Gf.Dot(tall.GetNormalized(), self._up)) >= math.cos(math.radians(UPRIGHT_DEG))
        return upright and tall.GetLength() >= HIGHER_THAN_THICK * thin.GetLength()

    def _hits(self, one: _Block, other: _Block) -> bool:
        """Whether ``one`` can fall on ``other``, over one of its flat sides."""
        tall, thin, wide = self._split(one)
        ways = [(thin, wide)]
        if thin.GetLength() >= WIDER_THAN_THICK * wide.GetLength():  # nearly square: over any side
            ways.append((wide, thin))
        between = other.middle - one.middle
        height = 2 * tall.GetLength()
        for over, along in ways:
            way, aside = over.GetNormalized(), along.GetNormalized()
            gap = abs(Gf.Dot(between, way)) - one.reach(way) - other.reach(way)
            if (
                0 < gap <= height
                and abs(Gf.Dot(between, aside)) < one.reach(aside) + other.reach(aside)
                and abs(Gf.Dot(between, self._up)) < height / 2
            ):
                return True
        return False

    def _longest_row(self, dominoes: Sequence[_Block]) -> list[_Block]:
        """The most dominoes that are linked, one after another, by those that can fall on each other."""
        left, longest = list(dominoes), list[_Block]()
        while left:
            row = [left.pop()]
            for one in row:  # it grows meanwhile
                linked = [other for other in left if self._hits(one, other) or self._hits(other, one)]
                row += linked
                left = [other for other in left if other not in linked]
            longest = max(longest, row, key=len)
        return sorted(longest, key=lambda one: one.path)

    def _overlap(self, one: _Block, other: _Block) -> bool:
        ways = [side.GetNormalized() for side in (*one.sides, *other.sides)]
        between = other.middle - one.middle
        return all(abs(Gf.Dot(between, way)) < one.reach(way) + other.reach(way) - _FLAT for way in ways)

    def _is_held(self, block: _Block) -> bool:
        height = 2 * block.reach(self._up)
        bottom = Gf.Dot(block.middle, self._up) - height / 2
        return any(
            -INTO_THE_FLOOR * height <= bottom - surface.height <= ABOVE_THE_FLOOR * height
            for shape, triangles in self._holds
            for surface in self._surfaces(shape, triangles, block.middle)
        )

    # ------------------------------------------------------------------ what stays where it is

    def _stays(self, shape: Usd.Prim) -> bool:
        """Whether nothing moves ``shape``. A kinematic body without keys is as good as a static one."""
        if kind_of(shape) == DYNAMIC:
            return False
        while shape and shape.IsA(UsdGeom.Xformable):
            if UsdGeom.Xformable(shape).TransformMightBeTimeVarying():
                return False
            shape = shape.GetParent()
        return True

    def _ramps_at(self, place: Gf.Vec3d) -> list[_Surface]:
        height = Gf.Dot(place, self._up)
        found = [one for shape, sides in self._holds for one in self._surfaces(shape, sides, place)]
        return [one for one in found if one.height <= height and self._is_tilted(one)]

    def _is_tilted(self, surface: _Surface) -> bool:
        return Gf.Dot(surface.normal, self._up) < math.cos(math.radians(RAMP_TILT_DEG))

    def _flat(self, way: Gf.Vec3d) -> Gf.Vec3d:
        """The part of ``way`` that does not point up or down. For a normal: where its surface goes down."""
        return way - self._up * Gf.Dot(way, self._up)

    def _surfaces(
        self, shape: Usd.Prim, triangles: Sequence[tuple[Gf.Vec3d, ...]], place: Gf.Vec3d
    ) -> list[_Surface]:
        """The top of ``shape`` on the vertical line through ``place``: none, or one."""
        found: list[_Surface] = []
        for a, b, c in triangles:
            normal = Gf.Cross(b - a, c - a)
            steep = Gf.Dot(normal, self._up)
            if abs(steep) < _FLAT:  # upright, or without an area
                continue
            hit = place + self._up * (Gf.Dot(a - place, normal) / steep)
            turns = [Gf.Dot(Gf.Cross(q - p, hit - p), normal) for p, q in ((a, b), (b, c), (c, a))]
            if min(turns) >= -_FLAT * Gf.Dot(normal, normal):
                up = normal.GetNormalized() * math.copysign(1, steep)
                found.append(_Surface(str(shape.GetPath()), Gf.Dot(hit, self._up), up))
        return [max(found, key=lambda one: one.height)] if found else []

    def _triangles(self, shape: Usd.Prim) -> Iterator[tuple[Gf.Vec3d, ...]]:
        """The surface of ``shape`` in the world. What is round, and holds nothing here, is its box."""
        faces: list[tuple[int, ...]] = []
        if shape.IsA(UsdGeom.Mesh):
            points, corners = (_values(shape, name, self._time) for name in ("points", "faceVertexIndices"))
            first = 0
            for size in _values(shape, "faceVertexCounts", self._time):
                faces.append(tuple(corners[first : first + size]))
                first += size
        elif shape.IsA(UsdGeom.Plane):
            normal = "XYZ".index(str(UsdGeom.Plane(shape).GetAxisAttr().Get()))
            one, other = (Gf.Vec3d.Axis((normal + step) % 3) * _FAR for step in (1, 2))
            points, faces = [one + other, one - other, -one - other, other - one], [(0, 1, 2, 3)]
        else:
            bound = own_bound(self._bounds, shape)
            points, faces = [bound.GetCorner(index) for index in range(8)], list(_SIDES)
        pose = self._places.GetLocalToWorldTransform(shape)
        placed = [pose.Transform(Gf.Vec3d(point)) for point in points]
        for face in faces:
            for second, third in itertools.pairwise(face[1:]):
                yield placed[face[0]], placed[second], placed[third]


def _values(shape: Usd.Prim, name: str, time: Usd.TimeCode) -> Sequence[Any]:
    return shape.GetAttribute(name).Get(time) or ()


def _has_sphere(body: Usd.Prim) -> bool:
    return any(part.IsA(UsdGeom.Sphere) for part in colliders_in(body))
