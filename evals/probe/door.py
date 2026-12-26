# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Finds a door that opens for a box in a stage, and says what is wrong. How it was made does not matter.

The two are found by the names that the request gives: what has "door" in its name, and what has "box". When
nothing has one of them, any object can be it. Then the scene is played with a hand on the box:

1. the box is held far away: the door must stay where it is;
2. it is put in front of the door, nearly touching it and at its own height: a part of the door must leave
   its place by at least ``OPEN`` of its own size. It can slide, turn or shrink. To become invisible is not
   enough;
3. it is far away again: the door must come back.

The side from which the box comes is not said in the request, so one side of the four is enough.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator
from dataclasses import dataclass

from pxr import Gf, Usd, UsdGeom

from . import Stage
from .bounds import bounds_at
from .physics import start_of, up_of
from .playing import STEPS_PER_SECOND, Act, Playing

OPEN = 0.25
SHUT = 0.05
_FAR = 100.0  # times the size of the two, and at least as many units
_GAP = 0.1  # of the size of the box
_NEAR_AT, _AWAY_AT, _END = 3.0, 13.0, 23.0  # ten seconds to open, and as long to close
_MAX_PAIRS = 24
NOT_FOUND, MOVES_ALONE, STAYS_SHUT, STAYS_OPEN = range(4)
"""How far a pair got before it failed."""


@dataclass(frozen=True, slots=True)
class _Fault:
    step: int
    reason: str


def why_no_door(copy: Callable[[], Stage], door: str, box: str, programs: Collection[str] = ()) -> str | None:
    """Why nothing called ``door`` opens for something called ``box``, or None.

    ``copy`` gives a copy of the stage for each play. ``programs`` is the code that may run.
    """
    worst = _Fault(NOT_FOUND, f"there is no {door} and {box}: the stage has fewer than two objects")
    for number, (one, other) in enumerate(_pairs(copy(), door, box)):
        if number == _MAX_PAIRS:
            break
        fault = _fault_of(copy, one, other, programs)
        if fault is None:
            return None
        worst = max(worst, fault, key=lambda found: found.step)
    return worst.reason


def _pairs(stage: Usd.Stage, door: str, box: str) -> Iterator[tuple[str, str]]:
    things = _things(stage)
    objects = [prim for prim in stage.Traverse() if prim.IsA(UsdGeom.Xformable) and _has_shape(prim)]
    doors, boxes = (
        [prim for prim in objects if word.casefold() in prim.GetName().casefold()] for word in (door, box)
    )
    for one in _outermost(doors, without=boxes) or _outermost(things, without=boxes):
        for other in _outermost(boxes, without=[one]) or _outermost(things, without=[one]):
            yield str(one.GetPath()), str(other.GetPath())


def _things(stage: Usd.Stage) -> list[Usd.Prim]:
    """The objects of the stage, whatever they are called: what is in the one group that has them all."""
    inside = [prim for prim in stage.GetPseudoRoot().GetChildren() if _has_shape(prim)]
    while len(inside) == 1 and (deeper := [prim for prim in inside[0].GetChildren() if _has_shape(prim)]):
        inside = deeper
    return inside


def _has_shape(prim: Usd.Prim) -> bool:
    return any(part.IsA(UsdGeom.Gprim) for part in Usd.PrimRange(prim))


def _outermost(prims: list[Usd.Prim], without: list[Usd.Prim]) -> list[Usd.Prim]:
    """Those of ``prims`` that are in no other one, once a group that holds one of ``without`` is left out."""
    fit = [prim for prim in prims if not any(_related(prim, other) for other in without)]
    return [prim for prim in fit if not any(prim != other and _is_in(prim, other) for other in fit)]


def _is_in(prim: Usd.Prim, group: Usd.Prim) -> bool:
    return bool(prim.GetPath().HasPrefix(group.GetPath()))


def _related(one: Usd.Prim, other: Usd.Prim) -> bool:
    return _is_in(one, other) or _is_in(other, one)


def _fault_of(copy: Callable[[], Stage], door: str, box: str, programs: Collection[str]) -> _Fault | None:
    worst: _Fault | None = None
    for near, far in _places(copy(), door, box):
        acts = [
            Act(0, carry=box, to=far),
            Act(_NEAR_AT, carry=box, to=near),
            Act(_AWAY_AT, carry=box, to=far),
        ]
        playing = Playing(copy(), [door], acts, programs)
        last = _AWAY_AT - 0.1  # and the step before it: a door that flickers is open in one of the two
        times = (0, _NEAR_AT / 2, _NEAR_AT - 0.1, last - 1 / STEPS_PER_SECOND, last, _END)
        *alone, before, with_box, after = [moment.opened(door) for moment in playing.moments(*times)]
        with_box = min(before, with_box)
        if max(alone) > SHUT:
            reason = f"{door} moves while {box} is far away"
            return _Fault(MOVES_ALONE, _with(reason, playing.problems))  # from any side
        if with_box >= OPEN and after <= SHUT:
            return None
        if with_box < OPEN:
            fault = _Fault(STAYS_SHUT, f"{door} does not open when {box} is right in front of it")
        else:
            fault = _Fault(STAYS_OPEN, f"{door} opens for {box}, and does not come back when it is far away")
        fault = _Fault(fault.step, _with(fault.reason, playing.problems))
        worst = fault if worst is None else max(worst, fault, key=lambda found: found.step)
    return worst


def _with(reason: str, problems: list[str]) -> str:
    return "; ".join([reason, *problems])


def _places(
    stage: Usd.Stage, door: str, box: str
) -> Iterator[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    """For each side of the door, the place for the box in front of it, and one far away on that side."""
    bounds, up = bounds_at(start_of(stage)), up_of(stage)
    wall, crate = (
        bounds.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange() for path in (door, box)
    )
    sizes = wall.GetSize(), crate.GetSize()
    middle = wall.GetMidpoint()
    middle += up * Gf.Dot(crate.GetMidpoint() - middle, up)  # it comes at its own height
    away = _FAR * max(1.0, *(size.GetLength() for size in sizes))
    for way in (sign * Gf.Vec3d.Axis(axis) for axis in range(3) if not up[axis] for sign in (1, -1)):
        touching = sum(abs(Gf.Dot(size, way)) for size in sizes) / 2
        near = middle + way * (touching + _GAP * sizes[1].GetLength())
        yield tuple(near), tuple(near + way * away)
