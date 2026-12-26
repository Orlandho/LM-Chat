# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Plays a stage as a user does, and says where things are at given moments.

The logic of the scene runs in the ``ScenePlayer`` of the product, with the programs that the scripted user
approved, because nothing else can run it. What is measured does not come from there: the places are read
from the stage with ``pxr``. Keys over time are plain USD. Nothing simulates physics: a body that falls in
Omniverse stays where it is here.

What the user does while it plays is a list of acts, each at its second (``Act``): hold a key for a moment,
click an object, or carry one to another place. An object that is carried stays there until it is carried
again, whatever moves it in the scene.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass

from pxr import Gf, Usd, UsdGeom, UsdLux

from orlandodorival.lm_chat.domain.values import Vec3
from orlandodorival.lm_chat.scene.play_inputs import NOTHING, PlayInputs
from orlandodorival.lm_chat.scene.programs import ApprovedPrograms
from orlandodorival.lm_chat.scene.scene_player import ScenePlayer

from . import Stage
from .bounds import bounds_at, own_bound

STEPS_PER_SECOND = 30
KEY_HELD_S = 0.2  # as long as somebody who presses a key and lets it go
_CARRIED = "carried"
_NOISE = 1e-9  # of the seconds


@dataclass(frozen=True, slots=True)
class Act:
    """What the user does ``at`` seconds after the start: one of ``press``, ``click`` and ``carry``.

    ``press`` is a key, and the others are paths. The middle of what is carried goes ``to`` a place in the
    world.
    """

    at: float
    press: str = ""
    click: str = ""
    carry: str = ""
    to: Vec3 = (0.0, 0.0, 0.0)


@dataclass(frozen=True, slots=True)
class _Part:
    """A prim with a transform, with the corners of its shapes in its own space, and its first pose."""

    prim: Usd.Prim
    corners: tuple[Gf.Vec3d, ...]
    first: Gf.Matrix4d

    @property
    def size(self) -> float:
        """The diagonal of its shapes in the world, when the scene starts. 1 for one without a size."""
        low, high = (self.first.Transform(corner) for corner in (self.corners[0], self.corners[-1]))
        return float((high - low).GetLength()) or 1.0


class Moment:
    """The stage at one moment while it plays. Read it before the next one: it does not keep anything."""

    def __init__(self, playing: Playing, time: float) -> None:
        self._playing = playing
        self.time = time
        """Seconds since the start."""

    def position(self, path: str) -> Vec3 | None:
        """Where the origin of the prim is in the world. None without such a prim."""
        prim = self._playing.stage.GetPrimAtPath(path)
        if not prim or not prim.IsA(UsdGeom.Xformable):
            return None
        x, y, z = self._pose(prim).ExtractTranslation()
        return (float(x), float(y), float(z))

    def displaced(self, path: str) -> float:
        """How far a point of the object, or of a part of it, is from where it was at the start.

        It counts a turn and another size too. Infinite if there is no such object.
        """
        return max((self._distance(part) for part in self._playing.parts[path]), default=math.inf)

    def opened(self, path: str) -> float:
        """``displaced``, for the part that moved the most for its size, as a share of that size."""
        return max((self._distance(part) / part.size for part in self._playing.parts[path]), default=0.0)

    def turned(self, path: str) -> float:
        """How many degrees the object is turned from how it was at the start, from 0 to 180."""
        parts = self._playing.parts[path]
        if not parts:
            return 0.0
        now, first = (_rotation(pose) for pose in (self._pose(parts[0].prim), parts[0].first))
        angle = abs(float((first.GetInverse() * now).GetAngle())) % 360
        return min(angle, 360 - angle)

    def lit(self, path: str) -> bool | None:
        """Whether the light gives light: it is visible, and neither its intensity nor its color is 0."""
        prim = self._playing.stage.GetPrimAtPath(path)
        if not prim or not prim.HasAPI(UsdLux.LightAPI):
            return None
        code, light = self._playing.code(self.time), UsdLux.LightAPI(prim)
        if UsdGeom.Imageable(prim).ComputeVisibility(code) == UsdGeom.Tokens.invisible:
            return False
        return light.GetIntensityAttr().Get(code) > 0 and any(
            part > 0 for part in light.GetColorAttr().Get(code)
        )

    def _pose(self, prim: Usd.Prim) -> Gf.Matrix4d:
        return UsdGeom.XformCache(self._playing.code(self.time)).GetLocalToWorldTransform(prim)

    def _distance(self, part: _Part) -> float:
        if not part.prim:  # a program can take it away
            return math.inf
        now = self._pose(part.prim)
        return max(
            float((now.Transform(corner) - part.first.Transform(corner)).GetLength())
            for corner in part.corners
        )


class Playing:
    """One play of ``stage``, from its start. ``stage`` is a copy only for this (``copy_to_play``).

    ``paths`` are the objects to look at, and ``acts`` is what the user does. ``programs`` is the code that
    the scripted user approved: no other one runs. ``problems`` says which logic of the scene could not run,
    once the play has ended.
    """

    def __init__(
        self,
        stage: Stage,
        paths: Collection[str],
        acts: Sequence[Act] = (),
        programs: Collection[str] = (),
    ) -> None:
        self.stage: Usd.Stage = stage
        self._acts = tuple(acts)
        self._approved = ApprovedPrograms()
        for code in programs:
            self._approved.add(code)
        # Now, because the scene moves them once it plays.
        self.parts = {path: self._parts_of(path) for path in (*paths, *(act.carry for act in acts))}
        """What each object consists of: itself, and all that is inside it and has a shape."""
        self.problems: list[str] = []

    def code(self, time: float) -> Usd.TimeCode:
        """The time code of the stage ``time`` seconds after its start."""
        return Usd.TimeCode(self.stage.GetStartTimeCode() + time * self.stage.GetTimeCodesPerSecond())

    def _parts_of(self, path: str) -> tuple[_Part, ...]:
        prim = self.stage.GetPrimAtPath(path) if path else None
        bounds, cache = bounds_at(self.code(0)), UsdGeom.XformCache(self.code(0))
        return tuple(
            _Part(part, _corners(own_bound(bounds, part)), cache.GetLocalToWorldTransform(part))
            for part in (Usd.PrimRange(prim) if prim else ())
            if part.IsA(UsdGeom.Xformable) and (part == prim or part.IsA(UsdGeom.Boundable))
        )

    def moments(self, *times: float) -> Iterator[Moment]:
        """Play once, until the last of ``times``, and give the stage at each one. Go through all of them.

        What somebody carries at second 0 is there before the scene starts.
        """
        left = sorted(times)
        self._carry(-1, 0)
        player = ScenePlayer(self.stage, may_run=self._approved.covers)
        try:
            player.start()
            yield from self._due(left, 0)
            step = 0
            while left:
                before, step = step / STEPS_PER_SECOND, step + 1
                now = step / STEPS_PER_SECOND
                self._carry(before, now)
                code = self.code(now).GetValue()
                player.step(1 / STEPS_PER_SECOND, code, self._inputs(before, now))
                yield from self._due(left, now)
        finally:
            player.stop()
            self.problems = list(player.problems)
            self.problems += [f"nobody approved the program {one.path}" for one in player.not_approved]

    def _due(self, left: list[float], now: float) -> Iterator[Moment]:
        while left and left[0] <= now + _NOISE:
            left.pop(0)
            yield Moment(self, now)

    def _carry(self, before: float, now: float) -> None:
        for act in self._acts:
            if self.parts[act.carry] and _is_in(act.at, before, now):
                self._put(self.parts[act.carry][0], act.to)

    def _inputs(self, before: float, now: float) -> PlayInputs:
        """The keys and clicks of the step from ``before`` to ``now``."""
        held = [one.press for one in self._acts if one.press and one.at <= now + _NOISE < one.at + KEY_HELD_S]
        clicked = [one.click for one in self._acts if one.click and _is_in(one.at, before, now)]
        return PlayInputs(frozenset(held), tuple(clicked)) if held or clicked else NOTHING

    def _put(self, part: _Part, to: Vec3) -> None:
        """Hold the object there with a transform in the session layer, which is stronger than any other."""
        middle = part.first.Transform((part.corners[0] + part.corners[-1]) / 2)
        pose = Gf.Matrix4d(part.first)
        pose.SetTranslateOnly(part.first.ExtractTranslation() + Gf.Vec3d(*to) - middle)
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            xformable = UsdGeom.Xformable(part.prim)
            name = f"xformOp:transform:{_CARRIED}"
            held = part.prim.GetAttribute(name)
            if not held:
                xformable.ClearXformOpOrder()
                xformable.SetResetXformStack(True)
                held = xformable.AddTransformOp(opSuffix=_CARRIED).GetAttr()
            held.Set(pose)


def _corners(bound: Gf.Range3d) -> tuple[Gf.Vec3d, ...]:
    """The first one is the lowest of all, and the last one the highest."""
    if bound.IsEmpty():  # a group without shapes: a cube of size 1 shows how it turns
        bound = Gf.Range3d(Gf.Vec3d(-0.5), Gf.Vec3d(0.5))
    return tuple(bound.GetCorner(index) for index in range(8))


def _rotation(pose: Gf.Matrix4d) -> Gf.Rotation:
    return pose.RemoveScaleShear().ExtractRotation()


def _is_in(at: float, before: float, now: float) -> bool:
    """Whether the second ``at`` is in the step from ``before`` to ``now``, and in no other one."""
    return before + _NOISE < at <= now + _NOISE
