# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""How an operation that makes a scene move is written: first the places, then the change (LMCHAT-140).

No Kit command writes keys, physics or logic in all the versions of Kit that LM Chat runs in, so these
operations are written with the USD API. A ``Plan`` checks the operation and says every place that it may
change before it writes any of them. ``UsdSceneGateway`` gives the places to its ``LayerHistory``, and the
Kit command ``LMChatAuthor`` keeps what is there (``layer_history.Parts``), so that Ctrl+Z puts it back.

A plan writes to the edit target of the stage. The metadata of the stage, such as its last time code, is
always in the root layer: USD reads it only there and in the session layer.

Pure pxr: no omni imports.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from ..domain.errors import PrimNotFoundError
from ..domain.scene import AttrValue, SetLength
from ..domain.values import Vec3
from .layer_history import Edits, Parts
from .session_argument import error_text
from .usd_values import from_vec3


@dataclass(frozen=True, slots=True)
class Plan:
    """An operation that was checked and not written yet.

    ``edits`` names the places in the edit target, by their paths on the stage. ``write`` makes the change
    and returns the path of the prim that it created, if any. ``stage_metadata``: it may also change how long
    the scene is (``make_room``).
    """

    edits: Edits
    write: Callable[[], str | None]
    stage_metadata: bool = False


class Authored:
    """An operation written with its undo, for a host whose undo is a list of steps: Kit.

    ``created`` is the path of the prim that it made, if any. If it cannot be written, everything is put back
    at once, and ``fault`` says why.
    """

    def __init__(self, stage: Usd.Stage, plan: Plan) -> None:
        target = stage.GetEditTarget()
        self.created: str | None = None
        self.fault = ""
        self._parts = Parts(target.GetLayer(), _in_layer(plan.edits, target))
        self._length = _Length(stage.GetRootLayer()) if plan.stage_metadata else None
        try:
            self.created = plan.write()
            if self._length is not None:
                self._length.note_written()
        except Exception as error:
            self.undo()  # first: nothing about the reason may stand in its way
            self.fault = reason_of(error)

    def undo(self) -> None:
        """Put back what was there before."""
        if self._length is not None:
            self._length.put_back()
        self._parts.put_back()


class _Length:
    """The first and the last time code of a root layer before a change of them (``make_room``).

    ``put_back`` leaves alone the rest of what the layer says of itself, such as its sublayers, and a time
    code that is another one since: Kit's undo does not know who changed these.
    """

    def __init__(self, root: Sdf.Layer) -> None:
        self._root = root
        self._before = self._now()
        self._written: tuple[float | None, float | None] | None = None

    def _now(self) -> tuple[float | None, float | None]:
        root = self._root
        return (
            root.startTimeCode if root.HasStartTimeCode() else None,
            root.endTimeCode if root.HasEndTimeCode() else None,
        )

    def note_written(self) -> None:
        """The change is made."""
        self._written = self._now()

    def put_back(self) -> None:
        root, now = self._root, self._now()
        start, end = self._before
        written = self._written or now
        if start != now[0] == written[0]:
            if start is None:
                root.ClearStartTimeCode()
            else:
                root.startTimeCode = start
        if end != now[1] == written[1]:
            if end is None:
                root.ClearEndTimeCode()
            else:
                root.endTimeCode = end


# How USD writes an error: with the function and the line of its own source before the message.
_FROM_USD = re.compile(
    r"Error in '[^\n]*' at line \d+ in file [^\n]*? : '(.*?)'\s*(?=Error in '|\Z)", re.DOTALL
)


def reason_of(error: Exception) -> str:
    """Why something failed, for the model and the user, without the places in the source of USD."""
    text = error_text(error)
    if isinstance(error, ValueError):  # our own, with all that is to say
        return text
    messages = _FROM_USD.findall(text)
    return f"USD says: {'; '.join(messages)}" if messages else f"{type(error).__name__}: {text}"


def _in_layer(edits: Edits, target: Usd.EditTarget) -> Edits:
    """``edits`` with the paths that they have in the layer. In a variant, they are others."""
    found = Edits()
    for path, starts in edits.prims.items():
        found.prim(target.MapToSpecPath(path), *starts)
    for path in edits.subtrees:
        found.subtree(target.MapToSpecPath(path))
    return found


def note_parents(edits: Edits, stage: Usd.Stage, path: Sdf.Path | str) -> None:
    """Tell ``edits`` the parents of ``path`` that a new prim there changes too.

    USD makes a real prim of each parent that is only an "over", one that waits for another layer.
    """
    for parent in Sdf.Path(path).GetParentPath().GetPrefixes():
        prim = stage.GetPrimAtPath(parent)
        if prim and not prim.IsDefined():
            edits.prim(parent)


def prim_to_edit(stage: Usd.Stage, path: str) -> Usd.Prim:
    """The prim at ``path``, which can get opinions of its own.

    Raises:
        PrimNotFoundError: it does not exist.
        ValueError: it is inside an instance, whose content is shared.
    """
    prim = stage.GetPrimAtPath(path)
    if not prim:
        raise PrimNotFoundError(path)
    if prim.IsInstanceProxy():
        raise ValueError(f"{path} is inside an instance, and what is inside one cannot be changed")
    return prim


def _is_dynamic(prim: Usd.Prim) -> bool:
    return bool(prim.HasAPI(UsdPhysics.RigidBodyAPI)) and not is_kinematic(prim)


def simulated_body(prim: Usd.Prim) -> Usd.Prim | None:
    """The dynamic body that ``prim`` is or belongs to: the simulation alone decides where that one is."""
    body = rigid_body(prim)
    return None if body is None or is_kinematic(body) else body


def rigid_body(prim: Usd.Prim) -> Usd.Prim | None:
    """The body, dynamic or kinematic, that ``prim`` is or belongs to."""
    current = prim
    while current and not current.IsPseudoRoot():
        if current.HasAPI(UsdPhysics.RigidBodyAPI):
            return current
        current = current.GetParent()
    return None


def is_kinematic(body: Usd.Prim) -> bool:
    """Whether a rigid body moves only as it is told."""
    return bool(UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get())


def check_free_to_move(prim: Usd.Prim, name: str) -> None:
    """Raise ValueError if the simulation would fight a change of the transform of ``prim``."""
    body = simulated_body(prim)
    if body is not None:
        raise ValueError(
            f"{body.GetPath()} is a dynamic body, so the simulation decides its {name}; "
            "to move it this way, first use set_physics with body kinematic"
        )
    inside = next((part for part in Usd.PrimRange(prim) if _is_dynamic(part)), None)
    if inside is not None:
        raise ValueError(
            f"{inside.GetPath()}, inside {prim.GetPath()}, is a dynamic body, so the simulation decides its "
            f"{name}; to move them together, first use set_physics with body kinematic on it"
        )


def check_transformable(prim: Usd.Prim) -> None:
    """Raise ValueError if ``prim`` has no translate, rotate and scale that can be set."""
    path = prim.GetPath()
    if not UsdGeom.Xformable(prim):
        raise ValueError(f"{path} is not transformable (not a UsdGeom.Xformable)")
    if not UsdGeom.XformCommonAPI(prim):
        raise ValueError(f"{path} has an xformOp stack that XformCommonAPI cannot edit")


def as_vec3(name: str, value: AttrValue) -> Vec3:
    """``value`` as three numbers, which each part of a transform takes."""
    vector = from_vec3(value) if isinstance(value, tuple) else None
    if vector is None:
        raise ValueError(f"{name} takes 3 numbers, such as [0, 0, 1]")
    return vector


LONG_ENOUGH_S = 10.0
"""A scene that simulates or reacts lasts at least this long. A new one of Kit ends after 1.7 seconds, and
then its keys start again before anything has happened. Physics goes on through that, until Stop."""


def make_room(stage: Usd.Stage, last: float | None = None) -> None:
    """The scene lasts at least until the time code ``last``, by default for ``LONG_ENOUGH_S``.

    It never becomes shorter. One without a length gets one from its start, which is 0 if the scene does not
    say it. A file can have only one of the two ends.
    """
    root = stage.GetRootLayer()
    start = stage.GetStartTimeCode()
    if last is None:
        last = start + LONG_ENOUGH_S * stage.GetTimeCodesPerSecond()
    if last <= start:
        return
    if stage.GetEndTimeCode() < last:
        root.endTimeCode = last
    if not stage.HasAuthoredTimeCodeRange():
        root.startTimeCode = start


def plan_length(stage: Usd.Stage, op: SetLength) -> Plan:
    """See ``usd_motion.plan_motion``."""
    root, session = stage.GetRootLayer(), stage.GetSessionLayer()
    rate = stage.GetTimeCodesPerSecond()
    if rate <= 0:
        raise ValueError("the scene says that a second has no time codes (timeCodesPerSecond)")
    if session and session.HasEndTimeCode():
        raise ValueError("the length comes from the session layer, which is stronger than the file")

    def write() -> None:
        start = stage.GetStartTimeCode()
        root.startTimeCode, root.endTimeCode = start, start + op.seconds * rate

    return Plan(Edits(), write, stage_metadata=True)


def center_of(prim: Usd.Prim, time: Usd.TimeCode) -> Vec3 | None:
    """The middle of the shapes of ``prim``, in the world, or its origin if it has none."""
    bound = _bound_of(prim, time)
    if not bound.IsEmpty():
        return from_vec3(bound.GetMidpoint())
    if not UsdGeom.Xformable(prim):
        return None
    return from_vec3(UsdGeom.XformCache(time).GetLocalToWorldTransform(prim).ExtractTranslation())


def size_of(prim: Usd.Prim, time: Usd.TimeCode) -> float:
    """The diagonal of the shapes of ``prim``, in the units of the stage. 1 if it has none."""
    bound = _bound_of(prim, time)
    return 1.0 if bound.IsEmpty() else float(bound.GetSize().GetLength())


def half_thickness(prim: Usd.Prim) -> float:
    """From the middle of ``prim`` to its nearest side, at the start of the scene. 0 if it has no shape."""
    bound = _bound_of(prim, Usd.TimeCode(prim.GetStage().GetStartTimeCode()))
    return 0.0 if bound.IsEmpty() else min(bound.GetSize()) / 2


def _bound_of(prim: Usd.Prim, time: Usd.TimeCode) -> Gf.Range3d:
    """Also of what is invisible now: a zone that only a reaction looks at, or what appears later."""
    tokens = UsdGeom.Tokens
    purposes = [tokens.default_, tokens.render, tokens.proxy]
    cache = UsdGeom.BBoxCache(time, purposes, useExtentsHint=False, ignoreVisibility=True)
    return cache.ComputeWorldBound(prim).ComputeAlignedRange()
