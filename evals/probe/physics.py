# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What a simulation would find in a stage: bodies, collisions, joints and gravity. Nothing simulates here.

It is read from the physics schemas of OpenUSD with ``pxr``, and not with the code of the product, which
writes them. A body, a collision or a joint that is switched off does not count.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from pxr import Gf, Usd, UsdGeom, UsdPhysics

from orlandodorival.lm_chat.domain.values import Vec3

from . import Stage

DYNAMIC, STATIC, KINEMATIC = "dynamic", "static", "kinematic"
_JOINTS = {
    "fixed": UsdPhysics.FixedJoint,
    "hinge": UsdPhysics.RevoluteJoint,
    "slider": UsdPhysics.PrismaticJoint,
    "ball": UsdPhysics.SphericalJoint,
}
_DRIVES = {"hinge": "angular", "slider": "linear"}
_AXES = {"X": Gf.Vec3d(1, 0, 0), "Y": Gf.Vec3d(0, 1, 0), "Z": Gf.Vec3d(0, 0, 1)}
_SAME_WAY_DEG = 2.0


def start_of(stage: Usd.Stage) -> Usd.TimeCode:
    """The moment at which a simulation starts, and at which all the places here are taken."""
    return Usd.TimeCode(stage.GetStartTimeCode())


def body_of(prim: Usd.Prim) -> Usd.Prim | None:
    """The rigid body that ``prim`` is or is a part of. None for what a simulation does not move."""
    while prim and not prim.IsPseudoRoot():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            enabled = UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get()
            return prim if enabled is not False else None
        prim = prim.GetParent()
    return None


def kind_of(prim: Usd.Prim) -> str:
    """How ``prim`` takes part in the simulation, if it has collisions."""
    body = body_of(prim)
    if body is None:
        return STATIC
    return KINEMATIC if UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get() else DYNAMIC


def colliders_in(prim: Usd.Prim) -> list[Usd.Prim]:
    """The shapes with collisions that ``prim`` is or has inside."""
    return [
        part
        for part in Usd.PrimRange(prim)
        if part.IsA(UsdGeom.Gprim)
        and part.HasAPI(UsdPhysics.CollisionAPI)
        and UsdPhysics.CollisionAPI(part).GetCollisionEnabledAttr().Get() is not False
    ]


def why_not_a_body(stage: Stage, path: str, wanted: str) -> str | None:
    """Why the object at ``path`` is not a ``wanted`` body with collisions, or None."""
    prim = stage.GetPrimAtPath(path)
    if not prim:
        return f"{path} does not exist"
    if not colliders_in(prim):
        return f"{path} has no collisions"
    kind = kind_of(prim)
    return None if kind == wanted else f"{path} is {kind}, not {wanted}"


def why_no_gravity(stage: Stage) -> str | None:
    """Why nothing falls in ``stage``, or None.

    A ``PhysicsScene`` without values has the gravity of the Earth: USD says so with a negative magnitude and
    a direction of 0.
    """
    scenes = [prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene)]
    if not scenes:
        return "the stage has no PhysicsScene, so nothing in it says that there is gravity"
    scene = UsdPhysics.Scene(scenes[0])
    pull, way = scene.GetGravityMagnitudeAttr().Get(), scene.GetGravityDirectionAttr().Get()
    if pull == 0:
        return f"the gravity of {scenes[0].GetPath()} is 0"
    if way.GetLength() > 0 and Gf.Dot(Gf.Vec3d(way), up_of(stage)) >= 0:
        return f"the gravity of {scenes[0].GetPath()} does not pull down"
    return None


def up_of(stage: Usd.Stage) -> Gf.Vec3d:
    """The direction up."""
    return _AXES[str(UsdGeom.GetStageUpAxis(stage))]


# --------------------------------------------------------------------------- joints


@dataclass(frozen=True, slots=True)
class WantedJoint:
    """What a scenario asks of a joint. None means that anything will do.

    ``body`` hangs on ``to``. The limits and the motor are in degrees for a hinge and in units of the stage
    for a slider, and count from how the two are at the start.
    """

    kind: str
    body: str
    to: str
    axis: Vec3 | None = None
    through: Vec3 | None = None
    limits: tuple[float, float] | None = None
    motor_speed: float | None = None
    tolerance: float = 0.05


def why_not_joined(stage: Stage, wanted: WantedJoint) -> str | None:
    """Why no joint of ``stage`` is the ``wanted`` one, or None. With several, what is wrong with the first.

    Which of the two is the first body does not matter. A joint that holds the body in the world is as good
    as one to an object that does not move. The motor can turn either way: the scenarios do not ask for one.
    """
    kind = _JOINTS[wanted.kind]
    found = [prim for prim in stage.Traverse() if prim.IsA(kind)]
    if not found:
        return f"there is no {wanted.kind} joint"
    faults = [_joint_fault(stage, prim, wanted) for prim in found]
    return None if None in faults else f"{found[0].GetPath()} {faults[0]}"


def _joint_fault(stage: Usd.Stage, prim: Usd.Prim, wanted: WantedJoint) -> str | None:
    joint = UsdPhysics.Joint(prim)
    if joint.GetJointEnabledAttr().Get() is False:
        return "is switched off"
    ends = [_target(relationship) for relationship in (joint.GetBody0Rel(), joint.GetBody1Rel())]
    others = {wanted.to}
    if (to := stage.GetPrimAtPath(wanted.to)) and kind_of(to) == STATIC:
        others.add("")
    if wanted.body not in ends or ends[1 - ends.index(wanted.body)] not in others:
        names = " and ".join(end or "the world" for end in ends)
        return f"joins {names}, not {wanted.body} and {wanted.to}"
    frames = [
        _frame(stage, end, position.Get(), rotation.Get())
        for end, position, rotation in zip(
            ends,
            (joint.GetLocalPos0Attr(), joint.GetLocalPos1Attr()),
            (joint.GetLocalRot0Attr(), joint.GetLocalRot1Attr()),
            strict=True,
        )
    ]
    if (frames[0][0] - frames[1][0]).GetLength() > wanted.tolerance:
        return "pulls its two bodies together at the start: they do not meet where it is"
    return _axis_fault(prim, frames[0], wanted) or _drive_fault(prim, wanted)


def _axis_fault(prim: Usd.Prim, frame: tuple[Gf.Vec3d, Gf.Rotation], wanted: WantedJoint) -> str | None:
    place, turn = frame
    if wanted.axis is not None:
        axis = turn.TransformDir(_AXES[str(prim.GetAttribute("physics:axis").Get())]).GetNormalized()
        asked = Gf.Vec3d(*wanted.axis).GetNormalized()
        if abs(Gf.Dot(axis, asked)) < math.cos(math.radians(_SAME_WAY_DEG)):
            return f"turns about {_numbers(axis)}, not {_numbers(asked)}"
        if wanted.through is not None:
            aside = Gf.Cross(place - Gf.Vec3d(*wanted.through), asked).GetLength()
            if aside > wanted.tolerance:
                return f"has its axis {aside:.3g} away from {_numbers(wanted.through)}"
    return None


def _drive_fault(prim: Usd.Prim, wanted: WantedJoint) -> str | None:
    if wanted.limits is not None:
        limits = [float(prim.GetAttribute(f"physics:{end}Limit").Get()) for end in ("lower", "upper")]
        if not all(
            math.isclose(is_, asked, rel_tol=0, abs_tol=wanted.tolerance)
            for is_, asked in zip(limits, wanted.limits, strict=True)
        ):
            return f"goes from {limits[0]:g} to {limits[1]:g}, not from {wanted.limits[0]:g} to " + (
                f"{wanted.limits[1]:g}"
            )
    if wanted.motor_speed is not None:
        drive = UsdPhysics.DriveAPI(prim, _DRIVES[wanted.kind])
        if not prim.HasAPI(UsdPhysics.DriveAPI, _DRIVES[wanted.kind]):
            return "has no motor"
        speed = drive.GetTargetVelocityAttr().Get()
        if not drive.GetDampingAttr().Get() > 0 or drive.GetMaxForceAttr().Get() == 0:
            return "has a motor without force: its damping or its maximum force is 0"
        if drive.GetStiffnessAttr().Get() > 0:
            return "has a motor that holds a place: its stiffness is not 0"
        if not math.isclose(abs(speed), abs(wanted.motor_speed), rel_tol=0, abs_tol=wanted.tolerance):
            return f"has a motor at {speed:g} per second, not {wanted.motor_speed:g}"
    return None


def _target(relationship: Usd.Relationship) -> str:
    targets = relationship.GetTargets()
    return str(targets[0]) if targets else ""


def _frame(
    stage: Usd.Stage, body: str, position: Gf.Vec3f, rotation: Gf.Quatf
) -> tuple[Gf.Vec3d, Gf.Rotation]:
    """Where the joint is in the world, and how it is turned, as one of its two bodies sees it."""
    turn = Gf.Rotation(Gf.Quatd(rotation))
    prim = stage.GetPrimAtPath(body) if body else None
    if not prim:
        return Gf.Vec3d(position), turn
    pose = UsdGeom.XformCache(start_of(stage)).GetLocalToWorldTransform(prim)
    return pose.Transform(Gf.Vec3d(position)), turn * pose.RemoveScaleShear().ExtractRotation()


def _numbers(vector: Sequence[float]) -> str:
    return "(" + ", ".join(f"{number + 0.0:.3g}" for number in vector) + ")"
