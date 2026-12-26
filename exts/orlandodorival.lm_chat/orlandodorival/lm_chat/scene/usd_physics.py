# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Physics for the objects of a scene: ``SetPhysics`` (LMCHAT-141) and ``AddJoint`` (LMCHAT-142).

Only the physics schemas of OpenUSD are written (``UsdPhysics``), so the scene simulates in Omniverse and in
any other program that reads them. Nothing here simulates: in Kit that is the extension ``omni.physx``.

What an object needs for each part in the simulation:

- the shapes inside it collide (``PhysicsCollisionAPI``). A mesh that moves collides as its convex hull,
  because the simulation has no exact one for it, and a mesh that stays as it is;
- one that is dynamic or kinematic is a body (``PhysicsRigidBodyAPI``), all of it as one piece. A body cannot
  have another one inside;
- friction and bounce are in a material of its own, bound for physics only, so its looks do not change. The
  simulation looks for it only on a shape that has ``MaterialBindingAPI``, also when it comes from the body;
- the scene has one ``PhysicsScene``. Without values of its own it has the gravity of the Earth, down along
  the up axis of the stage and in its units.

``AddJoint`` takes the axis and the anchor in the world, as people say them. It turns them into the frame of
the joint in each of the two bodies, so that the bodies stay where they are when the scene starts. As USD
and PhysX do, a position in a body is before its scale, and a rotation has no scale. PhysX takes the limits of
a hinge only together, and less than a full turn from 0: when one is missing, it gets the farthest there is.

Pure pxr: no omni imports.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Iterator

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from ..domain.scene import MAX_HINGE_LIMIT, AddJoint, JointKind, PhysicsBody, SetPhysics
from .layer_history import Edits
from .usd_animation import moves_by_keys
from .usd_author import (
    Plan,
    half_thickness,
    is_kinematic,
    make_room,
    note_parents,
    prim_to_edit,
    rigid_body,
    simulated_body,
)

SHAPES = frozenset(
    {"Cube", "Sphere", "Cylinder", "Cylinder_1", "Cone", "Capsule", "Capsule_1", "Plane", "Mesh"}
)
"""The types of prim that can collide."""
MAX_SHAPES = 1000
"""The most shapes in one object. Each one is written, on Kit's main thread."""
_PHYSICS = "physics:"
_PHYSICS_BINDING = "material:binding:physics"
_MATERIAL_NAME = "PhysicsMaterial"
_SCENE_NAME = "PhysicsScene"
_USUAL_FRICTION = 0.5  # that of PhysX without a material. USD's own default is 0: ice.
_BODY_APIS = (UsdPhysics.RigidBodyAPI, UsdPhysics.MassAPI)
_COLLISION_APIS = (UsdPhysics.CollisionAPI, UsdPhysics.MeshCollisionAPI)

_JOINT_TYPES = {
    JointKind.FIXED: "PhysicsFixedJoint",
    JointKind.HINGE: "PhysicsRevoluteJoint",
    JointKind.SLIDER: "PhysicsPrismaticJoint",
    JointKind.BALL: "PhysicsSphericalJoint",
}
_KINDS = {name: kind for kind, name in _JOINT_TYPES.items()}
_DRIVES = {JointKind.HINGE: "angular", JointKind.SLIDER: "linear"}
# The motor is an acceleration drive, so it does not depend on the mass of what it moves. It behaves like a
# spring that does not swing over: stiffness w * w and damping 2 * w. It follows a change in about 0.1 s.
_MOTOR_W = 30.0
_NO_SIZE = 1e-9  # a scale below this is 0


# --------------------------------------------------------------------------- SetPhysics


def plan_physics(stage: Usd.Stage, op: SetPhysics) -> Plan:
    """Check ``op`` and say what it would change. See ``Plan``.

    Raises:
        PrimNotFoundError: the prim does not exist.
        ValueError: it has no shape, or it cannot take that part in the simulation.
    """
    prim = prim_to_edit(stage, op.path)
    shapes = _shapes_in(prim)
    edits = Edits()
    edits.prim(op.path, _PHYSICS, _PHYSICS_BINDING)
    if op.body is PhysicsBody.NONE:
        return _plan_removal(prim, edits)
    if not shapes:
        raise ValueError(
            f"{op.path} has no shape that can collide: put a Cube, a Sphere, a Cylinder, a Cone, a Capsule "
            "or a Mesh inside it, or give the physics to the shape"
        )
    _check_body(prim, op.body, shapes)
    for shape in shapes:
        edits.prim(shape.GetPath(), _PHYSICS)
    material = prim.GetPath().AppendChild(_MATERIAL_NAME)
    has_material = op.friction is not None or op.bounce is not None
    if has_material:
        there = stage.GetPrimAtPath(material)
        if there and not there.IsA(UsdShade.Material):
            raise ValueError(f"{material} is in the way: it is not a material")
        edits.prim(material, _PHYSICS)
        note_parents(edits, stage, material)
    new_scene = None if find_physics_scene(stage) else _scene_path(stage, prim)
    if new_scene is not None:
        edits.prim(new_scene)
        note_parents(edits, stage, new_scene)

    def write() -> None:
        if new_scene is not None:
            UsdPhysics.Scene.Define(stage, new_scene)
        if op.body is PhysicsBody.STATIC:
            for api in _BODY_APIS:
                _remove_api(prim, api)
        else:
            body = UsdPhysics.RigidBodyAPI.Apply(prim)
            body.CreateRigidBodyEnabledAttr().Set(True)
            body.CreateKinematicEnabledAttr().Set(op.body is PhysicsBody.KINEMATIC)
        for shape in shapes:
            UsdPhysics.CollisionAPI.Apply(shape).CreateCollisionEnabledAttr().Set(True)
            if shape.IsA(UsdGeom.Mesh):
                exact = op.body is PhysicsBody.STATIC
                tokens = UsdPhysics.Tokens
                mesh = UsdPhysics.MeshCollisionAPI.Apply(shape)
                mesh.CreateApproximationAttr().Set(tokens.none if exact else tokens.convexHull)
        if op.mass is not None:
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr().Set(op.mass)
        if has_material:
            _write_material(stage, prim, material, op)
        if prim.HasRelationship(_PHYSICS_BINDING):
            for shape in shapes:
                UsdShade.MaterialBindingAPI.Apply(shape)
        _check_written(prim, op)
        make_room(stage)

    return Plan(edits, write, stage_metadata=True)


def _check_written(prim: Usd.Prim, op: SetPhysics) -> None:
    """Raise ValueError if a layer that is stronger than the edited one says something else."""
    if op.body is PhysicsBody.STATIC:
        taken = not prim.HasAPI(UsdPhysics.RigidBodyAPI)
    else:
        taken = _is_body(prim) and is_kinematic(prim) == (op.body is PhysicsBody.KINEMATIC)
    if taken and op.mass is not None:
        taken = math.isclose(UsdPhysics.MassAPI(prim).GetMassAttr().Get(), op.mass, rel_tol=1e-6)
    if not taken:
        raise ValueError(f"another layer hides the physics of {prim.GetPath()}")


def _check_body(prim: Usd.Prim, body: PhysicsBody, shapes: list[Usd.Prim]) -> None:
    path, parent = prim.GetPath(), rigid_body(prim.GetParent())
    if parent is not None:
        raise ValueError(
            f"{path} is inside {parent.GetPath()}, which already moves as one body with all that is in it"
        )
    inner = next((part for part in Usd.PrimRange(prim) if part != prim and _is_body(part)), None)
    if inner is not None:
        raise ValueError(f"{path} has another body inside, {inner.GetPath()}: give each part its own physics")
    if body is PhysicsBody.DYNAMIC:
        plane = next((shape for shape in shapes if shape.GetTypeName() == "Plane"), None)
        if plane is not None:
            raise ValueError(
                f"{plane.GetPath()} is a Plane, which has no end in the simulation and can only be static; "
                "for one that moves, use a flat Cube"
            )
        moved = next((part for part in _with_parents(prim) if moves_by_keys(part)), None)
        if moved is not None:
            raise ValueError(
                f"{moved.GetPath()} moves with keys, and the simulation decides where a dynamic body is; "
                "use body kinematic, which follows its keys and pushes the others"
            )


def _with_parents(prim: Usd.Prim) -> Iterator[Usd.Prim]:
    while prim and not prim.IsPseudoRoot():
        yield prim
        prim = prim.GetParent()


def _is_body(prim: Usd.Prim) -> bool:
    return bool(prim.HasAPI(UsdPhysics.RigidBodyAPI))


def _shapes_in(prim: Usd.Prim) -> list[Usd.Prim]:
    """The shapes of ``prim`` and of all that is inside it. What is inside an instance cannot be edited."""
    shapes: list[Usd.Prim] = []
    for part in Usd.PrimRange(prim):
        if part.IsInstance():
            raise ValueError(
                f"{part.GetPath()} is an instance, and what is inside one cannot be changed. Set its "
                "instanceable to false first"
            )
        if str(part.GetTypeName()) in SHAPES and UsdGeom.Imageable(part).ComputePurpose() != "guide":
            shapes.append(part)
    if len(shapes) > MAX_SHAPES:
        raise ValueError(f"{prim.GetPath()} has {len(shapes)} shapes, and at most {MAX_SHAPES} are allowed")
    return shapes


def _write_material(stage: Usd.Stage, prim: Usd.Prim, path: Sdf.Path, op: SetPhysics) -> None:
    material = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    friction = op.friction
    if friction is None and not api.GetDynamicFrictionAttr().HasAuthoredValue():
        friction = _USUAL_FRICTION
    if friction is not None:
        api.CreateStaticFrictionAttr().Set(friction)
        api.CreateDynamicFrictionAttr().Set(friction)
    if op.bounce is not None:
        api.CreateRestitutionAttr().Set(op.bounce)
    binding = UsdShade.MaterialBindingAPI.Apply(prim)
    if not binding.Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics"):
        raise ValueError(f"could not bind {path} to {prim.GetPath()}")


def _plan_removal(prim: Usd.Prim, edits: Edits) -> Plan:
    parts = [part for part in Usd.PrimRange(prim) if _has_physics(part)]
    if not parts:
        raise ValueError(f"{prim.GetPath()} has no physics")
    material = prim.GetChild(_MATERIAL_NAME)
    material = material if material and material.HasAPI(UsdPhysics.MaterialAPI) else None
    for part in parts:
        edits.prim(part.GetPath(), _PHYSICS)
    if material:
        edits.subtree(material.GetPath())

    def write() -> None:
        for part in parts:
            for api in (*_BODY_APIS, *_COLLISION_APIS):
                _remove_api(part, api)
        prim.RemoveProperty(_PHYSICS_BINDING)
        if material:
            prim.GetStage().RemovePrim(material.GetPath())
        left = next((part for part in parts if part and _has_physics(part)), None)  # one can go with it
        if left is not None:
            raise ValueError(f"another layer gives {left.GetPath()} its physics, so it cannot be taken off")

    return Plan(edits, write)


def _has_physics(prim: Usd.Prim) -> bool:
    return any(prim.HasAPI(api) for api in (*_BODY_APIS, *_COLLISION_APIS))


def _remove_api(prim: Usd.Prim, api: type[Usd.APISchemaBase]) -> None:
    """Take the schema off ``prim``, with the values that it has in the layer that is edited."""
    if not prim.HasAPI(api):
        return
    prim.RemoveAPI(api)
    for name in api.GetSchemaAttributeNames(includeInherited=False):
        prim.RemoveProperty(name)


# --------------------------------------------------------------------------- the PhysicsScene


def find_physics_scene(stage: Usd.Stage) -> Usd.Prim | None:
    """The prim with the settings of the simulation. The usual places first: the whole stage can be large."""
    default = stage.GetDefaultPrim()
    near = [*stage.GetPseudoRoot().GetChildren(), *(default.GetChildren() if default else ())]
    for prim in itertools.chain(near, stage.Traverse()):  # one by one: most often it is near
        if prim.IsA(UsdPhysics.Scene):
            return prim
    return None


def _scene_path(stage: Usd.Stage, body: Usd.Prim) -> Sdf.Path:
    """Where to put a new one: below the default prim, unless that one is an object that moves."""
    parent = stage.GetDefaultPrim()
    holds = bool(parent) and str(parent.GetTypeName()) in ("Xform", "Scope", "")
    if not holds or parent == body or rigid_body(parent):
        parent = stage.GetPseudoRoot()
    path, number = parent.GetPath().AppendChild(_SCENE_NAME), 0
    while stage.GetPrimAtPath(path):
        number += 1
        path = parent.GetPath().AppendChild(f"{_SCENE_NAME}_{number:02d}")
    return path


# --------------------------------------------------------------------------- AddJoint


def plan_joint(stage: Usd.Stage, op: AddJoint) -> Plan:
    """Check ``op`` and say what it would change. See ``Plan``.

    Raises:
        PrimNotFoundError: a body does not exist.
        ValueError: the bodies cannot be joined, or another prim is at the path of the joint.
    """
    body1 = prim_to_edit(stage, op.body1)
    body0 = prim_to_edit(stage, op.body0) if op.body0 is not None else None
    bodies = [body for body in (body0, body1) if body is not None]
    _check_can_move(bodies)
    there = stage.GetPrimAtPath(op.path)
    if there and not there.IsA(UsdPhysics.Joint):
        raise ValueError(f"a prim already exists at {op.path}, and it is not a joint")
    if there and there.GetAllChildren():
        raise ValueError(
            f"the joint at {op.path} has other prims inside, which would be deleted with it: use another path"
        )
    # Their places when the scene starts. The numbers of the motor and the limits count from there.
    cache = UsdGeom.XformCache(Usd.TimeCode(stage.GetStartTimeCode()))
    anchor = Gf.Vec3d(*op.anchor) if op.anchor else _origin_of(cache, body1)
    frames = [_frame_in(cache, body, anchor) for body in (body0, body1)]
    edits = Edits()
    edits.subtree(op.path)
    note_parents(edits, stage, op.path)

    def write() -> str | None:
        if there:
            stage.RemovePrim(op.path)
            if stage.GetPrimAtPath(op.path):
                raise ValueError(f"the joint at {op.path} comes from another layer, so it cannot be replaced")
        prim = stage.DefinePrim(op.path, _JOINT_TYPES[op.kind])
        joint = UsdPhysics.Joint(prim)
        if body0 is not None:
            joint.CreateBody0Rel().SetTargets([body0.GetPath()])
        joint.CreateBody1Rel().SetTargets([body1.GetPath()])
        (position0, rotation0), (position1, rotation1) = frames
        joint.CreateLocalPos0Attr().Set(position0)
        joint.CreateLocalRot0Attr().Set(rotation0)
        joint.CreateLocalPos1Attr().Set(position1)
        joint.CreateLocalRot1Attr().Set(rotation1)
        if op.kind in _DRIVES:
            _write_axis(prim, op)
        return op.path

    return Plan(edits, write)


def _check_can_move(bodies: list[Usd.Prim]) -> None:
    for prim in bodies:
        if not UsdGeom.Xformable(prim):
            raise ValueError(f"{prim.GetPath()} is not an object with a place in the scene")
    owners = [rigid_body(prim) for prim in bodies]
    if not any(owner is not None and not is_kinematic(owner) for owner in owners):
        names = " or ".join(str(prim.GetPath()) for prim in bodies)
        raise ValueError(f"a joint needs a dynamic body: first use set_physics with body dynamic on {names}")
    if len(owners) > 1 and owners[0] is not None and owners[0] == owners[1]:
        raise ValueError(f"both are part of the same body, {owners[0].GetPath()}, so they cannot move apart")


def _origin_of(cache: UsdGeom.XformCache, prim: Usd.Prim) -> Gf.Vec3d:
    return cache.GetLocalToWorldTransform(prim).ExtractTranslation()


def _frame_in(
    cache: UsdGeom.XformCache, body: Usd.Prim | None, anchor: Gf.Vec3d
) -> tuple[Gf.Vec3f, Gf.Quatf]:
    """The joint's frame, which is that of the world moved to ``anchor``, as ``body`` sees it."""
    if body is None:
        return Gf.Vec3f(anchor), Gf.Quatf(1)
    placed = Gf.Transform(cache.GetLocalToWorldTransform(body))
    scale, turn = placed.GetScale(), placed.GetRotation()
    if any(not math.isfinite(size) or abs(size) < _NO_SIZE for size in scale):
        raise ValueError(f"{body.GetPath()} has a scale of 0, so nothing can be joined to it")
    # By parts, as the simulation reads it, and not through the inverse matrix: a body that is turned inside
    # a stretched parent is also slanted, and the simulation leaves that out.
    from_middle = turn.GetInverse().TransformDir(anchor - placed.GetTranslation())
    back = turn.GetQuat().GetInverse().GetNormalized()
    position = [from_middle[axis] / scale[axis] + 0.0 for axis in range(3)]  # 0, not -0
    return Gf.Vec3f(*position), Gf.Quatf(back.GetReal(), *(part + 0.0 for part in back.GetImaginary()))


def _write_axis(prim: Usd.Prim, op: AddJoint) -> None:
    """The axis, the limits and the motor of a hinge or a slider."""
    hinge = op.kind is JointKind.HINGE
    joint = UsdPhysics.RevoluteJoint(prim) if hinge else UsdPhysics.PrismaticJoint(prim)
    joint.CreateAxisAttr().Set((op.axis or str(UsdGeom.GetStageUpAxis(prim.GetStage()))).upper())
    lower, upper = op.lower, op.upper
    if hinge and (lower is None) != (upper is None):
        lower = -MAX_HINGE_LIMIT if lower is None else lower
        upper = MAX_HINGE_LIMIT if upper is None else upper
    if lower is not None:
        joint.CreateLowerLimitAttr().Set(lower)
    if upper is not None:
        joint.CreateUpperLimitAttr().Set(upper)
    if op.motor_speed is None and op.motor_target is None:
        return
    # The gains of an angular drive are per degree.
    unit = math.radians(1) if hinge else 1.0
    drive = UsdPhysics.DriveAPI.Apply(prim, _DRIVES[op.kind])
    drive.CreateTypeAttr().Set(UsdPhysics.Tokens.acceleration)
    drive.CreateDampingAttr().Set(2 * _MOTOR_W * unit)
    if op.motor_speed is not None:
        drive.CreateStiffnessAttr().Set(0.0)
        drive.CreateTargetVelocityAttr().Set(op.motor_speed)
    else:
        drive.CreateStiffnessAttr().Set(_MOTOR_W * _MOTOR_W * unit)
        drive.CreateTargetPositionAttr().Set(op.motor_target)


# --------------------------------------------------------------------------- what there is


def physics_of(prim: Usd.Prim) -> str:  # noqa: PLR0911 - one return for each part that it can have
    """The part of ``prim`` in the simulation, in words, or empty."""
    if prim.IsA(UsdPhysics.Joint):
        return _joint_text(prim)
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        kind = PhysicsBody.KINEMATIC if is_kinematic(prim) else PhysicsBody.DYNAMIC
        text = f"physics: {kind} body, {_count_colliding(prim)} shape(s) collide"
        mass = UsdPhysics.MassAPI(prim).GetMassAttr().Get() if prim.HasAPI(UsdPhysics.MassAPI) else 0
        return text + (f", mass {mass:g} kg" if mass else "") + _surface_text(prim)
    body = rigid_body(prim)
    if prim.HasAPI(UsdPhysics.CollisionAPI):
        if body is not None:
            return f"physics: a shape of the body {body.GetPath()}"
        return f"physics: static, it collides and does not move{_surface_text(prim)}"
    if body is not None:
        return f"physics: part of the body {body.GetPath()}"
    if prim.IsA(UsdPhysics.Scene):
        gravity = UsdPhysics.Scene(prim).GetGravityMagnitudeAttr().Get()
        return "physics: gravity " + (
            f"{gravity:g}" if gravity is not None and gravity >= 0 else "of the Earth"
        )
    return ""


def static_group(prim: Usd.Prim) -> str:
    """What the shapes inside ``prim`` do, if it is no body and no shape itself. Empty if none collides."""
    shapes = _count_colliding(prim)
    return f"physics: static, {shapes} shape(s) inside collide and do not move" if shapes else ""


def _count_colliding(prim: Usd.Prim) -> int:
    return sum(1 for part in Usd.PrimRange(prim) if part.HasAPI(UsdPhysics.CollisionAPI))


def _surface_text(prim: Usd.Prim) -> str:
    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
    if not material or not material.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
        return ""
    api = UsdPhysics.MaterialAPI(material.GetPrim())
    friction, bounce = api.GetDynamicFrictionAttr().Get(), api.GetRestitutionAttr().Get()
    return f", friction {friction or 0:g}, bounce {bounce or 0:g}"


def _joint_text(prim: Usd.Prim) -> str:
    joint = UsdPhysics.Joint(prim)
    ends = [relationship.GetTargets() for relationship in (joint.GetBody0Rel(), joint.GetBody1Rel())]
    first, second = (str(targets[0]) if targets else "the world" for targets in ends)
    kind = _KINDS.get(str(prim.GetTypeName()))
    text = f"joint: {kind or prim.GetTypeName()} between {first} and {second}"
    if kind is None or kind not in _DRIVES:
        return text
    limits = [prim.GetAttribute(f"physics:{name}Limit").Get() for name in ("lower", "upper")]
    text += f", axis {prim.GetAttribute('physics:axis').Get()}"
    if any(limit is not None and math.isfinite(limit) for limit in limits):
        text += f", from {limits[0]:g} to {limits[1]:g}"
    if prim.HasAPI(UsdPhysics.DriveAPI, _DRIVES[kind]):
        drive = UsdPhysics.DriveAPI(prim, _DRIVES[kind])
        if drive.GetStiffnessAttr().Get():
            text += f", motor to {drive.GetTargetPositionAttr().Get():g}"
        else:
            text += f", motor speed {drive.GetTargetVelocityAttr().Get():g} per second"
    return text


def meet_at(first: Usd.Prim, second: Usd.Prim) -> float:
    """How near the middles of two solid objects can come at least. 0 if one of them goes through the other.

    It is a cautious guess: they can stop farther apart, and not nearer.
    """
    solid = [
        any(part.HasAPI(UsdPhysics.CollisionAPI) for part in Usd.PrimRange(one)) for one in (first, second)
    ]
    if not all(solid):
        return 0.0
    return sum(half_thickness(one) for one in (first, second))


def nothing_holds(stage: Usd.Stage, bodies: Iterable[Usd.Prim]) -> bool:
    """Whether one of the dynamic ``bodies`` falls forever.

    Nothing in the scene collides and stays, or moves only as it is told, and no joint ties that body to what
    does not fall.
    """
    held: set[Sdf.Path | None] = {None}  # None: what does not fall
    joints: list[set[Sdf.Path | None]] = []
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI) and simulated_body(prim) is None:
            return False
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            joints.append({_falling_end(stage, end) for end in (joint.GetBody0Rel(), joint.GetBody1Rel())})
    reached = -1
    while len(held) != reached:  # a chain can hang from its first body
        reached = len(held)
        held.update(*(ends for ends in joints if ends & held))
    return any(body.GetPath() not in held for body in bodies)


def _falling_end(stage: Usd.Stage, end: Usd.Relationship) -> Sdf.Path | None:
    targets = end.GetTargets()
    prim = stage.GetPrimAtPath(targets[0]) if targets else None
    body = simulated_body(prim) if prim else None
    return body.GetPath() if body else None
