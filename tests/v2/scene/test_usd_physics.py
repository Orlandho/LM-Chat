# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``SetPhysics`` and ``AddJoint``, read as a simulation reads them (LMCHAT-141, LMCHAT-142).

OpenUSD has a parser of its own for ``UsdPhysics``, on which programs that simulate can build. What it says of
a scene is compared with what was asked. USD 24.5 does not have it yet, so there these tests are skipped after
their other checks.
"""

from __future__ import annotations

import itertools
import math
import random
from typing import Any, TypeAlias

import pytest

from orlandodorival.lm_chat.domain.scene import (
    MAX_HINGE_LIMIT,
    AddJoint,
    Animate,
    JointKind,
    PhysicsBody,
    SetPhysics,
)

from .conftest import UsdApi
from .motion_helpers import Prim, Stage, attribute, author, layer_texts, value

DYNAMIC, STATIC, KINEMATIC, NONE = PhysicsBody
HINGE, SLIDER = JointKind.HINGE, JointKind.SLIDER
SHAPES = ("Cube", "Sphere", "Cylinder", "Cylinder_1", "Cone", "Capsule", "Capsule_1", "Plane", "Mesh")
UPRIGHT = ((0, 0, 0), (0, 1, 0))
Parsed: TypeAlias = dict[str, Any]  # what the parser says of each path


@pytest.fixture
def stage(usd: UsdApi) -> Stage:
    """``/World``, the default prim, with Y up."""
    stage = usd.Usd.Stage.CreateInMemory()
    usd.UsdGeom.SetStageUpAxis(stage, "Y")
    stage.SetDefaultPrim(usd.UsdGeom.Xform.Define(stage, "/World").GetPrim())
    return stage


def shape(usd: UsdApi, stage: Stage, path: str, kind: str = "Cube") -> Prim:
    prim = stage.DefinePrim(path, kind)
    if kind == "Mesh":
        mesh = usd.UsdGeom.Mesh(prim)
        mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)])
        mesh.CreateFaceVertexCountsAttr([3, 3, 3, 3])
        mesh.CreateFaceVertexIndicesAttr([0, 2, 1, 0, 1, 3, 1, 2, 3, 0, 3, 2])
    return prim


def plan(usd: UsdApi, stage: Stage, op: SetPhysics | AddJoint | Animate) -> object:
    return usd.motion.plan_motion(stage, op)


def parsed(usd: UsdApi, stage: Stage) -> Parsed:
    """What OpenUSD finds for a simulation. Each thing must be valid."""
    if not hasattr(usd.UsdPhysics, "LoadUsdPhysicsFromRange"):
        pytest.skip("this USD has no parser for physics")
    load = getattr(usd.UsdPhysics, "UsdPhysicsLoadStageFromPrimRange", usd.UsdPhysics.LoadUsdPhysicsFromRange)
    found: Parsed = {}
    for paths, things in load(stage, ["/"]).values():
        for path, thing in zip(paths, things, strict=True):
            assert thing.isValid, path
            found[str(path)] = thing
    return found


# ------------------------------------------------------------------------------------ bodies


@pytest.mark.parametrize("kind", SHAPES)
@pytest.mark.parametrize("body", [DYNAMIC, STATIC, KINEMATIC])
def test_a_simulation_finds_the_body_that_was_asked_for(
    usd: UsdApi, stage: Stage, kind: str, body: PhysicsBody
) -> None:
    if kind == "Plane" and body is DYNAMIC:
        pytest.skip("see test_a_plane_cannot_fall")
    shape(usd, stage, "/World/Thing", kind)
    author(usd, stage, SetPhysics("/World/Thing", body, friction=0.25, bounce=0.5))
    found = parsed(usd, stage)
    assert set(found) >= {"/World/PhysicsScene", "/World/Thing/PhysicsMaterial", "/World/Thing"}
    material = found["/World/Thing/PhysicsMaterial"]
    assert (material.staticFriction, material.dynamicFriction, material.restitution) == (0.25, 0.25, 0.5)
    thing = found["/World/Thing"]
    if body is STATIC:
        assert (thing.collisionEnabled, str(thing.rigidBody)) == (True, "")
        assert [str(path) for path in thing.materials] == ["/World/Thing/PhysicsMaterial"]
    else:
        assert (thing.rigidBodyEnabled, thing.kinematicBody) == (True, body is KINEMATIC)
        assert [str(path) for path in thing.collisions] == ["/World/Thing"]


def test_a_group_is_one_body_and_all_its_shapes_get_the_friction(usd: UsdApi, stage: Stage) -> None:
    """The simulation looks for a material only on the shapes that have ``MaterialBindingAPI``."""
    usd.UsdGeom.Xform.Define(stage, "/World/Car")
    names = ("Chassis", "Seats/Left", "Nose")
    for name, kind in zip(names, ("Cube", "Sphere", "Mesh"), strict=True):
        shape(usd, stage, f"/World/Car/{name}", kind)
    shape(usd, stage, "/World/Car/Helper").GetAttribute("purpose").Set("guide")
    stage.DefinePrim("/World/Car/Lamp", "SphereLight")
    author(usd, stage, SetPhysics("/World/Car", DYNAMIC, friction=1))
    shapes = {f"/World/Car/{name}" for name in names}
    for path in shapes:
        prim = stage.GetPrimAtPath(path)
        assert prim.HasAPI(usd.UsdShade.MaterialBindingAPI)
        assert prim.HasAPI(usd.UsdPhysics.CollisionAPI)
    for name in ("Helper", "Lamp"):
        assert not stage.GetPrimAtPath(f"/World/Car/{name}").HasAPI(usd.UsdPhysics.CollisionAPI)
    assert usd.motion.motion_of(stage.GetPrimAtPath("/World/Car")) == (
        "physics: dynamic body, 3 shape(s) collide, friction 1, bounce 0",
    )
    if not hasattr(usd.UsdPhysics, "UsdPhysicsLoadStageFromPrimRange"):
        return  # before USD 26.05 the parser adds the shapes of one body in several threads at once
    found = parsed(usd, stage)
    assert {str(path) for path in found["/World/Car"].collisions} == shapes
    for path in shapes:
        assert str(found[path].rigidBody) == "/World/Car"
        assert [str(material) for material in found[path].materials] == ["/World/Car/PhysicsMaterial"]


def test_a_mesh_collides_as_it_is_only_while_it_stays(usd: UsdApi, stage: Stage) -> None:
    shape(usd, stage, "/World/Rock", "Mesh")
    for body, expected in ((DYNAMIC, "convexHull"), (STATIC, "none"), (KINEMATIC, "convexHull")):
        author(usd, stage, SetPhysics("/World/Rock", body))
        assert value(stage, "/World/Rock.physics:approximation") == expected


def test_a_plane_cannot_fall(usd: UsdApi, stage: Stage) -> None:
    """It has no end in the simulation, and PhysX takes no dynamic body with one."""
    usd.UsdGeom.Xform.Define(stage, "/World/Table")
    shape(usd, stage, "/World/Table/Top", "Plane")
    with pytest.raises(ValueError, match=r"/World/Table/Top is a Plane, .* use a flat Cube"):
        plan(usd, stage, SetPhysics("/World/Table", DYNAMIC))
    author(usd, stage, SetPhysics("/World/Table", STATIC))


def test_the_looks_of_an_object_do_not_change(usd: UsdApi, stage: Stage) -> None:
    prim = shape(usd, stage, "/World/Ball", "Sphere")
    red = usd.UsdShade.Material.Define(stage, "/World/Red")
    binding = usd.UsdShade.MaterialBindingAPI.Apply(prim)
    binding.Bind(red)
    author(usd, stage, SetPhysics("/World/Ball", DYNAMIC, bounce=0.9))
    for purpose, path in (("", "/World/Red"), ("full", "/World/Red"), ("physics", None)):
        material = binding.ComputeBoundMaterial(purpose)[0]
        assert str(material.GetPath()) == (path or "/World/Ball/PhysicsMaterial")


def test_none_keeps_the_value_and_friction_is_not_ice(usd: UsdApi, stage: Stage) -> None:
    shape(usd, stage, "/World/Ball", "Sphere")
    material = "/World/Ball/PhysicsMaterial.physics:"
    author(usd, stage, SetPhysics("/World/Ball", DYNAMIC, mass=2, bounce=0.75))
    assert value(stage, f"{material}dynamicFriction") == 0.5  # USD's own default is 0
    author(usd, stage, SetPhysics("/World/Ball", DYNAMIC, friction=0.25))
    author(usd, stage, SetPhysics("/World/Ball", DYNAMIC))
    assert value(stage, "/World/Ball.physics:mass") == 2
    assert [value(stage, material + name) for name in ("staticFriction", "restitution")] == [0.25, 0.75]
    author(usd, stage, SetPhysics("/World/Ball", DYNAMIC, bounce=0))
    assert [value(stage, material + name) for name in ("dynamicFriction", "restitution")] == [0.25, 0]


def test_changing_the_kind_of_body_leaves_nothing_of_the_old_one(usd: UsdApi, stage: Stage) -> None:
    prim = shape(usd, stage, "/World/Box")
    for body in (DYNAMIC, STATIC, KINEMATIC, STATIC, DYNAMIC, KINEMATIC):
        author(usd, stage, SetPhysics("/World/Box", body, mass=3 if body is DYNAMIC else None))
        moves = body is not STATIC
        assert prim.HasAPI(usd.UsdPhysics.RigidBodyAPI) is moves
        assert bool(prim.GetAttribute("physics:kinematicEnabled")) is moves
        if moves:
            assert value(stage, "/World/Box.physics:kinematicEnabled") is (body is KINEMATIC)
        else:
            assert not prim.HasAPI(usd.UsdPhysics.MassAPI)
        assert prim.HasAPI(usd.UsdPhysics.CollisionAPI)


def test_none_takes_all_the_physics_off_and_leaves_the_rest(usd: UsdApi, stage: Stage) -> None:
    usd.UsdGeom.Xform.Define(stage, "/World/Car")
    shape(usd, stage, "/World/Car/Nose", "Mesh")
    shape(usd, stage, "/World/Car/Seat")
    names = {str(prim.GetPath()): prim.GetAuthoredPropertyNames() for prim in stage.Traverse()}
    author(usd, stage, SetPhysics("/World/Car", DYNAMIC, 5, 0.5, 0.5), SetPhysics("/World/Car", NONE))
    names["/World/PhysicsScene"] = []  # it does nothing by itself, and another object can need it
    assert {str(prim.GetPath()): prim.GetAuthoredPropertyNames() for prim in stage.Traverse()} == names
    with pytest.raises(ValueError, match="/World/Car has no physics"):
        plan(usd, stage, SetPhysics("/World/Car", NONE))


def test_what_somebody_put_into_the_material_goes_with_it(usd: UsdApi, stage: Stage) -> None:
    shape(usd, stage, "/World/Box")
    author(usd, stage, SetPhysics("/World/Box", STATIC, friction=1))
    shape(usd, stage, "/World/Box/PhysicsMaterial/Odd")
    author(usd, stage, SetPhysics("/World/Box", STATIC), SetPhysics("/World/Box", NONE))
    assert not stage.GetPrimAtPath("/World/Box/PhysicsMaterial")


def test_an_object_without_a_shape_says_what_it_needs(usd: UsdApi, stage: Stage) -> None:
    usd.UsdGeom.Xform.Define(stage, "/World/Empty")
    stage.DefinePrim("/World/Empty/Lamp", "SphereLight")
    with pytest.raises(ValueError, match="/World/Empty has no shape that can collide: put a Cube"):
        plan(usd, stage, SetPhysics("/World/Empty", DYNAMIC))


def test_what_is_in_an_instance_cannot_get_physics(usd: UsdApi, stage: Stage) -> None:
    usd.UsdGeom.Xform.Define(stage, "/Tree")
    shape(usd, stage, "/Tree/Trunk")
    copy = usd.UsdGeom.Xform.Define(stage, "/World/Wood/Copy").GetPrim()
    copy.GetReferences().AddInternalReference("/Tree")
    copy.SetInstanceable(True)
    for path in ("/World/Wood", "/World/Wood/Copy"):
        with pytest.raises(ValueError, match=r"/World/Wood/Copy is an instance, .* instanceable to false"):
            plan(usd, stage, SetPhysics(path, STATIC))
    with pytest.raises(ValueError, match="/World/Wood/Copy/Trunk is inside an instance"):
        plan(usd, stage, SetPhysics("/World/Wood/Copy/Trunk", STATIC))
    copy.SetInstanceable(False)
    author(usd, stage, SetPhysics("/World/Wood", STATIC))


def test_too_many_shapes_are_refused(usd: UsdApi, stage: Stage) -> None:
    limit = usd.physics.MAX_SHAPES
    usd.UsdGeom.Xform.Define(stage, "/World/Pile")
    with usd.Sdf.ChangeBlock():
        for number in range(limit + 1):
            spec = usd.Sdf.CreatePrimInLayer(stage.GetRootLayer(), f"/World/Pile/S{number}")
            spec.specifier, spec.typeName = usd.Sdf.SpecifierDef, "Cube"
    with pytest.raises(ValueError, match=f"/World/Pile has {limit + 1} shapes, and at most {limit}"):
        plan(usd, stage, SetPhysics("/World/Pile", STATIC))
    stage.RemovePrim(f"/World/Pile/S{limit}")
    plan(usd, stage, SetPhysics("/World/Pile", STATIC))


def test_a_body_has_no_other_body_inside(usd: UsdApi, stage: Stage) -> None:
    shape(usd, stage, "/World/Car/Wheel", "Cylinder")
    shape(usd, stage, "/World/Car/Wheel/Bolt")
    author(usd, stage, SetPhysics("/World/Car/Wheel", DYNAMIC))
    with pytest.raises(ValueError, match="/World/Car has another body inside, /World/Car/Wheel"):
        plan(usd, stage, SetPhysics("/World/Car", STATIC))
    with pytest.raises(ValueError, match="/World/Car/Wheel/Bolt is inside /World/Car/Wheel, which already"):
        plan(usd, stage, SetPhysics("/World/Car/Wheel/Bolt", KINEMATIC))


def test_what_keys_move_cannot_fall(usd: UsdApi, stage: Stage) -> None:
    shape(usd, stage, "/World/Lift/Box")
    usd.UsdGeom.Xform.Define(stage, "/World/Lift")
    author(usd, stage, Animate("/World/Lift", "translate", (0, 1), UPRIGHT))
    with pytest.raises(ValueError, match=r"/World/Lift moves with keys, .* use body kinematic"):
        plan(usd, stage, SetPhysics("/World/Lift/Box", DYNAMIC))
    author(usd, stage, SetPhysics("/World/Lift/Box", KINEMATIC))
    author(usd, stage, Animate("/World/Lift", "translate", (0,), ((0, 0, 0),)))  # one key moves nothing
    author(usd, stage, SetPhysics("/World/Lift/Box", DYNAMIC))


# ------------------------------------------------------------------------------------ the scene


@pytest.mark.parametrize(
    ("default", "expected"),
    [
        ("/World", "/World/PhysicsScene"),
        (None, "/PhysicsScene"),
        ("/Box", "/PhysicsScene"),  # an object that moves
        ("/Taken", "/Taken/PhysicsScene_01"),
    ],
)
def test_the_first_body_makes_one_scene_for_the_simulation(
    usd: UsdApi, stage: Stage, default: str | None, expected: str
) -> None:
    for path in ("/Box", "/World/Floor"):
        shape(usd, stage, path)
    stage.DefinePrim("/Taken/PhysicsScene", "Xform")
    stage.ClearDefaultPrim()
    if default:
        stage.SetDefaultPrim(stage.GetPrimAtPath(default))
    author(usd, stage, SetPhysics("/Box", DYNAMIC), SetPhysics("/World/Floor", STATIC))
    scenes = [str(prim.GetPath()) for prim in stage.Traverse() if prim.IsA(usd.UsdPhysics.Scene)]
    assert scenes == [expected]


def test_a_scene_for_the_simulation_that_is_there_is_kept(usd: UsdApi, stage: Stage) -> None:
    deep = usd.UsdPhysics.Scene.Define(stage, "/World/Settings/Deep/Physics")
    deep.CreateGravityMagnitudeAttr(1.6)
    shape(usd, stage, "/World/Box")
    author(usd, stage, SetPhysics("/World/Box", DYNAMIC))
    assert [prim for prim in stage.Traverse() if prim.IsA(usd.UsdPhysics.Scene)] == [deep.GetPrim()]


@pytest.mark.parametrize(("up", "down"), [("Y", (0, -1, 0)), ("Z", (0, 0, -1))])
@pytest.mark.parametrize("meters", [0.01, 1])
def test_gravity_is_that_of_the_earth_in_the_units_of_the_stage(
    usd: UsdApi, stage: Stage, up: str, down: tuple[float, float, float], meters: float
) -> None:
    usd.UsdGeom.SetStageUpAxis(stage, up)
    usd.UsdGeom.SetStageMetersPerUnit(stage, meters)
    shape(usd, stage, "/World/Box")
    author(usd, stage, SetPhysics("/World/Box", DYNAMIC))
    assert usd.motion.motion_of(stage.GetPrimAtPath("/World/PhysicsScene")) == (
        "physics: gravity of the Earth",
    )
    scene = parsed(usd, stage)["/World/PhysicsScene"]
    assert scene.gravityMagnitude == pytest.approx(9.81 / meters)
    assert tuple(scene.gravityDirection) == down


# ------------------------------------------------------------------------------------ joints

PLACES = ("plain", "scaled", "stretched", "mirrored")


def place(usd: UsdApi, prim: Prim, how: str, dice: random.Random) -> None:
    """Put ``prim`` somewhere, turned in some way."""
    api = usd.UsdGeom.XformCommonAPI(prim)
    api.SetTranslate([dice.uniform(-9, 9) for _ in range(3)])
    api.SetRotate([dice.uniform(-180, 180) for _ in range(3)])
    sizes = [dice.uniform(0.2, 4) for _ in range(3)]
    if how == "scaled":
        sizes = sizes[:1] * 3
    if how != "plain":
        api.SetScale([-sizes[0], *sizes[1:]] if how == "mirrored" else sizes)


def frame(usd: UsdApi, stage: Stage, end: int) -> tuple[Any, Any]:
    """Where the frame of ``/World/Joint`` in one of its bodies is in the world: its point and its rotation.

    As a simulation does it: the body has a place, a rotation and a scale, and no slant.
    """
    joint = usd.UsdPhysics.Joint(stage.GetPrimAtPath("/World/Joint"))
    ends = (
        (joint.GetBody0Rel(), joint.GetLocalPos0Attr(), joint.GetLocalRot0Attr()),
        (joint.GetBody1Rel(), joint.GetLocalPos1Attr(), joint.GetLocalRot1Attr()),
    )
    body, position, rotation = ends[end]
    point, turn = usd.Gf.Vec3d(position.Get()), usd.Gf.Rotation(usd.Gf.Quatd(rotation.Get()))
    if not body.GetTargets():
        return point, turn
    prim = stage.GetPrimAtPath(body.GetTargets()[0])
    placed = usd.Gf.Transform(usd.UsdGeom.XformCache(0).GetLocalToWorldTransform(prim))
    scaled = usd.Gf.CompMult(point, placed.GetScale())
    return placed.GetRotation().TransformDir(scaled) + placed.GetTranslation(), turn * placed.GetRotation()


@pytest.mark.parametrize(("parent", "body"), list(itertools.product(PLACES, PLACES)))
def test_the_two_frames_of_a_joint_meet_at_the_anchor(
    usd: UsdApi, stage: Stage, parent: str, body: str
) -> None:
    """Else the simulation pulls the two bodies together when the scene starts."""
    dice = random.Random(f"{parent} {body}")  # noqa: S311 - the same numbers each time
    for name in "AB":
        place(usd, usd.UsdGeom.Xform.Define(stage, f"/World/{name}").GetPrim(), parent, dice)
        place(usd, shape(usd, stage, f"/World/{name}/Box"), body, dice)
        author(usd, stage, SetPhysics(f"/World/{name}/Box", DYNAMIC))
    for other, axis in itertools.product((None, "/World/A/Box"), "xyz"):
        anchor = (dice.uniform(-9, 9), dice.uniform(-9, 9), dice.uniform(-9, 9))
        author(usd, stage, AddJoint("/World/Joint", HINGE, "/World/B/Box", other, axis, anchor))
        for end in (0, 1):
            point, turn = frame(usd, stage, end)
            assert tuple(point) == pytest.approx(anchor, abs=1e-4)
            for direction in (usd.Gf.Vec3d.XAxis(), usd.Gf.Vec3d.YAxis(), usd.Gf.Vec3d.ZAxis()):
                assert tuple(turn.TransformDir(direction)) == pytest.approx(tuple(direction), abs=1e-4)


def test_the_parser_of_usd_puts_the_joint_at_the_anchor_too(usd: UsdApi, stage: Stage) -> None:
    dice = random.Random(7)  # noqa: S311 - the same numbers each time
    for name, how in (("A", "stretched"), ("B", "mirrored")):
        place(usd, usd.UsdGeom.Xform.Define(stage, f"/World/{name}").GetPrim(), "stretched", dice)
        place(usd, shape(usd, stage, f"/World/{name}/Box"), how, dice)
        author(usd, stage, SetPhysics(f"/World/{name}/Box", DYNAMIC))
    author(usd, stage, AddJoint("/World/Joint", HINGE, "/World/B/Box", "/World/A/Box", anchor=(3, 4, 5)))
    found = parsed(usd, stage)
    joint = found["/World/Joint"]
    for body, point in (
        (found[str(joint.body0)], joint.localPose0Position),
        (found[str(joint.body1)], joint.localPose1Position),
    ):
        turn = usd.Gf.Rotation(usd.Gf.Quatd(body.rotation))
        in_world = turn.TransformDir(usd.Gf.Vec3d(point)) + usd.Gf.Vec3d(body.position)
        assert tuple(in_world) == pytest.approx((3, 4, 5), abs=1e-4)


def two_bodies(usd: UsdApi, stage: Stage) -> None:
    for name, kind in (("Post", STATIC), ("Door", DYNAMIC)):
        shape(usd, stage, f"/World/{name}")
        author(usd, stage, SetPhysics(f"/World/{name}", kind))


@pytest.mark.parametrize(
    ("kind", "limits", "expected"),
    [
        (HINGE, (None, None), (-math.inf, math.inf)),
        (HINGE, (-45, 90), (-45, 90)),
        # A simulation takes the limits of a hinge only together, and less than a full turn.
        (HINGE, (0, None), (0, MAX_HINGE_LIMIT)),
        (HINGE, (None, 90), (-MAX_HINGE_LIMIT, 90)),
        (SLIDER, (None, None), (-math.inf, math.inf)),
        (SLIDER, (0, None), (0, math.inf)),
        (SLIDER, (None, 2), (-math.inf, 2)),
        (SLIDER, (0, 2), (0, 2)),
    ],
)
def test_a_simulation_keeps_each_limit(
    usd: UsdApi,
    stage: Stage,
    kind: JointKind,
    limits: tuple[float | None, float | None],
    expected: tuple[float, float],
) -> None:
    two_bodies(usd, stage)
    author(usd, stage, AddJoint("/World/Joint", kind, "/World/Door", lower=limits[0], upper=limits[1]))
    names = ("/World/Joint.physics:lowerLimit", "/World/Joint.physics:upperLimit")
    assert tuple(value(stage, name) for name in names) == expected
    limit = parsed(usd, stage)["/World/Joint"].limit
    assert (limit.enabled, limit.lower, limit.upper) == (limits != (None, None), *expected)


@pytest.mark.parametrize(("kind", "drive"), [(HINGE, "angular"), (SLIDER, "linear")])
def test_a_motor_keeps_a_speed_or_goes_to_a_place(
    usd: UsdApi, stage: Stage, kind: JointKind, drive: str
) -> None:
    two_bodies(usd, stage)
    joint = "/World/Joint"
    author(usd, stage, AddJoint(joint, kind, "/World/Door", "/World/Post", axis="x", motor_speed=30))
    assert value(stage, f"{joint}.physics:axis") == "X"
    at_speed = [value(stage, f"{joint}.drive:{drive}:physics:{name}") for name in ("stiffness", "damping")]
    assert at_speed[0] == 0 < at_speed[1]
    assert value(stage, f"{joint}.drive:{drive}:physics:targetVelocity") == 30
    # Another joint there takes its place, and nothing of the first motor is left.
    author(usd, stage, AddJoint(joint, kind, "/World/Door", "/World/Post", motor_target=-5))
    stiffness, damping = (
        value(stage, f"{joint}.drive:{drive}:physics:{name}") for name in ("stiffness", "damping")
    )
    unit = math.radians(1) if kind is HINGE else 1  # the gains of a hinge are per degree
    assert damping / unit == pytest.approx(2 * math.sqrt(stiffness / unit))  # it does not swing over
    assert value(stage, f"{joint}.drive:{drive}:physics:targetPosition") == -5
    assert not attribute(stage, f"{joint}.drive:{drive}:physics:targetVelocity").HasAuthoredValue()
    assert value(stage, f"{joint}.physics:axis") == "Y"  # the one that points up
    motor = parsed(usd, stage)[joint].drive
    assert (motor.enabled, motor.targetPosition, motor.acceleration) == (True, -5, True)


def test_each_kind_of_joint_is_the_one_of_usd(usd: UsdApi, stage: Stage) -> None:
    two_bodies(usd, stage)
    expected = {
        JointKind.FIXED: "FixedJoint",
        HINGE: "RevoluteJoint",
        SLIDER: "PrismaticJoint",
        JointKind.BALL: "SphericalJoint",
    }
    for kind, name in expected.items():
        author(usd, stage, AddJoint("/World/Joint", kind, "/World/Door"))
        prim = stage.GetPrimAtPath("/World/Joint")
        assert prim.IsA(getattr(usd.UsdPhysics, name))
        assert not usd.UsdPhysics.Joint(prim).GetBody0Rel().HasAuthoredTargets()  # the world
    assert str(parsed(usd, stage)["/World/Joint"].type).endswith("SphericalJoint")


def test_a_joint_is_where_the_bodies_are_when_the_scene_starts(usd: UsdApi, stage: Stage) -> None:
    root = stage.GetRootLayer()
    root.startTimeCode, root.endTimeCode = 10, 500
    two_bodies(usd, stage)
    author(usd, stage, SetPhysics("/World/Post", KINEMATIC))
    author(usd, stage, Animate("/World/Post", "translate", (0, 1), ((4, 0, 0), (9, 0, 0))))
    # By default at the place of body1.
    author(usd, stage, AddJoint("/World/Joint", JointKind.BALL, "/World/Post", "/World/Door"))
    assert value(stage, "/World/Joint.physics:localPos0") == (4, 0, 0)
    assert value(stage, "/World/Joint.physics:localPos1") == (0, 0, 0)


def test_bodies_that_cannot_be_joined_say_why(usd: UsdApi, stage: Stage) -> None:
    two_bodies(usd, stage)
    shape(usd, stage, "/World/Door/Handle")
    before = layer_texts(stage)
    flat = shape(usd, stage, "/World/Flat")
    usd.UsdGeom.XformCommonAPI(flat).SetScale((1, 0, 1))
    author(usd, stage, SetPhysics("/World/Flat", DYNAMIC))
    for op, reason in (
        (AddJoint("/World/J", HINGE, "/World/Post"), "needs a dynamic body: .* on /World/Post$"),
        (AddJoint("/World/J", HINGE, "/World/Door/Handle", "/World/Door"), "both are part of the same body"),
        (AddJoint("/World/J", HINGE, "/World/PhysicsScene", "/World/Door"), "is not an object with a place"),
        (AddJoint("/World/J", HINGE, "/World/Flat"), "/World/Flat has a scale of 0"),
        (
            AddJoint("/World/Post", HINGE, "/World/Door"),
            "a prim already exists at /World/Post, and",
        ),
    ):
        with pytest.raises(ValueError, match=reason):
            plan(usd, stage, op)
    assert before != layer_texts(stage)
    assert not stage.GetPrimAtPath("/World/J")


def test_a_joint_with_other_prims_inside_is_not_replaced(usd: UsdApi, stage: Stage) -> None:
    """The user approves another joint, and not that they are deleted."""
    two_bodies(usd, stage)
    author(usd, stage, AddJoint("/World/J", HINGE, "/World/Door"))
    author(usd, stage, AddJoint("/World/J", JointKind.BALL, "/World/Door"))
    assert stage.GetPrimAtPath("/World/J").GetTypeName() == "PhysicsSphericalJoint"
    shape(usd, stage, "/World/J/Handle")
    with pytest.raises(ValueError, match="has other prims inside, which would be deleted with it"):
        plan(usd, stage, AddJoint("/World/J", HINGE, "/World/Door"))
