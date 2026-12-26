# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Undo and redo of each operation that makes a scene move, as the Kit command does them (LMCHAT-140).

Undo must leave the text of every layer as it was, with the order of the prims and the properties. Each
operation runs in several edit targets, over values that are there already. ``tests`` also runs this file with
the USD of each Kit (``.github/workflows/test.yml``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from orlandodorival.lm_chat.domain.scene import (
    AddJoint,
    Animate,
    JointKind,
    MotionOp,
    PhysicsBody,
    React,
    SetLength,
    SetPhysics,
    SetScript,
)

from .conftest import UsdApi
from .motion_helpers import Stage, attribute, author, fault_of, layer_texts, value

# A robot that a scene brings in by reference: a kinematic body with keys, a shape and a mesh.
ASSET = """#usda 1.0
(
    defaultPrim = "Box"
)

def Xform "Box" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{
    bool physics:kinematicEnabled = 1
    float physics:mass = 3
    double3 xformOp:translate = (0, 1, 0)
    double3 xformOp:translate.timeSamples = {
        0: (0, 1, 0),
        10: (0, 5, 0),
    }
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def Cube "Shape" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double size = 1
    }

    def Mesh "Mesh"
    {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    }
}
"""
# Something is already in each place that an operation writes to, with other things before and after it.
SCENE = """#usda 1.0
(
    defaultPrim = "World"
    doc = "what a user wrote"
    endTimeCode = 40
    startTimeCode = 5
    timeCodesPerSecond = 24
    customLayerData = {
        string note = "keep"
    }
)

def Xform "World" (
    doc = "the world"
)
{
    custom double first = 1

    def Cube "Cube" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]
    )
    {
        custom double aaa = 1
        rel material:binding:physics = </World/Looks/Red>
        bool physics:collisionEnabled = 0
        color3f[] primvars:displayColor = [(1, 0, 0)] (
            interpolation = "constant"
        )
        double size = 2
        float3 xformOp:rotateZYX = (10, 20, 30)
        float3 xformOp:scale = (1, 2, 1)
        double3 xformOp:translate = (1, 2, 3)
        double3 xformOp:translate.timeSamples = {
            3: (1, 1, 1),
            7: (2, 2, 2),
        }
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZYX", "xformOp:scale"]
        custom double zzz = 1

        def Scope "Before"
        {
        }

        def Material "PhysicsMaterial" (
            prepend apiSchemas = ["PhysicsMaterialAPI"]
        )
        {
            float physics:density = 5
            float physics:restitution = 0.2
            custom int mine = 1
        }

        def Scope "React_size"
        {
            custom string mine = "keep"
            custom uniform token lmchat:logic = "reaction"
        }

        def Scope "After"
        {
        }
    }

    def Sphere "Ball"
    {
    }

    def Sphere "Body" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
    }

    def Scope "Looks"
    {
        def Material "Red" (
            prepend apiSchemas = ["PhysicsMaterialAPI"]
        )
        {
        }
    }

    def PhysicsFixedJoint "Joint"
    {
        custom double mine = 3
        rel physics:body1 = </World/Ball>
    }

    def Scope "Logic"
    {
        def Scope "Program"
        {
            custom string lmchat:code = "old"
            custom uniform token lmchat:logic = "program"
        }

        def Xform "Next"
        {
        }
    }

    def "Robot" (
        prepend references = @ASSET@
    )
    {
    }

    def "Shelf" (
        variants = {
            string kind = "full"
        }
        prepend variantSets = "kind"
    )
    {
        variantSet "kind" = {
            "empty" {
            }
            "full" {
                custom int books = 4

                def Cube "Book"
                {
                    double size = 4
                }
            }
        }
    }
}

def Xform "Last"
{
}
"""
CUBE, BALL, BODY, ROBOT, BOOK = (
    "/World/Cube",
    "/World/Ball",
    "/World/Body",
    "/World/Robot",
    "/World/Shelf/Book",
)
UP_AND_DOWN = ((0, 0, 0), (0, 4, 0), (0, 0, 0))
CODE = "def update(time, dt):\n    print('''it's \"on\"''', \"\\\\\")  # ñ \N{GRINNING FACE}\r\n"
OPS: dict[str, MotionOp | SetScript] = {
    "keys over keys": Animate(CUBE, "translate", (0, 1, 2), UP_AND_DOWN),
    "keys beyond the end": Animate(CUBE, "translate", (0, 100, 200), UP_AND_DOWN),
    "stop the keys": Animate(CUBE, "translate", (), ()),
    "keys that need another rotate op": Animate(CUBE, "rotate_xyz_deg", (0, 9), ((0, 0, 0), (90, 10, 20))),
    "keys for a missing op": Animate(BALL, "scale", (0, 1), ((1, 1, 1), (1, 2, 3))),
    "keys for a number": Animate(CUBE, "zzz", (0, 1), (1, 2)),
    "keys for the visibility": Animate(CUBE, "visibility", (0, 1), ("inherited", "invisible")),
    "keys for a color": Animate(CUBE, "primvars:displayColor", (0, 1), ((1, 0, 0), (0, 1, 0))),
    "keys over a reference": Animate(ROBOT, "translate", (0, 1), ((0, 0, 0), (1, 1, 1))),
    "stop the keys of a reference": Animate(ROBOT, "translate", (), ()),
    "keys in a variant": Animate(BOOK, "size", (0, 1), (1, 2)),
    "dynamic with everything": SetPhysics(BALL, PhysicsBody.DYNAMIC, 2, 0.3, 0.4),
    "static": SetPhysics(CUBE, PhysicsBody.STATIC),
    "kinematic over a material": SetPhysics(CUBE, PhysicsBody.KINEMATIC, bounce=0.4),
    "no physics": SetPhysics(CUBE, PhysicsBody.NONE),
    "no physics of a reference": SetPhysics(ROBOT, PhysicsBody.NONE),
    "static over a reference": SetPhysics(ROBOT, PhysicsBody.STATIC, friction=1),
    "physics in a variant": SetPhysics(BOOK, PhysicsBody.DYNAMIC, friction=1),
    "a joint over another": AddJoint("/World/Joint", JointKind.HINGE, BODY, CUBE, lower=0, motor_speed=9),
    "a joint in new parents": AddJoint("/World/Joints/Arm/Pin", JointKind.BALL, BODY),
    "a reaction over another": React(CUBE, BALL, 3, "zzz", 4),
    "a reaction of a reference": React(ROBOT, BALL, 3, "translate", (1, 1, 1), near=CUBE, seconds=0),
    "a reaction in a variant": React(BOOK, BALL, 3, "size", 4),
    "a program over another": SetScript("/World/Logic/Program", CODE),
    "a program in new parents": SetScript("/World/New/Deep/Program", CODE),
    "a program at the top": SetScript("/Program", CODE),
}


def in_the_root(usd: UsdApi) -> Stage:
    return usd.Usd.Stage.Open(scene_layer(usd))


def in_a_crate(usd: UsdApi) -> Stage:
    return usd.Usd.Stage.Open(scene_layer(usd, ".usdc"))


def in_the_session(usd: UsdApi) -> Stage:
    stage = in_the_root(usd)
    # Nothing in the session layer can take the place of a prim of the root layer, so it has the scene itself.
    root, session = stage.GetRootLayer(), stage.GetSessionLayer()
    session.TransferContent(root)
    root.Clear()
    stage.SetEditTarget(session)
    return stage


def in_a_sublayer(usd: UsdApi) -> Stage:
    root = usd.Sdf.Layer.CreateAnonymous()
    root.documentation, root.startTimeCode, root.endTimeCode = "the root", 5, 40
    layer = scene_layer(usd)
    root.subLayerPaths.append(layer.identifier)
    # The keys of this layer are read later and faster than those of the root layer.
    root.subLayerOffsets[0] = usd.Sdf.LayerOffset(7, 1 / 3)
    stage = usd.Usd.Stage.Open(root)
    stage.SetEditTarget(stage.GetEditTargetForLocalLayer(layer))
    return stage


def in_a_variant(usd: UsdApi) -> Stage:
    stage = in_the_root(usd)
    variants = stage.GetPrimAtPath("/World/Shelf").GetVariantSet("kind")
    stage.SetEditTarget(variants.GetVariantEditTarget())
    return stage


def scene_layer(usd: UsdApi, name: str = ".usda") -> Stage:
    asset = usd.Sdf.Layer.CreateAnonymous("robot.usda")
    assert asset.ImportFromString(ASSET)
    layer = usd.Sdf.Layer.CreateAnonymous(name)
    assert layer.ImportFromString(SCENE.replace("ASSET", asset.identifier))
    _KEPT.append(asset)  # USD keeps no layer that only a path names
    return layer


_KEPT: list[object] = []


@pytest.fixture(autouse=True)
def _forget_the_layers() -> None:
    _KEPT.clear()


TARGETS = [in_the_root, in_a_crate, in_the_session, in_a_sublayer, in_a_variant]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("name", OPS)
def test_undo_leaves_the_text_of_every_layer_as_it_was(
    usd: UsdApi, target: Callable[[UsdApi], Stage], name: str
) -> None:
    stage, op = target(usd), OPS[name]
    before = layer_texts(stage)
    written = author(usd, stage, op)
    after = layer_texts(stage)
    assert after != before
    written.undo()
    assert layer_texts(stage) == before
    again = author(usd, stage, op)  # redo
    assert layer_texts(stage) == after
    again.undo()
    assert layer_texts(stage) == before


def test_undo_goes_back_step_by_step_through_operations_on_one_prim(usd: UsdApi) -> None:
    stage = in_the_root(usd)
    texts = [layer_texts(stage)]
    steps: list[Any] = []
    for op in (
        SetPhysics(BALL, PhysicsBody.KINEMATIC, friction=1),
        Animate(BALL, "translate", (0, 1), ((0, 0, 0), (1, 1, 1))),
        React(BALL, CUBE, 3, "scale", (2, 2, 2)),
        SetPhysics(BALL, PhysicsBody.NONE),
        Animate(BALL, "translate", (), ()),
        SetPhysics(BALL, PhysicsBody.DYNAMIC, mass=1),
    ):
        steps.append(author(usd, stage, op))
        texts.append(layer_texts(stage))
    for step in reversed(steps):
        assert layer_texts(stage) == texts.pop()
        step.undo()
    assert layer_texts(stage) == texts.pop()


def test_a_plan_changes_nothing(usd: UsdApi) -> None:
    stage = in_the_root(usd)
    before = layer_texts(stage)
    for op in OPS.values():
        assert usd.motion.plan_motion(stage, op).edits is not None
    assert layer_texts(stage) == before


@pytest.mark.parametrize(
    "op",
    [
        AddJoint("/World/Joint", JointKind.FIXED, "/Body"),
        React("/World/Cube", "/Body", 3, "size", 4),
        SetScript("/World/Program", "def update(time, dt): pass"),
        SetPhysics("/Body", PhysicsBody.STATIC, friction=1),
    ],
    ids=lambda op: type(op).__name__,
)
def test_undo_puts_back_a_parent_that_was_only_an_over(usd: UsdApi, op: MotionOp | SetScript) -> None:
    """USD makes a real prim of it when a new prim is defined below."""
    stage = usd.Usd.Stage.CreateInMemory()
    usd.UsdPhysics.RigidBodyAPI.Apply(usd.UsdGeom.Sphere.Define(stage, "/Body").GetPrim())
    layer = stage.GetRootLayer()
    for path, kind in (("/World", ""), ("/World/Cube", "Cube")):
        spec = usd.Sdf.CreatePrimInLayer(layer, path)
        spec.specifier, spec.typeName = usd.Sdf.SpecifierOver, kind
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    before = layer_texts(stage)
    written = author(usd, stage, op)
    assert stage.GetPrimAtPath("/World").IsDefined()
    written.undo()
    assert layer_texts(stage) == before


@pytest.mark.parametrize(
    ("op", "reason"),
    [
        (Animate(CUBE, "size", (0, 1), (1, 2)), "another layer hides the keys of /World/Cube.size"),
        (Animate(CUBE, "scale", (0, 1), ((1, 1, 1), (2, 2, 2))), "another layer hides the keys of"),
        (Animate(ROBOT, "translate", (), ()), "another layer has the keys of"),
        (SetPhysics(BALL, PhysicsBody.STATIC), "another layer hides the physics of /World/Ball"),
        (SetPhysics(BALL, PhysicsBody.KINEMATIC, friction=1), "another layer hides the physics of"),
        (SetPhysics(BALL, PhysicsBody.NONE), "another layer gives /World/Ball its physics"),
        (
            AddJoint("/World/Joint", JointKind.FIXED, BALL),
            "the joint at /World/Joint comes from another",
        ),
        (React(CUBE, BALL, 3, "size", 4), "the reaction at /World/Cube/React_size comes from another layer"),
        (SetScript("/World/Logic/Program", CODE), "the program at /World/Logic/Program comes from another"),
    ],
)
def test_what_a_stronger_layer_hides_fails_and_leaves_nothing_behind(
    usd: UsdApi, op: MotionOp | SetScript, reason: str
) -> None:
    stage = in_a_sublayer(usd)
    root = stage.GetRootLayer()
    with usd.Usd.EditContext(stage, root):
        stage.GetPrimAtPath(CUBE).GetAttribute("size").Set(9.0)
        stage.GetPrimAtPath(CUBE).GetAttribute("xformOp:scale").Set(usd.Gf.Vec3f(9, 9, 9))
        stage.GetPrimAtPath(ROBOT).GetAttribute("xformOp:translate").Set(usd.Gf.Vec3d(9, 9, 9), 5)
        stage.GetPrimAtPath(ROBOT).GetAttribute("xformOp:translate").Set(usd.Gf.Vec3d(1, 9, 9), 6)
        body = usd.UsdPhysics.RigidBodyAPI.Apply(stage.GetPrimAtPath(BALL))
        body.CreateKinematicEnabledAttr().Set(False)
        for path in ("/World/Joint", "/World/Cube/React_size", "/World/Logic/Program"):
            text = stage.OverridePrim(path).CreateAttribute("lmchat:code", usd.Sdf.ValueTypeNames.String)
            text.Set("of the root layer")
            root.GetPrimAtPath(path).specifier = usd.Sdf.SpecifierDef
    if isinstance(op, SetPhysics) and op.body is PhysicsBody.NONE:
        usd.UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath(BALL))
    assert fault_of(usd, stage, op).startswith(reason)


def test_what_usd_raises_is_a_fault_and_leaves_nothing_behind(usd: UsdApi) -> None:
    stage = in_the_root(usd)
    fault = fault_of(usd, stage, SetScript("/World/New/Program", "x = '\ud800'"))
    assert fault  # USD writes UTF-8, and this is no character


def test_what_usd_says_is_told_without_its_source(usd: UsdApi) -> None:
    stage = in_the_root(usd)
    stage.GetPrimAtPath(ROBOT).SetInstanceable(True)
    fault = fault_of(usd, stage, SetScript("/World/Robot/Shape/Program", CODE))
    reason = "authoring to an instance proxy is not allowed."
    assert fault == f"USD says: Cannot create prim at path </World/Robot/Shape/Program>; {reason}"


class CutError(RuntimeError):
    """USD can cut its message in the middle of a letter."""

    def __str__(self) -> str:
        return b"no \xc3".decode()


def test_a_reason_that_cannot_be_read_does_not_stop_the_undo(usd: UsdApi) -> None:
    stage = in_the_root(usd)
    before = layer_texts(stage)
    plan = usd.motion.plan_motion(stage, SetScript("/World/New", CODE))

    def write() -> str:
        plan.write()
        raise CutError

    written = usd.author.Authored(stage, usd.author.Plan(plan.edits, write, stage_metadata=True))
    assert written.fault == "CutError: no \N{REPLACEMENT CHARACTER}"
    assert layer_texts(stage) == before


def test_a_prim_that_is_not_there_is_named_before_anything_changes(usd: UsdApi) -> None:
    stage = in_the_root(usd)
    before = layer_texts(stage)
    for op in (
        Animate("/No", "translate", (0, 1), ((0, 0, 0), (1, 1, 1))),
        SetPhysics("/No", PhysicsBody.STATIC),
        AddJoint("/J", JointKind.FIXED, "/No"),
        AddJoint("/J", JointKind.FIXED, BODY, "/No"),
        React("/No", BALL, 1, "size", 1),
        React(CUBE, "/No", 1, "size", 1),
        React(CUBE, BALL, 1, "size", 1, near="/No"),
    ):
        with pytest.raises(Exception, match="/No"):
            usd.motion.plan_motion(stage, op)
    assert layer_texts(stage) == before


# ------------------------------------------------------------------------------- how long the scene is

SHORT, LONG = Animate("/C", "size", (0, 1), (1, 2)), Animate("/C", "size", (0, 100), (1, 2))
PROGRAM = SetScript("/P", "def update(time, dt): pass")


def test_an_undo_leaves_alone_what_else_changed_in_the_root_layer_since(usd: UsdApi) -> None:
    """Python code can add a sublayer, and Kit writes to the metadata of the layer, without a step to undo."""
    stage = in_the_root(usd)
    root, other = stage.GetRootLayer(), usd.Sdf.Layer.CreateAnonymous("other")
    long, longer = (Animate(CUBE, "size", (0, end), (1, 2)) for end in (1000, 2000))
    first = author(usd, stage, long)
    of_kit = {"cameraSettings": {"boundCamera": "/Camera"}}
    root.subLayerPaths.append(other.identifier)
    root.customLayerData = of_kit
    author(usd, stage, longer).undo()
    assert root.endTimeCode == attribute(stage, f"{CUBE}.size").GetTimeSamples()[-1]
    root.endTimeCode = 7  # as the user does in the timeline
    first.undo()
    assert (list(root.subLayerPaths), root.customLayerData) == ([other.identifier], of_kit)
    assert root.endTimeCode == 7
    assert not attribute(stage, f"{CUBE}.size").GetNumTimeSamples()


@pytest.mark.parametrize(
    ("ends", "rate", "op", "expected"),
    [
        ((None, None), 24, SHORT, (0, 24)),
        ((None, None), 60, PROGRAM, (0, 600)),  # ten seconds
        ((0, 100), 24, SHORT, (0, 100)),
        ((0, 100), 24, LONG, (0, 2400)),
        ((101, 125), 24, PROGRAM, (101, 341)),
        ((None, 1000), 24, SHORT, (0, 1000)),  # a file can say one of the two only
        ((None, 10), 24, SHORT, (0, 24)),
        ((100, None), 24, SHORT, (100, 124)),
        ((-24, 0), 24, LONG, (-24, 2376)),
        ((None, None), 24, SetLength(5), (0, 120)),
        ((48, 480), 24, SetLength(0.5), (48, 60)),  # it can be shorter too
        ((None, 10), 60, SetLength(2), (0, 120)),
    ],
)
def test_the_scene_is_long_enough_and_shorter_only_when_that_is_asked(
    usd: UsdApi,
    ends: tuple[float | None, float | None],
    rate: float,
    op: MotionOp | SetScript,
    expected: tuple[float, float],
) -> None:
    stage = usd.Usd.Stage.CreateInMemory()
    usd.UsdGeom.Cube.Define(stage, "/C")
    root = stage.GetRootLayer()
    root.timeCodesPerSecond = rate
    if ends[0] is not None:
        root.startTimeCode = ends[0]
    if ends[1] is not None:
        root.endTimeCode = ends[1]
    before = layer_texts(stage)
    written = author(usd, stage, op)
    assert (stage.GetStartTimeCode(), stage.GetEndTimeCode()) == expected
    assert stage.HasAuthoredTimeCodeRange()
    if isinstance(op, Animate):
        codes = attribute(stage, "/C.size").GetTimeSamples()
        assert codes == [expected[0], expected[0] + op.times[-1] * rate]
    written.undo()
    assert layer_texts(stage) == before


def test_a_length_that_another_layer_says_or_that_cannot_be_counted_is_refused(usd: UsdApi) -> None:
    stage = in_the_root(usd)
    before = layer_texts(stage)
    session = stage.GetSessionLayer()
    session.endTimeCode = 9
    with pytest.raises(ValueError, match="the length comes from the session layer, which is stronger"):
        usd.motion.plan_motion(stage, SetLength(5))
    session.ClearEndTimeCode()
    assert layer_texts(stage) == before
    stage.GetRootLayer().timeCodesPerSecond = 0
    with pytest.raises(ValueError, match="a second has no time codes"):
        usd.motion.plan_motion(stage, SetLength(5))


def test_one_key_at_the_start_gives_a_scene_no_length(usd: UsdApi) -> None:
    """One that ends where it starts would be shorter than what Omniverse gives a scene without a length."""
    stage = usd.Usd.Stage.CreateInMemory()
    usd.UsdGeom.Cube.Define(stage, "/C")
    author(usd, stage, Animate("/C", "size", (0,), (3,)))
    assert not stage.HasAuthoredTimeCodeRange()
    assert value(stage, "/C.size", 50) == 3


# ------------------------------------------------------------------------------- places and sizes


def test_the_middle_and_the_size_are_those_of_the_shapes(usd: UsdApi) -> None:
    stage = usd.Usd.Stage.CreateInMemory()
    group = usd.UsdGeom.Xform.Define(stage, "/Group")
    group.AddTranslateOp().Set(usd.Gf.Vec3d(10, 0, 0))
    cube = usd.UsdGeom.Cube.Define(stage, "/Group/Cube")
    cube.AddTranslateOp().Set(usd.Gf.Vec3d(0, 5, 0))
    empty = usd.UsdGeom.Xform.Define(stage, "/Group/Empty")
    empty.AddTranslateOp().Set(usd.Gf.Vec3d(0, 0, 7))
    now = usd.Usd.TimeCode.Default()
    assert usd.author.center_of(group.GetPrim(), now) == (10, 5, 0)
    assert usd.author.center_of(empty.GetPrim(), now) == (10, 0, 7)
    assert usd.author.size_of(cube.GetPrim(), now) == pytest.approx(12**0.5)
    assert usd.author.size_of(empty.GetPrim(), now) == 1
    cube.MakeInvisible()  # a zone that only a reaction looks at
    assert usd.author.center_of(group.GetPrim(), now) == (10, 5, 0)
