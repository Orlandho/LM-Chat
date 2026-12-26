# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What LM Chat says of a scene that moves: of one prim, and after a batch (LMCHAT-144)."""

from __future__ import annotations

import pytest

from orlandodorival.lm_chat.domain.scene import (
    AddJoint,
    Animate,
    CreatePrim,
    JointKind,
    MotionOp,
    MovePrim,
    PhysicsBody,
    React,
    SceneOp,
    SetAttribute,
    SetLength,
    SetPhysics,
    SetScript,
    SetTransform,
)
from orlandodorival.lm_chat.tools.scene_tools import describe_change

from .conftest import UsdApi
from .motion_helpers import Stage, author

BALL, FLOOR, DOOR = "/World/Ball", "/World/Floor", "/World/Door"
DYNAMIC, STATIC, KINEMATIC, NONE = PhysicsBody
FALLS = "nothing holds the dynamic bodies, so they fall forever: give the floor set_physics with body static"
UP = ((0, 0, 0), (0, 1, 0))


@pytest.fixture
def stage(usd: UsdApi) -> Stage:
    """A ball, a door and a floor."""
    stage = usd.Usd.Stage.CreateInMemory()
    stage.SetDefaultPrim(usd.UsdGeom.Xform.Define(stage, "/World").GetPrim())
    usd.UsdGeom.Sphere.Define(stage, BALL)
    for path in (DOOR, FLOOR):
        usd.UsdGeom.Cube.Define(stage, path)
    return stage


def said(usd: UsdApi, stage: Stage, path: str) -> tuple[str, ...]:
    return usd.motion.motion_of(stage.GetPrimAtPath(path))


def report(usd: UsdApi, stage: Stage, *ops: MotionOp | SetScript) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """What the result of a batch says."""
    author(usd, stage, *ops)
    return usd.motion.motion_report(stage, ops)


def falls(usd: UsdApi, stage: Stage, *ops: MotionOp | SetScript) -> bool:
    """Whether a batch says that something falls forever."""
    return FALLS in report(usd, stage, *ops)[1]


# ------------------------------------------------------------------------------------ one prim


def test_physics_is_said_in_words(usd: UsdApi, stage: Stage) -> None:
    usd.UsdGeom.Xform.Define(stage, "/World/Car")
    for name in ("Seat", "Nose"):
        usd.UsdGeom.Cube.Define(stage, f"/World/Car/{name}")
    stage.DefinePrim("/World/Car/Lamp", "SphereLight")
    assert said(usd, stage, BALL) == ()
    author(usd, stage, SetPhysics("/World/Car", DYNAMIC, 1200, 0.5, 0.25))
    author(usd, stage, SetPhysics(BALL, KINEMATIC), SetPhysics(FLOOR, STATIC, bounce=1))
    lines = {
        "/World/Car": "physics: dynamic body, 2 shape(s) collide, mass 1200 kg, friction 0.5, bounce 0.25",
        "/World/Car/Seat": "physics: a shape of the body /World/Car",
        "/World/Car/Lamp": "physics: part of the body /World/Car",
        BALL: "physics: kinematic body, 1 shape(s) collide",
        FLOOR: "physics: static, it collides and does not move, friction 0.5, bounce 1",
        "/World/PhysicsScene": "physics: gravity of the Earth",
    }
    assert {path: said(usd, stage, path) for path in lines} == {path: (line,) for path, line in lines.items()}
    usd.UsdPhysics.Scene(stage.GetPrimAtPath("/World/PhysicsScene")).CreateGravityMagnitudeAttr(1.62)
    assert said(usd, stage, "/World/PhysicsScene") == ("physics: gravity 1.62",)


def test_joints_are_said_in_words(usd: UsdApi, stage: Stage) -> None:
    author(usd, stage, SetPhysics(BALL, DYNAMIC), SetPhysics(DOOR, DYNAMIC))
    hinge = JointKind.HINGE
    for op, line in (
        (AddJoint("/J", JointKind.FIXED, BALL), f"joint: fixed between the world and {BALL}"),
        (AddJoint("/J", JointKind.BALL, BALL, DOOR), f"joint: ball between {DOOR} and {BALL}"),
        (
            AddJoint("/J", hinge, BALL, axis="z"),
            f"joint: hinge between the world and {BALL}, axis Z",
        ),
        (
            AddJoint("/J", hinge, BALL, DOOR, lower=-90, upper=0, motor_speed=30),
            f"joint: hinge between {DOOR} and {BALL}, axis Y, from -90 to 0, motor speed 30 per second",
        ),
        (
            AddJoint("/J", JointKind.SLIDER, BALL, lower=0, motor_target=2.5),
            f"joint: slider between the world and {BALL}, axis Y, from 0 to inf, motor to 2.5",
        ),
    ):
        author(usd, stage, op)
        assert said(usd, stage, "/J") == (line,)


def test_keys_are_said_in_seconds_and_not_all_of_them(usd: UsdApi, stage: Stage) -> None:
    root = stage.GetRootLayer()
    root.timeCodesPerSecond, root.startTimeCode, root.endTimeCode = 60, 30, 90
    author(usd, stage, Animate(BALL, "translate", (0.5, 1, 2), (*UP, (0, 0, 0))))
    author(usd, stage, Animate(BALL, "radius", (0,), (3,)))  # one key changes nothing
    assert said(usd, stage, BALL) == ("animated: xformOp:translate, 3 keys from 0.5 to 2 s",)
    for name in "abcd":
        stage.GetPrimAtPath(BALL).CreateAttribute(name, usd.Sdf.ValueTypeNames.Double)
        author(usd, stage, Animate(BALL, name, (0, 1), (0, 1)))
    lines = said(usd, stage, BALL)
    assert lines[-1] == "animated: 1 more attribute(s)"
    assert len(lines) == 5


def test_a_file_without_time_codes_per_second_can_be_read(usd: UsdApi, stage: Stage) -> None:
    author(usd, stage, Animate(BALL, "radius", (0, 1), (1, 2)))
    stage.GetRootLayer().timeCodesPerSecond = 0
    assert said(usd, stage, BALL) == ("animated: radius, 2 keys from 0 to 24 s",)


# ------------------------------------------------------------------------------------ a batch


def test_the_report_has_one_line_for_each_prim_as_it_is_in_the_end(usd: UsdApi, stage: Stage) -> None:
    program = SetScript("/World/P", "def update(time, dt): pass")
    usd.UsdGeom.XformCommonAPI(stage.GetPrimAtPath(BALL)).SetTranslate((9, 0, 0))
    lines, warnings = report(
        usd,
        stage,
        SetPhysics(FLOOR, STATIC),
        SetPhysics(BALL, DYNAMIC, mass=1),
        SetPhysics(BALL, DYNAMIC, mass=2),
        SetPhysics(DOOR, KINEMATIC),
        Animate(DOOR, "translate", (0, 1), UP),
        React(DOOR, BALL, 2, "size", 4),
        AddJoint("/World/J", JointKind.FIXED, BALL),
        program,
    )
    assert warnings == ()
    assert lines == (
        f"{FLOOR}: physics: static, it collides and does not move",
        f"{BALL}: physics: dynamic body, 1 shape(s) collide, mass 2 kg",
        f"{DOOR}: animated: xformOp:translate, 2 keys from 0 to 1 s",
        f"{DOOR}/React_size: reaction: while {BALL} is within 2 of its first place, size of {DOOR} goes "
        "from 2.0 to 4.0 in 1 s, and back",
        f"/World/J: joint: fixed between the world and {BALL}",
        "/World/P: program: 1 line(s) of Python that LM Chat runs while the scene plays",
    )


def test_the_report_of_a_group_that_is_static_says_what_collides(usd: UsdApi, stage: Stage) -> None:
    usd.UsdGeom.Xform.Define(stage, "/World/Room")
    for name in ("Wall", "Shelf"):
        usd.UsdGeom.Cube.Define(stage, f"/World/Room/{name}")
    lines, _ = report(usd, stage, SetPhysics("/World/Room", STATIC))
    assert lines == ("/World/Room: physics: static, 2 shape(s) inside collide and do not move",)


def test_what_stopped_moving_says_so(usd: UsdApi, stage: Stage) -> None:
    author(usd, stage, Animate(BALL, "radius", (0, 1), (1, 2)), SetPhysics(DOOR, STATIC))
    lines, _ = report(usd, stage, Animate(BALL, "radius", (), ()), SetPhysics(DOOR, NONE))
    assert lines == tuple(f"{path}: it does not move by itself now" for path in (BALL, DOOR))


def test_what_is_not_there_any_more_and_the_other_operations_are_left_out(usd: UsdApi, stage: Stage) -> None:
    ops: tuple[SceneOp, ...] = (
        CreatePrim("/World/New", "Cube"),
        SetPhysics(BALL, STATIC),
        MovePrim(BALL, "/World/Sphere"),
        SetTransform(DOOR, (0, 0, 0)),
    )
    author(usd, stage, SetPhysics(BALL, STATIC))
    stage.RemovePrim(BALL)
    assert usd.motion.motion_report(stage, ops) == ((), ())


def test_a_body_with_nothing_below_it_falls_forever(usd: UsdApi, stage: Stage) -> None:
    assert falls(usd, stage, SetPhysics(BALL, DYNAMIC))
    # What falls too holds nothing.
    assert falls(usd, stage, SetPhysics(DOOR, DYNAMIC))
    # Nor does an object that only looks like a floor.
    assert not falls(usd, stage, SetPhysics(FLOOR, STATIC), SetPhysics(BALL, DYNAMIC))
    assert falls(usd, stage, SetPhysics(FLOOR, NONE), SetPhysics(BALL, DYNAMIC))
    # A lift that moves only as it is told does hold them.
    assert not falls(usd, stage, SetPhysics(FLOOR, KINEMATIC), SetPhysics(BALL, DYNAMIC))


def test_the_warning_is_for_a_batch_that_makes_something_fall(usd: UsdApi, stage: Stage) -> None:
    author(usd, stage, SetPhysics(BALL, DYNAMIC))
    assert not falls(usd, stage, SetPhysics(DOOR, KINEMATIC), SetPhysics(DOOR, NONE))
    assert not falls(usd, stage, SetPhysics(DOOR, DYNAMIC), SetPhysics(DOOR, NONE))


def test_what_hangs_on_a_joint_does_not_fall_forever(usd: UsdApi, stage: Stage) -> None:
    """A pendulum has no floor, and a chain hangs from its first body."""
    bodies = (SetPhysics(BALL, DYNAMIC), SetPhysics(DOOR, DYNAMIC))
    assert falls(usd, stage, *bodies, AddJoint("/World/B", JointKind.BALL, BALL, DOOR))
    assert not falls(usd, stage, *bodies, AddJoint("/World/A", JointKind.HINGE, DOOR))
    usd.UsdGeom.Cube.Define(stage, "/World/Loose")
    assert falls(usd, stage, SetPhysics("/World/Loose", DYNAMIC))


# ------------------------------------------------------------------------------------ before it plays

INSIDE = (
    "these start inside something, and the simulation throws them out: {}. Move them, or make them smaller: "
    "a new Cube is 2 units wide"
)
THROUGH = (
    "these have no physics, so the bodies go through them: {}. Give body static to what must hold or stop "
    "them"
)


@pytest.fixture
def room(usd: UsdApi, stage: Stage) -> Stage:
    """The three objects with a floor of 20 x 20 x 0.2 at 0, and the others above it, 5 apart."""
    for path, place, scale in (
        (FLOOR, (0, 0, 0), (10, 10, 0.1)),
        (BALL, (0, 0, 1.1), (1, 1, 1)),
        (DOOR, (5, 0, 1.1), (0.1, 0.5, 1)),
    ):
        api = usd.UsdGeom.XformCommonAPI(stage.GetPrimAtPath(path))
        api.SetTranslate(place)
        api.SetScale(scale)
    usd.UsdGeom.SetStageUpAxis(stage, "Z")
    return stage


def test_what_starts_deep_inside_something_is_said_by_the_batch_that_makes_them_collide(
    usd: UsdApi, room: Stage
) -> None:
    door = usd.UsdGeom.XformCommonAPI(room.GetPrimAtPath(DOOR))
    ready = SetPhysics(FLOOR, STATIC), SetPhysics(BALL, DYNAMIC), SetPhysics(DOOR, DYNAMIC)
    assert report(usd, room, *ready)[1] == ()
    door.SetTranslate((5, 0, 0.5))  # as for a cube of 1: it goes down to -0.5
    assert report(usd, room, *ready)[1] == (INSIDE.format(f"{DOOR} (0.6 in {FLOOR})"),)
    assert report(usd, room, SetPhysics(BALL, DYNAMIC))[1] == ()  # another one: it was told before
    assert report(usd, room, SetPhysics(FLOOR, STATIC))[1] == (INSIDE.format(f"{DOOR} (0.6 in {FLOOR})"),)
    door.SetTranslate((5, 0, 0.9))  # a little is no harm
    assert report(usd, room, *ready)[1] == ()
    door.SetTranslate((5, 0, 0.5))
    assert report(usd, room, *ready, SetPhysics(DOOR, STATIC))[1] == ()  # nothing throws a static one


def test_a_ball_next_to_a_tilted_ramp_is_not_inside_it(usd: UsdApi, room: Stage) -> None:
    """Its box is, and so is it in the box of the ramp along the axes of the world."""
    ramp = usd.UsdGeom.Cube.Define(room, "/World/Ramp").GetPrim()
    api = usd.UsdGeom.XformCommonAPI(ramp)
    api.SetScale((3, 1, 0.1))
    api.SetRotate((0, 45, 0))
    api.SetTranslate((0, 0, 3))
    ball = usd.UsdGeom.XformCommonAPI(room.GetPrimAtPath(BALL))
    ops = SetPhysics("/World/Ramp", STATIC), SetPhysics(DOOR, STATIC), SetPhysics(FLOOR, STATIC)
    ball.SetTranslate((0.8, 0, 3.8))  # 1.13 above its middle, and it is 1.1 when they touch
    assert report(usd, room, *ops, SetPhysics(BALL, DYNAMIC))[1] == ()
    ball.SetTranslate((0.2, 0, 3.2))
    assert report(usd, room, SetPhysics(BALL, DYNAMIC))[1] == (
        INSIDE.format(f"{BALL} (0.817 in /World/Ramp)"),
    )


def test_what_a_joint_holds_can_be_inside_the_other_one(usd: UsdApi, room: Stage) -> None:
    usd.UsdGeom.XformCommonAPI(room.GetPrimAtPath(DOOR)).SetTranslate((0, 0, 1.1))
    ops = SetPhysics(FLOOR, STATIC), SetPhysics(BALL, DYNAMIC), SetPhysics(DOOR, DYNAMIC)
    assert "these start inside something" in report(usd, room, *ops)[1][0]
    author(usd, room, AddJoint("/World/Hinge", JointKind.HINGE, DOOR, BALL))
    assert report(usd, room, *ops)[1] == ()


def test_shapes_without_physics_are_named_while_something_can_go_through_them(
    usd: UsdApi, room: Stage
) -> None:
    assert report(usd, room, SetPhysics(FLOOR, STATIC))[1] == ()  # nothing falls
    ramp = usd.UsdGeom.Cube.Define(room, "/World/Ramp")
    ramp.GetPrim().GetAttribute("size").Set(0.1)
    assert report(usd, room, SetPhysics(BALL, DYNAMIC))[1] == (THROUGH.format(f"{DOOR}, /World/Ramp"),)
    author(usd, room, SetPhysics(DOOR, KINEMATIC))
    for number in range(9):
        usd.UsdGeom.Cube.Define(room, f"/World/Row/P{number}")
    row = ", ".join(f"/World/Row/P{number}" for number in range(3))
    assert report(usd, room, SetPhysics(BALL, DYNAMIC))[1] == (
        THROUGH.format(f"/World/Ramp, {row} and more"),
    )
    room.RemovePrim("/World/Row")
    ramp.MakeInvisible()  # a zone that only a reaction looks at
    usd.UsdGeom.Cube.Define(room, f"{BALL}/Handle")  # a part of the ball that only shows
    assert report(usd, room, SetPhysics(FLOOR, STATIC))[1] == ()


def test_the_length_is_said_with_the_animation_that_it_cuts(usd: UsdApi, stage: Stage) -> None:
    walk = Animate(BALL, "translate", (0, 8), ((0, 0, 0), (8, 0, 0)))
    ready, warnings = report(usd, stage, walk, SetLength(20))
    assert (ready[-1], warnings) == ("the scene: it lasts 20 s", ())
    ready, warnings = report(usd, stage, SetLength(5))
    assert ready == ("the scene: it lasts 5 s",)
    assert warnings == (f"the animation of {BALL} goes on until 8 s, and the scene ends before that",)


def test_the_length_is_that_of_the_scene_after_all_of_the_batch(usd: UsdApi, stage: Stage) -> None:
    walk = Animate(BALL, "translate", (0, 8), ((0, 0, 0), (8, 0, 0)))
    assert report(usd, stage, SetLength(3), walk)[0][0] == "the scene: it lasts 8 s"


def test_an_animation_of_a_value_is_cut_too(usd: UsdApi, stage: Stage) -> None:
    grows = Animate(BALL, "radius", (0, 8), (1, 2))
    assert "goes on until 8 s" in report(usd, stage, grows, SetLength(5))[1][0]


def test_what_needs_a_simulation(usd: UsdApi, stage: Stage) -> None:
    author(usd, stage, SetPhysics(FLOOR, STATIC), SetPhysics(DOOR, KINEMATIC))
    author(usd, stage, Animate(DOOR, "translate", (0, 1), UP), Animate(FLOOR, "size", (0, 1), (1, 2)))
    assert not usd.motion.needs_physics(stage)
    assert [str(prim.GetPath()) for prim in usd.motion.moving_prims(stage)] == [DOOR]
    author(usd, stage, SetPhysics(BALL, DYNAMIC))
    assert usd.motion.needs_physics(stage)
    assert {str(prim.GetPath()) for prim in usd.motion.moving_prims(stage)} == {DOOR, BALL}


# ------------------------------------------------------------------------------------ before the approval


@pytest.mark.parametrize(
    "op",
    [
        Animate(DOOR, "size", (0, 1), (3, 4)),
        SetPhysics(DOOR, STATIC),
        React(DOOR, BALL, 1, "size", 9),
        SetScript(DOOR, "x = 1"),
        AddJoint(DOOR, JointKind.FIXED, BALL),
    ],
    ids=lambda op: type(op).__name__,
)
def test_nothing_is_said_of_a_value_that_an_operation_before_may_have_changed(
    usd: UsdApi, stage: Stage, op: MotionOp | SetScript
) -> None:
    """The user reads the value of now next to the new one, before they approve the batch."""
    size, radius = SetAttribute(DOOR, "size", 5), SetAttribute(BALL, "radius", 5)

    def lines(*ops: SceneOp) -> list[str]:
        old = usd.before.values_before(stage, ops, stage.GetRootLayer(), lambda: 0.0)
        assert len(old) == len(ops)
        return [describe_change(change, known) for change, known in zip(ops, old, strict=True)]

    before, after = f"Set {DOOR}: size 2 -> 5", f"Set {DOOR}: size to 5"
    assert lines(size, op, radius)[0::2] == [before, f"Set {BALL}: radius 1 -> 5"]
    assert lines(op, size)[1] == after
    assert usd.before.values_before(stage, [op], stage.GetRootLayer(), lambda: 0.0) == ({},)


# ------------------------------------------------------------------------------------ a reaction that waits


def place(usd: UsdApi, stage: Stage, path: str, x: float) -> None:
    usd.UsdGeom.XformCommonAPI(stage.GetPrimAtPath(path)).SetTranslate((x, 0, 0))


def test_a_reaction_to_something_that_nothing_moves_says_so_until_something_does(
    usd: UsdApi, stage: Stage
) -> None:
    place(usd, stage, BALL, 10)
    react = React(DOOR, BALL, 2, "translate", (0, 3, 0))
    why = f"nothing moves {BALL} yet, so it does not come near: animate it or make it dynamic"
    assert report(usd, stage, react)[1] == (f"{DOOR}/React_translate: {why}",)
    walks = Animate(BALL, "translate", (0, 1), ((10, 0, 0), (0, 0, 0)))
    assert report(usd, stage, walks, react)[1] == ()


@pytest.mark.parametrize(
    "mover",
    [
        Animate("/World", "translate", (0, 1), UP),  # what it is in
        Animate(DOOR, "translate", (0, 1), UP),  # the other one
        SetScript("/World/P", "def update(time, dt): pass"),  # anything
        React(BALL, None, None, "translate", (0, 3, 0), key="E"),
    ],
    ids=lambda op: f"{type(op).__name__} {op.path}",
)
def test_whatever_can_bring_them_together_is_enough(
    usd: UsdApi, stage: Stage, mover: MotionOp | SetScript
) -> None:
    place(usd, stage, BALL, 10)
    assert report(usd, stage, mover, React(DOOR, BALL, 2, "size", 4))[1] == ()


def test_a_reaction_that_is_near_from_the_start_says_so(usd: UsdApi, stage: Stage) -> None:
    place(usd, stage, BALL, 1.5)
    _, (warning,) = report(usd, stage, React(DOOR, BALL, 2, "translate", (0, 3, 0)))
    assert warning.startswith(f"{DOOR}/React_translate: {BALL} is only 1.5 from {DOOR} at the start")


def test_solid_objects_never_come_nearer_than_they_touch(usd: UsdApi, stage: Stage) -> None:
    """The ball has a radius of 1 and the door is a cube of 2, so they stop when they are 2 apart."""
    place(usd, stage, BALL, 10)
    react = React(DOOR, BALL, 1.5, "size", 4)
    solid = (SetPhysics(BALL, DYNAMIC), SetPhysics(DOOR, STATIC))
    *_, warning = report(usd, stage, *solid, react)[1]
    assert "collide when their middles are 2 apart, so they never come within 1.5" in warning
    assert report(usd, stage, React(DOOR, BALL, 2, "size", 4))[1] == ()
    author(usd, stage, SetPhysics(DOOR, NONE))
    assert report(usd, stage, react)[1] == ()  # the ball goes through it


def test_a_key_needs_nothing_to_move(usd: UsdApi, stage: Stage) -> None:
    assert report(usd, stage, React(DOOR, None, None, "size", 4, key="E"))[1] == ()
