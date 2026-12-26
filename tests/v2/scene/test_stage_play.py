# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What a model reads after a scene played: what moved, what did not, and what failed (LMCHAT-144).

``Watcher`` looks at the objects, here and in Omniverse. ``StagePlay`` plays a scene without Omniverse.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest

from orlandodorival.lm_chat.domain import SceneUnsupportedError
from orlandodorival.lm_chat.domain.scene import (
    Animate,
    MotionOp,
    PhysicsBody,
    PlayAction,
    PlayReport,
    React,
    SetPhysics,
    SetScript,
)
from orlandodorival.lm_chat.domain.values import Vec3
from orlandodorival.lm_chat.scene.programs import ApprovedPrograms

from .conftest import UsdApi
from .motion_helpers import Stage, author, layer_texts

CUBE, BALL = "/World/Cube", "/World/Ball"
RATE = 24


@pytest.fixture
def stage(usd: UsdApi) -> Stage:
    """A cube at (1, 2, 3) and a ball, 24 time codes per second."""
    stage = usd.Usd.Stage.CreateInMemory()
    stage.SetDefaultPrim(usd.UsdGeom.Xform.Define(stage, "/World").GetPrim())
    usd.UsdGeom.Cube.Define(stage, CUBE).AddTranslateOp().Set(usd.Gf.Vec3d(1, 2, 3))
    usd.UsdGeom.Sphere.Define(stage, BALL)
    return stage


def play(
    usd: UsdApi, stage: Stage, seconds: float = 2, *ops: MotionOp | SetScript, approve: bool = True
) -> PlayReport:
    """Play the scene as ``play_scene`` does without Omniverse. It must leave no trace."""
    author(usd, stage, *ops)
    approved = ApprovedPrograms()
    for op in ops:
        if isinstance(op, SetScript) and approve:
            approved.add(op.code)
    before = layer_texts(stage)
    report = asyncio.run(usd.play.StagePlay(lambda: stage, approved).play(seconds))
    assert layer_texts(stage) == before
    return report


def watched(usd: UsdApi, stage: Stage, pose_of: Callable[[float], Any], seconds: int = 4) -> str:
    """The line about the ball, a body that a simulation moves as ``pose_of`` says for each second."""
    author(usd, stage, SetPhysics(BALL, PhysicsBody.DYNAMIC))
    now = {"seconds": 0.0}

    def ask(_prim: object) -> Any:  # noqa: ANN401
        return pose_of(now["seconds"])

    watcher = usd.player.Watcher(stage, ask)
    for step in range(1, seconds * 20 + 1):
        now["seconds"] = step / 20
        watcher.look(step / 20 * RATE)
    moved, still = watcher.report()
    assert len(moved) + len(still) == 1
    return moved[0].removeprefix(f"{BALL} ") if moved else ""


# ------------------------------------------------------------------------------------ what moved


def test_what_keys_move_is_told_from_where_to_where(usd: UsdApi, stage: Stage) -> None:
    lift = Animate(CUBE, "translate", (0, 1), ((1, 2, 3), (1, 7.5, 3)))
    spin = Animate(BALL, "rotate_xyz_deg", (0, 2), ((0, 0, 0), (0, 90, 0)))
    report = play(usd, stage, 2, lift, spin)
    lines = (f"{CUBE} moved from (1, 2, 3) to (1, 7.5, 3)", f"{BALL} turned 90 degrees")
    assert report == PlayReport(2, lines)


def test_the_place_is_in_the_world_and_that_of_the_middle(usd: UsdApi, stage: Stage) -> None:
    group = usd.UsdGeom.Xform.Define(stage, "/World/Arm")
    group.AddTranslateOp().Set(usd.Gf.Vec3d(100, 0, 0))
    usd.UsdGeom.Cube.Define(stage, "/World/Arm/Hand").AddTranslateOp().Set(usd.Gf.Vec3d(10, 0, 0))
    turn = Animate("/World/Arm", "rotate_xyz_deg", (0, 1), ((0, 0, 0), (0, 0, 90)))
    (line,) = play(usd, stage, 1, turn).moved
    assert line == "/World/Arm moved from (110, 0, 0) to (100, 10, 0), turned 90 degrees"


def test_what_came_back_and_what_never_moved(usd: UsdApi, stage: Stage) -> None:
    there_and_back = Animate(CUBE, "translate", (0, 1, 2), ((1, 2, 3), (1, 6, 3), (1, 2, 3)))
    same = Animate(BALL, "translate", (0, 1), ((0, 0, 0), (0, 0, 0)))
    report = play(usd, stage, 2, there_and_back, same)
    assert report.moved == (f"{CUBE} moved 4 away from (1, 2, 3) and came back",)
    assert report.still == (BALL,)


def test_a_reaction_whose_object_stays_too_far_away_says_how_near_it_came(usd: UsdApi, stage: Stage) -> None:
    """The model asked for a distance that the ball never reaches, and it cannot see that."""
    comes = Animate(BALL, "translate", (0, 1), ((1, 9, 3), (1, 5, 3)))
    opens = React(CUBE, BALL, 2.5, "translate", (1, 2, 9), seconds=0.1)
    report = play(usd, stage, 2, comes, opens)
    why = f"{BALL} came no nearer than 3 to the first place of {CUBE}, and it waits for 2.5"
    assert report.problems == (f"{CUBE}/React_translate never started: {why}",)
    assert report.still == (CUBE,)
    near = replace(opens, distance=3.5)
    assert play(usd, stage, 2, near).problems == ()
    assert "3 to /World/Post, and" in play(usd, stage, 2, post(usd, stage, near)).problems[0]


def post(usd: UsdApi, stage: Stage, op: React) -> React:
    """The same reaction, near to a post that is as far away as the cube."""
    usd.UsdGeom.Xform.Define(stage, "/World/Post").AddTranslateOp().Set(usd.Gf.Vec3d(1, 2, 3))
    return replace(op, near="/World/Post", distance=2.5)


FLICKER = """
def update(time, dt):
    near = scene.distance('/World/Ball', '/World/Cube') < 4
    scene.set('/World/Cube', 'translate', (1, 2, 9) if near else (1, 2, 3))
"""


def test_a_program_that_measures_to_what_it_moves_flickers(usd: UsdApi, stage: Stage) -> None:
    """Small models write this door: it is away once it opened, so it closes in the next step."""
    program = SetScript("/World/Logic", FLICKER)
    (line,) = play(usd, stage, 1, program).moved
    assert line == (
        f"{CUBE} FLICKERS: it jumped 6 away from (1, 2, 3) and back 15 times. A program must not measure to "
        "what it moves itself"
    )
    fixed = SetScript("/World/Logic", FLICKER.replace("'/World/Cube')", "'/World')"))
    assert play(usd, stage, 1, fixed).moved == (f"{CUBE} moved from (1, 2, 3) to (1, 2, 9)",)


def test_a_change_of_scale_is_a_change(usd: UsdApi, stage: Stage) -> None:
    grow = Animate(CUBE, "scale", (0, 1), ((0, 0, 0), (2, 2, 2)))
    beat = Animate(BALL, "scale", (0, 1, 2), ((1, 1, 1), (3, 1, 1), (1, 1, 1)))
    report = play(usd, stage, 2, grow, beat)
    assert report.moved == (
        f"{CUBE} changed its scale from (0, 0, 0) to (2, 2, 2)",
        f"{BALL} changed its scale and back",
    )


def wheel(seconds: float) -> float:
    return 90 * seconds  # after four seconds it is again as at the start


def pendulum(seconds: float) -> float:
    return 40 * math.sin(math.pi * seconds)


def door(seconds: float) -> float:
    return min(90.0, 90 * seconds)


def tremor(seconds: float) -> float:
    return 0.1 * (seconds % 2)


def test_what_only_changes_its_color_or_its_size_works_too(usd: UsdApi, stage: Stage) -> None:
    color = Animate(BALL, "primvars:displayColor", (0, 1), ((1, 0, 0), (0, 1, 0)))
    size = Animate(CUBE, "size", (0, 1, 2), (2, 5, 2))
    same = Animate(BALL, "radius", (0, 1), (1, 1))
    report = play(usd, stage, 2, color, size, same)
    paths = (f"{CUBE}.size", f"{BALL}.primvars:displayColor")
    assert report == PlayReport(2, tuple(f"{path} changed with its keys" for path in paths))


@pytest.mark.parametrize(
    ("degrees", "line"),
    [
        (wheel, "turned 360 degrees in all"),
        (pendulum, "turned 40 degrees and back"),
        (door, "turned 90 degrees"),
        (tremor, ""),
    ],
)
def test_what_goes_round_is_not_told_as_what_swings(
    usd: UsdApi, stage: Stage, degrees: Callable[[float], float], line: str
) -> None:
    def pose_of(seconds: float) -> Any:  # noqa: ANN401
        half = math.radians(degrees(seconds)) / 2
        return usd.player.rigid_pose((0, 0, 0), (0, math.sin(half), 0, math.cos(half)))

    assert watched(usd, stage, pose_of) == line


@pytest.mark.parametrize(
    ("radius", "moves", "stays"),
    [
        (0.001, 0.0001, 1e-6),  # a grain of sand, in meters
        (50, 1, 0.01),  # a ball, in centimeters
        (5000, 100, 1),  # an asteroid
    ],
)
def test_how_much_is_a_move_depends_on_the_size_of_the_object(
    usd: UsdApi, stage: Stage, radius: float, moves: float, stays: float
) -> None:
    stage.GetAttributeAtPath(f"{BALL}.radius").Set(radius)

    def line(moved_by: float) -> str:
        return watched(usd, stage, lambda now: usd.player.rigid_pose((moved_by * now / 4, 0, 0), _NO_TURN))

    assert line(moves)
    assert not line(stays)


_NO_TURN = (0.0, 0.0, 0.0, 1.0)


def test_the_noise_of_a_place_far_away_is_no_move(usd: UsdApi, stage: Stage) -> None:
    """The simulation counts with 32 bits: a thousand meters away they are 0.06 millimeters apart."""
    stage.GetAttributeAtPath(f"{BALL}.radius").Set(0.01)
    usd.UsdGeom.XformCommonAPI(stage.GetPrimAtPath(BALL)).SetTranslate((1000, 0, 0))

    def pose_of(seconds: float) -> Any:  # noqa: ANN401
        return usd.player.rigid_pose((1000 + 6e-5 * (seconds > 1), 0, 0), _NO_TURN)

    assert watched(usd, stage, pose_of) == ""


def test_a_body_that_a_simulation_moves_is_where_it_says(usd: UsdApi, stage: Stage) -> None:
    line = watched(usd, stage, lambda seconds: usd.player.rigid_pose((0, 10 - seconds, 0), _NO_TURN))
    assert line == "moved from (0, 10, 0) to (0, 6, 0)"


def test_what_a_program_moves_is_found_with_its_first_place(usd: UsdApi, stage: Stage) -> None:
    """Nothing in the scene says before that this cube will move."""
    move = f"scene.set('{CUBE}', 'translate', (9, 2, 3)); scene.set('{CUBE}', 'rotate_xyz_deg', (0, 30, 0))"
    code = f"def update(time, dt):\n    {move}\n    scene.set('{BALL}', 'radius', 1 + time)"
    report = play(usd, stage, 1, SetScript("/World/P", code))
    assert report.moved == (f"{CUBE} moved from (1, 2, 3) to (9, 2, 3), turned 30 degrees",)
    assert (report.still, report.changed, report.problems) == ((), (f"{BALL}.radius",), ())


def test_what_a_program_moves_below_a_group_that_it_moves_too(usd: UsdApi, stage: Stage) -> None:
    code = """def update(time, dt):
    scene.set('/World', 'translate', (10, 0, 0))
    if time > 0.5:
        stage.DefinePrim('/World/Late', 'Cube')
        scene.set('/World/Late', 'translate', (0, time, 0))
        scene.set('/World/Cube', 'scale', (4, 4, 4))"""
    report = play(usd, stage, 1, SetScript("/P", code))
    assert set(report.moved) == {
        "/World moved from (0.5, 1, 1.5) to (10.5, 1, 1.5)",
        "/World/Cube moved from (1, 2, 3) to (11, 2, 3), changed its scale from (1, 1, 1) to (4, 4, 4)",
        "/World/Late moved from (10, 0.5333, 0) to (10, 1, 0)",
    }


def test_an_object_that_a_program_takes_away_does_not_stop_the_look(usd: UsdApi, stage: Stage) -> None:
    lift = Animate(CUBE, "translate", (0, 1), ((1, 2, 3), (1, 7, 3)))
    code = """def update(time, dt):
    stage.GetPrimAtPath('/World').SetActive(not 0.2 < time < 0.8)"""
    report = play(usd, stage, 1, lift, SetScript("/P", code))
    assert report.moved == (f"{CUBE} moved from (1, 2, 3) to (1, 7, 3)",)


def test_more_objects_than_it_can_look_at_are_counted(usd: UsdApi, stage: Stage) -> None:
    limit = usd.player.MAX_WATCHED
    for number in range(limit + 3):
        usd.UsdGeom.Cube.Define(stage, f"/World/C{number}")
        author(usd, stage, SetPhysics(f"/World/C{number}", PhysicsBody.KINEMATIC))
    report = play(usd, stage, 1)
    assert len(report.still) == limit
    assert report.problems == ("3 more object(s) can move, and nothing looked at them",)


# ------------------------------------------------------------------------------------ without Omniverse


def test_a_reaction_runs_and_what_did_not_is_said(usd: UsdApi, stage: Stage) -> None:
    program = "def update(time, dt): 1 / 0"
    report = play(
        usd,
        stage,
        3,
        Animate(BALL, "translate", (0, 1), ((50, 0, 0), (1, 2, 3))),
        React(CUBE, BALL, 0.5, "translate", (1, 9, 3)),
        React(CUBE, BALL, 0.5, "size", 5),
        SetScript("/World/P", program),
    )
    assert report.moved == (
        f"{BALL} moved from (50, 0, 0) to (1, 2, 3)",
        f"{CUBE} moved from (1, 2, 3) to (1, 9, 3)",
    )
    assert report.changed == (f"{CUBE}.size",)
    assert report.problems == ("/World/P stopped, line 1: ZeroDivisionError: division by zero",)


def test_a_program_without_a_yes_does_not_run(usd: UsdApi, stage: Stage) -> None:
    code = f"def update(time, dt): scene.set('{CUBE}', 'size', 9)"
    report = play(usd, stage, 1, SetScript("/World/P", code), approve=False)
    assert report == PlayReport(1, problems=("/World/P did not run: the user has not approved its code",))


def test_physics_without_a_simulation_is_said(usd: UsdApi, stage: Stage) -> None:
    push = Animate(CUBE, "translate", (0, 1), ((1, 2, 3), (4, 2, 3)))
    kinematic = SetPhysics(CUBE, PhysicsBody.KINEMATIC)
    assert play(usd, stage, 1, kinematic, push).problems == ()
    report = play(usd, stage, 1, SetPhysics(BALL, PhysicsBody.DYNAMIC))
    assert (report.still, report.problems) == ((BALL,), (usd.play.NO_PHYSICS,))


@pytest.mark.parametrize(("rate", "start"), [(24, 0), (60, 100), (30, -30)])
def test_the_seconds_are_those_of_the_stage(usd: UsdApi, stage: Stage, rate: float, start: float) -> None:
    root = stage.GetRootLayer()
    root.timeCodesPerSecond, root.startTimeCode, root.endTimeCode = rate, start, start + 9
    line = Animate(CUBE, "translate", (0, 10), ((0, 0, 0), (10, 0, 0)))
    assert play(usd, stage, 2.5, line).moved == (f"{CUBE} moved from (0, 0, 0) to (2.5, 0, 0)",)


def test_the_scene_is_back_also_when_the_look_fails(usd: UsdApi, stage: Stage) -> None:
    code = f"def update(time, dt):\n    scene.set('{CUBE}', 'size', 9)\n    raise KeyboardInterrupt"
    with pytest.raises(KeyboardInterrupt):  # Ctrl+C in the command line
        play(usd, stage, 1, SetScript("/World/P", code))
    assert stage.GetAttributeAtPath(f"{CUBE}.size").Get() == 2
    assert not stage.GetSessionLayer().subLayerPaths


def test_the_first_center_is_the_one_of_the_pose(usd: UsdApi, stage: Stage) -> None:
    """The numbers of a simulation, a place and a quaternion with its real part last, make a transform."""
    pose = usd.player.rigid_pose((1, 2, 3), (0, 0, math.sqrt(0.5), math.sqrt(0.5)))
    turned: Vec3 = tuple(pose.Transform(usd.Gf.Vec3d(1, 0, 0)))
    assert turned == pytest.approx((1, 3, 3))


async def test_the_buttons_say_that_nobody_sees_a_scene_play_here(usd: UsdApi, stage: Stage) -> None:
    host = usd.play.StagePlay(lambda: stage)
    assert (host.notes(), host.why_always_ask()) == ((), "")
    for action in (PlayAction.START, PlayAction.PAUSE, PlayAction.STEP, PlayAction.STOP):
        with pytest.raises(SceneUnsupportedError, match=f"{action} works only in Omniverse. The action test"):
            await host.control(action)


async def test_what_waits_for_a_key_shows_what_the_key_does(usd: UsdApi, stage: Stage) -> None:
    author(usd, stage, React(CUBE, None, None, "translate", (1, 5, 3), seconds=0.5, key="E"))
    report = await usd.play.StagePlay(lambda: stage).play(5)
    assert report.inputs == ("the key E, at 0.5 s and at 2.8 s",)
    assert report.moved == (f"{CUBE} moved 3 away from (1, 2, 3) and came back",)
    assert report.problems == ()
