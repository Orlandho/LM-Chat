# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``ScenePlayer``: the logic of a scene from its start to its stop (LMCHAT-143).

The two promises: while it plays, the logic does what it says, and after Stop every layer is byte for byte as
it was, whatever a program did.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from orlandodorival.lm_chat.domain import PrimNotFoundError, SceneError
from orlandodorival.lm_chat.domain.scene import (
    MAX_SCRIPT_CHARS,
    Animate,
    AttrValue,
    MotionOp,
    PhysicsBody,
    React,
    SetPhysics,
    SetScript,
)
from orlandodorival.lm_chat.domain.values import Vec3
from orlandodorival.lm_chat.scene.play_inputs import Awaited, PlayInputs, Rehearsal
from orlandodorival.lm_chat.scene.programs import Program

from .conftest import UsdApi
from .motion_helpers import Stage, author, layer_texts, value

DOOR, BALL, PROGRAM = "/World/Door", "/World/Ball", "/World/Program"
UP, DOWN = (0.0, 3.0, 0.0), (0.0, 0.0, 0.0)
DT = 0.25  # steps that a float holds exactly


@pytest.fixture
def stage(usd: UsdApi) -> Stage:
    """A door at the origin, and a ball 10 units away. 24 time codes per second."""
    stage = usd.Usd.Stage.CreateInMemory()
    stage.SetDefaultPrim(usd.UsdGeom.Xform.Define(stage, "/World").GetPrim())
    usd.UsdGeom.Cube.Define(stage, DOOR)
    usd.UsdGeom.Sphere.Define(stage, BALL).AddTranslateOp().Set(usd.Gf.Vec3d(10, 0, 0))
    return stage


def anybody(_program: Program) -> bool:
    return True


class Play:
    """A scene that plays, in which the test moves the ball. All its programs are approved."""

    def __init__(
        self, usd: UsdApi, stage: Stage, *ops: MotionOp | SetScript | str, **options: object
    ) -> None:
        self.usd, self.stage = usd, stage
        author(usd, stage, *(SetScript(PROGRAM, op) if isinstance(op, str) else op for op in ops))
        self.before, self.dirty = layer_texts(stage), stage.GetRootLayer().dirty
        self.prims = prims_of(stage)
        self.player = usd.player.ScenePlayer(stage, **{"may_run": anybody, **options})
        self.player.start()

    def ball(self, x: float) -> None:
        """Put the ball at ``x``, as something else in the scene does."""
        with self.usd.Usd.EditContext(self.stage, self.stage.GetRootLayer()):
            self.stage.GetAttributeAtPath(f"{BALL}.xformOp:translate").Set(self.usd.Gf.Vec3d(x, 0, 0))

    def steps(self, number: int = 1) -> None:
        for _ in range(number):
            self.player.step(DT)

    def press(self, *keys: str) -> float:
        """One step in which the user holds ``keys``. Returns how high the door is then."""
        self.player.step(DT, inputs=PlayInputs(frozenset(keys)))
        return self.door[1]

    def click(self, *paths: str) -> float:
        """One step in which the user clicks ``paths``. Returns how high the door is then."""
        self.player.step(DT, inputs=PlayInputs(clicked=paths))
        return self.door[1]

    def value(self, path: str) -> Any:  # noqa: ANN401
        """The value that the stage has now, which is what Omniverse draws."""
        return value(self.stage, path)

    @property
    def door(self) -> Vec3:
        """Where the door is."""
        return tuple(self.value(f"{DOOR}.xformOp:translate"))


def prims_of(stage: Stage) -> list[str]:
    return [str(prim.GetPath()) for prim in stage.TraverseAll()]


def run(usd: UsdApi, stage: Stage, code: str, steps: int = 1, **options: object) -> Play:
    """The scene with one program, after some steps."""
    play = Play(usd, stage, code, **options)
    play.steps(steps)
    return play


# ------------------------------------------------------------------------------------ reactions


def test_a_door_opens_while_the_ball_is_near_and_closes_after(usd: UsdApi, stage: Stage) -> None:
    play = Play(usd, stage, React(DOOR, BALL, 2, "translate", UP))
    play.steps(3)
    assert play.player.changed() == ()  # far away it touches nothing
    play.ball(2)  # as near as it says counts
    heights: list[float] = []
    for _ in range(5):
        play.steps()
        heights.append(play.door[1])
    # One second, slow at both ends, and then it stays.
    assert heights == [0.46875, 1.5, 2.53125, 3, 3]
    play.ball(2.001)
    play.steps(2)
    assert play.door[1] == 1.5
    play.ball(0)  # it turns around half way
    play.steps()
    assert play.door[1] == 2.53125
    play.ball(10)
    play.steps(9)
    assert play.door == DOWN


def test_without_a_time_it_changes_at_once(usd: UsdApi, stage: Stage) -> None:
    play = Play(usd, stage, React(DOOR, BALL, 2, "translate", UP, seconds=0))
    play.ball(0)
    play.steps()
    assert play.door == UP
    play.ball(9)
    play.steps()
    assert play.door == DOWN


def test_the_first_place_of_the_door_counts_and_not_where_it_goes(usd: UsdApi, stage: Stage) -> None:
    """Else a door that opens far would close again at once."""
    play = Play(usd, stage, React(DOOR, BALL, 2, "translate", (0, 50, 0), seconds=0))
    play.ball(1)
    play.steps(4)
    assert play.door == (0, 50, 0)


def test_an_object_in_near_counts_where_it_is_now(usd: UsdApi, stage: Stage) -> None:
    usd.UsdGeom.Cube.Define(stage, "/World/Cart")
    author(usd, stage, Animate("/World/Cart", "translate", (0, 1), ((100, 0, 0), (0, 0, 0))))
    play = Play(usd, stage, React(DOOR, BALL, 11, "translate", UP, near="/World/Cart", seconds=0))
    play.steps(3)
    assert play.player.changed() == ()  # the cart is still at 25
    play.steps()
    assert play.door == UP


def test_a_room_that_holds_the_ball_does_not_go_with_it(usd: UsdApi, stage: Stage) -> None:
    """The place of a group is that of what moves inside it, and this one is there to compare with."""
    author(usd, stage, SetPhysics(BALL, PhysicsBody.DYNAMIC))
    usd.UsdGeom.Xform.Define(stage, "/World/Room")
    layer, ball = stage.GetRootLayer(), "/World/Room/Ball"
    assert usd.Sdf.CopySpec(layer, BALL, layer, ball)
    play = Play(usd, stage, React(DOOR, ball, 5, "translate", UP, near="/World/Room", seconds=0))
    stage.GetAttributeAtPath(f"{ball}.xformOp:translate").Set(usd.Gf.Vec3d(16, 0, 0))
    play.steps()
    assert play.player.changed() == ()


def test_what_keys_move_is_followed(usd: UsdApi, stage: Stage) -> None:
    play = Play(
        usd,
        stage,
        Animate(BALL, "translate", (0, 1, 2), ((10, 0, 0), (0, 0, 0), (10, 0, 0))),
        React(DOOR, BALL, 0.5, "translate", UP, seconds=0),
    )
    opened: list[bool] = []
    for _ in range(8):
        play.steps()
        opened.append(bool(play.player.changed()) and play.door == UP)
    assert opened == [False, False, False, True, False, False, False, False]


def test_what_the_simulation_moves_is_followed(usd: UsdApi, stage: Stage) -> None:
    """Omniverse may leave the places of the bodies out of USD, so it is asked for them."""
    author(usd, stage, SetPhysics(BALL, PhysicsBody.DYNAMIC))
    where = {"x": 10.0}

    def pose_of(prim: Any) -> Any:  # noqa: ANN401
        assert str(prim.GetPath()) == BALL
        return usd.player.rigid_pose((where["x"], 0, 0), (0, 0, 0, 1))

    op = React(DOOR, BALL, 1, "translate", UP, seconds=0)
    code = f"def update(time, dt):\n    print(scene.position('{BALL}')[0])"
    play = Play(usd, stage, op, code, pose_of=pose_of)
    play.steps()
    where["x"] = 0.5
    play.steps()
    assert play.door == UP
    assert play.player.printed() == "10.0\n0.5\n"


def test_a_group_around_a_body_is_where_the_body_is(usd: UsdApi, stage: Stage) -> None:
    """A small model gives the physics to the shape and then watches the group around it."""
    usd.UsdGeom.Xform.Define(stage, "/World/Toy").AddTranslateOp().Set(usd.Gf.Vec3d(5, 0, 0))
    for number, name in enumerate(("Body", "Wheel")):
        part = usd.UsdGeom.Cube.Define(stage, f"/World/Toy/{name}")
        part.AddTranslateOp().Set(usd.Gf.Vec3d(0, 0, 4 * number))
        author(usd, stage, SetPhysics(f"/World/Toy/{name}", PhysicsBody.DYNAMIC))
    shift = {"x": 0.0}

    def pose_of(prim: Any) -> Any:  # noqa: ANN401
        depth = 4 if prim.GetName() == "Wheel" else 0
        return usd.player.rigid_pose((5 + shift["x"], 0, depth), (0, 0, 0, 1))

    code = "def update(time, dt):\n    print(scene.position('/World/Toy'))"
    play = Play(usd, stage, code, pose_of=pose_of)
    play.steps()
    shift["x"] = 20
    play.steps()
    assert play.player.printed() == "(5.0, 0.0, 2.0)\n(25.0, 0.0, 2.0)\n"
    play.player.stop()
    # With a part that stays, such as a table with a ball on it, the group stays too.
    usd.UsdGeom.Cube.Define(stage, "/World/Toy/Stand")
    shift["x"] = 0
    play = Play(usd, stage, code, pose_of=pose_of)
    shift["x"] = 20
    play.steps()
    assert play.player.printed() == "(5.0, 0.0, 2.0)\n"


@pytest.mark.parametrize(
    ("name", "kind", "rest", "goal", "half"),
    [
        ("size", "Double", 2.0, 4, 3.0),
        ("mine", "Float", 1.0, 2, 1.5),
        ("mine", "Half", 1.0, 2, 1.5),
        ("mine", "Int", 1, 4, 2),  # 2.5, to the even one
        ("mine", "Int3", (0, 0, 10), (5, 1, 0), (2, 0, 5)),
        ("mine", "Color3f", (1, 0, 0), (0, 1, 0), (0.5, 0.5, 0)),
        ("mine", "Color3fArray", [(1, 0, 0)], (0, 1, 0), [(0.5, 0.5, 0)]),
        ("mine", "IntArray", [0, 10], (4, 0), [2, 5]),
        ("mine", "FloatArray", [0], (4, 0), [4, 0]),  # another length: at once
        ("mine", "Bool", False, True, True),
        ("visibility", "Token", "inherited", "invisible", "invisible"),
    ],
)
def test_each_type_goes_there_and_back(  # noqa: PLR0917 - one for each column
    usd: UsdApi, stage: Stage, name: str, kind: str, rest: object, goal: AttrValue, half: object
) -> None:
    path, value_type = f"{DOOR}.{name}", getattr(usd.Sdf.ValueTypeNames, kind)
    first = value_type.type.pythonClass(*rest) if isinstance(rest, tuple) else rest
    stage.GetPrimAtPath(DOOR).CreateAttribute(name, value_type).Set(first)
    play = Play(usd, stage, React(DOOR, BALL, 2, name, goal))
    play.ball(0)
    play.steps(2)
    now = play.value(path)
    assert now == type(now)(half)
    play.steps(2)
    now = play.value(path)
    assert now == type(now)([goal] if kind == "Color3fArray" else goal)
    play.ball(9)
    play.steps(4)
    now = play.value(path)
    assert now == type(now)(rest)


def test_a_quaternion_turns_the_short_way(usd: UsdApi, stage: Stage) -> None:
    kind = usd.Sdf.ValueTypeNames.Quatf
    stage.GetPrimAtPath(DOOR).CreateAttribute("mine", kind).Set(usd.Gf.Quatf(1))
    play = Play(usd, stage, React(DOOR, BALL, 2, "mine", (0, 0, 1, 0)))
    play.ball(0)
    play.steps(2)
    half = play.value(f"{DOOR}.mine")
    assert (half.GetReal(), half.GetImaginary()[1]) == pytest.approx((0.5**0.5, 0.5**0.5))


def test_a_value_that_nobody_wrote_has_none_again_in_the_end(usd: UsdApi, stage: Stage) -> None:
    play = Play(usd, stage, React(DOOR, BALL, 2, "primvars:displayColor", (0, 1, 0)))
    color = f"{DOOR}.primvars:displayColor"
    play.ball(0)
    play.steps()
    assert play.value(color) == type(play.value(color))([(0, 1, 0)])  # there is nothing half way
    play.ball(9)
    play.steps()
    assert play.value(color) is None


def test_a_value_with_keys_gets_them_back(usd: UsdApi, stage: Stage) -> None:
    """The change starts from the value of that moment, and the animation goes on after it."""
    grows = Animate(DOOR, "size", (0, 100), (0, 100))  # as large as the seconds that went by
    play = Play(usd, stage, grows, React(DOOR, BALL, 2, "size", 50))

    def size(seconds: float) -> float:
        return float(value(stage, f"{DOOR}.size", seconds * 24))

    play.steps(4)
    assert size(1) == 1
    play.ball(0)
    play.steps()
    assert size(1.25) == pytest.approx(1.25 + (50 - 1.25) * 0.15625)
    play.steps(3)
    assert size(2) == 50
    play.ball(9)
    play.steps(4)
    assert (size(3), size(30)) == (3, 30)
    play.ball(0)  # and again, from another value
    play.steps(40)
    play.ball(9)
    play.steps(4)
    assert size(14) == pytest.approx(14)


def test_several_reactions_of_one_door(usd: UsdApi, stage: Stage) -> None:
    play = Play(
        usd,
        stage,
        React(DOOR, BALL, 2, "translate", UP, seconds=0),
        React(DOOR, BALL, 4, "rotate_xyz_deg", (0, 90, 0), seconds=0),
        React(DOOR, BALL, 6, "scale", (1, 5, 1), seconds=0),
        React(DOOR, BALL, 8, "size", 7, seconds=0),
    )
    names = ("size", "xformOp:scale", "xformOp:rotateXYZ", "xformOp:translate")
    for number, x in enumerate((7, 5, 3, 1), start=1):
        play.ball(x)
        play.steps()
        changed = {path for path in play.player.changed() if "Order" not in path}
        assert changed == {f"{DOOR}.{name}" for name in names[:number]}
    to_world = usd.UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(DOOR))
    corner = to_world.Transform(usd.Gf.Vec3d(1, 1, 0))  # scaled, then turned, then moved
    assert tuple(corner) == pytest.approx((0, 8, -1))


def test_a_reaction_that_the_session_layer_hides_says_so(usd: UsdApi, stage: Stage) -> None:
    with usd.Usd.EditContext(stage, stage.GetSessionLayer()):
        stage.GetAttributeAtPath(f"{DOOR}.size").Set(9.0)
    play = Play(usd, stage, React(DOOR, BALL, 2, "size", 4), React(DOOR, BALL, 2, "translate", UP))
    play.ball(0)
    play.steps(4)
    reason = f"the session layer hides the change of {DOOR}.size"
    assert play.player.problems == [f"{DOOR}/React_size stopped, {reason}"]
    assert play.door == UP  # the other one goes on


def test_a_reaction_whose_object_goes_away_says_which_one(usd: UsdApi, stage: Stage) -> None:
    author(usd, stage, SetScript("/P", _TURN_THE_WORLD_OFF))
    for path in ("/Lamp", "/Cart"):
        usd.UsdGeom.Sphere.Define(stage, path)
    play = Play(
        usd,
        stage,
        React(DOOR, BALL, 20, "size", 4),
        React("/Lamp", BALL, 20, "radius", 3),
        React("/Cart", "/Lamp", 20, "radius", 3),
    )
    play.steps(4)
    gone = "stopped, an object that it needs is gone"
    assert sorted(play.player.problems) == [f"/Lamp/React_radius {gone}", f"{DOOR}/React_size {gone}"]
    assert play.value("/Cart.radius") == 3


_TURN_THE_WORLD_OFF = """def update(time, dt):
    if time > 0.5:
        stage.GetPrimAtPath('/World').SetActive(False)"""


def test_an_object_that_appears_from_nothing_has_a_place(usd: UsdApi, stage: Stage) -> None:
    """With a scale of 0 it has no size and no rotation, and it can still come near."""
    ball = usd.UsdGeom.XformCommonAPI(stage.GetPrimAtPath(BALL))
    ball.SetScale((0, 0, 0))
    code = f"""def update(time, dt):
    print(scene.position('{BALL}'))
    scene.set('{BALL}', 'scale', (time, time, time))"""
    play = Play(usd, stage, code, React(DOOR, BALL, 10, "translate", UP, seconds=0))
    play.steps(2)
    assert play.player.printed() == "(10.0, 0.0, 0.0)\n" * 2
    assert play.door == UP


def test_a_key_switches_with_each_press_and_not_while_it_is_down(usd: UsdApi, stage: Stage) -> None:
    play = Play(usd, stage, React(DOOR, None, None, "translate", UP, seconds=0, key="E"))
    assert [str(one) for one in play.player.awaited] == ["the key E"]
    heights = [play.press("E"), play.press("E"), play.press(), play.press("X"), play.press("E", "X")]
    assert heights == [3, 3, 3, 3, 0]
    play.player.stop()
    assert layer_texts(stage) == play.before


def test_a_click_on_the_object_or_a_part_of_it_switches(usd: UsdApi, stage: Stage) -> None:
    stage.DefinePrim("/World/Button/Cap", "Cube")
    stage.DefinePrim("/World/Button", "Xform")
    stage.DefinePrim("/World/Button2", "Cube")
    usd.UsdGeom.Cube(stage.GetPrimAtPath(DOOR)).AddTranslateOp().Set(usd.Gf.Vec3d(0))
    play = Play(usd, stage, React(DOOR, None, None, "translate", UP, seconds=0, click="/World/Button"))
    assert [str(one) for one in play.player.awaited] == ["a click on /World/Button"]
    clicks = [
        play.click("/World/Button2"),
        play.click("/World"),
        play.click("/World/Button/Cap"),
        play.click(),
        play.click("/World/Button"),
    ]
    assert clicks == [0, 0, 3, 3, 0]


def test_one_change_leads_to_another_and_back(usd: UsdApi, stage: Stage) -> None:
    """A key opens the door, the ball grows while it is open, and the world hides while the ball is big."""
    play = Play(
        usd,
        stage,
        React(DOOR, None, None, "translate", UP, seconds=0, key="E"),
        React(BALL, None, None, "radius", 5, seconds=0, follow=DOOR),
        React("/World", None, None, "visibility", "invisible", seconds=0, follow=BALL),
    )

    def state() -> tuple[float, float, str]:
        return play.door[1], play.value(f"{BALL}.radius"), play.value("/World.visibility")

    play.press("E")
    play.steps(2)
    assert state() == (3, 5, "invisible")
    play.press("E")
    play.steps(2)
    assert state() == (0, 1, "inherited")


def test_two_reactions_that_follow_each_other_rest(usd: UsdApi, stage: Stage) -> None:
    author(usd, stage, React(DOOR, BALL, 0.5, "size", 4, seconds=0))
    author(usd, stage, React(BALL, None, None, "radius", 5, seconds=0, follow=DOOR))
    play = Play(usd, stage, React(DOOR, None, None, "size", 4, seconds=0, follow=BALL))
    play.steps(5)
    assert (play.value(f"{DOOR}.size"), play.value(f"{BALL}.radius")) == (2, 1)


def test_a_program_knows_what_the_user_presses_and_clicks(usd: UsdApi, stage: Stage) -> None:
    code = f"""
def update(time, dt):
    if scene.pressed('up'):
        scene.state['height'] = scene.state.get('height', 0) + 1
    if scene.clicked('{BALL}'):
        scene.state['height'] = 0
    scene.set('{DOOR}', 'translate', (0, scene.state.get('height', 0), 0))
"""
    play = Play(usd, stage, code)
    assert [play.press("UP"), play.press("UP"), play.press(), play.click(BALL)] == [1, 2, 2, 0]
    assert play.player.problems == []
    assert [str(one) for one in play.player.awaited] == ["the key UP", f"a click on {BALL}"]


def test_programs_share_a_state_until_the_scene_stops(usd: UsdApi, stage: Stage) -> None:
    author(usd, stage, SetScript("/World/A", "def update(time, dt): scene.state['open'] = True"))
    sets = f"def update(time, dt): scene.set('{DOOR}', 'translate', (0, len(scene.state), 0))"
    play = Play(usd, stage, SetScript("/World/B", sets))
    play.steps()
    assert play.door == (0, 1, 0)


def test_a_key_that_does_not_exist_is_a_fault_of_the_program(usd: UsdApi, stage: Stage) -> None:
    play = run(usd, stage, "def update(time, dt): scene.pressed('space')")
    assert "ValueError: no key is called 'space': use one of A, B" in play.player.problems[0]


# ------------------------------------------------------------------------------------ in place of the user


def pressed(user: Rehearsal, seconds: float, awaited: list[Awaited]) -> list[tuple[float, str]]:
    """What ``user`` does, each with the moment at which it begins. The steps are of 0.1 s."""
    found: list[tuple[float, str]] = []
    held: frozenset[str] = frozenset()
    for step in range(round(seconds * 10) + 1):
        inputs = user.at(step / 10, awaited)
        assert len(inputs.held) + len(inputs.clicked) <= 1
        found.extend((step / 10, name) for name in (*(inputs.held - held), *inputs.clicked))
        held = inputs.held
    return found


def test_the_rehearsal_does_each_thing_twice_and_never_two_at_once() -> None:
    awaited = [Awaited("LEFT", is_key=True), Awaited("RIGHT", is_key=True), Awaited("/World/B", is_key=False)]
    user = Rehearsal(10)
    done = pressed(user, 10, awaited)
    assert [name for _, name in done] == ["LEFT", "RIGHT", "/World/B"] * 2
    assert done[0][0] == 1
    assert done[3][0] == 5.5
    assert user.described()[0] == "the key LEFT, at 1 s and at 5.5 s"


@pytest.mark.parametrize("seconds", [1, 5, 30])
def test_a_rehearsal_has_time_for_all_the_keys(seconds: float) -> None:
    awaited = [Awaited(key, is_key=True) for key in "WASD"]
    steps = [Rehearsal(seconds)]
    held: list[str] = []
    for step in range(round(seconds * 60)):
        inputs = steps[0].at(step / 60, awaited)
        held.extend(inputs.held)
    assert {key: held.count(key) > 3 for key in "WASD"} == dict.fromkeys("WASD", True)


def test_a_rehearsal_of_nothing_does_nothing() -> None:
    user = Rehearsal(5)
    assert pressed(user, 5, []) == []
    assert user.described() == ()


def test_the_try_of_a_program_presses_what_it_waits_for(usd: UsdApi, stage: Stage) -> None:
    code = f"def update(time, dt):\n    if scene.pressed('E'): scene.set('{DOOR}', 'translate', (0, 1, 0))"
    author(usd, stage, SetScript(PROGRAM, code))
    trial = usd.player.try_program(stage, PROGRAM)
    assert (trial.fault, trial.changed) == ("", (f"{DOOR}.xformOp:translate", f"{DOOR}.xformOpOrder"))
    assert trial.inputs == ("the key E, at 0.1 s and at 0.55 s",)


# ------------------------------------------------------------------------------------ programs


def test_only_a_program_that_may_run_does(usd: UsdApi, stage: Stage) -> None:
    good, bad = "def update(time, dt): print('good')", "def update(time, dt): print('bad')\nprint('bad')"
    author(usd, stage, SetScript("/World/Bad", bad))

    def is_good(program: Program) -> bool:
        return program.code == good

    play = run(usd, stage, good, may_run=is_good)
    assert play.player.printed() == "good\n"
    assert [program.path for program in play.player.not_approved] == ["/World/Bad"]
    play.player.stop()
    nobody = usd.player.ScenePlayer(stage)  # without a word about who may
    nobody.start()
    nobody.step(DT)
    assert (nobody.printed(), len(nobody.not_approved), nobody.has_work) == ("", 2, False)
    nobody.stop()


def test_a_program_is_called_at_the_start_for_each_step_and_at_the_end(usd: UsdApi, stage: Stage) -> None:
    code = """
steps = []
def start(): print('start')
def update(time, dt): steps.append((time, dt))
def stop(): print('stop', steps)
"""
    play = run(usd, stage, code, 3)
    assert play.player.printed() == "start\n"
    play.player.stop()
    assert play.player.printed() == "start\nstop [(0.25, 0.25), (0.5, 0.25), (0.75, 0.25)]\n"
    assert play.player.problems == []


@pytest.mark.parametrize(
    ("parameters", "expected"),
    [
        ("", ""),
        ("time, dt", "0.5 0.25"),
        ("*given", "0.5 0.25"),
        ("t, delta=9", "0.5 0.25"),
        ("dt", "0.25"),
        ("delta_time", "0.25"),
        ("step", "0.25"),
        ("time", "0.5"),
        ("t", "0.5"),
        ("elapsed", "0.5"),
        ("current_time", "0.5"),
        ("time, *, dt=7", "0.5 7"),
    ],
)
def test_update_gets_what_its_parameters_say(
    usd: UsdApi, stage: Stage, parameters: str, expected: str
) -> None:
    names = [name.split("=")[0].strip(" *") for name in parameters.split(",")]
    shown = "*given" if "given" in names else ", ".join(name for name in names if name)
    play = run(usd, stage, f"def update({parameters}): print({shown})", 2)
    assert play.player.problems == []
    assert play.player.printed().splitlines()[1] == expected


@pytest.mark.parametrize(
    ("code", "fault"),
    [
        ("x = 1", "ValueError: a program must define update(time, dt), which LM Chat calls for each step"),
        (
            "update = 3",
            "ValueError: a program must define update(time, dt), which LM Chat calls for each step",
        ),
        ("async def update(time, dt): pass", "ValueError: update is async, and nothing waits for it here"),
        ("x = 1\ndef update(time, dt)\n    pass", "line 2: SyntaxError: expected ':'"),
        ("import no_such_module\ndef update(time, dt): pass", "line 1: ModuleNotFoundError: No module named"),
        ("def update(time, dt):\n    x = 1\n    y = 1 / 0", "line 3: ZeroDivisionError: division by zero"),
        (
            "def update(time, dt, me): pass",
            "TypeError: update() missing 1 required positional argument: 'me'",
        ),
        ("def update(time, dt):\n    assert time < 0", "line 2: AssertionError"),
        ("def update(time, dt):\n    eval('1 +')", "line 2: SyntaxError: "),
        ("import json\ndef update(time, dt):\n    json.loads('{')", "line 3: JSONDecodeError: "),
        (
            "def update(time, dt):\n    scene.set('/No', 'size', 1)",
            "line 2: PrimNotFoundError: prim not found",
        ),
        ("def update(time, dt):\n    scene.position('/World').x", "line 2: AttributeError: 'tuple' object"),
        ("import sys\ndef update(time, dt):\n    sys.exit()", "line 3: SystemExit: None"),
        ("def update(time, dt):\n    exit(3)", "line 2: SystemExit: 3"),
        ("def update(time, dt):\n    quit()", "line 2: SystemExit: None"),
        ("def start(): raise KeyError('k')\ndef update(time, dt): pass", "line 1: KeyError: 'k'"),
    ],
)
def test_a_program_that_fails_stops_with_its_line_and_the_others_go_on(
    usd: UsdApi, stage: Stage, code: str, fault: str
) -> None:
    author(usd, stage, SetScript("/World/Other", "def update(time, dt): print(time)"))
    before = sys.exit
    play = run(usd, stage, code, 3)
    assert len(play.player.problems) == 1
    problem = play.player.problems[0]
    assert problem.startswith(f"{PROGRAM} stopped, {fault}")
    assert not problem.endswith(": ")
    assert play.player.printed().endswith("0.25\n0.5\n0.75\n")
    assert sys.exit is before


def test_a_program_that_fails_when_it_stops_says_so_too(usd: UsdApi, stage: Stage) -> None:
    play = run(usd, stage, f"def update(time, dt): scene.set('{DOOR}', 'size', 5)\ndef stop(): 1 / 0")
    play.player.stop()
    assert play.player.problems == [f"{PROGRAM} stopped, line 2: ZeroDivisionError: division by zero"]
    assert layer_texts(stage) == play.before


def test_a_program_that_fails_can_still_take_away_what_its_start_left(usd: UsdApi, stage: Stage) -> None:
    left: list[str] = []
    code = "def start(): left.append('it')\ndef update(time, dt): 1 / 0\ndef stop(): left.clear(); 'a' + 1"
    play = Play(usd, stage, code, names={"left": left})
    play.steps(2)
    assert left == ["it"]
    play.player.stop()
    assert left == []
    assert play.player.problems == [f"{PROGRAM} stopped, line 2: ZeroDivisionError: division by zero"]


def test_a_program_that_does_not_load_is_not_told_to_stop(usd: UsdApi, stage: Stage) -> None:
    left: list[str] = []
    play = Play(usd, stage, "def stop(): left.append('it')", names={"left": left})
    play.player.stop()
    assert left == []


def test_what_an_event_changes_with_scene_goes_away_too_and_nothing_does_after_stop(
    usd: UsdApi, stage: Stage
) -> None:
    """A program can listen to events of Omniverse, which call it while no step runs."""
    events: list[Callable[[], None]] = []
    code = f"""def start():
    mine = scene
    events.append(lambda: mine.set('{DOOR}', 'size', 7))
def update(time, dt): pass"""
    play = Play(usd, stage, code, names={"events": events})
    play.steps()
    events[0]()
    assert value(stage, f"{DOOR}.size") == 7
    play.player.stop()
    assert layer_texts(stage) == play.before
    with pytest.raises(SceneError, match="does not play"):
        events[0]()
    assert layer_texts(stage) == play.before


def test_a_program_that_nobody_could_read_does_not_run(usd: UsdApi, stage: Stage) -> None:
    """A file can hold one that ``add_scene_script`` would refuse."""
    prim = author(usd, stage, SetScript(PROGRAM, "def update(time, dt): pass"))
    stage.GetAttributeAtPath(f"{prim.created}.lmchat:code").Set("#" * (MAX_SCRIPT_CHARS + 1))
    player = usd.player.ScenePlayer(stage, may_run=anybody)
    assert (player.has_work, player.not_approved) == (False, [])
    assert player.problems == [f"{PROGRAM}: its code is longer than {MAX_SCRIPT_CHARS} characters"]


def test_a_program_can_define_a_dataclass(usd: UsdApi, stage: Stage) -> None:
    """The code does not get the "from __future__" of the module that runs it."""
    code = """from dataclasses import dataclass
@dataclass
class Lamp:
    on: bool = True
def update(time, dt): print(Lamp())"""
    play = run(usd, stage, code)
    assert (play.player.problems, play.player.printed()) == ([], "Lamp(on=True)\n")


def test_what_a_program_prints_is_kept_up_to_a_limit(usd: UsdApi, stage: Stage) -> None:
    play = run(usd, stage, "def update(time, dt): print('x' * 999)", 20)
    assert play.player.printed() == ("x" * 999 + "\n") * 4


def test_two_programs_share_nothing_but_the_scene(usd: UsdApi, stage: Stage) -> None:
    first = f"shared = 1\ndef update(time, dt): scene.set('{DOOR}', 'size', 5)"
    second = f"def update(time, dt): print('shared' in globals(), scene.get('{DOOR}', 'size'), extra)"
    author(usd, stage, SetScript("/World/A", first))
    play = Play(usd, stage, SetScript("/World/B", second), names={"extra": "of the host"})
    play.steps()
    assert play.player.printed() == "False 5.0 of the host\n"


def test_a_program_reads_and_changes_values_in_plain_python(usd: UsdApi, stage: Stage) -> None:
    door, types = stage.GetPrimAtPath(DOOR), usd.Sdf.ValueTypeNames
    author(usd, stage, Animate(DOOR, "size", (0, 1), (0, 8)))
    for name, kind, first in (
        ("turn", types.Quatf, usd.Gf.Quatf(1)),
        ("grid", types.Matrix4d, usd.Gf.Matrix4d(2)),
        ("points", types.Point3fArray, [(1, 2, 3), (4, 5, 6)]),
        ("names", types.TokenArray, ["a", "b"]),
        ("file", types.Asset, usd.Sdf.AssetPath("a.png")),
        ("color", types.Color3f, usd.Gf.Vec3f(1, 2, 3)),
        ("count", types.Int, 7),
    ):
        door.CreateAttribute(name, kind).Set(first)
    names = ("turn", "grid", "points", "names", "file", "color", "count", "size", "visibility")
    code = f"""
def update(time, dt):
    print(scene.get('{DOOR}', 'translate'), scene.get('{DOOR}', 'scale'), scene.get('{DOOR}', 'color'))
    print(scene.get('{DOOR}', 'size'), scene.distance('{DOOR}', '{BALL}'))
    for name in {names}:  # what it reads it can write
        scene.set('{DOOR}', name, scene.get('{DOOR}', name))
    scene.set('{DOOR}', 'primvars:displayColor', [(1, 0, 0), [0, 1, 0]])
    scene.set('{DOOR}', 'translate', [0, 1, 0])
    scene.set('{DOOR}', 'rotate_xyz_deg', (0, 90, 0))
"""
    play = run(usd, stage, code)
    assert play.player.problems == []
    assert play.player.printed() == "(0, 0, 0) (1, 1, 1) (1.0, 2.0, 3.0)\n2.0 10.0\n"
    changed = {path.partition(".")[2] for path in play.player.changed()}
    assert changed >= {*names, "xformOp:translate", "xformOp:rotateXYZ"}
    colors = play.value(f"{DOOR}.primvars:displayColor")
    assert [tuple(color) for color in colors] == [(1, 0, 0), (0, 1, 0)]
    assert [tuple(point) for point in play.value(f"{DOOR}.points")] == [(1, 2, 3), (4, 5, 6)]
    assert play.door == (0, 1, 0)


@pytest.mark.parametrize(
    ("call", "reason"),
    [
        ("scene.set(DOOR, 'size', None)", "ValueError: the value is None"),
        ("scene.set(DOOR, 'size', 'big')", "ValueError: expected a double value, got str"),
        ("scene.set(DOOR, 'translate', (1, 2))", "ValueError: translate takes 3 numbers, such as [0, 0, 1]"),
        ("scene.set(DOOR, 'nothing', 1)", "ValueError: attribute not found: /World/Door.nothing"),
        ("scene.get(DOOR, 'nothing')", "ValueError: attribute not found: /World/Door.nothing"),
        ("scene.distance(DOOR, '/No')", "PrimNotFoundError: prim not found: /No"),
    ],
)
def test_a_wrong_call_says_what_is_wrong(usd: UsdApi, stage: Stage, call: str, reason: str) -> None:
    play = run(usd, stage, f"DOOR = '{DOOR}'\ndef update(time, dt):\n    {call}")
    assert play.player.problems == [f"{PROGRAM} stopped, line 3: {reason}"]


def test_the_time_of_the_host_counts_when_it_says_it(usd: UsdApi, stage: Stage) -> None:
    root = stage.GetRootLayer()
    root.startTimeCode, root.endTimeCode = 48, 96
    author(usd, stage, Animate(DOOR, "size", (0, 2), (0, 2)))
    play = Play(usd, stage, f"def update(time, dt): print(time, scene.get('{DOOR}', 'size'))")
    play.player.step(1.0)  # from the start of the stage
    play.player.step(0.5, 60.0)
    assert play.player.printed() == "1.0 1.0\n1.5 0.5\n"


# ------------------------------------------------------------------------------------ Stop

EDITS_THE_FILE = {
    "at the root layer": "stage.SetEditTarget(stage.GetRootLayer()); "
    "stage.GetPrimAtPath(DOOR).GetAttribute('size').Set(9.0)",
    "through its specs": "stage.GetRootLayer().GetPrimAtPath(DOOR).typeName = 'Sphere'",
    "by emptying a layer": "stage.GetRootLayer().Clear()",
    "in the session layer": "stage.GetSessionLayer().Clear()",
    "by taking the layer of the player away": "del stage.GetSessionLayer().subLayerPaths[0]",
    "how long the scene is": "stage.SetEditTarget(stage.GetRootLayer()); stage.SetEndTimeCode(3)",
}
MISCHIEF = {
    "sets values": "scene.set(DOOR, 'size', 9); scene.set(DOOR, 'translate', (1, 2, 3))",
    "makes and deletes prims": "stage.DefinePrim('/World/New/Deep', 'Cube'); stage.RemovePrim(DOOR)",
    "turns a prim off": "stage.GetPrimAtPath(DOOR).SetActive(False)",
    "writes keys": "stage.GetPrimAtPath(DOOR).GetAttribute('size').Set(4.0, 10)",
    "references a file": "stage.DefinePrim('/World/R').GetReferences().AddReference('no_such_file.usda')",
    "chooses another edit target": "stage.SetEditTarget(stage.GetRootLayer()); scene.set(DOOR, 'size', 9)",
}
FAILS = {
    "edits half and fails": "scene.set(DOOR, 'size', 9); 1 / 0",
    "exits": "scene.set(DOOR, 'size', 9); exit()",
}


@pytest.mark.parametrize(
    ("line", "fails"),
    [
        *((line, False) for line in MISCHIEF.values()),
        *((line, True) for line in (*FAILS.values(), *EDITS_THE_FILE.values())),
    ],
    ids=[*MISCHIEF, *FAILS, *EDITS_THE_FILE],
)
def test_stop_leaves_every_layer_as_it_was(usd: UsdApi, stage: Stage, line: str, fails: bool) -> None:
    author(usd, stage, React(BALL, DOOR, 20, "radius", 3), SetScript("/World/Z", _MOVES))
    session, mine = stage.GetSessionLayer(), usd.Sdf.Layer.CreateAnonymous("mine")
    session.documentation = "of the user"
    session.subLayerPaths.append(mine.identifier)
    mine.SetPermissionToEdit(False)
    play = Play(usd, stage, f"DOOR = '{DOOR}'\ndef start(): {line}\ndef update(time, dt): {line}")
    target = stage.GetEditTarget()
    play.steps(4)
    assert len(play.player.problems) == fails
    # The others go on.
    assert play.value(f"{BALL}.radius") == 3
    assert play.value(f"{BALL}.xformOp:translate") == (1, 0, 0)
    play.player.stop()
    play.player.stop()  # twice does nothing more
    assert layer_texts(stage) == play.before
    assert stage.GetEditTarget() == target
    assert prims_of(stage) == play.prims
    root = stage.GetRootLayer()
    assert (root.dirty, root.permissionToEdit) == (play.dirty, True)
    assert (session.permissionToEdit, mine.permissionToEdit) == (True, False)


def test_a_program_that_writes_to_the_file_is_told_that_it_cannot(usd: UsdApi, stage: Stage) -> None:
    play = run(usd, stage, "def update(time, dt):\n    stage.GetRootLayer().Clear()")
    assert play.player.problems == [f"{PROGRAM} stopped, line 2: USD says: Clear: Permission denied."]


def test_a_program_cannot_change_a_file_that_the_scene_references(usd: UsdApi, stage: Stage) -> None:
    file = usd.Sdf.Layer.CreateAnonymous("robot.usda")
    model = usd.Usd.Stage.Open(file)
    usd.UsdGeom.Cube.Define(model, "/Robot").GetSizeAttr().Set(2)
    stage.DefinePrim("/World/Robot").GetReferences().AddReference(file.identifier, "/Robot")
    robot = "next(one for one in stage.GetUsedLayers() if one.GetPrimAtPath('/Robot'))"
    play = run(usd, stage, f"def update(time, dt):\n    {robot}.Clear()")
    assert play.player.problems == [f"{PROGRAM} stopped, line 2: USD says: Clear: Permission denied."]
    assert file.permissionToEdit
    play.player.stop()
    assert layer_texts(stage) == play.before


def test_a_name_that_scene_does_not_have_is_answered_with_those_that_it_has(
    usd: UsdApi, stage: Stage
) -> None:
    play = run(usd, stage, "def update(time, dt):\n    scene.get_position('/World/Door')")
    assert play.player.problems == [
        f"{PROGRAM} stopped, line 2: AttributeError: scene has no get_position: it has position, distance, "
        "get, set, pressed, clicked and state"
    ]


def test_a_program_can_take_away_what_references_a_file(usd: UsdApi, stage: Stage, tmp_path: Path) -> None:
    """USD lets go of the file in the middle of the step, and nobody can unlock it then."""
    for name in ("one", "two"):
        file = tmp_path / f"{name}.usda"
        file.write_text('#usda 1.0\ndef Cube "Robot"\n{\n}\n', encoding="utf-8")
        stage.DefinePrim(f"/World/{name}").GetReferences().AddReference(str(file), "/Robot")
    code = "def update(time, dt):\n    stage.GetPrimAtPath('/World/one').GetReferences().SetReferences([])"
    play = run(usd, stage, code)
    play.steps()
    assert play.player.problems == []
    assert all(layer.permissionToEdit for layer in stage.GetUsedLayers())
    play.player.stop()
    assert layer_texts(stage) == play.before


def test_the_logic_goes_on_when_somebody_empties_the_session_layer(usd: UsdApi, stage: Stage) -> None:
    play = Play(usd, stage, React(DOOR, BALL, 20, "size", 3))
    play.steps()
    stage.GetSessionLayer().Clear()
    play.steps(4)
    assert play.value(f"{DOOR}.size") == 3
    play.player.stop()
    assert layer_texts(stage) == play.before


_MOVES = f"def update(time, dt): scene.set('{BALL}', 'translate', (time, 0, 0))"


def test_the_file_of_the_scene_stays_clean(usd: UsdApi, stage: Stage, tmp_path: Path) -> None:
    """Else Omniverse asks to save a scene that the user only played."""
    author(usd, stage, React(DOOR, BALL, 20, "size", 3), SetScript("/World/Z", _MOVES))
    file = str(tmp_path / "scene.usda")
    assert stage.GetRootLayer().Export(file)
    saved = usd.Usd.Stage.Open(file)
    player = usd.player.ScenePlayer(saved, may_run=anybody)
    player.start()
    player.step(DT)
    assert saved.GetAttributeAtPath(f"{DOOR}.size").Get() != 2
    player.stop()
    assert not saved.GetRootLayer().dirty
    assert saved.GetAttributeAtPath(f"{DOOR}.size").Get() == 2


def test_starting_and_stopping_composes_nothing_again(usd: UsdApi, stage: Stage) -> None:
    """In a large scene that would take seconds."""
    author(usd, stage, React(DOOR, BALL, 20, "size", 3))
    resynced: list[str] = []

    def listen(notice: Any, _sender: object) -> None:  # noqa: ANN401
        resynced.extend(map(str, notice.GetResyncedPaths()))

    player = usd.player.ScenePlayer(stage)
    listener = usd.Tf.Notice.Register(usd.Usd.Notice.ObjectsChanged, listen, stage)
    player.start()
    assert resynced == []
    player.step(DT)
    player.stop()
    listener.Revoke()
    assert not {path for path in resynced if "." not in path}  # no prim, only the one property


def test_a_program_that_chooses_another_edit_target_does_not_take_the_others_with_it(
    usd: UsdApi, stage: Stage
) -> None:
    """What the next one sets would stay in the scene after Stop."""
    author(
        usd, stage, SetScript("/World/A", "def update(time, dt): stage.SetEditTarget(stage.GetRootLayer())")
    )
    play = Play(usd, stage, SetScript("/World/B", f"def update(time, dt): scene.set('{DOOR}', 'size', 9)"))
    play.steps(2)
    assert play.value(f"{DOOR}.size") == 9
    play.player.stop()
    assert layer_texts(stage) == play.before


def test_keys_that_a_program_writes_are_at_the_time_that_it_says(usd: UsdApi, stage: Stage) -> None:
    """USD scales the times of a layer whose rate is not that of the stage, as the one of the player."""
    stage.GetRootLayer().timeCodesPerSecond = 60
    code = f"def update(time, dt): stage.GetAttributeAtPath('{DOOR}.size').Set(5.0, 30)"
    play = run(usd, stage, code)
    assert stage.GetAttributeAtPath(f"{DOOR}.size").GetTimeSamples() == [30]
    assert play.player.problems == []


def test_a_player_that_does_not_play_changes_nothing(usd: UsdApi, stage: Stage) -> None:
    player = usd.player.ScenePlayer(stage)
    before = layer_texts(stage)
    player.stop()
    with pytest.raises(Exception, match="the scene does not play"):
        player.step(DT)
    assert (player.changed(), layer_texts(stage)) == ((), before)


# ------------------------------------------------------------------------------------ a try


def try_it(usd: UsdApi, stage: Stage, code: str, clock: Callable[[], float] | None = None) -> Any:  # noqa: ANN401
    author(usd, stage, SetScript(PROGRAM, code))
    before = layer_texts(stage)
    trial = usd.player.try_program(stage, PROGRAM, None, clock or (lambda: 0.0))
    assert layer_texts(stage) == before
    return trial


def test_a_try_runs_one_second_of_that_program_only(usd: UsdApi, stage: Stage) -> None:
    author(usd, stage, SetScript("/World/Other", "def update(time, dt): print('other')"))
    author(usd, stage, React(DOOR, BALL, 20, "size", 3))
    code = f"""
def update(time, dt):
    scene.set('{BALL}', 'radius', time)
def stop(): print(round(scene.get('{BALL}', 'radius'), 6))"""
    trial = try_it(usd, stage, code)
    assert (trial.fault, trial.changed) == ("", (f"{BALL}.radius",))
    code = "def start(): print('started')\ndef update(time, dt): pass"
    trial = try_it(usd, stage, code)
    assert (trial.fault, trial.changed, trial.printed) == ("", (), "started\n")


def test_a_try_does_not_count_what_a_program_writes_as_it_was(usd: UsdApi, stage: Stage) -> None:
    """A door that waits is written shut in each step, and "it changed the door" would say that it opens."""
    code = """
def update(time, dt):
    scene.set('{0}', 'radius', {1})
    scene.set('{0}', 'visibility', {2!r})"""
    radius = value(stage, f"{BALL}.radius")
    assert try_it(usd, stage, code.format(BALL, radius, "inherited")).changed == ()
    assert try_it(usd, stage, code.format(BALL, radius, "invisible")).changed == (f"{BALL}.visibility",)


def test_a_try_says_the_fault_once(usd: UsdApi, stage: Stage) -> None:
    trial = try_it(usd, stage, "def update(time, dt):\n    print('here')\n    door.open()")
    assert trial.fault == f"{PROGRAM} stopped, line 3: NameError: name 'door' is not defined"
    assert trial.printed == "here\n"
    trial = try_it(usd, stage, "def update(time, dt): pass\ndef stop(): 1 / 0")
    assert trial.fault == f"{PROGRAM} stopped, line 2: ZeroDivisionError: division by zero"


def test_a_program_that_takes_too_long_is_told_so(usd: UsdApi, stage: Stage) -> None:
    """Omniverse stands still while it runs, as with a program that sleeps."""
    now = {"seconds": 0.0}
    calls = "def update(time, dt): print('.')"

    def clock() -> float:
        now["seconds"] += 0.3
        return now["seconds"]

    trial = try_it(usd, stage, calls, clock)
    assert trial.fault.startswith("update is too slow: it ran 3 time(s) in 1 s.")
    assert trial.printed == ".\n" * 3
    assert try_it(usd, stage, calls).printed == ".\n" * 60


def test_a_try_of_what_is_no_program_says_so(usd: UsdApi, stage: Stage) -> None:
    with pytest.raises(PrimNotFoundError):
        usd.player.try_program(stage, DOOR)
