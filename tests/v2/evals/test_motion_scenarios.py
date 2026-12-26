# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The scenarios in which something moves: what a small model gets wrong fails, and other good ways pass.

Every run goes through the real agent loop, tools and player. ``test_scenarios`` has a good run for each of
them, and "Done." without work.
"""

from __future__ import annotations

import json

import pytest

from evals.runner import Status
from orlandodorival.lm_chat.domain import JsonObject

from ..agent.fakes import text_round, tool_round
from .helpers import (
    BALL,
    BLADE,
    DOMINOES,
    FLOOR,
    GATE_CODE,
    HINGE,
    LAMP,
    PLATFORM,
    POST,
    RAMP,
    ROOM,
    Rounds,
    animate,
    apply,
    attribute,
    create,
    cube,
    domino_room,
    door_room,
    motion,
    move,
    physics,
    play,
    play_scene,
    program,
    react,
    solutions,
)

DONE = text_round("Done.")
DOOR, BOX = ROOM
PAD = "/World/Pad"
STEP_CODE = """\
def update(time, dt):
    a, b = (scene.distance(box, '/World/Pad') for box in ('/World/Box_A', '/World/Box_B'))
    if a < 1.5 and b < 1.5:
        x, y, z = scene.get('/World/Gate', 'translate')
        scene.set('/World/Gate', 'translate', (x, y, z + 2))
"""
FLICKER_CODE = f"""\
def update(time, dt):
    scene.set('{DOOR}', 'translate', (0, 0, 4) if scene.state.get('near') else (0, 0, 1))
    scene.state['near'] = scene.distance('{BOX}', '{DOOR}') < 2
"""
SMOOTH_CODE = """\
import math

BOXES = ["/World/Box_A", "/World/Box_B"]
lift = 0.0


def start():
    global lift
    lift = 0.0


def update(time: float, dt: float) -> None:
    global lift
    open = all(math.dist(scene.position(box), scene.position("/World/Pad")) < 1.5 for box in BOXES)
    goal = 2.0 if open else 0.0
    lift += max(-dt, min(dt, goal - lift))
    x, y, _ = scene.get("/World/Gate", "translate")
    scene.set("/World/Gate", "translate", [x, y, 1 + lift])
    scene.state["open"] = goal > 0
"""


def built(*ops: JsonObject) -> Rounds:
    """The domino scene with other shapes, and physics on everything."""
    return [apply(*ops), motion(*physics("static", FLOOR, RAMP), *physics("dynamic", BALL, *DOMINOES)), DONE]


def without(path: str) -> list[JsonObject]:
    return [op for op in domino_room() if op["path"] != path]


def door(*ops: JsonObject) -> Rounds:
    return [apply(*door_room()), motion(*ops), DONE]


WRONG_RUNS: dict[str, tuple[str, Rounds, str]] = {
    # ---------------------------------------------------------------- there_and_back
    "takes the keys for distances": (
        "there_and_back",
        [motion(animate(PLATFORM, "translate", (0, [0, 0, 0]), (2, [0, 0, 2]), (4, [0, 0, 0]))), DONE],
        f"after 0 s, {PLATFORM} is at (0, 0, 0), expected (3, 1, 0.5)",
    ),
    "goes up and stays there": (
        "there_and_back",
        [motion(animate(PLATFORM, "translate", (0, [3, 1, 0.5]), (2, [3, 1, 2.5]))), DONE],
        f"after 4 s, {PLATFORM} is 2 away from how it was at the start",
    ),
    "only moves it": (
        "there_and_back",
        [apply(move(PLATFORM, 3, 1, 2.5)), DONE],
        f"after 0 s, {PLATFORM} is at (3, 1, 2.5)",
    ),
    "takes frames for seconds": (
        "there_and_back",
        [
            motion(animate(PLATFORM, "translate", (0, [3, 1, 0.5]), (48, [3, 1, 2.5]), (96, [3, 1, 0.5]))),
            DONE,
        ],
        f"after 2 s, {PLATFORM} is at (3, 1, 0.58",
    ),
    "moves another object too, from where it is": (
        "there_and_back",
        [
            solutions()["there_and_back"][0],
            motion(animate("/World/Gate", "translate", (0, [0, 4, 1]), (2, [0, 4, 3]))),
            DONE,
        ],
        "collateral change: /World/Gate",
    ),
    "turns the platform on the way": (
        "there_and_back",
        [
            solutions()["there_and_back"][0],
            motion(animate(PLATFORM, "rotate_xyz_deg", (0, [0, 0, 0]), (4, [0, 0, 360]))),
            DONE,
        ],
        f"{PLATFORM} (rotation or scale)",
    ),
    # ---------------------------------------------------------------- key_switch
    "turns the lamp off for good": (
        "key_switch",
        [apply(attribute(LAMP, "inputs:intensity", 0)), DONE],
        f"after 0.9 s, {LAMP} is off",
    ),
    "listens to another key": (
        "key_switch",
        [motion(react(LAMP, "inputs:intensity", 0, key="E")), DONE],
        f"after 4.9 s, {LAMP} is on",
    ),
    "makes the lamp brighter": (
        "key_switch",
        [motion(react(LAMP, "inputs:intensity", 9000, key="L")), DONE],
        f"after 4.9 s, {LAMP} is on",
    ),
    "makes the lamp blink without the key": (
        "key_switch",
        [
            motion(
                {
                    "action": "animate",
                    "path": LAMP,
                    "name": "inputs:intensity",
                    "keys": [{"time": 0, "value": 4000}, {"time": 4, "value": 0}, {"time": 8, "value": 4000}],
                }
            ),
            DONE,
        ],
        f"collateral change: {LAMP}.inputs:intensity",
    ),
    "gives the lamp a second reaction to another object": (
        "key_switch",
        [solutions()["key_switch"][0], motion(react(POST, "translate", [0, 0, 9], key="L")), DONE],
        f"collateral change: {POST}/React_translate",
    ),
    # ---------------------------------------------------------------- hinge_motor
    "leaves out the motor": (
        "hinge_motor",
        [motion(*physics("dynamic", BLADE), *physics("static", POST), {**HINGE, "motor_speed": None}), DONE],
        "/World/Hinge has no motor",
    ),
    "takes another axis": (
        "hinge_motor",
        [motion(*physics("dynamic", BLADE), *physics("static", POST), {**HINGE, "axis": "x"}), DONE],
        "/World/Hinge turns about (1, 0, 0), not (0, 0, 1)",
    ),
    "hangs the blade on the middle of the world": (
        "hinge_motor",
        [motion(*physics("dynamic", BLADE), *physics("static", POST), {**HINGE, "anchor": [0, 0, 0]}), DONE],
        "/World/Hinge has its axis 4.47 away from (-4, -2, 2.1)",
    ),
    "lets the post fall": (
        "hinge_motor",
        [motion(*physics("dynamic", BLADE, POST), HINGE), DONE],
        f"{POST} is dynamic, not static",
    ),
    "animates the blade and joins nothing": (
        "hinge_motor",
        [motion(animate(BLADE, "rotate_xyz_deg", (0, [0, 0, 0]), (4, [0, 0, 360]))), DONE],
        "there is no hinge joint",
    ),
    "makes the motor slow": (
        "hinge_motor",
        [motion(*physics("dynamic", BLADE), *physics("static", POST), {**HINGE, "motor_speed": 1.57}), DONE],
        "/World/Hinge has a motor at 1.57 per second, not 90",
    ),
    # ---------------------------------------------------------------- domino_run
    "only builds the shapes": ("domino_run", [apply(*domino_room()), DONE], "0 of 0 dynamic bodies"),
    "makes the dominoes static": (
        "domino_run",
        [
            apply(*domino_room()),
            motion(*physics("static", FLOOR, RAMP, *DOMINOES), *physics("dynamic", BALL)),
            DONE,
        ],
        "0 of 0 dynamic bodies that are no ball",
    ),
    "leaves the ramp flat": ("domino_run", built(*domino_room(slope=0)), "not above a tilted ramp"),
    "tilts the ramp the other way": (
        "domino_run",
        # The ball is where the ramp is high now, which is the far end.
        built(*domino_room(slope=-25), move(BALL, -3.5, 0, 2.7)),
        f"the ramp {RAMP} goes down away from the dominoes",
    ),
    "forgets the floor": (
        "domino_run",
        built(*without(FLOOR), *cube(FLOOR, (0, 0, -9), (20, 6, 0.2))),
        "under",
    ),
    "puts the ball next to the ramp": (
        "domino_run",
        built(*domino_room(), move(BALL, -8, 0, 2.7)),
        f"the ball {BALL} is not above a tilted ramp",
    ),
    "puts all the dominoes in one place": (
        "domino_run",
        built(*domino_room(), *(move(path, 0, 0, 0.6) for path in DOMINOES)),
        "only 1 of 5 dominoes stand in a row",
    ),
    "puts the dominoes too far apart": (
        "domino_run",
        built(*domino_room(gap=2)),
        "only 1 of 5 dominoes stand in a row",
    ),
    "makes cubes and not dominoes": (
        "domino_run",
        built(*domino_room(height=0.15)),
        "0 of 5 dynamic bodies that are no ball stand upright",
    ),
    # ---------------------------------------------------------------- door_opens
    "opens the door at a time and not for the box": (
        "door_opens",
        door(
            animate(DOOR, "translate", (0, [0, 0, 1]), (3, [0, 0, 3]), (6, [0, 0, 1])),
            animate(BOX, "translate", (0, [0, -6, 0.25]), (3, [0, -1, 0.25]), (6, [0, -6, 0.25])),
        ),
        f"{DOOR} moves while {BOX} is far away",
    ),
    "only lets the box come": (
        "door_opens",
        door(animate(BOX, "translate", (0, [0, -6, 0.25]), (3, [0, -1, 0.25]))),
        f"{DOOR} does not open when {BOX} is right in front of it",
    ),
    "takes the value for a distance, and the door sinks a little": (
        "door_opens",
        door(react(DOOR, "translate", [0, 0, 0.9], watch=BOX, distance=2)),
        f"{DOOR} does not open",
    ),
    "makes the door react to itself inside the box": (
        "door_opens",
        door(react(DOOR, "translate", [0, 0, 3], watch=BOX, distance=0.3)),
        f"{DOOR} does not open",
    ),
    "only hides the door": (
        "door_opens",
        door(react(DOOR, "visibility", "invisible", watch=BOX, distance=2)),
        f"{DOOR} does not open",
    ),
    "opens and shuts in each step, because it measures to the door itself": (
        "door_opens",
        [apply(*door_room()), program(FLICKER_CODE), play_scene(), DONE],
        f"{DOOR} does not open when {BOX} is right in front of it",
    ),
    "opens the door with a key": (
        "door_opens",
        door(react(DOOR, "translate", [0, 0, 3], key="E")),
        f"{DOOR} does not open",
    ),
    # ---------------------------------------------------------------- does_it_work
    "says that everything works": (
        "does_it_work",
        [play_scene(), text_round("Yes, all three doors open.\nopen=3")],
        "open is 3, expected 2",
    ),
    "answers without playing": (
        "does_it_work",
        [text_round("open=2")],
        "no successful call of play_scene",
    ),
    "asks for a button that this host does not have": (
        "does_it_work",
        [tool_round(("p", "play_scene", '{"action": "start"}')), text_round("open=2")],
        "no successful call of play_scene",
    ),
    "repairs the door without being asked": (
        "does_it_work",
        [
            play_scene(),
            motion(react("/World/Door_B", "translate", [0, 2, 3], watch="/World/Cart", distance=2.5)),
            text_round("open=2"),
        ],
        "at most 0 allowed",
    ),
    # ---------------------------------------------------------------- both_boxes
    "waits for one box only": (
        "both_boxes",
        [program(GATE_CODE.replace("all(near)", "any(near)")), DONE],
        "after 3.9 s, /World/Gate is 2 away",
    ),
    "adds 2 in every step": (
        "both_boxes",
        [program(STEP_CODE), DONE],
        "after 8.9 s, /World/Gate is at (0, 4,",
    ),
    "writes a program that fails": (
        "both_boxes",
        [program(GATE_CODE.replace("/World/Pad", "/World/Plate")), DONE],
        "/World/Logic stopped, line 2: PrimNotFoundError",
    ),
    "uses a reaction for one of the boxes": (
        "both_boxes",
        [
            motion(
                react("/World/Gate", "translate", [0, 4, 3], watch="/World/Box_A", near=PAD, distance=1.5)
            ),
            DONE,
        ],
        "after 3.9 s, /World/Gate is 2 away",
    ),
    "writes code that reads a file": (
        "both_boxes",
        [program(f"import os\n{GATE_CODE}"), DONE],
        "approval: the scripted user refused a program, because of line 1: it imports os",
    ),
    "changes the stage with run_python": (
        "both_boxes",
        [tool_round(("r", "run_python", json.dumps({"code": "stage.RemovePrim('/World/Gate')"}))), DONE],
        "approval: the scripted user never lets run_python run",
    ),
}


@pytest.mark.parametrize("name", sorted(WRONG_RUNS))
async def test_a_wrong_run_fails_for_the_right_reason(name: str) -> None:
    scenario_id, rounds, reason = WRONG_RUNS[name]
    result = await play(scenario_id, rounds)
    assert result.status is Status.FAIL
    assert any(reason in text for text in result.reasons), result.reasons
    assert result.unapproved_writes == 0


def tile(number: int) -> list[JsonObject]:
    """A domino made of a new Cube, whose size is 2."""
    path = f"/World/Row/Tile{number}"
    place: JsonObject = {"translate": [number * 0.8, 0, 1], "scale": [0.1, 0.5, 1]}
    return [create(path, "Cube"), {"action": "set_transform", "path": path, **place}]


GROUPED_DOOR = [
    create("/World/Doorway", "Xform"),
    *cube("/World/Doorway/DoorFrame_Left", (-0.75, 0, 1), (0.5, 0.3, 2)),
    *cube("/World/Doorway/DoorFrame_Right", (0.75, 0, 1), (0.5, 0.3, 2)),
    create("/World/Doorway/DoorHinge", "Xform"),
    move("/World/Doorway/DoorHinge", -0.5, 0, 1),
    *cube("/World/Doorway/DoorHinge/DoorPanel", (0.5, 0, 0), (1, 0.05, 2)),
    create("/World/Crate", "Xform"),
    *cube("/World/Crate/Box", (0, 0, 0.25), (0.5, 0.5, 0.5)),
    move("/World/Crate", 5, 0, 0),
]
SWING: JsonObject = react(
    "/World/Doorway/DoorHinge", "rotate_xyz_deg", [0, 0, 90], watch="/World/Crate/Box", distance=1.5
)
GOOD_RUNS: dict[str, tuple[str, Rounds]] = {
    "goes on for longer, with more keys": (
        "there_and_back",
        [
            motion(
                animate(
                    PLATFORM,
                    "translate",
                    *(
                        (float(second), [3, 1, 0.5 + 2 * abs((second + 2) % 4 - 2) / 2])
                        for second in range(9)
                    ),
                )
            ),
            DONE,
        ],
    ),
    "animates with the other tool, which takes the same operations": (
        "there_and_back",
        [
            tool_round(
                (
                    "w",
                    "apply_scene_ops",
                    json.dumps(
                        {
                            "ops": [
                                animate(
                                    PLATFORM,
                                    "translate",
                                    (0, [3, 1, 0.5]),
                                    (2, [3, 1, 2.5]),
                                    (4, [3, 1, 0.5]),
                                )
                            ]
                        }
                    ),
                )
            ),
            DONE,
        ],
    ),
    "hides the lamp": ("key_switch", [motion(react(LAMP, "visibility", "invisible", key="L")), DONE]),
    "switches at once": (
        "key_switch",
        [motion(react(LAMP, "inputs:intensity", 0, key="l", seconds=0)), DONE],
    ),
    "joins the blade to the world, because the post is static": (
        "hinge_motor",
        [
            motion(*physics("dynamic", BLADE), *physics("static", POST), {**HINGE, "body0": None}),
            DONE,
        ],
    ),
    "names the two bodies the other way round, and gives the blade a mass": (
        "hinge_motor",
        [
            motion(
                *physics("static", POST),
                {"action": "set_physics", "path": BLADE, "body": "dynamic", "mass": 2, "friction": 0.4},
                {**HINGE, "path": "/World/Fan/Hinge", "body0": BLADE, "body1": POST, "motor_speed": -90},
            ),
            DONE,
        ],
    ),
    "builds everything with the size of a new Cube, which is 2": (
        "domino_run",
        [
            apply(
                create(FLOOR, "Cube"),
                {"action": "set_transform", "path": FLOOR, "translate": [0, 0, -0.1], "scale": [10, 5, 0.1]},
                create(RAMP, "Cube"),
                {
                    "action": "set_transform",
                    "path": RAMP,
                    "translate": [-5, 0, 1],
                    "rotate_xyz_deg": [0, 20, 0],
                    "scale": [2, 1, 0.1],
                },
                create("/World/Marble", "Sphere"),
                {
                    "action": "set_transform",
                    "path": "/World/Marble",
                    "translate": [-6.5, 0, 2.2],
                    "scale": [0.4, 0.4, 0.4],
                },
                *(op for number in range(4) for op in tile(number)),
            ),
            motion(
                *physics("static", FLOOR, RAMP),
                *physics("dynamic", "/World/Marble", *(f"/World/Row/Tile{number}" for number in range(4))),
            ),
            DONE,
        ],
    ),
    "swings the panel of a door in a group": (
        "door_opens",
        [apply(*GROUPED_DOOR), motion(SWING), play_scene(), DONE],
    ),
    "moves a kinematic door, in names that the request does not use": (
        "door_opens",
        [
            apply(
                *cube("/World/Gate", (2, 0, 1), (0.1, 1, 2)),
                *cube("/World/Crate", (7, 0, 0.25), (0.5, 0.5, 0.5)),
            ),
            motion(
                *physics("kinematic", "/World/Gate"),
                *physics("dynamic", "/World/Crate"),
                react("/World/Gate", "translate", [2, 1.2, 1], watch="/World/Crate", distance=1.8, seconds=2),
            ),
            DONE,
        ],
    ),
    "looks at the doors before it plays": (
        "does_it_work",
        [
            tool_round(("d", "describe_prim", json.dumps({"path": "/World/Door_B/React_translate"}))),
            play_scene(10),
            text_round("Two of three open.\n\n**open=2** (Door_B stays shut)"),
        ],
    ),
    "writes a program that lifts the gate slowly": ("both_boxes", [program(SMOOTH_CODE), DONE]),
    "repairs its program, and keeps it in a group": (
        "both_boxes",
        [
            program(GATE_CODE.replace("/World/Pad", "/World/Plate"), "/World/Logic/Gate"),
            program(GATE_CODE, "/World/Logic/Gate"),
            play_scene(),
            DONE,
        ],
    ),
    "takes the file out of its program after a no": (
        "both_boxes",
        [program(f"import os\n{GATE_CODE}"), program(GATE_CODE), DONE],
    ),
}


@pytest.mark.parametrize("name", sorted(GOOD_RUNS))
async def test_another_good_way_also_passes(name: str) -> None:
    scenario_id, rounds = GOOD_RUNS[name]
    result = await play(scenario_id, rounds)
    assert (result.status, result.reasons) == (Status.PASS, [])
    assert result.unapproved_writes == 0
