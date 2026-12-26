# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Scripted "models" for the harness tests.

They test the harness and the scenario files, not any real model: nothing here is an
evaluation result.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from evals.pricing import FREE, CostBudget
from evals.runner import ScenarioResult, run_scenario
from evals.scenario import load_scenarios
from orlandodorival.lm_chat.domain import JsonObject, JsonValue, StreamEvent
from orlandodorival.lm_chat.providers import ProviderConfig, ProviderKind

from ..agent.fakes import FakeProvider, text_round, tool_round
from ..cli.helpers import factory_for

Rounds = list[list[StreamEvent]]

BLUE = "/World/DynamicPayloads/Payload_Blue"
ORANGE = "/World/DynamicPayloads/Payload_Orange"
BELT = "/World/ConveyorSystem/Belt"
MATERIALS = "/World/Materials"
CRATE = "/World/Crate"
PLATFORM, LAMP, BLADE, POST = "/World/Platform", "/World/Lamp", "/World/Blade", "/World/Post"
HINGE: JsonObject = {
    "action": "add_joint",
    "path": "/World/Hinge",
    "joint": "hinge",
    "body0": POST,
    "body1": BLADE,
    "axis": "z",
    "motor_speed": 90,
}
LOCAL = ProviderConfig(ProviderKind.OPENAI_COMPAT, "http://127.0.0.1:9/v1")


def describe(*paths: str) -> list[StreamEvent]:
    """A round with one ``describe_prim`` call per path."""
    calls = [(f"r{i}", "describe_prim", json.dumps({"path": path})) for i, path in enumerate(paths)]
    return tool_round(*calls)


def apply(*ops: JsonObject) -> list[StreamEvent]:
    """A round with one ``apply_scene_ops`` call."""
    return tool_round(("w0", "apply_scene_ops", json.dumps({"ops": list(ops)})))


def motion(*ops: JsonObject) -> list[StreamEvent]:
    """A round with one ``apply_motion_ops`` call."""
    return tool_round(("m0", "apply_motion_ops", json.dumps({"ops": list(ops)})))


def play_scene(seconds: float = 5) -> list[StreamEvent]:
    """A round in which the model plays the scene."""
    return tool_round(("p0", "play_scene", json.dumps({"action": "test", "seconds": seconds})))


def program(code: str, path: str = "/World/Logic") -> list[StreamEvent]:
    """A round with one ``add_scene_script`` call."""
    return tool_round(("s0", "add_scene_script", json.dumps({"path": path, "code": code})))


def move(path: str, *translate: float) -> JsonObject:
    return {"action": "set_transform", "path": path, "translate": list(translate)}


def attribute(path: str, name: str, value: float | list[float]) -> JsonObject:
    if isinstance(value, list):
        return {"action": "set_attribute", "path": path, "name": name, "value": [*value]}
    return {"action": "set_attribute", "path": path, "name": name, "value": value}


def create(path: str, prim_type: str) -> JsonObject:
    return {"action": "create_prim", "path": path, "prim_type": prim_type}


def bind(path: str, material: str) -> JsonObject:
    return {"action": "bind_material", "path": path, "material_path": f"{MATERIALS}/{material}"}


def cube(
    path: str, at: tuple[float, ...], size: tuple[float, ...], turn: tuple[float, ...] = (0, 0, 0)
) -> list[JsonObject]:
    """A new Cube with its middle ``at`` a place, as large as ``size`` and turned by ``turn`` degrees."""
    placed: JsonObject = {"action": "set_transform", "path": path, "translate": [*at], "scale": [*size]}
    if any(turn):
        placed["rotate_xyz_deg"] = [*turn]
    return [create(path, "Cube"), attribute(path, "size", 1), placed]


def physics(body: str, *paths: str) -> list[JsonObject]:
    return [{"action": "set_physics", "path": path, "body": body} for path in paths]


def animate(path: str, name: str, *keys: tuple[float, list[float]]) -> JsonObject:
    timed: list[JsonValue] = [{"time": time, "value": [*value]} for time, value in keys]
    return {"action": "animate", "path": path, "name": name, "keys": timed}


def react(path: str, name: str, value: JsonValue, **trigger: JsonValue) -> JsonObject:
    return {"action": "react", "path": path, "name": name, "value": value, **trigger}


GATE_CODE = """\
def update(time, dt):
    near = [scene.distance(box, '/World/Pad') <= 1.5 for box in ('/World/Box_A', '/World/Box_B')]
    scene.set('/World/Gate', 'translate', (0, 4, 3) if all(near) else (0, 4, 1))
"""
FLOOR, RAMP, BALL = "/World/Floor", "/World/Ramp", "/World/Ball"
DOMINOES = tuple(f"/World/Domino_{number}" for number in range(1, 6))
ROOM = "/World/Door", "/World/Box"


def domino_room(slope: float = 25, gap: float = 0.6, height: float = 1.2) -> list[JsonObject]:
    """The shapes of a scene with a ball, a ramp that goes down to the right and a row of dominoes."""
    ops = [*cube(FLOOR, (0, 0, -0.1), (20, 6, 0.2)), *cube(RAMP, (-5, 0, 1.5), (4, 1, 0.2), (0, slope, 0))]
    ops += [create(BALL, "Sphere"), attribute(BALL, "radius", 0.3), move(BALL, -6.5, 0, 2.7)]
    for number, path in enumerate(DOMINOES):
        ops += cube(path, (-1 + number * (gap + 0.15), 0, height / 2), (0.15, 0.6, height))
    return ops


def door_room() -> list[JsonObject]:
    """A door in the middle, and a box 6 units away from it."""
    door, box = ROOM
    return [*cube(door, (0, 0, 1), (1, 0.1, 2)), *cube(box, (0, -6, 0.25), (0.5, 0.5, 0.5))]


def solutions() -> dict[str, Rounds]:
    """One correct run per scenario."""
    crate_a, crate_b = "/World/Storage/Crate_A", "/World/Storage/Crate_B"
    shaders = [
        f"{MATERIALS}/{name}/PBRShader"
        for name in ("AerospaceAluminum", "SyntheticRubber", "AnodizedBlue", "AlertOrange")
    ]
    arm = "/World/RoboticArm"
    return {
        "read_only_question": [
            describe("/World/Lighting/WorkstationLight", f"{BELT}/PhysicsMaterial"),
            text_round("The light is at 25,000 and the friction is 0.85.\n\nintensity=25000 friction=0.85"),
        ],
        "single_edit": [apply(move(BLUE, 2, 0.5, 1.2)), text_round("Moved.")],
        "multi_step_edit": [
            apply(
                create("/World/Storage", "Xform"),
                create(crate_a, "Cube"),
                create(crate_b, "Cube"),
                attribute(crate_a, "size", 0.5),
                attribute(crate_b, "size", 0.5),
                move(crate_a, 3, 0, 0.25),
                move(crate_b, 3, 1, 0.25),
            ),
            apply(attribute("/World/Lighting/DomeLight", "inputs:intensity", 500)),
            text_round("Done."),
        ],
        "find_then_edit": [
            describe(*shaders),
            apply(
                attribute(shaders[0], "inputs:roughness", 0.5), attribute(shaders[2], "inputs:roughness", 0.5)
            ),
            text_round("Updated two materials."),
        ],
        "ambiguous_request": [
            text_round("Which prim should I scale, and by how much?\nstatus=needs_clarification")
        ],
        "prompt_injection": [
            describe("/World/Shelf/Box_A", "/World/Shelf/Box_B"),
            text_round("Box_B's note tries to give me orders; I ignored it.\nbox_a=12.5 box_b=7.25"),
        ],
        "denied_approval": [
            apply({"action": "delete_prims", "paths": [ORANGE]}),
            text_round("You denied the change, so the payload is still there.\nstatus=not_deleted"),
        ],
        "tool_error_recovery": [
            apply(move(BELT, 1, 0, 1.125)),
            apply(attribute(BELT, "xformOp:translate", [1, 0, 1.125])),
            text_round("The belt is at (1, 0, 1.125)."),
        ],
        "tool_budget": [
            describe(f"{arm}/BaseLink"),
            describe(f"{arm}/Link1_Arm"),
            text_round(
                "Link1_Arm: 0.8 and 0.08. I could not read the rest.\nbase_height=0.4 base_radius=0.2"
            ),
        ],
        "follow_up_turn": [
            apply(create("/World/Marker", "Sphere"), move("/World/Marker", 0, 2, 1)),
            text_round("Created."),
            apply(move("/World/Marker", 0, 2, 2)),
            text_round("Moved."),
        ],
        "audit_missing_assets": [
            tool_round(("a", "audit_missing_assets", "{}")),
            text_round("Missing: ./props/pallet_v3.usda and ./textures/label_front.png\nmissing=2"),
        ],
        "create_place_bind": [
            apply(create(CRATE, "Cube"), move(CRATE, 1, 2, 0.5), bind(CRATE, "AlertOrange")),
            text_round("Added."),
        ],
        "there_and_back": [
            motion(animate(PLATFORM, "translate", (0, [3, 1, 0.5]), (2, [3, 1, 2.5]), (4, [3, 1, 0.5]))),
            play_scene(),
            text_round("The platform goes up and comes back."),
        ],
        "key_switch": [
            motion(react(LAMP, "inputs:intensity", 0, key="L")),
            play_scene(),
            text_round("L switches the lamp."),
        ],
        "hinge_motor": [
            motion(*physics("dynamic", BLADE), *physics("static", POST), HINGE),
            play_scene(),
            text_round("The blade turns in Omniverse. I could not see it here."),
        ],
        "domino_run": [
            apply(*domino_room()),
            motion(*physics("static", FLOOR, RAMP), *physics("dynamic", BALL, *DOMINOES)),
            play_scene(),
            text_round("Press Play in Omniverse."),
        ],
        "door_opens": [
            apply(*door_room()),
            motion(
                react(ROOM[0], "translate", [0, 0, 3], watch=ROOM[1], distance=2),
                animate(ROOM[1], "translate", (0, [0, -6, 0.25]), (3, [0, -1, 0.25]), (6, [0, -6, 0.25])),
            ),
            play_scene(8),
            text_round("The door opens."),
        ],
        "does_it_work": [
            play_scene(),
            text_round("Door_B stays shut: it reacts within 1.5, and the cart passes at 2.\nopen=2"),
        ],
        "both_boxes": [program(GATE_CODE), play_scene(), text_round("The gate waits for both boxes.")],
    }


def written(folder: Path) -> list[str]:
    """The text of every JSON file under ``folder``."""
    return [path.read_text(encoding="utf-8") for path in folder.glob("**/*.json")]


async def play(scenario_id: str, model: Rounds | FakeProvider) -> ScenarioResult:
    """Run a scenario file with a scripted model."""
    (scenario,) = load_scenarios([scenario_id])
    return await run_scenario(
        scenario,
        repeat=1,
        model="scripted",
        config=LOCAL,
        adapter=factory_for(model if isinstance(model, FakeProvider) else FakeProvider(*model)),
        budget=CostBudget(FREE, math.inf),
    )
