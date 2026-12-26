# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The operations that make a scene move, in a batch of ``UsdSceneGateway`` (LMCHAT-140).

The command line and the evaluations use this gateway. It needs a newer USD than Kit 107.3.7 has; how the
operations are written is tested in the other files, which run there too.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Callable

import pytest

from orlandodorival.lm_chat.domain import SceneApplyError
from orlandodorival.lm_chat.domain.scene import (
    AddJoint,
    Animate,
    BindMaterial,
    CreatePrim,
    DeletePrims,
    GroupPrims,
    JointKind,
    MovePrim,
    PhysicsBody,
    React,
    SceneOp,
    SetAttribute,
    SetPhysics,
    SetScript,
    SetTransform,
)

from .conftest import UsdApi
from .motion_helpers import Stage, layer_texts

CUBE, SPHERE, DOOR = "/World/Cube", "/World/Sphere", "/World/Door"
DYNAMIC, STATIC, KINEMATIC, NONE = PhysicsBody
UP = ((0, 0, 0), (0, 3, 0))
PROGRAM = f"def update(time, dt): scene.set('{CUBE}', 'size', 1 + time)"
SCENE: tuple[SceneOp, ...] = (
    CreatePrim(DOOR, "Cube"),
    SetPhysics("/World/Cube", STATIC, friction=0.5),
    SetPhysics(SPHERE, DYNAMIC, 2, 0.1, 0.9),
    SetPhysics(DOOR, KINEMATIC),
    Animate(DOOR, "translate", (0, 1), UP),
    AddJoint("/World/Joints/Pin", JointKind.HINGE, SPHERE, CUBE, lower=0),
    React(CUBE, SPHERE, 3, "primvars:displayColor", (0, 1, 0), near=DOOR),
    SetScript("/World/Logic/Program", PROGRAM),
)


@pytest.fixture
def stage(usd: UsdApi) -> Stage:
    return usd.new_world()


def test_a_batch_makes_a_scene_that_moves_and_says_what_is_ready(usd: UsdApi, stage: Stage) -> None:
    result = usd.gateway.UsdSceneGateway(stage).apply(SCENE)
    assert result.applied == len(SCENE)
    assert result.created_paths == (
        DOOR,
        "/World/Joints/Pin",
        f"{CUBE}/React_primvars_displayColor",
        "/World/Logic/Program",
    )
    inside, warning = result.motion_warnings  # everything in this scene is at the same place
    assert inside.startswith(f"these start inside something, and the simulation throws them out: {SPHERE} (")
    assert warning.startswith(
        f"{CUBE}/React_primvars_displayColor: {SPHERE} is only 0 from {DOOR} at the start"
    )
    assert [line.partition(": ")[0] for line in result.motion] == [
        CUBE,
        SPHERE,
        DOOR,
        *result.created_paths[1:],
    ]
    detail = usd.gateway.UsdSceneGateway(stage).describe_prim(SPHERE)
    assert detail.motion == (
        "physics: dynamic body, 1 shape(s) collide, mass 2 kg, friction 0.1, bounce 0.9",
    )


def test_a_batch_that_fails_leaves_nothing_and_says_which_operation(usd: UsdApi, stage: Stage) -> None:
    before = layer_texts(stage)
    gateway = usd.gateway.UsdSceneGateway(stage)
    for bad, reason in (
        (Animate("/World/No", "translate", (0, 1), UP), "/World/No"),
        (Animate(SPHERE, "translate", (0, 1), UP), "is a dynamic body"),
        (React(DOOR, DOOR, 1, "size", 1, near="/World/Looks"), "/World/Looks is not an object with a place"),
    ):
        with pytest.raises(SceneApplyError, match=reason) as failure:
            gateway.apply((*SCENE, bad))
        assert (failure.value.failed_index, failure.value.rolled_back) == (len(SCENE), True)
        assert layer_texts(stage) == before


def test_a_batch_is_one_step_to_undo(usd: UsdApi, stage: Stage, caplog: pytest.LogCaptureFixture) -> None:
    layers = pytest.importorskip("orlandodorival.lm_chat.scene.layer_history")
    history = layers.LayerHistory(stage.GetRootLayer())
    gateway = usd.gateway.UsdSceneGateway(stage, history)
    texts, versions = [layer_texts(stage)], [history.version()]
    white = React(CUBE, SPHERE, 1, "primvars:displayColor", (1, 1, 1))
    batches: tuple[tuple[SceneOp, ...], ...] = (
        SCENE,
        (SetPhysics(SPHERE, NONE), Animate(DOOR, "translate", (), ()), SetPhysics(CUBE, DYNAMIC)),
        (SetScript("/World/Logic/Program", PROGRAM), white),
    )
    with caplog.at_level(logging.INFO):
        for batch in batches:
            gateway.apply(batch)
            texts.append(layer_texts(stage))
            versions.append(history.version())
    assert "changed more than it says" not in caplog.text
    assert [version.patch.whole for version in versions[:-1]] == [False] * len(batches)
    for number in (2, 1, 0, 3, 0, 2):
        history.restore(versions[number])
        assert layer_texts(stage) == texts[number]


def random_op(dice: random.Random, paths: list[str]) -> SceneOp:
    """Any operation, on prims that may have been changed by the ones before."""
    path, other = dice.sample([path for path in paths if path != "/World"], 2)
    number = dice.randint(1, 9)
    place = (dice.uniform(-5, 5), 0.0, float(number))
    makers: list[Callable[[], SceneOp]] = [
        lambda: CreatePrim(f"{path}/New{number}", dice.choice(["Cube", "Xform", "Mesh"])),
        lambda: CreatePrim(f"/World/New{number}", dice.choice(["Cube", "Sphere", "Xform"])),
        lambda: DeletePrims((path,)),
        lambda: SetTransform(path, place, None, (1, 1, number)),
        lambda: SetAttribute(path, "visibility", "invisible"),
        lambda: BindMaterial(path, "/World/Looks/Red"),
        lambda: GroupPrims((path, other)),
        lambda: MovePrim(path, f"/World/Moved{number}"),
        lambda: Animate(path, dice.choice(["translate", "scale"]), (0, number), ((0, 0, 0), place)),
        lambda: Animate(path, "rotate_xyz_deg", (0, 20 * number), ((0, 0, 0), place)),
        lambda: Animate(path, "translate", (), ()),
        lambda: SetPhysics(path, DYNAMIC, dice.choice([None, 2]), dice.choice([None, 0.5])),
        lambda: SetPhysics(path, dice.choice([STATIC, KINEMATIC]), bounce=dice.choice([None, 0.5])),
        lambda: SetPhysics(path, NONE),
        lambda: AddJoint(f"/World/J{number % 3}", dice.choice(list(JointKind)), path, other),
        lambda: AddJoint(f"/World/J{number % 3}", JointKind.HINGE, path, motor_speed=number),
        lambda: React(path, other, number, dice.choice(["scale", "translate"]), place),
        lambda: React(path, other, number, "visibility", "invisible", near="/World"),
        lambda: SetScript(f"/World/P{number % 3}", f"def update(time, dt): print({number})"),
    ]
    return dice.choice(makers)()


@pytest.mark.parametrize("seed", range(12))
def test_any_batch_says_all_the_places_that_it_changes(
    usd: UsdApi, seed: int, caplog: pytest.LogCaptureFixture
) -> None:
    """Else undo keeps a copy of the whole layer, which is slow for a large scene."""
    layers = pytest.importorskip("orlandodorival.lm_chat.scene.layer_history")
    dice, stage = random.Random(seed), usd.new_world()  # noqa: S311 - the same operations each time
    history = layers.LayerHistory(stage.GetRootLayer())
    gateway = usd.gateway.UsdSceneGateway(stage, history)
    texts, versions = [layer_texts(stage)], [history.version()]
    kinds: set[str] = set()
    with caplog.at_level(logging.INFO):
        for _ in range(120):
            paths = sorted({"/World/A", "/World/B"} | {str(prim.GetPath()) for prim in stage.Traverse()})
            ops = [random_op(dice, paths) for _ in range(dice.choice([1, 1, 2, 3]))]
            try:
                gateway.apply(ops)
            except SceneApplyError as failure:
                assert failure.rolled_back
                assert layer_texts(stage) == texts[-1]
                continue
            kinds |= {type(op).__name__ for op in ops}
            texts.append(layer_texts(stage))
            versions.append(history.version())
    assert "changed more than it says" not in caplog.text
    assert len(kinds) > 6
    for number in dice.sample(range(len(versions)), 8):
        history.restore(versions[number])
        assert layer_texts(stage) == texts[number]


def test_a_program_can_be_tried(usd: UsdApi, stage: Stage) -> None:
    gateway = usd.gateway.UsdSceneGateway(stage)
    gateway.apply((SetScript("/World/P", PROGRAM),))
    trial = gateway.try_program("/World/P")
    assert (trial.fault, trial.changed) == ("", (f"{CUBE}.size",))
    assert stage.GetAttributeAtPath(f"{CUBE}.size").Get() == 2
