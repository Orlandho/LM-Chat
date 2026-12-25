# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The examples in the description of ``run_python`` run as they are, with real usd-core (LMCHAT-138).

A model copies them, so one that does not work teaches it a mistake. Kit and the command line have the same
one for physics, and each its own for an animation. Those that need Kit are only compiled here:
``kit/tests/test_python_executor.py`` runs all four of Kit in Omniverse.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from orlandodorival.lm_chat.cli.python_executor import ANIMATION_CODE as CLI_ANIMATION_CODE
from orlandodorival.lm_chat.cli.python_executor import CLI_PYTHON_HOST, StagePythonExecutor
from orlandodorival.lm_chat.cli.session import EditableStage, open_stage
from orlandodorival.lm_chat.domain.scene import CreatePrim, SetTransform, Vec3
from orlandodorival.lm_chat.tools.run_python import (
    ANIMATION_CODE,
    FRAME_CODE,
    KIT_HOST,
    PHYSICS_CODE,
    PHYSX_CODE,
    PythonHost,
    lint,
)

from .helpers import pxr, usd_stage

KIT_EXAMPLES = {
    "animation": ANIMATION_CODE,
    "physics": PHYSICS_CODE,
    "PhysX": PHYSX_CODE,
    "each frame": FRAME_CODE,
}
CLI_EXAMPLES = {"animation of the command line": CLI_ANIMATION_CODE, "physics": PHYSICS_CODE}
EXAMPLES = KIT_EXAMPLES | CLI_EXAMPLES
FLOOR, BALL, DOOR = "/World/Floor", "/World/Ball", "/World/Door"
ZERO, ONE = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
PLACE = (3.0, 1.0, 0.0)
MAX_DESCRIPTION_CHARS = 2_000
"""Each request has the description, and a small model has little room."""


def _scene(folder: Path, *door: SetTransform) -> EditableStage:
    """The scene of the examples, made as the model makes it: with the operations of ``apply_scene_ops``."""
    file = folder / "scene.usda"
    file.write_text('#usda 1.0\n(\n    defaultPrim = "World"\n)\ndef Xform "World"\n{\n}\n', encoding="utf-8")
    opened = open_stage(file)
    opened.gateway.apply(
        (
            CreatePrim(FLOOR, "Cube"),
            CreatePrim(BALL, "Sphere"),
            CreatePrim(DOOR, "Cube"),
            SetTransform(FLOOR, ZERO, ZERO, (50.0, 0.1, 50.0)),
            SetTransform(BALL, (0.0, 5.0, 0.0), ZERO, ONE),
            *door,
        )
    )
    return opened


@pytest.fixture
def stage(tmp_path: Path) -> EditableStage:
    return _scene(tmp_path, SetTransform(DOOR, PLACE, ZERO, ONE))


def _run(stage: EditableStage, code: str) -> Any:  # noqa: ANN401 - a pxr Usd.Stage
    """Run ``code`` as ``lmchat`` does, and return the stage after it."""
    outcome = StagePythonExecutor(stage).execute(code)
    assert (outcome.error, outcome.stdout) == (None, "")
    return usd_stage(stage)


@pytest.mark.parametrize(
    ("door", "place", "scale"),
    [
        ((SetTransform(DOOR, PLACE, (0.0, 30.0, 0.0), (1.0, 2.0, 0.5)),), PLACE, (1.0, 2.0, 0.5)),
        ((SetTransform(DOOR, PLACE),), PLACE, ONE),
        ((), ZERO, ONE),
    ],
    ids=["position, rotation and scale", "only a position", "no transform"],
)
def test_the_animation_of_the_command_line_turns_a_door_with_or_without_a_rotation(
    tmp_path: Path, door: tuple[SetTransform, ...], place: Vec3, scale: Vec3
) -> None:
    """A model often gives only a position, and then the prim has no rotation yet."""
    after = _run(_scene(tmp_path, *door), CLI_ANIMATION_CODE)
    prim = after.GetPrimAtPath(DOOR)
    turn = prim.GetAttribute("xformOp:rotateXYZ")
    assert [tuple(turn.Get(time)) for time in (0, 24, 48)] == [(0, 0, 0), (0, 45, 0), (0, 90, 0)]
    assert turn.GetTimeSamples() == [0, 48]
    assert (after.GetTimeCodesPerSecond(), after.GetEndTimeCode()) == (24, 48)
    # What is drawn turns, and the door stays in its place and as big as it was.
    drawn = pxr("UsdGeom").Xformable(prim)
    wide, high, deep = scale
    for time, across, forward in ((0, (wide, 0, 0), (0, 0, deep)), (48, (0, 0, -wide), (deep, 0, 0))):
        matrix = drawn.GetLocalTransformation(time)
        assert tuple(matrix.ExtractTranslation()) == place
        assert tuple(matrix.TransformDir((1, 0, 0))) == pytest.approx(across)
        assert tuple(matrix.TransformDir((0, 1, 0))) == pytest.approx((0, high, 0))
        assert tuple(matrix.TransformDir((0, 0, 1))) == pytest.approx(forward)


def test_the_animation_of_kit_turns_a_door_that_has_a_rotation(stage: EditableStage) -> None:
    """Every prim that got a transform from ``apply_scene_ops`` has one in Kit."""
    after = _run(stage, ANIMATION_CODE)
    turn = after.GetPrimAtPath(DOOR).GetAttribute("xformOp:rotateXYZ")
    assert [tuple(turn.Get(time)) for time in (0, 24, 48)] == [(0, 0, 0), (0, 45, 0), (0, 90, 0)]
    assert turn.GetTimeSamples() == [0, 48]
    assert (after.GetTimeCodesPerSecond(), after.GetEndTimeCode()) == (24, 48)
    # It is an op of the prim, so it moves what is drawn, and the door stays in its place.
    assert "xformOp:rotateXYZ" in after.GetPrimAtPath(DOOR).GetAttribute("xformOpOrder").Get()
    assert tuple(after.GetPrimAtPath(DOOR).GetAttribute("xformOp:translate").Get(48)) == (3, 1, 0)


def test_the_physics_makes_the_ball_fall_on_the_floor(stage: EditableStage) -> None:
    after = _run(stage, PHYSICS_CODE)
    schemas = {path: set(after.GetPrimAtPath(path).GetAppliedSchemas()) for path in (FLOOR, BALL, DOOR)}
    assert schemas == {
        FLOOR: {"PhysicsCollisionAPI"},
        BALL: {"PhysicsCollisionAPI", "PhysicsRigidBodyAPI"},
        DOOR: set(),
    }
    assert after.GetPrimAtPath("/World/PhysicsScene").GetTypeName() == "PhysicsScene"


def test_both_run_one_after_the_other_and_again(stage: EditableStage) -> None:
    """A model asks for the same again, after a change of the user."""
    once = _run(stage, CLI_ANIMATION_CODE + PHYSICS_CODE).GetRootLayer().ExportToString()
    assert _run(stage, PHYSICS_CODE + CLI_ANIMATION_CODE).GetRootLayer().ExportToString() == once


@pytest.mark.parametrize("name", EXAMPLES)
def test_each_example_is_code_and_its_warnings_are_known(name: str) -> None:
    code = EXAMPLES[name]
    compile(code, name, "exec")
    assert code.endswith("\n")  # what comes next in the description is on another line
    warnings = ("line 5: manager.set_extension_enabled_immediate() enables or disables a Kit extension",)
    assert lint(code) == (warnings if name == "PhysX" else ())


def test_kit_gets_its_four_examples_and_the_command_line_those_that_run_here() -> None:
    for name, code in EXAMPLES.items():
        assert (f":\n{code}" in KIT_HOST.description) is (name in KIT_EXAMPLES), name
        assert (f":\n{code}" in CLI_PYTHON_HOST.description) is (name in CLI_EXAMPLES), name
    assert "omni" not in CLI_PYTHON_HOST.description  # the name of what is not here


@pytest.mark.parametrize("host", [KIT_HOST, CLI_PYTHON_HOST], ids=["Kit", "command line"])
def test_the_description_stays_short(host: PythonHost) -> None:
    assert len(host.description) <= MAX_DESCRIPTION_CHARS
