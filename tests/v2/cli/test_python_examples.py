# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The examples in the description of ``run_python`` run as they are, with real usd-core (LMCHAT-138).

A model copies them, so one that does not work teaches it a mistake. Those that need Kit are only compiled
here: ``kit/tests/test_python_executor.py`` runs all four of them in Omniverse.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from orlandodorival.lm_chat.cli.python_executor import CLI_PYTHON_HOST, StagePythonExecutor
from orlandodorival.lm_chat.cli.session import EditableStage, open_stage
from orlandodorival.lm_chat.domain.scene import CreatePrim, SetTransform
from orlandodorival.lm_chat.tools.run_python import (
    ANIMATION_CODE,
    FRAME_CODE,
    KIT_HOST,
    PHYSICS_CODE,
    PHYSX_CODE,
    PythonHost,
    lint,
)

from .helpers import usd_stage

EXAMPLES = {
    "animation": ANIMATION_CODE,
    "physics": PHYSICS_CODE,
    "PhysX": PHYSX_CODE,
    "each frame": FRAME_CODE,
}
ONLY_IN_KIT = ("PhysX", "each frame")
FLOOR, BALL, DOOR = "/World/Floor", "/World/Ball", "/World/Door"
MAX_DESCRIPTION_CHARS = 2_000
"""Each request has the description, and a small model has little room."""


@pytest.fixture
def stage(tmp_path: Path) -> EditableStage:
    """The scene of the examples, made as the model makes it: with the operations of ``apply_scene_ops``."""
    file = tmp_path / "scene.usda"
    file.write_text('#usda 1.0\n(\n    defaultPrim = "World"\n)\ndef Xform "World"\n{\n}\n', encoding="utf-8")
    opened = open_stage(file)
    zero, one = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    opened.gateway.apply(
        (
            CreatePrim(FLOOR, "Cube"),
            CreatePrim(BALL, "Sphere"),
            CreatePrim(DOOR, "Cube"),
            SetTransform(FLOOR, zero, zero, (50.0, 0.1, 50.0)),
            SetTransform(BALL, (0.0, 5.0, 0.0), zero, one),
            SetTransform(DOOR, (3.0, 1.0, 0.0), zero, one),
        )
    )
    return opened


def _run(stage: EditableStage, code: str) -> Any:  # noqa: ANN401 - a pxr Usd.Stage
    """Run ``code`` as ``lmchat`` does, and return the stage after it."""
    outcome = StagePythonExecutor(stage).execute(code)
    assert (outcome.error, outcome.stdout) == (None, "")
    return usd_stage(stage)


def test_the_animation_turns_the_door(stage: EditableStage) -> None:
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
    once = _run(stage, ANIMATION_CODE + PHYSICS_CODE).GetRootLayer().ExportToString()
    assert _run(stage, PHYSICS_CODE + ANIMATION_CODE).GetRootLayer().ExportToString() == once


@pytest.mark.parametrize("name", EXAMPLES)
def test_each_example_is_code_and_its_warnings_are_known(name: str) -> None:
    code = EXAMPLES[name]
    compile(code, name, "exec")
    assert code.endswith("\n")  # what comes next in the description is on another line
    warnings = ("line 5: manager.set_extension_enabled_immediate() enables or disables a Kit extension",)
    assert lint(code) == (warnings if name == "PhysX" else ())


def test_kit_gets_the_four_examples_and_the_command_line_those_that_run_here() -> None:
    for name, code in EXAMPLES.items():
        assert f":\n{code}" in KIT_HOST.description, name
        assert (f":\n{code}" in CLI_PYTHON_HOST.description) is (name not in ONLY_IN_KIT), name
    assert "omni" not in CLI_PYTHON_HOST.description  # the name of what is not here


@pytest.mark.parametrize("host", [KIT_HOST, CLI_PYTHON_HOST], ids=["Kit", "command line"])
def test_the_description_stays_short(host: PythonHost) -> None:
    assert len(host.description) <= MAX_DESCRIPTION_CHARS
