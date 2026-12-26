# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``add_scene_script``: the user sees all the code, what they approved is what runs, and the model learns
whether it works.

What it does to a real stage, behind the gate of a window too, is in ``tests/v2/scene/test_motion_tools.py``,
and what the player gives to a program is in the tests of the player.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

import pytest

from orlandodorival.lm_chat.domain import (
    JsonObject,
    SceneApplyError,
    SceneUnavailableError,
    ToolArgumentError,
    ToolEffect,
    ToolExecutionError,
)
from orlandodorival.lm_chat.domain.scene import MAX_SCRIPT_CHARS, ProgramTrial, SetScript
from orlandodorival.lm_chat.tools.scene_script import AddSceneScriptTool, program_preview

from .fake_scene import FakeScene

PATH = "/World/Logic/Door"
OPENS = """\
def update(time, dt):
    near = scene.distance('/World/Ball', '/World/Door') < 5
    scene.set('/World/Door', 'translate', (0, 0, 3) if near else (0, 0, 0))
"""
NOTHING = "def update(time, dt):\n    pass\n"
KEPT = f"the program is in the scene at {PATH}, as one undo step."


class Trying(FakeScene):
    """A scene in which each program ends as ``trial`` says."""

    def __init__(self, trial: ProgramTrial | None = None) -> None:
        super().__init__()
        self.trial = trial
        self.tried: list[str] = []

    def try_program(self, path: str) -> ProgramTrial | None:
        self.tried.append(path)
        return self.trial


def nobody(_code: str) -> None:
    """For a test in which it does not matter that the user approved the code."""


def call(code: str = OPENS, path: str = PATH) -> JsonObject:
    return {"path": path, "code": code}


# --------------------------------------------------------------------------- what the user approves


def test_every_call_asks_as_any_other_code() -> None:
    spec = AddSceneScriptTool(FakeScene(), nobody).spec
    assert (spec.name, spec.effect, spec.on_stage) == ("add_scene_script", ToolEffect.EXTERNAL, True)
    assert spec.parameters()["required"] == ["path", "code"]


def test_the_preview_has_all_of_the_code_and_says_when_it_runs() -> None:
    code = "\n".join(f"x{number} = {number}" for number in range(3000)) + "\n" + OPENS
    lines = AddSceneScriptTool(FakeScene(), nobody).preview(call(code)).split("\n")
    assert lines[0] == (
        f"A program of the scene, at {PATH}. It is tried for one second now, and it runs each time the scene "
        "plays, with the full rights of the Kit process (not sandboxed):"
    )
    assert "\n".join(lines[1:-1]) == code
    assert lines[-1] == "Lint: no warnings (this does not mean the code is safe)."


def test_a_program_that_came_with_a_scene_is_not_tried_first() -> None:
    title = program_preview(PATH, OPENS, "Other").split("\n")[0]
    assert title == (
        f"A program of the scene, at {PATH}. It runs each time the scene plays, with the full rights of the "
        "Other process (not sandboxed):"
    )


def test_hidden_characters_are_escapes_and_risky_code_has_a_warning() -> None:
    hidden = "\N{RIGHT-TO-LEFT OVERRIDE}"
    code = f"import subprocess\ndef update(time, dt):\n    x = 'a{hidden}b'\r    while True:\n        pass\n"
    path = f"/World/a{hidden}b"
    text = AddSceneScriptTool(FakeScene(), nobody, "LM-Chat").preview(call(code, path))
    assert hidden not in text
    assert "/World/a\\u202eb" in text
    assert "    x = 'a\\u202eb'\\u000d    while True:" in text  # Python ends a line at a lone carriage return
    warnings = text.partition("Lint warnings (a usability check, not a safety guarantee):\n")[2]
    assert "- line 1: imports subprocess" in warnings
    assert "- line 4: 'while True' without 'break' blocks LM-Chat's main thread forever" in warnings
    assert "- line 3: hidden characters \\u202e, \\u000d" in warnings


@pytest.mark.parametrize(
    ("arguments", "text"),
    [
        ({"code": OPENS}, "add_scene_script: 'path' must be a non-empty string"),
        ({"path": PATH}, "add_scene_script: 'code' must be a non-empty string"),
        (call("  \n"), "add_scene_script: the code is empty"),
        (call("x\0"), "add_scene_script: the code has a NUL character"),
        (
            call("#" * (MAX_SCRIPT_CHARS + 1)),
            f"add_scene_script: the code is longer than {MAX_SCRIPT_CHARS} characters",
        ),
        (call(path="Door"), "add_scene_script: not an absolute prim path: 'Door'"),
        ({**call(), "name": "Door"}, "add_scene_script: unknown field(s) name"),
        ({**call(), "<tag>": 1}, 'add_scene_script: unknown field(s) "\\u003ctag>"'),
    ],
)
async def test_a_wrong_call_is_refused_before_anybody_is_asked(arguments: JsonObject, text: str) -> None:
    scene = Trying()
    tool = AddSceneScriptTool(scene, nobody)
    with pytest.raises(ToolArgumentError) as shown:
        tool.preview(arguments)
    with pytest.raises(ToolArgumentError) as ran:
        await tool.run(arguments)
    assert str(shown.value) == str(ran.value) == text
    assert scene.applied == []


# --------------------------------------------------------------------------- what the model reads


@pytest.mark.parametrize(
    ("trial", "lines"),
    [
        (None, ["It was not tried: it runs in Omniverse, while the scene plays."]),
        (
            ProgramTrial("line 2: NameError: name 'x' is not defined", ("/World/Door.xformOp:translate",)),
            [
                "It FAILED when it was tried: line 2: NameError: name 'x' is not defined",
                "It does not work yet. Fix the code and send all of it again with the same path.",
            ],
        ),
        (
            ProgramTrial("", ("/World/Door.xformOp:translate",)),
            ["Tried for one second, it changed /World/Door.xformOp:translate"],
        ),
        (
            ProgramTrial("", tuple(f"/P{number}.x" for number in range(15))),
            [
                "Tried for one second, it changed "
                + ", ".join(f"/P{number}.x" for number in range(12))
                + " and 3 more"
            ],
        ),
        (
            ProgramTrial("", (), "1\n2\n"),
            [
                "Tried for one second, it ran without an error and left everything as it was. That is right "
                "only if it waits for something.",
                "It printed:",
                "1",
                "2",
                "",
            ],
        ),
    ],
    ids=["not_here", "failed", "changed", "many", "nothing"],
)
async def test_the_result_says_whether_it_works(trial: ProgramTrial | None, lines: list[str]) -> None:
    scene = Trying(trial)
    text = await AddSceneScriptTool(scene, nobody).run(call())
    assert text.split("\n") == [KEPT, *lines]
    assert scene.applied == [(SetScript(PATH, OPENS),)]
    assert scene.tried == [PATH]


async def test_a_program_that_cannot_be_kept_is_neither_approved_nor_tried() -> None:
    approved: list[str] = []
    for error, text in (
        (SceneUnavailableError("closed"), "no USD stage is available: closed"),
        (
            SceneApplyError(0, "a prim already exists", rolled_back=True),
            f"op #0 (add_scene_script: keep a program of 3 line(s) at {PATH}) failed: a prim already exists; "
            "the ops before it were rolled back, so the stage is unchanged",
        ),
    ):
        scene = Trying()
        scene.fail_with = error
        with pytest.raises(ToolExecutionError) as info:
            await AddSceneScriptTool(scene, approved.append).run(call())
        assert str(info.value) == text
        assert (approved, scene.tried) == ([], [])


async def test_a_host_can_stop_a_program_that_does_not_end() -> None:
    log: list[str] = []

    @contextmanager
    def trying() -> Generator[None]:
        log.append("begin")
        yield
        log.append("end")

    class Scene(Trying):
        def try_program(self, path: str) -> ProgramTrial | None:
            log.append("try")
            return super().try_program(path)

    await AddSceneScriptTool(Scene(), log.append, trying=trying).run(call(NOTHING))
    assert log == [NOTHING, "begin", "try", "end"]  # what was approved is noted before it runs
