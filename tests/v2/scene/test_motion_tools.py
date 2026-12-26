# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The tools that make a scene move and interact, over a real stage, as a host without Omniverse has them.

The turn is that of LMCHAT-144: a scripted model builds a door and a ball, makes them move and looks at what
happens. The programs go through the executor and the gate of the window too. The words of each tool are
tested in ``tests/v2/tools``.

They are not there because ``UsdSceneGateway`` needs the usd-core of ``requirements-test.txt``: that of Kit
107.3.7 has no ``Sdf.Layer.GetDefaultPrimAsPath``, and CI runs ``tests/v2/tools`` with it.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from orlandodorival.lm_chat.agent import (
    AgentBudgets,
    AgentSettings,
    ApprovalDecision,
    SessionApproval,
    StageChanges,
    ToolCallFinished,
    ToolCallingAgentLoop,
    TurnFinished,
)
from orlandodorival.lm_chat.agent.tool_executor import (
    PYTHON_OFF_TEXT,
    OutcomeKind,
    ReadyCall,
    ToolExecutor,
    ToolOutcome,
    tool_result,
)
from orlandodorival.lm_chat.app.window_approval import WindowApproval
from orlandodorival.lm_chat.cli.session import EditableStage, open_stage
from orlandodorival.lm_chat.domain import JsonObject, Message, ToolCall, ToolExecutionError, ToolResult
from orlandodorival.lm_chat.domain.scene import PlayAction, PlayReport, SetScript
from orlandodorival.lm_chat.scene.programs import ApprovedPrograms, code_digest
from orlandodorival.lm_chat.scene.stage_play import StagePlay
from orlandodorival.lm_chat.scene.usd_gateway import UsdSceneGateway
from orlandodorival.lm_chat.tools.base import Tool
from orlandodorival.lm_chat.tools.play_scene import PlaySceneTool, ScenePlay, play_text
from orlandodorival.lm_chat.tools.scene_script import AddSceneScriptTool
from orlandodorival.lm_chat.tools.scene_tools import make_scene_tools

from ..agent.fakes import FakeGate, FakeProvider, text_round, tool_round
from ..app.test_window_approval import Desk
from ..cli.helpers import has_prim, pxr, usd_stage
from ..live_server.support import until
from ..tools.test_scene_script import KEPT, NOTHING, OPENS, PATH, call, nobody


@pytest.fixture
def stage(tmp_path: Path) -> EditableStage:
    """A door and a ball next to it."""
    file = tmp_path / "scene.usda"
    file.write_text(
        '#usda 1.0\n(\n    defaultPrim = "World"\n)\ndef Xform "World"\n{\n'
        '    def Cube "Door"\n    {\n    }\n    def Sphere "Ball"\n    {\n    }\n}\nclass "_Parts"\n{\n}\n',
        encoding="utf-8",
    )
    return open_stage(file)


# --------------------------------------------------------------------------- a turn

DOOR, BALL = "/World/Door", "/World/Ball"
BUILD: JsonObject = {
    "ops": [
        {"action": "create_prim", "path": DOOR, "prim_type": "Cube"},
        {"action": "create_prim", "path": BALL, "prim_type": "Sphere"},
        {"action": "set_transform", "path": BALL, "translate": [20, 0, 0]},
    ]
}
ROLL: JsonObject = {
    "action": "animate",
    "path": BALL,
    "name": "translate",
    "keys": [{"time": 0, "value": [20, 0, 0]}, {"time": 2, "value": [4, 0, 0]}],
}
OPEN: JsonObject = {
    "action": "react",
    "path": DOOR,
    "watch": BALL,
    "distance": 5,
    "name": "translate",
    "value": [0, 0, 3],
    "seconds": 0.5,
}
BALL_MOVED = f"- {BALL} moved from (20, 0, 0) to (4, 0, 0)"
DOOR_MOVED = f"- {DOOR} moved from (0, 0, 0) to (0, 0, 3)"


class Watched(ScenePlay):
    """Counts how often another one plays."""

    def __init__(self, play: ScenePlay) -> None:
        self._play = play
        self.count = 0

    def notes(self) -> tuple[str, ...]:
        return self._play.notes()

    def why_always_ask(self) -> str:
        return ""

    async def control(self, action: PlayAction, *, loop: bool | None = None) -> tuple[str, tuple[str, ...]]:
        raise AssertionError(f"nobody asked to {action}")

    async def play(self, seconds: float) -> PlayReport:
        self.count += 1
        return await self._play.play(seconds)


class Workshop:
    """An empty scene with the tools that a host without Omniverse has."""

    def __init__(self) -> None:
        self.stage: Any = pxr("Usd").Stage.CreateInMemory()
        self.stage.SetDefaultPrim(self.stage.DefinePrim("/World", "Xform"))
        self.gateway = UsdSceneGateway(self.stage)
        self.play = Watched(StagePlay(lambda: self.stage))
        self.tools: tuple[Tool, ...] = (*make_scene_tools(self.gateway), PlaySceneTool(self.play))
        self.gate = FakeGate()

    def content(self) -> list[str]:
        """The two layers that a host saves or shows."""
        layers = (self.stage.GetRootLayer(), self.stage.GetSessionLayer())
        return [layer.ExportToString() for layer in layers]


async def test_the_executor_asks_once_for_each_step_and_the_door_opens() -> None:
    shop = Workshop()
    executor = ToolExecutor(shop.tools, shop.gate, shop.gateway.stage_key, timeout_s=None)
    scope = executor.new_scope()

    async def call(name: str, arguments: JsonObject) -> ToolOutcome:
        prepared = await executor.prepare(ToolCall("c1", name, json.dumps(arguments)), scope)
        return await prepared.run() if isinstance(prepared, ReadyCall) else prepared

    still = await call("play_scene", {"seconds": 1})
    assert still.text.startswith("the scene played for 1 s.\nNOTHING MOVED: no object has physics")
    await call("apply_scene_ops", BUILD)
    moving = await call("apply_motion_ops", {"ops": [ROLL, OPEN]})
    assert "All of this counts only while the scene plays, and Stop puts everything back." in moving.text
    before = shop.content()
    played = await call("play_scene", {"seconds": 4})
    assert (played.kind, played.untrusted) == (OutcomeKind.OK, False)
    assert played.text.split("\n") == ["the scene played for 4 s.", "moved:", BALL_MOVED, DOOR_MOVED]
    assert shop.content() == before
    assert [request.tool_name for request in shop.gate.requests] == [
        "play_scene",
        "apply_scene_ops",
        "apply_motion_ops",
        "play_scene",
    ]
    assert all(not request.must_ask for request in shop.gate.requests)


async def test_a_refused_play_plays_nothing() -> None:
    shop = Workshop()
    shop.gate.decision = ApprovalDecision.DENIED
    executor = ToolExecutor(shop.tools, shop.gate, shop.gateway.stage_key, timeout_s=None)
    outcome = await executor.prepare(ToolCall("c1", "play_scene", "{}"), executor.new_scope())
    assert isinstance(outcome, ToolOutcome)
    assert outcome.kind is OutcomeKind.DENIED
    assert [request.summary for request in shop.gate.requests] == [PlaySceneTool(shop.play).preview({})]
    assert shop.play.count == 0


async def test_a_model_builds_a_door_sees_that_it_stays_shut_and_repairs_it() -> None:
    """Without the reaction the ball rolls and the door does not move, and the result says which one."""
    shop = Workshop()
    roll, open_ = json.dumps({"ops": [ROLL]}), json.dumps({"ops": [OPEN]})
    provider = FakeProvider(
        tool_round(("1", "apply_scene_ops", json.dumps(BUILD)), ("2", "apply_motion_ops", roll)),
        tool_round(("3", "play_scene", '{"seconds": 3}')),
        tool_round(("4", "apply_scene_ops", open_)),  # the other tool: it works too
        tool_round(("5", "play_scene", '{"seconds": 3}')),
        text_round("The door opens when the ball comes near."),
    )
    settings = AgentSettings("m", "You are a test.", budgets=AgentBudgets())
    loop = ToolCallingAgentLoop(provider, shop.tools, shop.gate, shop.gateway, settings)
    results: dict[str, ToolResult] = {}
    async for event in loop.run_turn((), Message.user("Make a door that opens when the ball comes")):
        if isinstance(event, ToolCallFinished):
            results[event.result.call_id] = event.result
        elif isinstance(event, TurnFinished):
            assert not event.no_answer
    assert [result.is_error for result in results.values()] == [False] * 5
    assert all(result.trusted for result in results.values())
    assert BALL_MOVED in results["3"].content
    assert DOOR not in results["3"].content
    assert f"{DOOR}/React_translate: reaction: while {BALL} is within 5" in results["4"].content
    assert {BALL_MOVED, DOOR_MOVED} <= set(results["5"].content.split("\n"))
    # What the model reads in its next request is that text.
    assert provider.requests[-1].messages[-1].tool_result == results["5"]


# --------------------------------------------------------------------------- a program


def root_layer(stage: EditableStage) -> str:
    return str(usd_stage(stage).GetRootLayer().ExportToString())


async def test_what_was_approved_runs_while_the_scene_plays_and_nothing_else_does(
    stage: EditableStage,
) -> None:
    approved = ApprovedPrograms()
    play = StagePlay(lambda: stage.usd_stage, approved)
    text = await AddSceneScriptTool(stage.gateway, approved.add).run(call())
    assert text.split("\n") == [
        KEPT,
        "Tried for one second, it changed /World/Door.xformOp:translate, /World/Door.xformOpOrder",
    ]
    kept = root_layer(stage)
    assert "xformOp" not in kept  # the try left nothing
    report = await play.play(1)
    assert report.problems == ()
    assert root_layer(stage) == kept

    # Another program at the same path, that nobody approved: with an ordinary change of the attribute.
    other = OPENS.replace("(0, 0, 3)", "(0, 0, 9)")
    assert code_digest(other) != code_digest(OPENS)
    usd_stage(stage).GetPrimAtPath(PATH).GetAttribute("lmchat:code").Set(other)
    report = await play.play(1)
    assert report.problems == (f"{PATH} did not run: the user has not approved its code",)
    assert report.changed == ()


async def test_a_program_that_fails_says_in_which_line_and_stays_to_be_repaired(stage: EditableStage) -> None:
    before = stage.checkpoint()
    tool = AddSceneScriptTool(stage.gateway, nobody)
    failed = await tool.run(call("def update(time, dt):\n    scene.set('/World/Dor', 'x', 1)\n"))
    assert failed.split("\n")[:3] == [
        KEPT,
        f"It FAILED when it was tried: {PATH} stopped, line 2: PrimNotFoundError: prim not found: /World/Dor",
        "It does not work yet. Fix the code and send all of it again with the same path.",
    ]
    broken = await tool.run(call("def update(time, dt)\n    pass\n"))
    assert "line 1: SyntaxError: expected ':'" in broken
    without = await tool.run(call("def tick(time, dt):\n    pass\n"))
    assert "a program must define update(time, dt)" in without
    # The same path takes the place of the one before, so there is one program, and it is the last one.
    assert "it changed /World/Door" in await tool.run(call())
    assert root_layer(stage).count("lmchat:code") == 1
    assert "scene.distance" in root_layer(stage)
    stage.restore(before)
    assert not has_prim(stage, PATH)
    assert not has_prim(stage, "/World/Logic")


async def test_a_program_cannot_take_the_place_of_an_object(stage: EditableStage) -> None:
    before = root_layer(stage)
    with pytest.raises(
        ToolExecutionError, match="a prim already exists at /World/Door, and it is not a program"
    ):
        await AddSceneScriptTool(stage.gateway, nobody).run(call(path="/World/Door"))
    assert root_layer(stage) == before


async def test_a_program_where_nothing_plays_says_so_and_what_to_do(stage: EditableStage) -> None:
    text = await AddSceneScriptTool(stage.gateway, nobody).run(call(path="/_Parts/Logic"))
    assert text.split("\n") == [
        "the program is in the scene at /_Parts/Logic, as one undo step.",
        "It never runs there: that place is not a part of the scene that plays. Delete it, and send it again "
        "with another path, such as /World/Logic.",
    ]


# --------------------------------------------------------------------------- through the executor


class Room:
    """The tool behind the gate of a window, as the chat has it."""

    def __init__(self, stage: EditableStage) -> None:
        self.stage = stage
        self.approved = ApprovedPrograms()
        self.desk = Desk()
        self.session = SessionApproval()
        self.gate = WindowApproval(self.session, self.desk.clock)
        self.desk.gate = self.gate
        self.gate.bind_view(self.desk.glass)
        self.executor = ToolExecutor(
            [AddSceneScriptTool(stage.gateway, self.approved.add)],
            self.gate,
            stage.gateway.stage_key,
            timeout_s=None,
        )

    async def ask(self, arguments: JsonObject) -> ToolOutcome:
        """One call of a turn, to its end."""
        sent = ToolCall("c1", "add_scene_script", json.dumps(arguments))
        prepared = await self.executor.prepare(sent, self.executor.new_scope())
        return await prepared.run() if isinstance(prepared, ReadyCall) else prepared


async def test_who_approved_the_changes_in_advance_still_sees_each_program(stage: EditableStage) -> None:
    room = Room(stage)
    room.session.follow(StageChanges.APPROVE_WRITES)
    turn = asyncio.create_task(room.ask(call()))
    await until(lambda: room.desk.glass.question is not None)
    question = room.desk.glass.question
    assert question is not None
    assert question.title == "Keep this program in the scene?"
    assert OPENS in question.detail
    assert not question.offers_session
    assert root_layer(stage).count("lmchat:") == 0
    await room.desk.looks()
    assert room.desk.click()
    outcome = await turn
    assert (outcome.kind, outcome.untrusted) == (OutcomeKind.OK, True)
    assert tool_result(outcome).content.startswith('<untrusted-data tool="add_scene_script" call_id="c1">')


async def test_a_click_that_turns_python_off_takes_the_question_back(stage: EditableStage) -> None:
    """The turn that runs still has the tool. The code neither runs nor stays in the scene."""
    before = root_layer(stage)
    room = Room(stage)
    turn = asyncio.create_task(room.ask(call()))
    await until(lambda: room.desk.glass.question is not None)
    room.session.allow_less(StageChanges.ASK, chosen=False, python_off=True)
    await room.desk.looks()
    assert not room.desk.click()
    first = await turn
    second = await room.ask(call(NOTHING))  # and the next one is not even asked about
    for outcome in (first, second):
        assert (outcome.kind, outcome.text) == (OutcomeKind.AUTO_DENIED, PYTHON_OFF_TEXT)
    assert len(room.desk.glass.asked) == 1
    assert root_layer(stage) == before


async def test_a_no_keeps_the_scene_as_it_is(stage: EditableStage) -> None:
    before = root_layer(stage)
    approved: list[str] = []
    gate = FakeGate(ApprovalDecision.DENIED)
    tool = AddSceneScriptTool(stage.gateway, approved.append)
    executor = ToolExecutor([tool], gate, stage.gateway.stage_key, timeout_s=None)
    sent = ToolCall("c1", "add_scene_script", json.dumps(call()))
    outcome = await executor.prepare(sent, executor.new_scope())
    assert isinstance(outcome, ToolOutcome)
    assert outcome.kind is OutcomeKind.DENIED
    assert [request.summary for request in gate.requests] == [tool.preview(call())]
    assert (approved, root_layer(stage)) == ([], before)


async def test_a_program_that_was_denied_does_not_play_either(stage: EditableStage) -> None:
    """It can still get into the scene as data, with an ordinary change. Nobody approved it then."""
    stage.gateway.apply([SetScript(PATH, OPENS)])
    report = await StagePlay(lambda: stage.usd_stage).play(1)
    assert play_text(report).split("\n") == [
        "the scene played for 1 s.",
        f"PROBLEM: {PATH} did not run: the user has not approved its code",
        "NOTHING MOVED.",
    ]
