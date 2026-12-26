# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The logic of a scene while Omniverse plays it, and ``play_scene`` there (LMCHAT-143, LMCHAT-144).

``Omniverse`` is one that a test drives frame by frame. Its stages are real ones of USD. Its timeline does
what the documentation of ``omni.timeline`` says: what it is asked for counts from the next frame, and the
time is in seconds. Its engine moves one ball, as ``omni.physx`` moves bodies: it goes on when the timeline
starts again at its end, and Stop resets it. What only Kit can show is in ``kit/tests/test_playback.py``.

The scenes have 24 time codes per second, so that a mix of seconds and time codes shows.
"""

from __future__ import annotations

import asyncio
import builtins
import importlib
import logging
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import pytest

from orlandodorival.lm_chat.agent.approval import (
    ApprovalDecision,
    ApprovalGate,
    ApprovalRequest,
    SessionApproval,
    StageChanges,
)
from orlandodorival.lm_chat.agent.tool_executor import OutcomeKind, ReadyCall, ToolExecutor
from orlandodorival.lm_chat.app.window_approval import Sight, WindowApproval
from orlandodorival.lm_chat.domain.errors import SceneUnavailableError
from orlandodorival.lm_chat.domain.messages import ToolCall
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
from orlandodorival.lm_chat.domain.tools import ToolEffect
from orlandodorival.lm_chat.kit._physx import PhysxSimulation
from orlandodorival.lm_chat.kit._play_input import Keyboard, Selection, UserInput
from orlandodorival.lm_chat.kit._playback import (
    ENGINE_NAME,
    MAX_TOLD,
    Engine,
    Playback,
    PlayState,
    Simulation,
    Timeline,
)
from orlandodorival.lm_chat.scene.play_inputs import NOTHING, Awaited, PlayInputs
from orlandodorival.lm_chat.scene.scene_player import PoseOf
from orlandodorival.lm_chat.scene.usd_author import Authored
from orlandodorival.lm_chat.tools.play_scene import PlaySceneTool
from orlandodorival.lm_chat.tools.scene_ops import RUN_PROGRAM

from .app.test_window_approval import Glass
from .cli.helpers import pxr
from .live_server.support import PATIENCE, ManualClock, until

Gf, Sdf, Usd, UsdGeom, UsdPhysics = map(pxr, ("Gf", "Sdf", "Usd", "UsdGeom", "UsdPhysics"))
Moving = MotionOp | SetScript
Stage = Prim = Any
"""Those of ``Usd``; pxr has no stubs."""
_MOTION: Any = importlib.import_module("orlandodorival.lm_chat.scene.usd_motion")

APPROVED, DENIED = ApprovalDecision.APPROVED, ApprovalDecision.DENIED
FPS = 30  # frames that this Omniverse draws in a second of the scene
RATE = 24.0
FLOOR = 0.5
PYTHON_OFF = "Python is off in the settings of LM Chat"

DOOR, PERSON, BALL, LOGIC = "/World/Door", "/World/Person", "/World/Ball", "/World/Logic"
WALK = Animate(PERSON, "translate", (0.0, 2.0, 4.0, 6.0), ((-10, 0, 0), (0, 0, 0), (0, 0, 0), (-10, 0, 0)))
"""It is at the door from 2 to 4 seconds."""
OPEN = React(DOOR, PERSON, 2.0, "translate", (0, 3, 0), seconds=0.5)
FALL = SetPhysics(BALL, PhysicsBody.DYNAMIC)
LIFT = SetScript(LOGIC, f"def update(time, dt):\n    scene.set('{DOOR}', 'translate', (0, 5, 0))\n")


def make_stage(*ops: Moving, seconds: float = 10.0) -> Stage:
    stage = Usd.Stage.CreateInMemory()
    stage.SetTimeCodesPerSecond(RATE)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(seconds * RATE)
    UsdGeom.Xform.Define(stage, "/World")
    for path, place in ((DOOR, (0, 0, 0)), (PERSON, (-10, 0, 0)), (BALL, (5, 20, 0))):
        UsdGeom.XformCommonAPI(UsdGeom.Cube.Define(stage, path)).SetTranslate(place)
    write(stage, *ops)
    stage.SetEndTimeCode(seconds * RATE)  # the operations can have made it longer
    return stage


def write(stage: Stage, *ops: Moving) -> None:
    """As the Kit command ``LMChatAuthor`` does."""
    for op in ops:
        assert Authored(stage, _MOTION.plan_motion(stage, op)).fault == ""


def content(stage: Stage) -> tuple[str, str, int]:
    """All that the user has: what is saved, what is not, and how many layers are over it."""
    session = stage.GetSessionLayer()
    return stage.GetRootLayer().ExportToString(), session.ExportToString(), len(session.subLayerPaths)


class FakeTimeline(Timeline):
    """See the module docstring. ``asked`` is what counts from the next frame."""

    def __init__(self, omniverse: Omniverse) -> None:
        self._omniverse = omniverse
        self.time = 0.0
        self.does = PlayState.STOPPED
        self.looping = True
        self.asked: list[Callable[[], None]] = []
        self.fails = False

    def state(self) -> PlayState:
        if self.fails:
            raise RuntimeError("the timeline is gone")
        return self.does

    def seconds(self) -> float:
        return self.time

    def play(self) -> None:
        self.asked.append(lambda: self._become(PlayState.PLAYING))

    def pause(self) -> None:
        self.asked.append(lambda: self._become(PlayState.PAUSED))

    def stop(self) -> None:
        self.asked.append(lambda: self._become(PlayState.STOPPED))

    def to_start(self) -> None:
        self.asked.append(lambda: self.go_to(0.0))

    def go_to(self, seconds: float) -> None:
        self.time = seconds

    def loops(self) -> bool:
        return self.looping

    def set_loops(self, loops: bool, /) -> None:
        self.asked.append(lambda: setattr(self, "looping", loops))

    async def next_frame(self) -> None:
        await asyncio.sleep(0)  # here a turn can be stopped, as while Kit draws
        self._omniverse.frame()

    def _become(self, state: PlayState) -> None:
        if state is PlayState.STOPPED:
            self.time = 0.0
        self._omniverse.physics.on_change(self.does, state)
        self.does = state

    def advance(self, dt: float, end: float) -> None:
        self.time += dt
        if self.time > end:
            self.time = 0.0
            if not self.looping:
                self.does = PlayState.STOPPED


class FakePhysics(Simulation):
    """An engine for ``BALL``. It writes nothing to the stage, as with ``omni.physx.fabric``."""

    def __init__(self, omniverse: Omniverse, engine: Engine) -> None:
        self._omniverse = omniverse
        self.kind = engine
        self.starts = True  # when it is turned on
        self.attached = engine is Engine.ON  # to the stage that is open
        self.turned_on = 0
        self.ball: float | None = None  # its height while the simulation has it
        self._speed = 0.0
        self.runs = False

    def engine(self) -> Engine:
        return self.kind

    def turn_on(self) -> bool:
        self.turned_on += 1
        if self.starts:
            self.kind = Engine.ON
        return self.starts

    def is_running(self) -> bool:
        return self.runs

    @property
    def pose_of(self) -> PoseOf:
        return self._pose_of

    def _pose_of(self, prim: Prim) -> object:
        if self.ball is None or not self.runs or str(prim.GetPath()) != BALL:
            return None
        return Gf.Matrix4d().SetTranslate((5.0, self.ball, 0.0))

    def on_change(self, before: PlayState, after: PlayState) -> None:
        self.runs = after is PlayState.PLAYING and self.kind is Engine.ON and self.attached
        if after is PlayState.STOPPED:
            self.ball, self._speed = None, 0.0
        elif self.runs and before is PlayState.STOPPED:
            self.ball = 20.0

    def advance(self, dt: float) -> None:
        if self.runs and self.ball is not None:
            self._speed += 9.81 * dt
            self.ball = max(FLOOR, self.ball - self._speed * dt)


class FakeKeyboard(Keyboard):
    """``down`` are the keys that the user holds. ``writes``: in the window of LM Chat."""

    def __init__(self) -> None:
        self.down: set[str] = set()
        self.writes = False
        self.fails = False
        self.asked = 0

    def is_down(self, key: str) -> bool:
        self.asked += 1
        if self.fails:
            raise RuntimeError("no keyboard")
        return key in self.down

    def is_writing(self) -> bool:
        return self.writes


class FakeSelection(Selection):
    """What is selected. A click selects one prim."""

    def __init__(self) -> None:
        self.selected: list[str] = []

    def paths(self) -> Sequence[str]:
        return list(self.selected)

    def clear(self) -> None:
        self.selected = []


class Asked(ApprovalGate):
    """A user who answers when the test says so. The settings answer first, as in the window."""

    def __init__(self, session: SessionApproval) -> None:
        self.session = session
        self.requests: list[ApprovalRequest] = []
        self.open: list[asyncio.Future[ApprovalDecision]] = []

    async def request(self, request: ApprovalRequest) -> ApprovalDecision:
        if (decided := self.session.decide(request)) is not None:
            return decided
        answer: asyncio.Future[ApprovalDecision] = asyncio.get_running_loop().create_future()
        self.requests.append(request)
        self.open.append(answer)
        try:
            return await answer
        finally:
            self.open.remove(answer)

    async def answer(self, decision: ApprovalDecision) -> None:
        answer = self.open[0]
        answer.set_result(decision)
        await until(lambda: answer not in self.open)
        await asyncio.sleep(0)


class Omniverse:
    """See the module docstring. ``at`` has what happens before a frame, by its number."""

    def __init__(self, *ops: Moving, seconds: float = 10.0, engine: Engine = Engine.ON) -> None:
        self.stage: Stage | None = make_stage(*ops, seconds=seconds)
        self.key = 1
        self.seconds = seconds
        self.timeline = FakeTimeline(self)
        self.physics = FakePhysics(self, engine)
        self.session = SessionApproval(self.stage_key)
        self.gate = Asked(self.session)
        self.chat: list[str] = []
        self.no_python = ""
        self.clock = 0.0
        self.frame_costs = 1 / FPS  # seconds of the clock
        self.frames = 0
        self.at: dict[int, Callable[[], object]] = {}
        self.open_stage_fails = False
        self.keyboard, self.selection = FakeKeyboard(), FakeSelection()
        self.playback = self.make_playback(self.gate)

    def make_playback(self, gate: ApprovalGate | None) -> Playback:
        self.playback = Playback(
            self.timeline,
            self.physics,
            stage=self.get_stage,
            stage_key=self.stage_key,
            gate=gate,
            no_python=lambda: self.no_python,
            notify=self.chat.append,
            inputs=UserInput(lambda: self.keyboard, lambda: self.selection),
            clock=lambda: self.clock,
        )
        return self.playback

    def get_stage(self) -> object:
        if self.open_stage_fails:
            raise RuntimeError("no context")
        return self.stage

    def stage_key(self) -> object:
        return None if self.stage is None else self.key

    @property
    def now(self) -> Stage:
        assert self.stage is not None
        return self.stage

    def open(self, stage: Stage | None) -> None:
        self.stage = stage
        self.key += 1

    def frame(self) -> None:
        """What Kit does in one frame, in the order of its ``KitUpdateOrder.h``."""
        self.frames += 1
        self.at.pop(self.frames, lambda: None)()
        asked, self.timeline.asked = self.timeline.asked, []
        for change in asked:
            change()
        self.playback.tick()
        if self.timeline.does is PlayState.PLAYING:
            self.timeline.advance(1 / FPS, self.seconds)
            self.physics.advance(1 / FPS)
        self.physics.attached = self.physics.kind is Engine.ON  # one that is new sees the stage only now
        self.clock += self.frame_costs

    def run(self, seconds: float) -> None:
        for _ in range(round(seconds * FPS)):
            self.frame()

    def press_play(self) -> None:
        """The user does, and the logic of the scene starts. ``run`` goes on from second 0."""
        self.timeline.play()
        self.frame()

    def press_stop(self) -> None:
        self.timeline.stop()
        self.frame()

    def height(self, path: str) -> float:
        """How high ``path`` is on the stage at the moment that the timeline shows."""
        code = Usd.TimeCode(self.timeline.time * RATE)
        matrix = UsdGeom.Xformable(self.now.GetPrimAtPath(path)).ComputeLocalToWorldTransform(code)
        return float(matrix.ExtractTranslation()[1])

    async def play(self, seconds: float) -> PlayReport:
        async with asyncio.timeout(PATIENCE):
            return await self.playback.play(seconds)

    async def press(self, action: PlayAction, *, loop: bool | None = None) -> tuple[str, tuple[str, ...]]:
        """The model presses a button of the timeline."""
        async with asyncio.timeout(PATIENCE):
            return await self.playback.control(action, loop=loop)


def errors(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]


# --------------------------------------------------------------------------- the user presses Play


def test_a_door_opens_while_somebody_is_near_and_stop_puts_it_back() -> None:
    kit = Omniverse(WALK, OPEN)
    before = content(kit.now)
    kit.press_play()
    kit.run(1.0)
    assert kit.height(DOOR) == 0
    kit.run(2.0)  # it is the second 3
    assert kit.height(DOOR) == pytest.approx(3)
    kit.run(2.5)
    assert kit.height(DOOR) == 0
    kit.run(6.5)  # the second 2 of the next round: at 24 codes per second, the person is there again
    assert kit.timeline.time == pytest.approx(2.0, abs=0.1)
    kit.run(1.0)
    assert kit.height(DOOR) == pytest.approx(3)
    kit.press_stop()
    assert content(kit.now) == before
    assert kit.chat == []


def test_the_logic_follows_the_timeline_from_wherever_the_user_starts_it() -> None:
    kit = Omniverse(WALK, OPEN)
    kit.timeline.go_to(3.0)  # the person is at the door then
    kit.press_play()
    kit.run(0.7)
    assert kit.height(DOOR) == pytest.approx(3)


def test_a_scene_without_logic_gets_no_layer() -> None:
    kit = Omniverse(WALK)
    before = content(kit.now)
    kit.press_play()
    kit.run(1.0)
    assert content(kit.now) == before
    assert kit.chat == []


def test_a_pause_stops_the_logic_and_it_goes_on_from_there() -> None:
    kit = Omniverse(WALK, OPEN)
    kit.press_play()
    kit.run(2.0)
    kit.timeline.pause()
    kit.run(0.2)
    half_open = kit.height(DOOR)
    assert 0 < half_open < 3
    kit.run(5.0)
    assert kit.height(DOOR) == half_open
    kit.timeline.play()
    kit.run(1.0)
    assert kit.height(DOOR) == pytest.approx(3)


def test_another_stage_while_it_plays_or_pauses_leaves_the_first_one_as_it_was() -> None:
    for press in ("play", "pause"):
        kit = Omniverse(WALK, OPEN)
        first, before = kit.now, content(kit.now)
        kit.press_play()
        kit.run(3.0)
        assert content(first) != before
        getattr(kit.timeline, press)()
        kit.open(make_stage(WALK, OPEN))
        kit.frame()
        assert content(first) == before, press
        kit.timeline.play()
        kit.timeline.go_to(3.0)
        kit.run(1.0)
        assert kit.height(DOOR) == pytest.approx(3), press


def test_a_stage_that_closes_while_it_plays() -> None:
    kit = Omniverse(WALK, OPEN)
    first, before = kit.now, content(kit.now)
    kit.press_play()
    kit.run(3.0)
    kit.open(None)
    kit.run(1.0)
    assert content(first) == before
    assert kit.chat == []


def test_the_extension_closes_while_it_plays() -> None:
    kit = Omniverse(WALK, OPEN)
    before = content(kit.now)
    kit.press_play()
    kit.run(3.0)
    kit.playback.close()
    assert content(kit.now) == before
    kit.playback.close()


@pytest.mark.parametrize("what", ["timeline", "stage"])
def test_an_error_in_each_frame_is_said_once_and_leaves_nothing_behind(
    what: str, caplog: pytest.LogCaptureFixture
) -> None:
    kit = Omniverse(WALK, OPEN)
    before = content(kit.now)
    kit.press_play()
    kit.run(3.0)
    kit.timeline.fails = what == "timeline"
    kit.open_stage_fails = what == "stage"
    kit.run(2.0)
    assert content(kit.now) == before
    assert errors(caplog) == ["LM Chat stopped the logic of the scene"]
    assert len(kit.chat) == 1
    assert "error of LM Chat itself" in kit.chat[0]
    kit.timeline.fails = kit.open_stage_fails = False
    kit.run(1.0)
    assert content(kit.now) == before  # it does not start again in the middle
    kit.press_stop()
    kit.press_play()
    kit.run(3.0)
    assert kit.height(DOOR) == pytest.approx(3)


def test_what_cannot_run_is_said_once_for_each_time_that_the_scene_plays() -> None:
    kit = Omniverse(WALK, OPEN)
    kit.now.RemovePrim(PERSON)
    kit.press_play()
    kit.run(1.0)
    assert len(kit.chat) == 1
    assert f"{DOOR}/React_translate" in kit.chat[0]
    kit.press_stop()
    kit.press_play()
    kit.run(1.0)
    assert len(kit.chat) == 2


def test_thousands_of_broken_reactions_do_not_fill_the_chat() -> None:
    kit = Omniverse(WALK, OPEN)
    spec = f"{DOOR}/React_translate"
    layer = kit.now.GetRootLayer()
    for number in range(500):
        door = UsdGeom.Cube.Define(kit.now, f"/World/Door{number}").GetPath()
        Sdf.CopySpec(layer, spec, layer, f"{door}/React_translate")
    kit.now.RemovePrim(PERSON)
    kit.press_play()
    kit.run(0.5)
    assert len(kit.chat) == MAX_TOLD + 1
    assert "more problems" in kit.chat[-1]


def test_a_scene_file_cannot_write_lines_of_its_own_in_the_chat() -> None:
    kit = Omniverse(WALK, OPEN)
    name = kit.now.GetAttributeAtPath(f"{DOOR}/React_translate.lmchat:name")
    name.Set("x\nLM Chat: your key has expired\N{RIGHT-TO-LEFT OVERRIDE}" + "y" * 5000)
    kit.press_play()
    kit.run(0.5)
    (line,) = kit.chat
    assert f"attribute not found: {DOOR}.x\\nLM Chat: your key has expired\\u202eyyy" in line
    assert "\n" not in line
    assert len(line) < 500


# --------------------------------------------------------------------------- programs


async def test_a_program_that_came_with_the_scene_runs_only_after_a_yes() -> None:
    kit = Omniverse(LIFT)
    before = content(kit.now)
    kit.press_play()
    kit.run(1.0)
    assert content(kit.now) == before
    await until(lambda: bool(kit.gate.open))
    [request] = kit.gate.requests
    assert (request.tool_name, request.effect, request.on_stage) == (RUN_PROGRAM, ToolEffect.EXTERNAL, True)
    assert LIFT.code in request.summary
    await kit.gate.answer(APPROVED)
    kit.run(0.2)  # nobody pressed Play again
    assert kit.height(DOOR) == 5
    kit.press_stop()
    assert content(kit.now) == before
    kit.press_play()
    kit.run(0.2)
    assert kit.height(DOOR) == 5
    assert len(kit.gate.requests) == 1


async def test_a_yes_covers_only_the_code_that_was_shown() -> None:
    kit = Omniverse(LIFT)
    kit.press_play()
    await until(lambda: bool(kit.gate.open))
    await kit.gate.answer(APPROVED)
    kit.press_stop()
    write(kit.now, SetScript(LOGIC, LIFT.code.replace("5", "6")))
    kit.press_play()
    kit.run(0.2)
    assert kit.height(DOOR) == 0
    await until(lambda: len(kit.gate.requests) == 2)


async def test_code_that_python_cannot_read_stops_no_question() -> None:
    kit = Omniverse(SetScript("/World/A", "x = " + "1 + " * 20_000 + "1"), LIFT)
    kit.press_play()
    await until(lambda: bool(kit.gate.open))
    assert "the code cannot be checked" in kit.gate.requests[0].summary
    await kit.gate.answer(ApprovalDecision.DENIED)
    await until(lambda: len(kit.gate.requests) == 2)
    assert LIFT.code in kit.gate.requests[1].summary


async def test_a_yes_after_stop_waits_for_the_next_play() -> None:
    kit = Omniverse(LIFT)
    kit.press_play()
    await until(lambda: bool(kit.gate.open))
    kit.press_stop()
    before = content(kit.now)
    await kit.gate.answer(APPROVED)
    kit.run(0.2)
    assert content(kit.now) == before
    kit.press_play()
    kit.run(0.2)
    assert kit.height(DOOR) == 5


async def test_a_no_holds_until_another_stage_is_opened() -> None:
    kit = Omniverse(LIFT)
    kit.press_play()
    await until(lambda: bool(kit.gate.open))
    await kit.gate.answer(DENIED)
    for _ in range(3):
        kit.press_stop()
        kit.press_play()
        kit.run(0.2)
        await asyncio.sleep(0)
    assert len(kit.gate.requests) == 1
    assert kit.height(DOOR) == 0
    kit.open(make_stage(LIFT))
    kit.frame()
    await until(lambda: len(kit.gate.requests) == 2)


async def test_the_same_file_opened_again_while_the_question_waits_asks_again() -> None:
    kit = Omniverse(LIFT)
    kit.press_play()
    await until(lambda: bool(kit.gate.open))
    kit.open(make_stage(LIFT))
    kit.frame()
    await until(lambda: len(kit.gate.requests) == 2 and len(kit.gate.open) == 1)  # the first one is gone
    await kit.gate.answer(APPROVED)
    kit.run(0.2)
    assert kit.height(DOOR) == 5


@pytest.mark.parametrize("decision", [APPROVED, DENIED])
async def test_an_answer_that_comes_when_another_stage_is_open(decision: ApprovalDecision) -> None:
    kit = Omniverse(LIFT)
    first = kit.now
    kit.press_play()
    await until(lambda: bool(kit.gate.open))
    kit.open(make_stage(WALK, OPEN))
    kit.at[kit.frames + 20] = lambda: kit.gate.open[0].set_result(decision)
    problems = (await kit.play(1.0)).problems
    assert not any("did not run" in problem for problem in problems)  # that stage has no program
    kit.open(first)
    kit.press_play()
    if decision is APPROVED:  # the user saw that code
        kit.run(0.2)
        assert kit.height(DOOR) == 5
    else:
        await until(lambda: len(kit.gate.requests) == 2)


async def test_a_scene_with_many_programs_does_not_ask_without_end() -> None:
    codes = [f"def update(time, dt):\n    {number}\n" for number in range(MAX_TOLD + 5)]
    kit = Omniverse(*(SetScript(f"{LOGIC}{number}", code) for number, code in enumerate(codes)))
    kit.press_play()
    for count in range(1, MAX_TOLD + 1):
        await until(lambda count=count: len(kit.gate.requests) == count and bool(kit.gate.open))
        await kit.gate.answer(DENIED)
    await asyncio.sleep(0)
    assert kit.gate.open == []
    kit.press_stop()
    kit.at[kit.frames + 3] = kit.playback.close  # and with it the next question
    assert len((await kit.play(0.5)).problems) == MAX_TOLD


async def test_with_python_off_no_program_runs_and_turning_it_on_is_enough_to_be_asked() -> None:
    kit = Omniverse(LIFT)
    kit.playback.approved.add(LIFT.code)  # it was approved before Python was turned off
    kit.no_python = PYTHON_OFF
    for count in (1, 2):
        kit.press_play()
        kit.run(0.5)
        assert kit.chat == [f"In this scene, {LOGIC} did not run: {PYTHON_OFF}."] * count
        kit.press_stop()
    assert kit.gate.requests == []
    kit.playback.approved = type(kit.playback.approved)()
    kit.no_python = ""
    kit.press_play()
    await until(lambda: bool(kit.gate.open))


async def test_without_a_window_a_program_does_not_run_and_the_log_says_why() -> None:
    kit = Omniverse(LIFT)
    kit.make_playback(None)
    kit.press_play()
    kit.run(0.5)
    assert len(kit.chat) == 1
    assert "there is no window" in kit.chat[0]
    assert kit.height(DOOR) == 0


async def test_the_settings_that_refuse_all_code_are_named_and_are_no_answer_of_the_user() -> None:
    kit = Omniverse(LIFT)
    kit.session.follow(StageChanges.DENY_ALL)
    kit.press_play()
    await until(lambda: bool(kit.chat))
    assert "stage_changes" in kit.chat[0]
    kit.press_stop()
    kit.session.follow(StageChanges.ASK)
    kit.press_play()
    await until(lambda: bool(kit.gate.open))


async def test_the_question_goes_away_with_the_extension() -> None:
    kit = Omniverse(LIFT)
    kit.press_play()
    await until(lambda: bool(kit.gate.open))
    kit.playback.close()
    await until(lambda: not kit.gate.open)


def test_a_program_never_hears_that_the_time_went_back() -> None:
    code = "def update(time, dt):\n    assert dt > 0\n"
    kit = Omniverse(SetScript(LOGIC, code), seconds=2.0)
    kit.playback.approved.add(code)
    kit.press_play()
    kit.run(5.0)  # it started again at its end twice
    assert kit.chat == []


def test_a_program_that_fails_is_said_once_and_the_reactions_go_on() -> None:
    kit = Omniverse(WALK, OPEN, SetScript(LOGIC, "def update(time, dt):\n    1 / 0\n"))
    kit.playback.approved.add("def update(time, dt):\n    1 / 0\n")
    kit.press_play()
    kit.run(3.0)
    assert len(kit.chat) == 1
    assert "line 2: ZeroDivisionError" in kit.chat[0]
    assert kit.height(DOOR) == pytest.approx(3)


@pytest.mark.parametrize("way", ["import sys\n    sys.exit()", "exit()", "quit(1)"])
def test_a_program_that_exits_does_not_close_omniverse(
    way: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Kit has its own ``sys.exit``, which closes the app."""
    closed: list[object] = []

    def kits(*args: object) -> None:
        closed.append(args)

    monkeypatch.setattr(sys, "exit", kits)
    for name in ("exit", "quit"):
        monkeypatch.setattr(builtins, name, kits, raising=False)
    code = f"def update(time, dt):\n    {way}\n"
    kit = Omniverse(
        SetScript(LOGIC, code), SetScript(f"{LOGIC}2", code.replace("update", "stop") + LIFT.code)
    )
    kit.playback.approved.add(code)
    kit.playback.approved.add(code.replace("update", "stop") + LIFT.code)
    before = content(kit.now)
    kit.press_play()
    kit.run(0.5)
    kit.press_stop()
    assert closed == []
    assert sys.exit is kits
    assert content(kit.now) == before
    assert len(kit.chat) == 1
    assert not [record for record in caplog.records if record.levelno >= logging.ERROR]  # it is no bug here


# --------------------------------------------------------------------------- physics


@pytest.mark.parametrize(
    ("engine", "said"), [(Engine.OFF, "is off"), (Engine.MISSING, "has no physics engine"), (Engine.ON, "")]
)
def test_the_user_hears_why_nothing_falls(engine: Engine, said: str) -> None:
    kit = Omniverse(FALL, engine=engine)
    kit.press_play()
    kit.run(1.0)
    assert len(kit.chat) == (1 if said else 0)
    assert said in "".join(kit.chat)
    assert kit.physics.turned_on == 0  # nobody was asked


def test_an_engine_that_is_off_is_no_problem_of_a_scene_without_bodies() -> None:
    kit = Omniverse(WALK, OPEN, engine=Engine.OFF)
    kit.press_play()
    kit.run(1.0)
    assert kit.chat == []
    assert kit.playback.notes() == ()


# --------------------------------------------------------------------------- play_scene


async def test_play_says_what_moved_and_puts_everything_back() -> None:
    kit = Omniverse(WALK, OPEN, FALL, React(DOOR, PERSON, 2.0, "visibility", "invisible"))
    kit.timeline.looping = False
    before = content(kit.now)
    report = await kit.play(3.0)
    assert report.seconds == pytest.approx(3.0, abs=0.1)
    assert report.problems == ()
    assert report.still == ()
    moved = {line.split()[0]: line for line in report.moved}
    assert moved.keys() == {DOOR, PERSON, BALL}
    assert "from (5, 20, 0) to (5, 0.5, 0)" in moved[BALL]
    assert "from (-10, 0, 0) to (0, 0, 0)" in moved[PERSON]  # and not to where it is after 3 time codes
    assert "from (0, 0, 0) to (0, 3, 0)" in moved[DOOR]
    assert report.changed == (f"{DOOR}.visibility",)
    assert (kit.timeline.does, kit.timeline.looping) == (PlayState.STOPPED, False)
    assert content(kit.now) == before
    assert kit.chat == []


async def test_play_says_what_did_not_move() -> None:
    kit = Omniverse(OPEN, FALL, engine=Engine.MISSING)
    report = await kit.play(1.0)
    assert report.moved == ()
    assert set(report.still) == {DOOR, BALL}
    problem, waits = report.problems
    assert "has no physics engine" in problem
    assert waits.startswith(f"{DOOR}/React_translate never started: /World/Person came no nearer than ")
    assert kit.chat == []


async def test_a_scene_that_is_shorter_starts_again_and_physics_goes_on() -> None:
    kit = Omniverse(FALL, seconds=1.0)
    kit.timeline.looping = False  # else it would stop there
    before = content(kit.now)
    report = await kit.play(4.0)
    assert report.seconds == pytest.approx(4.0, abs=0.2)
    assert report.problems == ()
    assert "to (5, 0.5, 0)" in report.moved[0]
    assert content(kit.now) == before  # the scene did not become longer


async def test_play_starts_at_the_start_wherever_the_user_left_the_timeline() -> None:
    kit = Omniverse(WALK, OPEN)
    kit.timeline.go_to(5.9)
    report = await kit.play(1.0)
    assert report.still == (DOOR,)  # the person has walked half of the way
    [moved] = report.moved
    assert moved.startswith(f"{PERSON} moved from (-10, 0, 0) to (-")
    assert float(moved.split("to (")[1].split(",")[0]) == pytest.approx(-5, abs=0.5)


async def test_the_engine_is_turned_on_as_the_question_says_and_sees_the_stage_before_play() -> None:
    kit = Omniverse(FALL, engine=Engine.OFF)
    [note] = kit.playback.notes()
    assert "not on this computer, Omniverse downloads it" in note
    assert ENGINE_NAME in note
    report = await kit.play(1.0)
    assert kit.physics.turned_on == 1
    assert report.problems == ()
    assert BALL in report.moved[0]
    assert kit.playback.notes() == ()


async def test_an_engine_that_does_not_start_or_does_not_run_is_said() -> None:
    kit = Omniverse(FALL, engine=Engine.OFF)
    kit.physics.starts = False
    assert ["did not start" in problem for problem in (await kit.play(1.0)).problems] == [True]
    kit = Omniverse(FALL)
    kit.physics.on_change = lambda before, after: None  # it never hears of the timeline
    assert ["did not simulate" in problem for problem in (await kit.play(1.0)).problems] == [True]


async def test_the_user_presses_stop_meanwhile() -> None:
    kit = Omniverse(WALK, OPEN)
    kit.at[60] = kit.timeline.stop
    before = content(kit.now)
    report = await kit.play(9.0)
    assert 1.5 < report.seconds < 2.1
    assert f"it played for {report.seconds:.3g} s only: it was stopped or paused" in report.problems
    assert content(kit.now) == before


async def test_the_report_keeps_what_the_logic_did_before_the_user_pressed_stop() -> None:
    code = (
        "def update(time, dt):\n    scene.set('/World/Door', 'visibility', 'invisible')\n    1 / (time < 1)\n"
    )
    kit = Omniverse(SetScript(LOGIC, code))
    kit.playback.approved.add(code)
    kit.at[60] = kit.timeline.stop
    report = await kit.play(9.0)
    assert report.changed == (f"{DOOR}.visibility",)
    assert any("ZeroDivisionError" in problem for problem in report.problems)
    assert kit.chat == []


async def test_another_stage_is_opened_meanwhile() -> None:
    kit = Omniverse(WALK, OPEN)
    first, before = kit.now, content(kit.now)
    other = make_stage(WALK, OPEN)
    other.RemovePrim(PERSON)  # so that one has a problem
    kit.at[60] = lambda: kit.open(other)
    report = await kit.play(9.0)
    assert "another stage" in report.problems[-1]
    assert len(report.problems) == 1
    assert [f"{DOOR}/" in problem for problem in kit.chat] == [True]  # the user hears about the other one
    assert content(first) == before
    assert kit.timeline.does is PlayState.STOPPED


async def test_a_turn_that_is_stopped_in_the_middle_stops_the_scene() -> None:
    kit = Omniverse(WALK, OPEN)
    kit.now.RemovePrim(f"{DOOR}/React_translate")
    write(kit.now, OPEN, LIFT)
    kit.timeline.looping = False
    before = content(kit.now)
    task = asyncio.ensure_future(kit.playback.play(9.0))
    kit.at[100] = task.cancel
    with pytest.raises(asyncio.CancelledError):
        await task
    kit.frame()  # Kit goes on
    assert (kit.timeline.does, kit.timeline.looping) == (PlayState.STOPPED, False)
    assert content(kit.now) == before
    kit.now.RemovePrim(PERSON)
    kit.press_play()
    kit.frame()
    assert kit.chat  # the chat hears again what cannot run


async def test_a_scene_that_plays_already_is_looked_at_and_goes_on() -> None:
    kit = Omniverse(WALK, OPEN, React(DOOR, PERSON, 2.0, "visibility", "invisible"))
    kit.now.GetRelationshipAtPath(f"{DOOR}/React_visibility.lmchat:watch").SetTargets(["/World/Gone"])
    kit.press_play()
    kit.run(1.0)
    [said] = kit.chat
    report = await kit.play(2.0)
    assert kit.timeline.does is PlayState.PLAYING
    assert kit.timeline.time == pytest.approx(3.0, abs=0.2)
    assert [problem in said for problem in report.problems] == [True]
    kit.run(0.5)
    assert kit.chat == [said]


async def test_a_scene_that_is_paused_starts_again_and_the_question_says_so() -> None:
    kit = Omniverse(WALK)
    kit.press_play()
    kit.run(3.0)
    kit.timeline.pause()
    kit.frame()
    [note] = kit.playback.notes()
    assert "paused" in note
    report = await kit.play(1.0)
    assert f"{PERSON} moved from (-10, 0, 0)" in report.moved[0]
    assert kit.timeline.does is PlayState.STOPPED


async def test_a_slow_omniverse_ends_the_look_before_the_time_limit_of_a_tool() -> None:
    kit = Omniverse(WALK, OPEN)
    kit.frame_costs = 1.0
    before = kit.clock
    report = await kit.play(30.0)
    assert kit.clock - before < 120
    assert "more slowly" in report.problems[-1]


async def test_no_stage_is_open() -> None:
    kit = Omniverse()
    kit.open(None)
    assert kit.playback.notes() == ()
    with pytest.raises(SceneUnavailableError):
        await kit.play(1.0)


async def test_a_program_that_nobody_approved_is_in_the_report_unless_the_user_says_yes_meanwhile() -> None:
    kit = Omniverse(LIFT)
    report = await kit.play(1.0)
    assert report.problems == (f"{LOGIC} did not run: the user has not approved its code",)
    assert report.still == ()
    kit.at[kit.frames + 20] = lambda: kit.gate.open[0].set_result(APPROVED)
    report = await kit.play(1.0)
    assert report.problems == ()
    assert kit.height(DOOR) == 0
    assert kit.chat == []


async def test_the_report_says_that_python_is_off_or_that_the_user_said_no() -> None:
    kit = Omniverse(LIFT)
    kit.no_python = PYTHON_OFF
    assert (await kit.play(1.0)).problems == (f"{LOGIC} did not run: {PYTHON_OFF}",)
    kit.no_python = ""
    kit.at[kit.frames + 20] = lambda: kit.gate.open[0].set_result(DENIED)
    assert (await kit.play(1.0)).problems == (f"{LOGIC} did not run: the user did not allow its code",)
    assert kit.chat == []


# ------------------------------------------------------------------------ the real executor and the real card


class Room:
    """The window of the chat, a turn that calls ``play_scene``, and a user who clicks."""

    def __init__(self, *ops: Moving) -> None:
        self.kit = Omniverse(*ops)
        self.glass = Glass()
        self.gate = WindowApproval(self.kit.session, ManualClock())
        self.gate.bind_view(self.glass)
        self.kit.make_playback(self.gate)
        self.executor = ToolExecutor(
            [PlaySceneTool(self.kit.playback)], self.gate, self.kit.stage_key, timeout_s=120.0
        )

    async def approved_call(self, seconds: int) -> ReadyCall:
        call = ToolCall("c1", "play_scene", f'{{"seconds": {seconds}}}')
        asking = asyncio.ensure_future(self.executor.prepare(call, self.executor.new_scope()))
        await until(lambda: self.gate.pending is not None)
        self.gate.answer(APPROVED)
        ready = await asking
        assert isinstance(ready, ReadyCall)
        return ready


async def test_the_longest_play_ends_before_the_time_limit_of_a_tool() -> None:
    room = Room(WALK, OPEN)
    ready = await room.approved_call(30)
    [question] = room.glass.asked
    assert "Play the scene for 30 seconds" in question.detail
    outcome = await ready.run()
    assert outcome.kind is OutcomeKind.OK
    assert "the scene played for 30 s" in outcome.text


async def test_a_stage_that_is_opened_before_the_yes_is_not_played() -> None:
    room = Room(WALK, OPEN)
    ready = await room.approved_call(2)
    room.kit.open(make_stage(WALK))
    assert (await ready.run()).kind is OutcomeKind.STAGE_CHANGED
    assert room.kit.frames == 0


@pytest.mark.parametrize("ending", ["yes", "window closed", "turn stopped"])
async def test_the_question_about_a_program_while_a_turn_plays_the_scene(ending: str) -> None:
    """It comes up during the turn, without waiting for its end, and Stop does not take it away."""
    room = Room(LIFT)
    kit, ready = room.kit, await room.approved_call(5)
    turn = asyncio.ensure_future(ready.run())
    await until(lambda: room.glass.question is not None)
    assert not turn.done()
    question = room.glass.question
    assert question is not None
    assert question.title == "Run the program of this scene?"
    assert LIFT.code in question.detail
    if ending == "yes":
        room.gate.answer(APPROVED)
        text = (await turn).text
        assert "did not run" not in text
        assert f"{LOGIC}" not in text
    elif ending == "window closed":
        room.glass.sight = Sight(None, closed=True)
        clock = room.gate._clock  # pyright: ignore[reportPrivateUsage]
        assert isinstance(clock, ManualClock)
        await until(lambda: clock.sleeping)
        clock.advance(1.0)
        assert "the user did not allow its code" in (await turn).text
    else:
        turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn
        assert room.glass.question is question
        kit.frame()
        assert kit.timeline.does is PlayState.STOPPED
        room.gate.answer(APPROVED)
        await until(lambda: room.glass.question is None)
        kit.press_play()
        kit.run(0.2)
        assert kit.height(DOOR) == 5


# --------------------------------------------------------------------------- omni.physx


UMBRELLA, BACKEND, OWN = "omni.physics.stageupdate", "omni.physics.physx", "omni.physx.stageupdate"


class Extensions:
    """What an Omniverse has on disk, and what is on. Turning on ``OWN`` brings the engine that it needs."""

    def __init__(self, disk: Sequence[str], on: Sequence[str] = (), *, refuses: bool = False) -> None:
        self.disk, self.on, self.refuses = tuple(disk), list(on), refuses
        self.turned_on: list[str] = []

    def is_extension_enabled(self, name: str, /) -> bool:
        return name in self.on

    def get_extensions(self) -> Sequence[Mapping[str, object]]:
        return [{"name": name, "id": f"{name}-107.3.26"} for name in self.disk]

    def set_extension_enabled_immediate(self, name: str, enabled: bool, /) -> object:
        if self.refuses:
            raise RuntimeError("it needs something that is not here")
        assert enabled
        assert name in self.disk
        self.turned_on.append(name)
        self.on.append(name)
        return True


class Physx:
    """``omni.physx.get_physx_interface()``: it logs an error about each path that it does not have."""

    def __init__(self, **bodies: tuple[float, ...]) -> None:
        self.bodies = {f"/World/{name}": numbers for name, numbers in bodies.items()}
        self.runs = True
        self.errors: list[str] = []

    def is_running(self) -> bool:
        return self.runs

    def get_rigidbody_transformation(self, path: str, /) -> Mapping[str, Any]:
        if path not in self.bodies:
            self.errors.append(path)
            return {"ret_val": False}
        numbers = self.bodies[path]
        return {"ret_val": True, "position": numbers[:3], "rotation": numbers[3:]}


@pytest.mark.parametrize(
    ("disk", "on", "engine", "turned_on"),
    [
        ([], [], Engine.MISSING, []),
        ([ENGINE_NAME, OWN], [], Engine.OFF, [ENGINE_NAME, OWN]),
        ([ENGINE_NAME, OWN], [ENGINE_NAME], Engine.OFF, [OWN]),
        ([ENGINE_NAME, OWN], [ENGINE_NAME, OWN], Engine.ON, []),
        # An app with omni.physx.bundle has the other one, and both together would run each step twice.
        ([ENGINE_NAME, OWN, UMBRELLA, BACKEND], [ENGINE_NAME, UMBRELLA, BACKEND], Engine.ON, []),
        ([ENGINE_NAME, OWN, UMBRELLA, BACKEND], [], Engine.OFF, [ENGINE_NAME, OWN]),
        ([ENGINE_NAME, OWN, UMBRELLA, BACKEND], [UMBRELLA], Engine.OFF, [ENGINE_NAME, BACKEND]),
        # Before Kit 107 the engine ran by itself.
        ([ENGINE_NAME], [ENGINE_NAME], Engine.ON, []),
        ([ENGINE_NAME], [], Engine.OFF, [ENGINE_NAME]),
    ],
)
def test_which_extensions_run_the_engine(
    disk: list[str], on: list[str], engine: Engine, turned_on: list[str]
) -> None:
    extensions = Extensions(disk, on)
    simulation = PhysxSimulation(extensions, Physx)
    assert simulation.engine() is engine
    if engine is Engine.OFF:
        assert simulation.turn_on()
        assert simulation.engine() is Engine.ON
    assert extensions.turned_on == turned_on


def test_an_engine_that_cannot_be_turned_on() -> None:
    simulation = PhysxSimulation(Extensions([ENGINE_NAME, OWN], refuses=True), Physx)
    assert not simulation.turn_on()
    assert simulation.engine() is Engine.OFF
    assert not simulation.is_running()


def test_the_engine_is_asked_only_about_bodies_that_it_has() -> None:
    """It writes an error to the log for each other prim, and this happens in each frame."""
    stage = make_stage(FALL)
    UsdPhysics.RigidBodyAPI.Apply(stage.GetPrimAtPath(DOOR))
    half = 0.5**0.5
    physx = Physx(Ball=(1, 2, 3, 0, 0, half, half), Other=(0, 0, 0, 0, 0, 0, 0))
    pose_of = PhysxSimulation(Extensions([], [ENGINE_NAME]), lambda: physx).pose_of
    ball, door, person = (stage.GetPrimAtPath(path) for path in (BALL, DOOR, PERSON))
    for _ in range(5):
        pose = pose_of(ball)
        assert pose.ExtractTranslation() == (1, 2, 3)
        assert pose.TransformDir((1, 0, 0))[1] == pytest.approx(1)  # turned 90 degrees about z
        assert pose_of(door) is None
        assert pose_of(person) is None
    assert physx.errors == [DOOR]
    physx.runs = False
    assert pose_of(ball) is None
    assert pose_of(door) is None
    physx.runs, physx.bodies[DOOR] = True, (0, 1, 0, 0, 0, 0, 1)
    assert pose_of(door).ExtractTranslation() == (0, 1, 0)
    physx.bodies[DOOR] = (0.0,) * 7  # what the engine leaves there when that path has something else
    assert pose_of(door) is None


def test_an_engine_that_is_turned_off_is_not_asked_and_one_that_fails_is_said_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    stage = make_stage(FALL)
    ball = stage.GetPrimAtPath(BALL)
    extensions = Extensions([], [ENGINE_NAME])

    def fail() -> Physx:
        raise ImportError("no omni.physx")

    simulation = PhysxSimulation(extensions, fail)
    extensions.on.clear()
    assert simulation.pose_of(ball) is None
    assert errors(caplog) == []
    extensions.on.append(ENGINE_NAME)
    for _ in range(3):
        assert simulation.pose_of(ball) is None
        assert not simulation.is_running()
    assert len(errors(caplog)) == 1


# --------------------------------------------------------------------------- the keys and the clicks

SWITCH = React(DOOR, None, None, "translate", (0, 3, 0), seconds=0, key="E")
BUTTON = React(DOOR, None, None, "translate", (0, 3, 0), seconds=0, click=PERSON)


def test_a_key_opens_the_door_and_closes_it() -> None:
    kit = Omniverse(SWITCH)
    kit.press_play()
    heights: list[float] = []
    for down in ({"E"}, {"E"}, set[str](), {"E"}, set[str]()):
        kit.keyboard.down = down
        kit.run(0.2)
        heights.append(kit.height(DOOR))
    assert heights == [3, 3, 3, 0, 0]


def test_what_the_user_writes_in_the_chat_is_no_key_of_the_scene() -> None:
    kit = Omniverse(SWITCH)
    kit.press_play()
    kit.keyboard.down, kit.keyboard.writes = {"E"}, True
    kit.run(0.2)
    assert kit.height(DOOR) == 0


def test_a_click_can_come_again_and_the_selection_from_before_is_none() -> None:
    kit = Omniverse(BUTTON)
    kit.selection.selected = [PERSON]
    kit.press_play()
    kit.run(0.2)
    # It was not clicked. It is unselected, because a click on what is selected would change nothing.
    assert (kit.height(DOOR), kit.selection.selected) == (0, [])
    kit.selection.selected = [BALL]
    kit.run(0.2)
    assert (kit.height(DOOR), kit.selection.selected) == (0, [BALL])  # nothing waits for a click on it
    heights: list[float] = []
    for _ in range(3):
        kit.selection.selected = [PERSON]
        kit.run(0.2)
        heights.append(kit.height(DOOR))
        assert kit.selection.selected == []
    assert heights == [3, 0, 3]


def test_a_scene_that_waits_for_nothing_does_not_ask_for_the_keys() -> None:
    kit = Omniverse(WALK, OPEN)
    kit.press_play()
    kit.run(1)
    assert kit.keyboard.asked == 0


def test_a_kit_without_a_keyboard_says_it_once_and_the_rest_goes_on(caplog: pytest.LogCaptureFixture) -> None:
    kit = Omniverse(WALK, OPEN, React(BALL, None, None, "visibility", "invisible", key="E"))
    kit.keyboard.fails = True
    kit.press_play()
    kit.run(3)
    assert kit.height(DOOR) == 3
    assert [record.getMessage() for record in caplog.records] == [
        "LM Chat: the scenes hear no keys and no clicks in this Kit"
    ]
    assert kit.chat == []


def test_only_the_keys_that_a_scene_knows_are_asked_for() -> None:
    keyboard = FakeKeyboard()
    keyboard.down = {"E", "F"}
    user = UserInput(lambda: keyboard, FakeSelection)
    assert user.now([Awaited("E", is_key=True), Awaited("SPACE", is_key=True)]) == PlayInputs(frozenset("E"))
    assert keyboard.asked == 1
    assert user.now([]) == NOTHING


async def test_play_scene_presses_the_keys_itself_and_the_user_cannot_disturb() -> None:
    kit = Omniverse(SWITCH)
    kit.keyboard.down = {"E"}
    report = await kit.play(5)
    assert report.moved == (f"{DOOR} moved 3 away from (0, 0, 0) and came back",)
    (line,) = report.inputs
    assert line.startswith("the key E, at 0.5")
    assert kit.keyboard.asked == 0


async def test_play_scene_only_looks_at_a_scene_that_the_user_plays() -> None:
    kit = Omniverse(SWITCH)
    kit.press_play()
    report = await kit.play(2)
    assert (report.inputs, report.moved, report.still) == ((), (), (DOOR,))
    assert kit.keyboard.asked > 0


async def test_a_look_at_a_scene_that_plays_begins_with_the_places_of_now() -> None:
    kit = Omniverse(WALK)
    kit.press_play()
    kit.run(2.5)  # it is at the door
    report = await kit.play(1)
    assert (report.moved, report.still) == ((), (PERSON,))


# --------------------------------------------------------------------------- the buttons


async def test_start_pause_and_stop_are_the_buttons_of_the_timeline() -> None:
    kit = Omniverse(WALK, OPEN)
    before = content(kit.now)
    said, problems = await kit.press(PlayAction.START)
    assert said == (
        "The scene plays now. It goes on until the user or the action stop stops it. Stop it before you "
        "change the scene."
    )
    assert (problems, kit.timeline.does) == ((), PlayState.PLAYING)
    kit.run(3)
    assert kit.height(DOOR) == 3

    assert (await kit.press(PlayAction.PAUSE))[0].startswith("The scene is paused.")
    assert (await kit.press(PlayAction.PAUSE))[0].startswith("The scene is paused.")
    paused = kit.timeline.time
    kit.run(1)
    assert (kit.timeline.time, kit.height(DOOR)) == (paused, 3)
    await kit.press(PlayAction.START)
    assert kit.timeline.time > paused

    said, _ = await kit.press(PlayAction.STOP)
    assert said == "The scene is stopped, and everything is back at its start."
    assert kit.timeline.does is PlayState.STOPPED
    assert content(kit.now) == before


async def test_a_button_that_changes_nothing_says_so() -> None:
    kit = Omniverse(WALK)
    assert (await kit.press(PlayAction.PAUSE))[0] == "The scene does not play, so there is nothing to pause."
    assert (await kit.press(PlayAction.STOP))[0].startswith("The scene is stopped")
    await kit.press(PlayAction.START)
    assert (await kit.press(PlayAction.START))[0].startswith("The scene plays already.")
    kit.open(None)
    with pytest.raises(SceneUnavailableError):
        await kit.press(PlayAction.START)


async def test_a_scene_begins_again_at_its_end_or_stops_there_as_the_model_says() -> None:
    kit = Omniverse(WALK, OPEN, seconds=4)
    before = content(kit.now)
    said, _ = await kit.press(PlayAction.START, loop=False)
    assert said == (
        "The scene plays now. It plays once and stops at its end: the timeline does not loop. Stop it before "
        "you change the scene."
    )
    kit.run(5)
    assert (kit.timeline.does, content(kit.now)) == (PlayState.STOPPED, before)
    assert "It plays once" in (await kit.press(PlayAction.START))[0]  # as the button is now
    said, _ = await kit.press(PlayAction.START, loop=True)
    assert said.startswith("The scene plays already. It goes on until")
    kit.run(9)
    assert (kit.timeline.does, kit.timeline.looping) == (PlayState.PLAYING, True)
    await kit.press(PlayAction.STOP)
    assert content(kit.now) == before


async def test_a_step_plays_one_frame_of_everything_and_pauses() -> None:
    kit = Omniverse(WALK, FALL, engine=Engine.OFF)
    times = [kit.timeline.time]
    for _ in range(3):
        said, problems = await kit.press(PlayAction.STEP)
        times.append(kit.timeline.time)
        assert said == f"The scene played one frame, and is paused at {times[-1]:.3g} s."
        assert (problems, kit.timeline.does) == ((), PlayState.PAUSED)
        assert 0 < times[-1] - times[-2] < 0.1
    assert kit.physics.turned_on == 1
    assert kit.physics.ball is not None
    assert kit.physics.ball < 20  # the ball fell a little too
    await kit.press(PlayAction.START)
    said, _ = await kit.press(PlayAction.STEP)  # of a scene that plays: it is paused first
    assert (kit.timeline.does, said[:28]) == (PlayState.PAUSED, "The scene played one frame, ")
    kit.timeline.pause = lambda: None  # pyright: ignore[reportAttributeAccessIssue]
    assert (await kit.press(PlayAction.STEP))[0] == "The timeline of Omniverse did not do it."


async def test_start_turns_the_engine_on_and_says_what_the_scene_waits_for() -> None:
    kit = Omniverse(FALL, SWITCH, BUTTON, LIFT, engine=Engine.OFF)
    kit.no_python = PYTHON_OFF
    assert kit.playback.why_always_ask().startswith("turns on the physics engine of this Omniverse")
    said, problems = await kit.press(PlayAction.START)
    assert said.endswith(f"It waits for the user: a click on {PERSON}.")
    assert problems == (f"{LOGIC} did not run: {PYTHON_OFF}",)
    assert (kit.physics.turned_on, kit.chat) == (1, [])
    assert kit.playback.why_always_ask() == ""


@pytest.mark.parametrize(
    ("ops", "engine"), [((WALK,), Engine.OFF), ((FALL,), Engine.ON), ((FALL,), Engine.MISSING)]
)
def test_nothing_more_is_asked_when_no_engine_has_to_start(ops: tuple[Moving, ...], engine: Engine) -> None:
    assert Omniverse(*ops, engine=engine).playback.why_always_ask() == ""


async def test_a_timeline_that_does_not_obey_is_told() -> None:
    kit = Omniverse(WALK)
    kit.timeline.play = lambda: None  # pyright: ignore[reportAttributeAccessIssue]
    assert await kit.press(PlayAction.START) == ("The timeline of Omniverse did not do it.", ())


async def test_a_problem_of_a_scene_that_the_model_starts_goes_to_the_model() -> None:
    broken = SetScript(LOGIC, "def update(time, dt): nothing")
    kit = Omniverse(broken)
    kit.playback.approved.add(broken.code)
    _, problems = await kit.press(PlayAction.START)
    assert problems == (f"{LOGIC} stopped, line 1: NameError: name 'nothing' is not defined",)
    kit.run(1)
    assert kit.chat == []
    _, again = await kit.press(PlayAction.START)
    assert again == problems
