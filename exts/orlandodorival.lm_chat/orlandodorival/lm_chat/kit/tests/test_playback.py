# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Kit tests of a scene that moves and reacts, with the real timeline and the real physics engine.

What ``Playback`` decides is covered by pytest (``tests/v2/test_kit_playback.py``), with a timeline and an
engine that do what their documentation says. Here is what only Kit can show: that its own do that too.

A scene plays here as fast as the clock, so each test takes some seconds. None waits for a number of frames,
because a Kit without a window draws them at any speed. They do not import ``pxr``: only ``scene/`` may.
"""

from __future__ import annotations

import asyncio
import importlib
import itertools
import re
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar, cast

import omni.kit.app
import omni.kit.test
import omni.kit.undo
import omni.usd

from ...agent.approval import ApprovalDecision, ApprovalRequest
from ...app.settings import AppSettings, ProviderProfile
from ...domain.events import Done, FinishReason, StreamEvent, TextDelta, ToolCallDelta
from ...domain.messages import Message, ToolCall
from ...domain.scene import Animate, PhysicsBody, React, SetPhysics, SetScript
from ...providers.base import ProviderConfig, ProviderKind
from ...tools.scene_ops import PLAY_TOOL, RUN_PROGRAM
from .._playback import ENGINE_NAME, Engine, Playback
from ..extension import DefaultServiceFactory, LMChatExtension, get_extension
from ..playback import physx_simulation
from ..scene_gateway import KitSceneGateway
from .test_smoke import ScriptedProvider

_T = TypeVar("_T")
_APPROVED, _DENIED = ApprovalDecision.APPROVED, ApprovalDecision.DENIED
_TIMELINE = "omni.timeline"

_DOOR, _PERSON, _BALL, _FLOOR = (f"/World/{name}" for name in ("Door", "Person", "Ball", "Floor"))
_LOGIC = "/World/Logic"
_OPENED, _LIFTED = 3.0, 5.0  # how high the reaction and the program take the door
_RATE = 24.0
_SECONDS = 10.0
_PRIM = """    def {kind} "{name}"
    {{
        {size}
        double3 xformOp:translate = {place}
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }}
"""
# In meters, and with Y up. The top of the floor is at 0, and the ball rests there at 1.
_SCENE = (
    f"#usda 1.0\n(\n    endTimeCode = {_SECONDS * _RATE:g}\n    metersPerUnit = 1\n    startTimeCode = 0\n"
    f'    timeCodesPerSecond = {_RATE:g}\n    upAxis = "Y"\n)\n\ndef Xform "World"\n{{\n'
    + "".join(
        _PRIM.format(kind=kind, name=path.rsplit("/", 1)[1], size=size, place=place)
        for path, kind, size, place in (
            (_DOOR, "Cube", "double size = 2", "(0, 0, 0)"),
            (_PERSON, "Cube", "double size = 2", "(-10, 0, 0)"),
            (_BALL, "Sphere", "double radius = 1", "(5, 5, 0)"),
            (_FLOOR, "Cube", "double size = 40", "(0, -20, 0)"),
        )
    )
    + "}\n"
)

_WALK = Animate(_PERSON, "translate", (0.0, 1.0, 3.0, 4.0), ((-10, 0, 0), (0, 0, 0), (0, 0, 0), (-10, 0, 0)))
"""It is at the door from 1 to 3 seconds."""
_OPEN = React(_DOOR, _PERSON, 2.0, "translate", (0.0, _OPENED, 0.0), seconds=0.25)


def _require(value: _T | None, what: str) -> _T:
    if value is None:
        raise AssertionError(f"missing: {what}")
    return value


def _lift(height: float) -> str:
    """A program that holds the door at ``height``. Each test has its own: a yes covers the same code."""
    return f"def update(time, dt):\n    scene.set('{_DOOR}', 'translate', (0, {height}, 0))\n"


def _tool_round(call: ToolCall) -> tuple[StreamEvent, ...]:
    delta = ToolCallDelta(0, call.id, call.name, call.arguments_json)
    return (delta, Done(Message.assistant(tool_calls=(call,)), FinishReason.TOOL_CALLS))


def _text_round(text: str) -> tuple[StreamEvent, ...]:
    return (TextDelta(text), Done(Message.assistant(text), FinishReason.STOP))


def _write_scene(folder: str, number: int) -> str:
    path = Path(folder, f"scene-{number}.usda")
    path.write_text(_SCENE, encoding="utf-8")
    return path.as_posix()


def _stage() -> Any:  # noqa: ANN401 - a pxr Usd.Stage
    return cast("Any", omni.usd.get_context().get_stage())


def _content() -> tuple[str, list[str], bool]:
    """The file as it would be saved, and what LM Chat could have left over it: a layer, or a value.

    Kit writes things of its own to the session layer, so its text is not compared.
    """
    stage = _stage()
    session = stage.GetSessionLayer()
    over = [str(path) for path in session.subLayerPaths]
    return str(stage.GetRootLayer().ExportToString()), over, bool(session.GetPrimAtPath("/World"))


async def _wait_until(condition: Callable[[], bool], seconds: float = 30.0) -> bool:
    app, deadline = omni.kit.app.get_app(), time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            return False
        await app.next_update_async()
    return True


async def _frames(count: int) -> None:
    for _ in range(count):
        await omni.kit.app.get_app().next_update_async()


class TestPlayback(omni.kit.test.AsyncTestCase):
    """The ``Playback`` of the running extension, on a scene from a file."""

    async def setUp(self) -> None:
        """Open the scene, with nothing that moves in it yet."""
        self._extension: LMChatExtension = _require(get_extension(), "running extension")
        if self._extension.playback is None:  # this process had no timeline when LM Chat started
            omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(_TIMELINE, True)
            self._extension.on_shutdown()
            await asyncio.wait_for(_require(self._extension.closing, "release task"), timeout=10)
            await _frames(10)  # omni.ui removes the old window
            self._extension.on_startup(self._extension.ext_id)
            await _frames(10)
        self._playback: Playback = _require(self._extension.playback, _TIMELINE)
        self._timeline: Any = importlib.import_module(_TIMELINE).get_timeline_interface()
        self._looping = bool(self._timeline.is_looping())
        self._folder = tempfile.TemporaryDirectory(prefix="lm_chat_playback_")
        self._files = itertools.count(1)
        await self._open()
        self._gateway = KitSceneGateway()
        self._said_before = len(self._all_notices())

    async def tearDown(self) -> None:
        """Stop the scene, and leave no question, turn or file behind."""
        self._extension.approval.answer(_DENIED)
        self._extension.approval.forget_session_approvals()
        self._extension.controller.stop()
        task = self._extension.controller.task
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)
        await self._stop()
        self._timeline.set_looping(self._looping)
        await omni.usd.get_context().new_stage_async()  # lets go of the file
        omni.kit.undo.clear_stack()
        self._folder.cleanup()

    # ------------------------------------------------------------------ helpers

    async def _open(self) -> None:
        """Open the scene from a file of its own: USD can still have the one before in memory, with edits."""
        await omni.usd.get_context().open_stage_async(_write_scene(self._folder.name, next(self._files)))
        omni.kit.undo.clear_stack()
        await _frames(3)

    async def _connect(self, provider: ScriptedProvider, *, python: bool) -> None:
        # The URL is never contacted: the provider factory replaces the HTTP adapter.
        config = ProviderConfig(ProviderKind.OPENAI_COMPAT, "http://127.0.0.1:9/v1")
        settings = AppSettings(
            (ProviderProfile("Scripted", config, default_model="scripted-model"),),
            "Scripted",
            allow_python_in_kit=python,
        )
        factory = DefaultServiceFactory(
            settings=settings, provider_factory=lambda _config: provider, playback=self._playback
        )
        await self._extension.connect(factory)
        self.assertTrue(self._extension.controller.connected, self._extension.controller.status)

    async def _until(self, condition: Callable[[], bool], what: str) -> None:
        met = await _wait_until(condition)
        state = (
            "plays" if self._timeline.is_playing() else "stopped" if self._timeline.is_stopped() else "paused"
        )
        self.assertTrue(met, f"not true after 30 s: {what}. The timeline {state} at {self._now():.3g} s")

    async def _stop(self) -> None:
        """Press Stop, and wait until Kit did it and the extension saw it."""
        self._timeline.stop()
        await self._until(lambda: bool(self._timeline.is_stopped()), "the timeline stopped")
        await _frames(3)

    async def _question(self) -> ApprovalRequest:
        await self._until(lambda: self._extension.approval.pending is not None, "the user is asked")
        return _require(self._extension.approval.pending, "question")

    def _now(self) -> float:
        return float(self._timeline.get_current_time())

    def _height(self, path: str) -> float:
        """How high ``path`` is at the moment that the timeline shows."""
        return float(_stage().GetAttributeAtPath(f"{path}.xformOp:translate").Get(self._now() * _RATE)[1])

    def _door_is_open(self) -> bool:
        return self._height(_DOOR) == _OPENED

    def _all_notices(self) -> list[str]:
        """What the chat said about a scene, also in the tests before."""
        shown = self._extension.window.transcript()
        return [text for kind, text in shown if kind == "notice" and "In this scene" in text]

    def _notices(self) -> list[str]:
        return self._all_notices()[self._said_before :]

    # ------------------------------------------------------------------ the user presses Play

    async def test_a_door_opens_while_somebody_is_near_and_stop_puts_it_back(self) -> None:
        """The logic runs with the timeline, also after Pause, and leaves nothing behind."""
        self._gateway.apply([_WALK, _OPEN])
        await _frames(3)
        before = _content()
        self._timeline.play()
        await self._until(self._door_is_open, "the door opened")
        self._timeline.pause()
        await self._until(lambda: not self._timeline.is_playing(), "the timeline paused")
        await _frames(20)
        self.assertTrue(self._door_is_open())
        self._timeline.play()
        await self._until(lambda: self._height(_DOOR) == 0, "the door closed again")
        self.assertGreater(self._now(), _WALK.times[2])
        await self._stop()
        self.assertEqual(_content(), before)
        self.assertEqual(self._notices(), [])

    async def test_the_timeline_follows_the_length_of_the_scene(self) -> None:
        """What moves for longer than the scene makes the scene longer, and Undo makes it short again.

        Only the stage says it, so the timeline has to follow. Kit must not write it to the file again either.
        """
        self.assertAlmostEqual(float(self._timeline.get_end_time()), _SECONDS, places=2)
        before = _content()
        self._gateway.apply([Animate(_PERSON, "translate", (0.0, 20.0), ((-10, 0, 0), (0, 0, 0)))])
        for end in (20.0, _SECONDS):
            await self._until(
                lambda end=end: round(float(self._timeline.get_end_time()), 2) == end,
                f"the timeline of Kit ends at {end:g} s, as the stage does",
            )
            omni.kit.undo.undo()
        await _frames(3)
        self.assertEqual(_content(), before)

    async def test_another_scene_that_is_opened_while_one_plays_starts_clean(self) -> None:
        """The logic of the stage that closed does not go on in the new one, and works there too."""
        first = _content()
        for _ in range(2):
            self._gateway.apply([_WALK, _OPEN])
            await _frames(3)
            self._timeline.play()
            await self._until(self._door_is_open, "the door opened")
            await self._open()
            self.assertEqual(_content(), first)
            await self._stop()
        self.assertEqual(self._notices(), [])

    # ------------------------------------------------------------------ programs

    async def test_a_program_of_the_scene_runs_after_the_user_says_yes(self) -> None:
        """The question comes up when the scene plays, and once."""
        await self._connect(ScriptedProvider(), python=True)
        self._gateway.apply([SetScript(_LOGIC, _lift(_LIFTED))])
        await _frames(3)
        before = _content()
        self._timeline.play()
        question = await self._question()
        self.assertEqual(question.tool_name, RUN_PROGRAM)
        self.assertIn(_lift(_LIFTED), question.summary)
        self.assertEqual(self._height(_DOOR), 0.0)
        self._extension.approval.answer(_APPROVED)
        await self._until(
            lambda: self._height(_DOOR) == _LIFTED, "the program runs, and nobody pressed Play again"
        )
        await self._stop()
        self.assertEqual(_content(), before)
        self._timeline.play()
        await self._until(lambda: self._height(_DOOR) == _LIFTED, "the program runs the second time")
        self.assertIsNone(self._extension.approval.pending)

    async def test_with_python_off_the_chat_says_why_a_program_does_not_run(self) -> None:
        """Nobody is asked about code that could not run."""
        await self._connect(ScriptedProvider(), python=False)
        self._gateway.apply([SetScript(_LOGIC, _lift(6))])
        self._timeline.play()
        await self._until(lambda: bool(self._notices()), "the chat says it")
        await _frames(20)
        [notice] = self._notices()
        self.assertIn("Python is off in the settings", notice)
        self.assertIsNone(self._extension.approval.pending)
        self.assertEqual(self._height(_DOOR), 0.0)

    async def test_a_program_that_exits_does_not_close_omniverse(self) -> None:
        """Kit replaces ``sys.exit`` with one that closes the app, and then no other test would run."""
        await self._connect(ScriptedProvider(), python=True)
        code = "import sys\ndef update(time, dt):\n    sys.exit()\n"
        self._playback.approved.add(code)
        self._gateway.apply([SetScript(_LOGIC, code)])
        before = _content()
        self._timeline.play()
        await self._until(lambda: bool(self._notices()), "the chat says it")
        await _frames(20)
        [notice] = self._notices()
        self.assertIn("exit", notice.lower())
        await self._stop()
        self.assertEqual(_content(), before)

    # ------------------------------------------------------------------ play_scene

    async def test_the_agent_plays_the_scene_and_hears_what_moved(self) -> None:
        """From the call of the model to its result. Then the timeline is as the user had it."""
        self._gateway.apply([_WALK, _OPEN])
        self._timeline.set_looping(False)
        self._timeline.set_current_time(5.0)  # it plays from the start in spite of this
        await _frames(3)
        before, end = _content(), float(self._timeline.get_end_time())
        call = ToolCall("call-play", PLAY_TOOL, '{"seconds": 2}')
        provider = ScriptedProvider([_tool_round(call), _text_round("The door opens.")])
        await self._connect(provider, python=False)
        turn = _require(self._extension.controller.submit("Does the door open?"), "turn task")
        self.assertEqual((await self._question()).tool_name, PLAY_TOOL)
        self._extension.approval.answer(_APPROVED)
        await asyncio.wait_for(turn, timeout=60)

        results = [message.tool_result for message in provider.requests[1].messages]
        [result] = [result for result in results if result is not None and result.call_id == call.id]
        self.assertFalse(result.is_error, result.content)
        self.assertNotIn("PROBLEM", result.content)
        self.assertIn(f"{_PERSON} moved from (-10, 0, 0) to (0, 0, 0)", result.content)
        self.assertIn(f"{_DOOR} moved from (0, 0, 0) to (0, 3, 0)", result.content)
        await _frames(3)
        self.assertTrue(self._timeline.is_stopped())
        self.assertFalse(self._timeline.is_looping())
        self.assertAlmostEqual(float(self._timeline.get_end_time()), end)
        self.assertEqual(_content(), before)

    async def test_stopping_the_turn_stops_the_scene(self) -> None:
        """Stop in the chat, while ``play_scene`` runs."""
        self._gateway.apply([_WALK, _OPEN])
        await _frames(3)
        before = _content()
        call = ToolCall("call-long-play", PLAY_TOOL, '{"seconds": 30}')
        await self._connect(ScriptedProvider([_tool_round(call)]), python=False)
        turn = _require(self._extension.controller.submit("Does the door open?"), "turn task")
        await self._question()
        self._extension.approval.answer(_APPROVED)
        await self._until(self._door_is_open, "the door opened")
        self._extension.controller.stop()
        await asyncio.wait({turn}, timeout=30)
        self.assertTrue(turn.done())
        await self._until(lambda: bool(self._timeline.is_stopped()), "the timeline stopped")
        await _frames(3)
        self.assertEqual(_content(), before)

    async def test_the_report_says_that_the_user_stopped_the_scene(self) -> None:
        """Stop of the timeline, while ``play_scene`` runs. What happened until then is in the report."""
        self._gateway.apply([_WALK, _OPEN])
        await _frames(3)
        playing = asyncio.ensure_future(self._playback.play(30.0))
        await self._until(self._door_is_open, "the door opened")
        self._timeline.stop()
        report = await asyncio.wait_for(playing, timeout=30)
        self.assertEqual(len(report.problems), 1, report.problems)
        self.assertIn("it was stopped or paused", report.problems[0])
        self.assertTrue(any(line.startswith(f"{_DOOR} moved") for line in report.moved), report.moved)

    # ------------------------------------------------------------------ physics

    async def test_a_ball_falls_on_the_floor_and_stop_puts_it_back(self) -> None:
        """Twice: Stop resets the simulation. ``play`` turns on an engine that is off, and says it before."""
        engine = physx_simulation().engine()
        if engine is Engine.MISSING:
            self.skipTest(f"this Kit has no {ENGINE_NAME} on this computer, so nothing can fall")
        self._gateway.apply([SetPhysics(_BALL, PhysicsBody.DYNAMIC), SetPhysics(_FLOOR, PhysicsBody.STATIC)])
        said = any(ENGINE_NAME in note for note in self._playback.notes())
        self.assertEqual(said, engine is Engine.OFF)
        for _ in range(2):
            report = await self._playback.play(5.0)  # it lands after 1, but an engine can start slowly
            self.assertEqual(report.problems, ())
            [line] = report.moved
            place = re.match(rf"{_BALL} moved from \(5, 5, 0\) to \([^,]+, ([^,]+), ", line)
            self.assertAlmostEqual(float(_require(place, line)[1]), 1.0, delta=0.1, msg=line)
            self.assertAlmostEqual(self._height(_BALL), 5.0, places=3)
        self.assertIs(physx_simulation().engine(), Engine.ON)
        self.assertEqual(self._playback.notes(), ())

    async def test_without_an_engine_the_report_says_why_nothing_falls(self) -> None:
        """Else a model would look for its mistake in the scene."""
        if physx_simulation().engine() is not Engine.MISSING:
            self.skipTest(f"this Kit has {ENGINE_NAME} on this computer")
        self._gateway.apply([_WALK, _OPEN, SetPhysics(_BALL, PhysicsBody.DYNAMIC)])
        report = await self._playback.play(2.0)
        self.assertEqual(report.still, (_BALL,))
        self.assertEqual(len(report.problems), 1, report.problems)
        self.assertIn("has no physics engine", report.problems[0])
        self.assertTrue(any(line.startswith(f"{_DOOR} moved") for line in report.moved), report.moved)
