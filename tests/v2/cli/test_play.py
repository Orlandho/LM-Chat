# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Scenes that move in the command line: the model plays them, and the file is as if nobody had (LMCHAT-144).

The real session, stage, player and console. Only the model is scripted.
"""

from __future__ import annotations

import asyncio
import json
import signal
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from orlandodorival.lm_chat.agent import AgentEvent, ToolCallFinished
from orlandodorival.lm_chat.cli.console import EXIT_OK
from orlandodorival.lm_chat.cli.session import EditableStage, StageSession, open_session, open_stage
from orlandodorival.lm_chat.domain import JsonObject, StreamEvent, TextDelta, ToolResult

from ..agent.fakes import FakeGate, FakeProvider, Script, text_round, tool_round
from .helpers import factory_for, has_prim, scripted_settings, usd_stage
from .test_main import Run, Terminal

DOOR, BALL, LOGIC = "/World/Door", "/World/Ball", "/World/Logic"
BUILD: JsonObject = {
    "ops": [
        {"action": "create_prim", "path": DOOR, "prim_type": "Cube"},
        {"action": "create_prim", "path": BALL, "prim_type": "Sphere"},
    ]
}
MOVE: JsonObject = {
    "ops": [
        {
            "action": "animate",
            "path": BALL,
            "name": "translate",
            "keys": [{"time": 0, "value": [20, 0, 0]}, {"time": 2, "value": [4, 0, 0]}],
        },
        {
            "action": "react",
            "path": DOOR,
            "watch": BALL,
            "distance": 5,
            "name": "translate",
            "value": [0, 0, 3],
        },
    ]
}
OPENS = f"""\
def update(time, dt):
    scene.set('{DOOR}', 'translate', (0, 0, 3) if time > 1.5 else (0, 0, 1))
"""
DOOR_MOVED = f"- {DOOR} moved from (0, 0, 0) to (0, 0, 3)"


def turn(*calls: tuple[str, JsonObject]) -> list[Script]:
    """A turn with one round for each call, and an answer."""
    rounds = [tool_round((f"c{name}", name, json.dumps(arguments))) for name, arguments in calls]
    return [*rounds, text_round("Done.")]


class Session:
    """A session on an empty scene, whose model makes the calls of each turn."""

    def __init__(self, folder: Path, *turns: list[Script]) -> None:
        self.provider = FakeProvider(*(script for scripts in turns for script in scripts))
        file = folder / "scene.usda"
        file.write_text(
            '#usda 1.0\n(\n    defaultPrim = "World"\n)\ndef Xform "World"\n{\n}\n', encoding="utf-8"
        )
        self.stage: EditableStage = open_stage(file)

    async def open(self, *, python: bool = False) -> StageSession:
        return await open_session(
            self.stage,
            scripted_settings(),
            approval=FakeGate(),
            enable_python=python,
            provider_factory=factory_for(self.provider),
            environ={},
        )


async def ask(session: StageSession) -> list[ToolResult]:
    """One turn, and what its calls gave."""
    events: list[AgentEvent] = []
    await session.ask("Go", events.append)
    results = [event.result for event in events if isinstance(event, ToolCallFinished)]
    assert not any(result.is_error for result in results), results
    return results


async def test_the_model_sees_the_door_open_and_the_file_is_as_if_nobody_had_played(tmp_path: Path) -> None:
    build = turn(("apply_scene_ops", BUILD), ("apply_motion_ops", MOVE))
    host = Session(
        tmp_path, turn(("play_scene", {"seconds": 1})), build, turn(("play_scene", {"seconds": 4}))
    )
    async with await host.open() as session:
        original = host.stage.checkpoint()
        await ask(session)  # a scene in which nothing moves
        assert not session.changed
        assert host.stage.checkpoint() == original

        await ask(session)
        built, content = host.stage.checkpoint(), session.content_id()
        assert session.last_turn_changed_stage
        without = session.export(tmp_path / "without.usda").read_bytes()

        (played,) = await ask(session)
        assert played.content.split("\n") == [
            "the scene played for 4 s.",
            "moved:",
            f"- {BALL} moved from (20, 0, 0) to (4, 0, 0)",
            DOOR_MOVED,
        ]
        assert session.export(tmp_path / "with.usda").read_bytes() == without
        assert (host.stage.checkpoint(), session.content_id()) == (built, content)
        assert not session.last_turn_changed_stage
        assert session.changed  # by the turn before
        assert session.unsaved_sublayers == ()
        saved = session.save().read_bytes()
        assert not session.changed
        assert b"lmchat-play" not in saved

        assert session.undo()  # the turn that played
        assert host.stage.checkpoint() == built
        assert session.undo()  # and the one that built
        assert host.stage.checkpoint() == original
        assert not has_prim(host.stage, DOOR)


async def test_undo_works_across_changes_with_a_play_between_them(tmp_path: Path) -> None:
    """A play asks for the stage itself, and from then on the history copies whole layers."""
    build = turn(("apply_scene_ops", BUILD), ("play_scene", {"seconds": 1}), ("apply_motion_ops", MOVE))
    more = turn(
        ("play_scene", {"seconds": 1}),
        ("apply_scene_ops", {"ops": [{"action": "delete_prims", "paths": [DOOR]}]}),
    )
    host = Session(tmp_path, build, more)
    async with await host.open() as session:
        original = usd_stage(host.stage).GetRootLayer().ExportToString()
        await ask(session)
        built = usd_stage(host.stage).GetRootLayer().ExportToString()
        await ask(session)
        assert not has_prim(host.stage, DOOR)
        for before in (built, original):
            assert session.undo()
            assert usd_stage(host.stage).GetRootLayer().ExportToString() == before


async def test_a_program_that_was_approved_plays_only_while_python_is_on(tmp_path: Path) -> None:
    play: tuple[str, JsonObject] = ("play_scene", {"seconds": 2})
    keep = turn(("apply_scene_ops", BUILD), ("add_scene_script", {"path": LOGIC, "code": OPENS}), play)
    host = Session(tmp_path, keep, turn(play), turn(play))
    async with await host.open(python=True) as session:
        _, kept, played = await ask(session)
        assert "Tried for one second, it changed /World/Door.xformOp:translate" in kept.content
        assert "Kit" not in kept.content
        assert "PROBLEM" not in played.content

        await session.change_settings(scripted_settings(), enable_python=False, reconnect=True)
        assert "add_scene_script" not in session.tool_names
        (played,) = await ask(session)
        assert f"PROBLEM: {LOGIC} did not run: Python is off in this session" in played.content

        await session.change_settings(scripted_settings(), enable_python=True, reconnect=True)
        (played,) = await ask(session)
        assert "PROBLEM" not in played.content


async def test_undo_takes_a_program_away_with_all_that_was_tried(tmp_path: Path) -> None:
    host = Session(
        tmp_path, turn(("apply_scene_ops", BUILD)), turn(("add_scene_script", {"path": LOGIC, "code": OPENS}))
    )
    async with await host.open(python=True) as session:
        await ask(session)
        before = host.stage.checkpoint()
        await ask(session)
        assert has_prim(host.stage, LOGIC)
        assert session.unsaved_sublayers == ()
        assert session.undo()
        assert host.stage.checkpoint() == before
        assert not has_prim(host.stage, LOGIC)


# In the console ------------------------------------------------------------------------------------


async def _sigterm_then_hang() -> AsyncIterator[StreamEvent]:
    yield TextDelta("thinking")
    signal.raise_signal(signal.SIGTERM)
    await asyncio.Event().wait()


def _rounds(*calls: tuple[str, JsonObject]) -> list[Script]:
    return turn(*calls)[:-1]


def test_a_play_is_no_change_that_is_lost(tmp_path: Path) -> None:
    calls = _rounds(
        ("play_scene", {"seconds": 1}), ("apply_scene_ops", BUILD), ("play_scene", {"seconds": 1})
    )
    run = Run(tmp_path, FakeProvider(*calls, _sigterm_then_hang))

    assert run("--prompt", "go", "--approve-writes") == 143

    assert "1 change was not saved: SIGTERM ended the session." in run.err.getvalue()


def test_a_session_that_only_played_has_nothing_to_save(tmp_path: Path) -> None:
    run = Run(tmp_path, FakeProvider(*turn(("play_scene", {"seconds": 1}))), stdin=Terminal("y\n"))

    assert run("--prompt", "Play it", "--save") == EXIT_OK

    said = run.err.getvalue()
    assert "  Play the scene for 1 seconds and stop it. Then it is again as it is now." in said
    assert "(WRITE): plays the scene and stops it; the stage is as before afterwards" in said
    assert "No unsaved changes" in run.err.getvalue()
    assert run.untouched


INTERRUPTED = """\
import pathlib, signal
def update(time, dt):
    if time > {after}:
        signal.raise_signal(signal.SIGINT)
        pathlib.Path({marker!r}).write_text('it went on')
"""


@pytest.mark.parametrize("after", [0, 1.5], ids=["while_it_is_tried", "while_the_scene_plays"])
def test_ctrl_c_stops_a_program_of_the_scene_as_it_stops_run_python(tmp_path: Path, after: float) -> None:
    """A program that does not end holds the event loop, so Ctrl-C has to reach the program itself."""

    async def wait_for_the_network() -> AsyncIterator[StreamEvent]:
        await asyncio.Event().wait()  # a real provider waits here, where the cancellation arrives
        yield TextDelta("not reached")

    marker = tmp_path / "marker.txt"
    code = INTERRUPTED.format(after=after, marker=str(marker))
    calls = _rounds(("add_scene_script", {"path": LOGIC, "code": code}), ("play_scene", {"seconds": 3}))
    if not after:
        calls.pop()
    before = signal.getsignal(signal.SIGINT)
    typed = Terminal("go\n" + "y\n" * len(calls) + "/quit\n")
    run = Run(tmp_path, FakeProvider(*calls, wait_for_the_network), stdin=typed)

    assert run("--enable-run-python") == EXIT_OK

    assert not marker.exists()
    assert "turn cancelled" in run.err.getvalue()
    assert "not reached" not in run.out.getvalue()
    assert signal.getsignal(signal.SIGINT) is before
