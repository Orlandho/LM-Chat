# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``cli.session``: the headless API on real usd-core, the real agent loop and a scripted provider.

Covers the acceptance rules of the CLI without a terminal: an approved WRITE changes
the stage, one undo reverts the whole turn, a denied WRITE is a no-op, the file is
written only by ``save``/``export``, and ``run_python`` exists only when enabled.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import threading
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from pathlib import Path
from typing import cast

import pytest

from orlandodorival.lm_chat.agent import (
    AgentEvent,
    AgentSettings,
    ApprovalDecision,
    ToolCallFinished,
    ToolCallingAgentLoop,
    TurnEndReason,
    TurnFinished,
)
from orlandodorival.lm_chat.app.status import AgentStatus, ModelState
from orlandodorival.lm_chat.cli.python_executor import CLI_PYTHON_HOST, StagePythonExecutor
from orlandodorival.lm_chat.cli.session import (
    EditableStage,
    LayerAwareStage,
    StageSession,
    answer_text,
    headless_system_prompt,
    open_session,
    open_stage,
)
from orlandodorival.lm_chat.domain import LMChatError, Message, Role, SceneError, StreamEvent, TextDelta
from orlandodorival.lm_chat.providers import ModelInfo
from orlandodorival.lm_chat.scene.gateway import SceneGateway

from ..agent.fakes import FakeGate, FakeProvider, Script, error_round, text_round, tool_round
from .helpers import (
    CRATE,
    CREATE_CRATE,
    CREATE_LID,
    EDIT_REFERENCE,
    EDIT_SUBLAYER,
    LID,
    ClosingProvider,
    apply_call,
    copy_example,
    factory_for,
    has_prim,
    layered_stage,
    offered_tools,
    scripted_settings,
    usd_stage,
)

SCENE_TOOLS = [
    "scene_snapshot",
    "describe_prim",
    "find_prims",
    "audit_missing_assets",
    "get_layer_stack",
    "apply_scene_ops",
    "apply_motion_ops",
    "play_scene",
]


async def _session(
    tmp_path: Path,
    provider: FakeProvider,
    decision: ApprovalDecision = ApprovalDecision.APPROVED,
    *,
    enable_python: bool = False,
) -> StageSession:
    stage = open_stage(copy_example(tmp_path))
    return await open_session(
        stage,
        scripted_settings(),
        approval=FakeGate(decision),
        enable_python=enable_python,
        provider_factory=factory_for(provider),
        environ={},
    )


async def test_approved_write_changes_the_stage_and_one_undo_reverts_the_whole_turn(tmp_path: Path) -> None:
    provider = FakeProvider(
        tool_round(apply_call("c1", CREATE_CRATE)),
        tool_round(apply_call("c2", CREATE_LID)),
        text_round("Added a crate and a lid."),
    )
    async with await _session(tmp_path, provider) as session:
        events: list[AgentEvent] = []
        finished = await session.ask("Add a crate and a lid", events.append)

        assert finished.reason is TurnEndReason.COMPLETED
        assert answer_text(finished) == "Added a crate and a lid."
        assert has_prim(session.stage, CRATE)
        assert has_prim(session.stage, LID)
        assert [e.result.is_error for e in events if isinstance(e, ToolCallFinished)] == [False, False]
        assert session.changed
        assert session.history[0] == Message.user("Add a crate and a lid")

        assert session.undo() is True

        assert not has_prim(session.stage, CRATE)
        assert not has_prim(session.stage, LID)
        assert session.history == ()
        assert not session.changed
        assert session.undo() is False


async def test_undo_reverts_one_turn_at_a_time(tmp_path: Path) -> None:
    provider = FakeProvider(
        tool_round(apply_call("c1", CREATE_CRATE)),
        text_round("crate"),
        tool_round(apply_call("c2", CREATE_LID)),
        text_round("lid"),
    )
    async with await _session(tmp_path, provider) as session:
        await session.ask("crate")
        await session.ask("lid")
        assert len(session.history) == 8

        session.undo()
        assert has_prim(session.stage, CRATE)
        assert not has_prim(session.stage, LID)
        assert len(session.history) == 4
        assert session.can_undo

        session.undo()
        assert not has_prim(session.stage, CRATE)
        assert not session.can_undo


async def test_denied_write_is_a_no_op(tmp_path: Path) -> None:
    provider = FakeProvider(tool_round(apply_call("c1", CREATE_CRATE)), text_round("Not done."))
    async with await _session(tmp_path, provider, ApprovalDecision.DENIED) as session:
        events: list[AgentEvent] = []
        await session.ask("Add a crate", events.append)

        results = [e.result for e in events if isinstance(e, ToolCallFinished)]
        assert len(results) == 1
        assert results[0].is_error
        assert "Denied" in results[0].content
        assert not has_prim(session.stage, CRATE)
        assert not session.changed


async def test_the_file_is_written_only_by_save_or_export(tmp_path: Path) -> None:
    provider = FakeProvider(tool_round(apply_call("c1", CREATE_CRATE)), text_round("ok"))
    session = await _session(tmp_path, provider)
    file = session.stage.path
    original = file.read_text(encoding="utf-8")
    await session.ask("Add a crate")
    assert file.read_text(encoding="utf-8") == original

    out = session.export(tmp_path / "copy.usda")
    assert file.read_text(encoding="utf-8") == original
    assert has_prim(open_stage(out), CRATE)
    assert session.changed  # exporting elsewhere does not save the opened file

    assert session.save() == file
    assert not session.changed
    assert has_prim(open_stage(file), CRATE)
    await session.aclose()


async def test_a_cancelled_turn_that_changed_the_stage_is_remembered_and_can_be_undone(
    tmp_path: Path,
) -> None:
    started = asyncio.Event()

    async def hang() -> AsyncIterator[StreamEvent]:
        started.set()
        await asyncio.Event().wait()
        yield TextDelta("never")

    provider = FakeProvider(text_round("Hi."), tool_round(apply_call("c1", CREATE_CRATE)), hang)
    async with await _session(tmp_path, provider) as session:
        await session.ask("hello")
        before = session.history
        task = asyncio.create_task(session.ask("Add a crate"))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert [m.role for m in session.history[2:]] == [Role.USER, Role.ASSISTANT, Role.TOOL]
        result = session.history[-1].tool_result
        assert result is not None
        assert "created: /World/Crate" in result.content
        assert has_prim(session.stage, CRATE)
        assert session.undo() is True
        assert not has_prim(session.stage, CRATE)
        assert session.history == before


async def test_a_turn_cancelled_before_any_change_leaves_the_history_as_it_was(tmp_path: Path) -> None:
    started = asyncio.Event()

    async def hang() -> AsyncIterator[StreamEvent]:
        started.set()
        await asyncio.Event().wait()
        yield TextDelta("never")

    async with await _session(tmp_path, FakeProvider(hang)) as session:
        task = asyncio.create_task(session.ask("Add a crate"))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert session.history == ()


async def test_provider_error_ends_the_turn_with_an_error(tmp_path: Path) -> None:
    async with await _session(tmp_path, FakeProvider(error_round("boom"))) as session:
        finished = await session.ask("hi")
        assert finished.reason is TurnEndReason.PROVIDER_ERROR
        assert finished.error is not None
        assert "boom" in finished.error.message


async def test_ask_raises_when_the_loop_ends_without_turn_finished(tmp_path: Path) -> None:
    class SilentLoop:
        async def run_turn(
            self, history: Sequence[Message], user_message: Message
        ) -> AsyncIterator[AgentEvent]:
            del history, user_message
            for event in ():
                yield event

    session = StageSession(SilentLoop(), open_stage(copy_example(tmp_path)))
    with pytest.raises(LMChatError, match="without TurnFinished"):
        await session.ask("hi")


async def test_open_session_offers_the_scene_tools_but_no_run_python_by_default(tmp_path: Path) -> None:
    """It is a function for other programs, and their code would run: they have to ask for it."""
    assert scripted_settings().allow_python  # that alone does not offer it here
    provider = ClosingProvider(text_round("hi"))
    session = await _session(tmp_path, provider)
    await session.ask("hello")

    assert offered_tools(provider) == SCENE_TOOLS
    assert list(session.tool_names) == SCENE_TOOLS
    assert session.model == "m-1"
    assert session.description == "Scripted: m-1"
    system = provider.requests[0].messages[0]
    assert system.role is Role.SYSTEM
    assert "Running Python code is not available here." in system.content

    await session.aclose()
    await session.aclose()
    assert provider.closed == 1


async def test_enable_python_offers_run_python_described_for_the_cli(tmp_path: Path) -> None:
    provider = FakeProvider(text_round("hi"))
    async with await _session(tmp_path, provider, enable_python=True) as session:
        await session.ask("hello")

    specs = {spec.name: spec for spec in provider.requests[0].tools}
    assert list(specs) == [*SCENE_TOOLS, "add_scene_script", "run_python"]
    assert specs["run_python"].description == CLI_PYTHON_HOST.description
    assert "omni" not in specs["run_python"].parameters_json
    prompt = provider.requests[0].messages[0].content
    assert "run_python runs Python in this process" in prompt
    assert "use it only when no other tool fits." in prompt


async def test_run_python_runs_against_the_open_stage_and_undo_reverts_it(tmp_path: Path) -> None:
    code = "from pxr import UsdGeom\nUsdGeom.Cube.Define(stage, '/World/Crate')\nprint('made it')"
    provider = FakeProvider(
        tool_round(("p1", "run_python", json.dumps({"code": code}))),
        text_round("done"),
    )
    async with await _session(tmp_path, provider, enable_python=True) as session:
        events: list[AgentEvent] = []
        await session.ask("make a crate with python", events.append)

        result = next(e.result for e in events if isinstance(e, ToolCallFinished))
        assert not result.is_error
        assert "made it" in result.content
        assert not result.trusted
        assert has_prim(session.stage, CRATE)

        session.undo()
        assert not has_prim(session.stage, CRATE)


def test_python_executor_rolls_back_a_failed_run(tmp_path: Path) -> None:
    stage = open_stage(copy_example(tmp_path))
    executor = StagePythonExecutor(stage)
    before = stage.checkpoint()

    outcome = executor.execute(
        "from pxr import UsdGeom\n"
        "UsdGeom.Cube.Define(stage, '/World/Crate')\n"
        "print('half')\n"
        "raise ValueError('nope')"
    )

    assert outcome.stdout == "half\n"
    assert outcome.error is not None
    assert "ValueError: nope" in outcome.error
    assert "rolled back" in outcome.error
    assert '<run_python>", line 4' in outcome.error
    assert stage.checkpoint() == before


def test_code_that_raises_cancelled_error_is_rolled_back(tmp_path: Path) -> None:
    stage = open_stage(copy_example(tmp_path))
    before = stage.checkpoint()

    outcome = StagePythonExecutor(stage).execute(
        "import asyncio\nstage.DefinePrim('/World/Crate', 'Cube')\nraise asyncio.CancelledError"
    )

    assert outcome.error is not None
    assert "CancelledError" in outcome.error
    assert "rolled back" in outcome.error
    assert stage.checkpoint() == before


def test_python_executor_contains_exit_and_reports_syntax_errors(tmp_path: Path) -> None:
    executor = StagePythonExecutor(open_stage(copy_example(tmp_path)))

    exited = executor.execute("print('bye')\nexit(3)")
    assert exited.stdout == "bye\n"
    assert exited.error is not None
    assert "SystemExit: 3" in exited.error

    broken = executor.execute("def (:")
    assert broken.error is not None
    assert "SyntaxError" in broken.error
    assert executor.execute("print(stage.GetPrimAtPath('/World').IsValid())").stdout == "True\n"


def _python_round(code: str) -> Script:
    return tool_round(("p1", "run_python", json.dumps({"code": code})))


def _size(stage: EditableStage, path: str) -> float:
    return usd_stage(stage).GetPrimAtPath(path).GetAttribute("size").Get()


async def _layered_session(folder: Path, provider: FakeProvider) -> StageSession:
    return await open_session(
        open_stage(layered_stage(folder)),
        scripted_settings(),
        approval=FakeGate(),
        enable_python=True,
        provider_factory=factory_for(provider),
        environ={},
    )


@pytest.mark.parametrize(
    ("code", "prim", "file"),
    [(EDIT_SUBLAYER, "/World/Box", "base.usda"), (EDIT_REFERENCE, "/World/Part", "part.usda")],
)
async def test_undo_reverts_edits_made_by_code_in_other_layers(
    tmp_path: Path, code: str, prim: str, file: str
) -> None:
    provider = FakeProvider(_python_round(code), text_round("done"))
    async with await _layered_session(tmp_path, provider) as session:
        await session.ask("resize")
        assert _size(session.stage, prim) == 42.0
        assert session.changed
        assert session.unsaved_sublayers == (str((tmp_path / file).resolve()),)

        session.undo()

        assert _size(session.stage, prim) == 1.0
        assert not session.changed
        assert session.unsaved_sublayers == ()
        stage = usd_stage(session.stage)
        assert stage.GetEditTarget().GetLayer() == stage.GetRootLayer()


@pytest.mark.parametrize(("code", "prim"), [(EDIT_SUBLAYER, "/World/Box"), (EDIT_REFERENCE, "/World/Part")])
def test_a_failed_run_rolls_back_every_layer(tmp_path: Path, code: str, prim: str) -> None:
    stage = open_stage(layered_stage(tmp_path))
    before = stage.checkpoint()

    outcome = StagePythonExecutor(stage).execute(f"{code}raise ValueError('nope')")

    assert outcome.error is not None
    assert "The stage was rolled back" in outcome.error
    assert _size(stage, prim) == 1.0
    assert stage.checkpoint() == before


def test_a_rollback_brings_back_a_sublayer_the_code_removed_with_its_earlier_edits(tmp_path: Path) -> None:
    stage = open_stage(layered_stage(tmp_path))
    executor = StagePythonExecutor(stage)
    assert executor.execute(EDIT_SUBLAYER).error is None

    outcome = executor.execute("stage.GetRootLayer().subLayerPaths.clear()\nraise ValueError")

    assert outcome.error is not None
    assert _size(stage, "/World/Box") == 42.0


def test_session_layer_edits_are_reverted_and_reported(tmp_path: Path) -> None:
    stage = open_stage(layered_stage(tmp_path))
    before = stage.checkpoint()
    executor = StagePythonExecutor(stage)
    code = (
        "from pxr import Usd\nwith Usd.EditContext(stage, stage.GetSessionLayer()):\n"
        "    stage.GetPrimAtPath('/World/Box').GetAttribute('size').Set(7.0)"
    )
    assert executor.execute(code).error is None
    assert isinstance(stage, LayerAwareStage)
    assert stage.changed_sublayers == ("session layer",)
    assert not stage.changed

    stage.restore(before)

    assert _size(stage, "/World/Box") == 1.0
    assert stage.changed_sublayers == ()


def test_undo_of_a_save_made_by_code_leaves_unsaved_changes(tmp_path: Path) -> None:
    stage = open_stage(copy_example(tmp_path))
    before = stage.checkpoint()
    code = "stage.DefinePrim('/World/Crate', 'Cube')\nstage.Save()"
    assert StagePythonExecutor(stage).execute(code).error is None
    assert isinstance(stage, LayerAwareStage)
    assert not stage.changed

    stage.restore(before)

    assert stage.changed  # the file still holds the crate
    stage.save()
    assert not has_prim(open_stage(stage.path), CRATE)


def test_ctrl_c_interrupts_running_code_and_rolls_it_back(tmp_path: Path) -> None:
    stage = open_stage(copy_example(tmp_path))
    before = stage.checkpoint()
    handler_before = signal.getsignal(signal.SIGINT)
    code = (
        "import signal\n"
        "from pxr import UsdGeom\n"
        "UsdGeom.Cube.Define(stage, '/World/Crate')\n"
        "signal.raise_signal(signal.SIGINT)\n"
        "print('not reached')"
    )

    outcome = StagePythonExecutor(stage).execute(code)

    assert outcome.error is not None
    assert "KeyboardInterrupt" in outcome.error
    assert "rolled back" in outcome.error
    assert outcome.stdout == ""
    assert stage.checkpoint() == before
    assert signal.getsignal(signal.SIGINT) is handler_before


def test_off_the_main_thread_the_sigint_handler_is_left_alone(tmp_path: Path) -> None:
    executor = StagePythonExecutor(open_stage(copy_example(tmp_path)))
    results: list[str] = []
    worker = threading.Thread(target=lambda: results.append(executor.execute("print(1 + 1)").stdout))
    worker.start()
    worker.join(30)
    assert results == ["2\n"]


def test_python_executor_reports_a_failed_rollback() -> None:
    class BrokenStage:
        usd_stage: object = None

        def checkpoint(self) -> str:
            return "before"

        def restore(self, checkpoint: str) -> None:
            raise SceneError(f"cannot restore {checkpoint}")

    outcome = StagePythonExecutor(BrokenStage()).execute("raise RuntimeError('x')")
    assert outcome.error is not None
    assert "rollback FAILED (cannot restore before)" in outcome.error


class _UnrestorableStage:
    """A real stage whose ``restore`` fails."""

    def __init__(self, stage: EditableStage) -> None:
        self._stage = stage

    @property
    def path(self) -> Path:
        return self._stage.path

    @property
    def gateway(self) -> SceneGateway:
        return self._stage.gateway

    @property
    def usd_stage(self) -> object:
        return self._stage.usd_stage

    def checkpoint(self) -> str:
        return self._stage.checkpoint()

    def restore(self, checkpoint: str) -> None:
        raise SceneError(f"cannot restore {len(checkpoint)} characters")

    def save(self) -> Path:
        return self._stage.save()

    def export(self, path: str | os.PathLike[str]) -> Path:
        return self._stage.export(path)


async def test_undo_keeps_the_step_when_restore_fails(tmp_path: Path) -> None:
    stage = _UnrestorableStage(open_stage(copy_example(tmp_path)))
    provider = FakeProvider(tool_round(apply_call("c1", CREATE_CRATE)), text_round("ok"))
    session = await open_session(
        stage, scripted_settings(), approval=FakeGate(), provider_factory=factory_for(provider), environ={}
    )
    await session.ask("hi")

    with pytest.raises(SceneError, match="cannot restore"):
        session.undo()
    assert session.can_undo
    assert len(session.history) == 4
    assert has_prim(stage, CRATE)
    await session.aclose()


def test_headless_prompt_and_answer_text() -> None:
    assert "apply_scene_ops" in headless_system_prompt(python=False)
    assert answer_text(TurnFinished(TurnEndReason.COMPLETED, ())) == ""
    messages = (Message.assistant("first"), Message.user("q"), Message.assistant("last"))
    assert answer_text(TurnFinished(TurnEndReason.COMPLETED, messages)) == "last"


async def test_the_status_knows_of_the_running_turn_and_of_what_is_not_saved(tmp_path: Path) -> None:
    provider = FakeProvider(tool_round(apply_call("c1", CREATE_CRATE)), text_round("Done."))
    session = await _session(tmp_path, provider)
    seen = [await session.status()]
    async for event in session.run_turn("Add a crate"):
        if isinstance(event, ToolCallFinished):
            seen.append(await session.status())
    seen.append(await session.status())
    session.save()
    seen.append(await session.status())
    assert [(status.turn_running, status.unsaved_changes) for status in seen] == [
        (False, False),
        (True, True),
        (False, True),
        (False, False),
    ]
    assert {status.connection for status in seen} == {ModelState.CONNECTED}
    await session.aclose()


async def test_the_status_after_a_turn_that_a_script_dropped(tmp_path: Path) -> None:
    """Python closes that turn while the next one runs."""
    session = await _session(tmp_path, FakeProvider(text_round("One."), text_round("Two.")))
    dropped = cast("AsyncGenerator[AgentEvent, None]", session.run_turn("Hi"))
    await anext(dropped)
    async for _ in session.run_turn("Hi again"):
        await dropped.aclose()
        assert (await session.status()).turn_running
    assert not (await session.status()).turn_running
    await session.aclose()


async def test_the_status_of_a_closed_session_asks_nobody(tmp_path: Path) -> None:
    """A request would open a connection that nobody closes."""

    class Counts(FakeProvider):
        asked = 0

        async def list_models(self) -> tuple[ModelInfo, ...]:
            self.asked += 1
            return await super().list_models()

    provider = Counts()
    session = await _session(tmp_path, provider)
    await session.aclose()
    asked = provider.asked
    closed = AgentStatus(ModelState.NOT_CONNECTED, "the session is closed", "m-1", unsaved_changes=False)
    assert await session.status() == closed
    assert provider.asked == asked


async def test_a_session_built_by_hand_does_not_know_about_the_model(tmp_path: Path) -> None:
    loop = ToolCallingAgentLoop(FakeProvider(), [], FakeGate(), None, AgentSettings("m-1", "p"))
    session = StageSession(loop, open_stage(copy_example(tmp_path)), model="m-1")
    assert await session.status() == AgentStatus(ModelState.UNKNOWN, model="m-1", unsaved_changes=False)
