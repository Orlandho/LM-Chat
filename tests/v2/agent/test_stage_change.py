# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""A turn only changes the stage that was open when it started (LMCHAT-83)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable

import pytest

from orlandodorival.lm_chat.agent import (
    AgentBudgets,
    AgentEvent,
    AgentSettings,
    ApprovalDecision,
    ApprovalRequest,
    ToolCallFinished,
    ToolCallingAgentLoop,
    ToolCallStarted,
    TurnEndReason,
    TurnFinished,
)
from orlandodorival.lm_chat.agent.tool_executor import STAGE_CHANGED_TEXT
from orlandodorival.lm_chat.domain import (
    JsonObject,
    Message,
    SceneSnapshot,
    SnapshotLimits,
    StreamEvent,
    ToolEffect,
    ToolExecutionError,
    ToolResult,
)

from ..tools.fake_scene import FakeScene
from .fakes import FakeGate, FakeProvider, FakeTool, text_round, tool_round


class StageScene(FakeScene):
    """A scene whose user can open another stage at any time."""

    def __init__(self) -> None:
        super().__init__()
        self.stage: object = 1
        self.during_snapshot: Callable[[], None] | None = None

    def stage_key(self) -> object:
        return self.stage

    def snapshot(self, limits: SnapshotLimits) -> SceneSnapshot:
        if self.during_snapshot is not None:
            self.during_snapshot()
        return super().snapshot(limits)

    def open_another(self) -> None:
        self.stage = 2


class SwitchingGate(FakeGate):
    """Approves, after ``meanwhile`` ran as if the user did it while the prompt was open."""

    def __init__(self, meanwhile: Callable[[], None]) -> None:
        super().__init__()
        self._meanwhile = meanwhile

    async def request(self, request: ApprovalRequest) -> ApprovalDecision:
        self._meanwhile()
        return await super().request(request)


class OpeningTool(FakeTool):
    """Its run opens another stage, as code of ``run_python`` can."""

    def __init__(
        self,
        scene: StageScene,
        effect: ToolEffect = ToolEffect.EXTERNAL,
        *,
        on_stage: bool = True,
        error: BaseException | None = None,
    ) -> None:
        super().__init__("open", effect, error=error, on_stage=on_stage)
        self._scene = scene

    async def run(self, arguments: JsonObject) -> str:
        self._scene.open_another()
        return await super().run(arguments)


def _loop(provider: FakeProvider, tool: FakeTool, gate: FakeGate, scene: FakeScene) -> ToolCallingAgentLoop:
    return _loop_with(provider, [tool], gate, scene)


def _loop_with(
    provider: FakeProvider, tools: list[FakeTool], gate: FakeGate, scene: FakeScene
) -> ToolCallingAgentLoop:
    settings = AgentSettings("m", "p", budgets=AgentBudgets(max_repairs=0))
    return ToolCallingAgentLoop(provider, tools, gate, scene, settings)


async def _collect(loop: ToolCallingAgentLoop) -> list[AgentEvent]:
    return [event async for event in loop.run_turn((), Message.user("change it"))]


def _refused(call_id: str) -> ToolResult:
    return ToolResult(call_id, "write", STAGE_CHANGED_TEXT, is_error=True)


def _results(events: list[AgentEvent]) -> list[ToolResult]:
    return [e.result for e in events if isinstance(e, ToolCallFinished)]


def _tool(effect: ToolEffect) -> FakeTool:
    """A tool that acts on the stage: any WRITE one, or an EXTERNAL one that says so."""
    return FakeTool("write", effect, on_stage=effect is ToolEffect.EXTERNAL)


@pytest.mark.parametrize("effect", [ToolEffect.WRITE, ToolEffect.EXTERNAL])
@pytest.mark.parametrize("now", [2, None], ids=["another stage", "no stage"])
async def test_approving_after_the_stage_changed_runs_nothing(effect: ToolEffect, now: object) -> None:
    scene, tool = StageScene(), _tool(effect)
    gate = SwitchingGate(lambda: setattr(scene, "stage", now))
    provider = FakeProvider(tool_round(("c1", "write", "{}")), text_round("Not done."))
    events = await _collect(_loop(provider, tool, gate, scene))
    assert len(gate.requests) == 1
    assert tool.calls == []
    assert _results(events) == [_refused("c1")]  # from the loop: trusted, and an error the window shows
    last = events[-1]
    assert isinstance(last, TurnFinished)
    assert last.reason is TurnEndReason.COMPLETED  # not a repair: max_repairs is 0


@pytest.mark.parametrize("effect", [ToolEffect.WRITE, ToolEffect.EXTERNAL])
async def test_nobody_is_asked_about_a_call_for_a_stage_that_is_gone(effect: ToolEffect) -> None:
    scene, tool, gate = StageScene(), _tool(effect), FakeGate()

    async def answer_after_the_switch() -> AsyncIterator[StreamEvent]:
        scene.open_another()
        for event in tool_round(("c1", "write", "{}")):
            yield event

    provider = FakeProvider(answer_after_the_switch, text_round("Not done."))
    events = await _collect(_loop(provider, tool, gate, scene))
    assert gate.requests == []
    assert tool.previews == []
    assert not any(isinstance(e, ToolCallStarted) for e in events)
    assert _results(events) == [_refused("c1")]


async def test_the_stage_is_compared_again_right_before_the_tool_runs() -> None:
    """The host can still do something between the approval and the run, such as drawing an event."""
    scene, tool = StageScene(), FakeTool("write", ToolEffect.WRITE)
    provider = FakeProvider(tool_round(("c1", "write", "{}")), text_round("Not done."))
    results: list[ToolResult] = []
    async for event in _loop(provider, tool, FakeGate(), scene).run_turn((), Message.user("change it")):
        if isinstance(event, ToolCallStarted):
            scene.open_another()
        elif isinstance(event, ToolCallFinished):
            results.append(event.result)
    assert tool.calls == []
    assert results == [_refused("c1")]


async def test_the_turn_belongs_to_the_stage_open_before_its_snapshot() -> None:
    scene, tool, gate = StageScene(), FakeTool("write", ToolEffect.WRITE), FakeGate()
    scene.during_snapshot = scene.open_another
    provider = FakeProvider(tool_round(("c1", "write", "{}")), text_round("Not done."))
    events = await _collect(_loop(provider, tool, gate, scene))
    assert _results(events) == [_refused("c1")]


async def test_it_stays_refused_for_the_turn_and_the_next_turn_takes_the_open_stage() -> None:
    scene, tool = StageScene(), FakeTool("write", ToolEffect.WRITE)
    gate = SwitchingGate(scene.open_another)
    provider = FakeProvider(
        tool_round(("c1", "write", "{}"), ("c2", "write", '{"a": 1}')),
        tool_round(("c3", "write", "{}")),
        text_round("Not done."),
        tool_round(("c4", "write", "{}")),
        text_round("Done."),
    )
    loop = _loop(provider, tool, gate, scene)
    assert _results(await _collect(loop)) == [_refused("c1"), _refused("c2"), _refused("c3")]
    assert [r.call_id for r in gate.requests] == ["c1"]
    assert _results(await _collect(loop)) == [ToolResult("c4", "write", "ok")]
    assert len(tool.calls) == 1


@pytest.mark.parametrize("error", [None, ToolExecutionError("a later line failed")], ids=["ok", "error"])
@pytest.mark.parametrize("same_round", [True, False], ids=["same round", "next round"])
async def test_the_turn_goes_on_in_the_stage_that_its_approved_code_opened(
    same_round: bool, error: BaseException | None
) -> None:
    """As in "make a new stage and build a table": the code opens it, the next call builds."""
    scene, gate = StageScene(), FakeGate()
    opening, tool = OpeningTool(scene, error=error), FakeTool("write", ToolEffect.WRITE)
    first, second = ("c1", "open", "{}"), ("c2", "write", "{}")
    rounds = [tool_round(first, second)] if same_round else [tool_round(first), tool_round(second)]
    provider = FakeProvider(*rounds, text_round("Done."))
    events = await _collect(_loop_with(provider, [opening, tool], gate, scene))
    assert [r.call_id for r in gate.requests] == ["c1", "c2"]  # the edit of the new stage asks
    assert _results(events)[1] == ToolResult("c2", "write", "ok")


async def test_an_edit_denied_in_the_first_stage_asks_again_in_the_one_the_code_opened() -> None:
    """Only an edit does. Other calls that the user denied, and an edit in the same stage, do not."""

    class DenyingFirst(FakeGate):
        async def request(self, request: ApprovalRequest) -> ApprovalDecision:
            await super().request(request)
            is_first = [r.tool_name for r in self.requests].count(request.tool_name) == 1
            is_denied = is_first and request.tool_name != "open"
            return ApprovalDecision.DENIED if is_denied else ApprovalDecision.APPROVED

    scene, gate = StageScene(), DenyingFirst()
    write, send = FakeTool("write", ToolEffect.WRITE), FakeTool("send", ToolEffect.EXTERNAL)
    calls = ("write", "send", "write", "open", "write", "send")
    provider = FakeProvider(
        *(tool_round((f"c{number}", name, "{}")) for number, name in enumerate(calls)), text_round("Done.")
    )
    await _collect(_loop_with(provider, [write, send, OpeningTool(scene)], gate, scene))
    assert [r.call_id for r in gate.requests] == ["c0", "c1", "c3", "c4"]
    assert (len(write.calls), send.calls) == (1, [])


async def test_code_that_opens_no_stage_does_not_forget_a_denied_edit() -> None:
    """With the approval for the session on, the edit would run without a question."""

    class DenyingEdits(FakeGate):
        async def request(self, request: ApprovalRequest) -> ApprovalDecision:
            await super().request(request)
            return ApprovalDecision.DENIED if request.tool_name == "write" else ApprovalDecision.APPROVED

    scene, gate = StageScene(), DenyingEdits()
    write = FakeTool("write", ToolEffect.WRITE)
    code = FakeTool("code", ToolEffect.EXTERNAL, on_stage=True)
    calls = enumerate(("write", "code", "write"))
    rounds = [tool_round((f"c{number}", name, "{}")) for number, name in calls]
    await _collect(_loop_with(FakeProvider(*rounds, text_round("Done.")), [write, code], gate, scene))
    assert [r.call_id for r in gate.requests] == ["c0", "c1"]


async def test_a_stage_the_user_opens_after_that_is_refused() -> None:
    scene, tool = StageScene(), FakeTool("write", ToolEffect.WRITE)

    async def answer_after_the_switch() -> AsyncIterator[StreamEvent]:
        scene.stage = 3
        for event in tool_round(("c2", "write", "{}")):
            yield event

    provider = FakeProvider(tool_round(("c1", "open", "{}")), answer_after_the_switch, text_round("No."))
    events = await _collect(_loop_with(provider, [OpeningTool(scene), tool], FakeGate(), scene))
    assert _results(events)[1] == _refused("c2")


@pytest.mark.parametrize("wait_s", [0.0, 0.001], ids=["one step", "a while"])
async def test_a_stage_the_user_opens_while_the_code_is_suspended_is_refused(wait_s: float) -> None:
    """While a call waits, the user can act: nobody can tell who opened the stage."""
    scene, tool = StageScene(), FakeTool("write", ToolEffect.WRITE)

    class Waiting(FakeTool):
        async def run(self, arguments: JsonObject) -> str:
            asyncio.get_running_loop().call_soon(scene.open_another)  # the user, meanwhile
            await asyncio.sleep(wait_s)
            return await super().run(arguments)

    waiting = Waiting("open", ToolEffect.EXTERNAL, on_stage=True)
    provider = FakeProvider(tool_round(("c1", "open", "{}"), ("c2", "write", "{}")), text_round("No."))
    events = await _collect(_loop_with(provider, [waiting, tool], FakeGate(), scene))
    assert scene.stage == 2
    assert len(waiting.calls) == 1
    assert _results(events)[1] == _refused("c2")
    assert tool.calls == []


@pytest.mark.parametrize(
    ("effect", "on_stage"),
    [
        (ToolEffect.READ, False),
        (ToolEffect.READ, True),
        (ToolEffect.WRITE, False),
        (ToolEffect.WRITE, True),
        (ToolEffect.EXTERNAL, False),
    ],
)
async def test_a_stage_opened_by_any_other_call_is_refused(effect: ToolEffect, on_stage: bool) -> None:
    """READ, WRITE, and an EXTERNAL call that does not act on the stage, as those of MCP servers."""
    scene, tool = StageScene(), FakeTool("write", ToolEffect.WRITE)
    provider = FakeProvider(tool_round(("c1", "open", "{}"), ("c2", "write", "{}")), text_round("No."))
    opening = OpeningTool(scene, effect, on_stage=on_stage)
    events = await _collect(_loop_with(provider, [opening, tool], FakeGate(), scene))
    assert len(opening.calls) == 1
    assert _results(events)[1] == _refused("c2")
    assert tool.calls == []


@pytest.mark.parametrize("effect", [ToolEffect.READ, ToolEffect.EXTERNAL])
async def test_calls_that_do_not_act_on_the_stage_still_run(effect: ToolEffect) -> None:
    scene, tool = StageScene(), FakeTool("other", effect)
    scene.during_snapshot = scene.open_another
    provider = FakeProvider(tool_round(("c1", "other", "{}")), text_round("ok"))
    await _collect(_loop(provider, tool, FakeGate(), scene))
    assert len(tool.calls) == 1


def test_the_refusal_says_what_the_user_needs_to_know() -> None:
    assert "one of its own approved calls opened it" in STAGE_CHANGED_TEXT
    for part in ("another stage was opened", "changed nothing", "send the request again", "open now"):
        assert part in STAGE_CHANGED_TEXT
