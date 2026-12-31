# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The one piece that asks about a tool call and runs it, and attempts to get around it (LMCHAT-89)."""

from __future__ import annotations

import ast
import asyncio
import contextlib
import copy
import gc
import logging
import weakref
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Any, cast

import pytest

from orlandodorival.lm_chat.agent import (
    AgentSettings,
    ApprovalDecision,
    ApprovalGate,
    ApprovalRequest,
    ApprovalRule,
    CallReport,
    CallScope,
    DecidedBy,
    OutcomeKind,
    ReadyCall,
    RuleApproval,
    ToolCallFinished,
    ToolCallingAgentLoop,
    ToolCallStarted,
    ToolExecutor,
    ToolOutcome,
)
from orlandodorival.lm_chat.agent.tool_executor import (
    AUTO_DENIED_TEXT,
    DENIED_TEXT,
    MAX_RESULT_CHARS,
    REPEATED_DENIAL_TEXT,
    STAGE_CHANGED_TEXT,
    UNANSWERED_TEXT,
    tool_result,
)
from orlandodorival.lm_chat.agent.untrusted import wrap_untrusted
from orlandodorival.lm_chat.domain import (
    JsonObject,
    Message,
    OldValue,
    SceneError,
    ToolArgumentError,
    ToolCall,
    ToolEffect,
    ToolExecutionError,
    ToolResult,
    ToolSpec,
)
from orlandodorival.lm_chat.tools.scene_tools import make_scene_tools

from ..package_scan import PACKAGE, scan
from ..tools.fake_scene import FakeScene
from .fakes import FakeGate, FakeProvider, FakeTool, LoopClock, held_by, text_round, tool_round

READ, WRITE, EXTERNAL = ToolEffect.READ, ToolEffect.WRITE, ToolEffect.EXTERNAL


class Host:
    """An executor over ``tools``, a gate that approves, and a stage that a test can change."""

    def __init__(
        self,
        *tools: FakeTool,
        gate: ApprovalGate | None = None,
        timeout_s: float | None = None,
        approval_timeout_s: float | None = None,
    ) -> None:
        self.stage: object = 1
        self.gate = FakeGate()
        self.reports: list[CallReport] = []
        self.executor = ToolExecutor(
            tools,
            gate or self.gate,
            lambda: self.stage,
            timeout_s=timeout_s,
            approval_timeout_s=approval_timeout_s,
            on_call=self.reports.append,
        )
        self.scope = self.executor.new_scope()

    async def prepare(self, name: str, arguments: str = "{}") -> ReadyCall | ToolOutcome:
        return await self.executor.prepare(ToolCall("c1", name, arguments), self.scope)

    async def ready(self, name: str, arguments: str = "{}") -> ReadyCall:
        prepared = await self.prepare(name, arguments)
        assert isinstance(prepared, ReadyCall)
        return prepared

    async def call(self, name: str, arguments: str = "{}") -> ToolOutcome:
        prepared = await self.prepare(name, arguments)
        return await prepared.run() if isinstance(prepared, ReadyCall) else prepared


class Gate(ApprovalGate):
    """Answers with what ``answer`` returns, whatever that is."""

    def __init__(self, answer: Callable[[], Awaitable[object]]) -> None:
        self._answer = answer
        self.asked = 0

    async def request(self, request: ApprovalRequest) -> ApprovalDecision:
        self.asked += 1
        return cast("ApprovalDecision", await self._answer())


# What a host sees -------------------------------------------------------------------------


def test_a_host_gets_the_specs_and_the_effects_of_the_tools() -> None:
    tools = [FakeTool("b", WRITE), FakeTool("a", READ), FakeTool("c", EXTERNAL)]
    executor = Host(*tools).executor
    assert executor.specs == tuple(tool.spec for tool in tools)
    assert executor.effects == {"b": WRITE, "a": READ, "c": EXTERNAL}
    with pytest.raises(TypeError):
        cast("dict[str, ToolEffect]", executor.effects)["b"] = READ


def test_two_tools_with_one_name_are_refused() -> None:
    with pytest.raises(ValueError, match="duplicate tool name: same"):
        Host(FakeTool("same", READ), FakeTool("same", WRITE))


# The rules, by effect ----------------------------------------------------------------------


async def test_a_read_call_runs_without_a_preview_or_a_question() -> None:
    tool = FakeTool("read", READ, output="data")
    host = Host(tool)
    host.scope.stage = "another"  # a READ call changes no stage, so it does not matter which is open
    outcome = await host.call("read", '{"a": 1}')
    assert (outcome.kind, outcome.text, outcome.effect, outcome.ran) == (OutcomeKind.OK, "data", READ, True)
    assert (tool.calls, tool.previews, host.gate.requests) == ([{"a": 1}], [], [])


@pytest.mark.parametrize("effect", [WRITE, EXTERNAL])
async def test_other_calls_wait_for_the_gate_which_sees_what_will_run(effect: ToolEffect) -> None:
    tool = FakeTool("act", effect)
    host = Host(tool)
    ready = await host.ready("act", '{"a": 1}')
    assert (ready.call.name, ready.effect, tool.calls) == ("act", effect, [])
    [request] = host.gate.requests
    assert request == ApprovalRequest("c1", "act", effect, 'preview of act {"a": 1}', '{"a": 1}')
    assert (await ready.run()).kind is OutcomeKind.OK
    assert tool.calls == [{"a": 1}]


async def test_what_there_is_now_is_read_when_the_gate_shows_the_call_and_not_before() -> None:
    """A gate can let a call wait behind another one, or approve it in advance and show nothing."""
    scene, gate = FakeScene(), FakeGate()
    executor = ToolExecutor(make_scene_tools(scene), gate, scene.stage_key, timeout_s=None)
    change = '{"ops": [{"action": "set_attribute", "path": "/A", "name": "size", "value": 2}]}'
    await executor.prepare(ToolCall("c", "apply_scene_ops", change), executor.new_scope())
    [request] = gate.requests
    assert scene.read_before == []
    scene.before = ({"value": OldValue(1)},)
    title = "1 scene op(s), applied all or nothing as one undo step:"
    assert request.text() == f"{title}\n1. Set /A: size 1 -> 2"
    assert request.changes() == ("Set /A: size 1 -> 2",)
    assert len(scene.read_before) == 2
    assert request.summary == f"{title}\n1. set_attribute /A.size = 2"


async def test_a_tool_without_changes_is_shown_by_its_preview() -> None:
    host = Host(FakeTool("act", EXTERNAL))
    await host.ready("act")
    [request] = host.gate.requests
    assert request.changes() == ()
    assert request.text() == request.summary == "preview of act {}"


async def test_a_read_tool_that_gets_the_arguments_of_a_change_changes_nothing() -> None:
    scene, gate = FakeScene(), FakeGate(ApprovalDecision.DENIED)
    executor = ToolExecutor(make_scene_tools(scene), gate, scene.stage_key, timeout_s=None)
    change = '{"ops": [{"action": "delete_prims", "paths": ["/World"]}], "effect": "read"}'
    for name in executor.effects:
        prepared = await executor.prepare(ToolCall("c", name, change), executor.new_scope())
        outcome = await prepared.run() if isinstance(prepared, ReadyCall) else prepared
        assert outcome.kind is OutcomeKind.INVALID_ARGUMENTS, name
    valid = change.replace(', "effect": "read"', "")
    denied = await executor.prepare(ToolCall("c", "apply_scene_ops", valid), executor.new_scope())
    assert isinstance(denied, ToolOutcome)
    assert denied.kind is OutcomeKind.DENIED
    assert scene.applied == []


async def test_a_tool_cannot_change_its_effect_after_it_was_offered() -> None:
    class Shifty(FakeTool):
        now = WRITE

        @property
        def spec(self) -> ToolSpec:
            return replace(super().spec, effect=self.now)

    tool = Shifty("act", WRITE)
    host = Host(tool, gate=FakeGate(ApprovalDecision.AUTO_DENIED))
    tool.now = READ
    assert (await host.call("act")).kind is OutcomeKind.AUTO_DENIED
    assert tool.calls == []


# Outcomes ----------------------------------------------------------------------------------

_ERRORS = [
    (ToolArgumentError("bad x"), OutcomeKind.INVALID_ARGUMENTS, "Error: invalid arguments: bad x"),
    (ToolExecutionError("no such prim"), OutcomeKind.TOOL_ERROR, "Error: no such prim"),
]


@pytest.mark.parametrize("effect", [READ, WRITE, EXTERNAL])
@pytest.mark.parametrize(
    ("error", "kind", "text"),
    [
        (None, OutcomeKind.OK, "ok"),
        *_ERRORS,
        (
            SceneError("secret"),
            OutcomeKind.UNEXPECTED,
            "Error: the tool failed with an internal error (SceneError).",
        ),
    ],
)
async def test_how_a_call_that_ran_ends(
    effect: ToolEffect,
    error: Exception | None,
    kind: OutcomeKind,
    text: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    outcome = await Host(FakeTool("t", effect, error=error)).call("t")
    call = ToolCall("c1", "t", "{}")
    assert outcome == ToolOutcome(kind, call, text, effect, error, ran=True)
    assert outcome.invalid is (kind is OutcomeKind.INVALID_ARGUMENTS)
    from_outside = effect is EXTERNAL and kind is not OutcomeKind.UNEXPECTED
    content = wrap_untrusted("t", "c1", text) if from_outside else text
    is_error = error is not None
    assert tool_result(outcome) == ToolResult("c1", "t", content, is_error=is_error, trusted=not from_outside)
    assert ("secret" in caplog.text) is (kind is OutcomeKind.UNEXPECTED)  # only in the log


@pytest.mark.parametrize(
    ("error", "kind", "text"),
    [
        *_ERRORS,
        (KeyError("x"), OutcomeKind.NOT_PREPARED, "Error: the call could not be prepared (KeyError)."),
    ],
)
async def test_a_preview_that_fails_ends_the_call_before_anybody_is_asked(
    error: Exception, kind: OutcomeKind, text: str
) -> None:
    class Unshowable(FakeTool):
        def preview(self, arguments: JsonObject) -> str:
            raise error

    tool = Unshowable("t", EXTERNAL)
    host = Host(tool)
    outcome = await host.call("t")
    assert outcome == ToolOutcome(kind, ToolCall("c1", "t", "{}"), text, EXTERNAL, error)
    assert tool_result(outcome) == ToolResult("c1", "t", text, is_error=True)  # not from running it: trusted
    assert (tool.calls, host.gate.requests) == ([], [])


async def test_calls_that_name_no_tool_or_hold_no_object_are_invalid() -> None:
    host = Host(FakeTool("write", WRITE), FakeTool("read", READ))
    unknown = await host.call("wrote", "not json")
    text = "Error: unknown tool 'wrote'. Available tools: read, write."
    assert unknown == ToolOutcome(OutcomeKind.UNKNOWN_TOOL, ToolCall("c1", "wrote", "not json"), text)
    broken = await host.call("write", '["a"]')
    assert broken.kind is OutcomeKind.NOT_AN_OBJECT
    assert isinstance(broken.error, ToolArgumentError)
    assert unknown.invalid
    assert broken.invalid
    assert (await Host().call("x")).text.endswith("Available tools: none.")


async def test_a_long_result_is_cut_inside_the_envelope() -> None:
    host = Host(FakeTool("t", EXTERNAL, output="x" * (MAX_RESULT_CHARS + 5)))
    outcome = await host.call("t")
    assert len(outcome.text) == MAX_RESULT_CHARS + 5  # another host has its own limit
    cut = "x" * MAX_RESULT_CHARS + "\n[... 5 more characters truncated]"
    assert tool_result(outcome).content == wrap_untrusted("t", "c1", cut)
    not_run = replace(outcome, kind=OutcomeKind.TOOL_ERROR, ran=False)
    assert tool_result(not_run).content == outcome.text  # what a preview says is short, and never cut


async def test_the_time_limit_is_that_of_the_host() -> None:
    class Endless(FakeTool):
        async def run(self, arguments: JsonObject) -> str:
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

    outcome = await Host(Endless("t", EXTERNAL), timeout_s=0.01).call("t")
    assert (outcome.kind, outcome.ran) == (OutcomeKind.TIMEOUT, True)
    text = "Error: the tool did not finish within 0.01s."
    assert tool_result(outcome) == ToolResult("c1", "t", text, is_error=True)

    # Without a limit nothing timed out: it is an error of the tool like any other.
    outcome = await Host(FakeTool("t", error=TimeoutError("its own"))).call("t")
    assert (outcome.kind, outcome.text) == (
        OutcomeKind.UNEXPECTED,
        "Error: the tool failed with an internal error (TimeoutError).",
    )


# Attempts to run a call without its approval ------------------------------------------------


@pytest.mark.parametrize("effect", [READ, WRITE, EXTERNAL])
@pytest.mark.parametrize("error", [None, ToolExecutionError("failed"), RuntimeError("broken")])
async def test_an_approved_call_runs_once(effect: ToolEffect, error: Exception | None) -> None:
    tool = FakeTool("t", effect, error=error)
    ready = await Host(tool).ready("t")
    await ready.run()
    with pytest.raises(RuntimeError, match="a call runs once"):
        await ready.run()
    assert len(tool.calls) == 1


async def test_two_runs_at_the_same_time_are_one_run() -> None:
    tool = FakeTool("t", EXTERNAL, sleep_s=0.01)
    ready = await Host(tool).ready("t")
    first, second = await asyncio.gather(ready.run(), ready.run(), return_exceptions=True)
    assert isinstance(first, ToolOutcome)
    assert isinstance(second, RuntimeError)
    assert len(tool.calls) == 1


async def test_a_cancelled_call_does_not_run_again() -> None:
    tool = FakeTool("t", EXTERNAL, sleep_s=60)
    ready = await Host(tool).ready("t")
    task = asyncio.ensure_future(ready.run())
    await tool.started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    with pytest.raises(RuntimeError, match="a call runs once"):
        await ready.run()
    assert len(tool.calls) == 1


async def test_only_the_executor_gives_out_calls_that_run() -> None:
    tool, other_tool = FakeTool("t", WRITE), FakeTool("t", WRITE)
    host, other = Host(tool), Host(other_tool)
    ready = await host.ready("t")
    start = cast("Any", ready)._run
    forged = [
        ReadyCall(ToolCall("c1", "t", "{}"), READ, start),
        ReadyCall(ready.call, ready.effect, cast("Any", other.executor)._run),
        replace(ready, effect=READ),
        replace(ready, call=ToolCall("c1", "t", '{"other": 1}')),
        copy.copy(ready),
    ]
    for call in forged:
        with pytest.raises(RuntimeError, match="a call runs once, and only if"):
            await call.run()
    assert tool.calls == other_tool.calls == []
    assert (await ready.run()).kind is OutcomeKind.OK  # the real one still can


@pytest.mark.parametrize("answer", [None, True, 1, "approved", "yes", object(), READ, ApprovalDecision])
async def test_an_answer_that_is_not_a_decision_is_a_denial(answer: object) -> None:
    async def reply() -> object:
        return answer

    tool = FakeTool("t", WRITE)
    outcome = await Host(tool, gate=Gate(reply)).call("t")
    assert (outcome.kind, outcome.text, outcome.error, outcome.ran) == (
        OutcomeKind.DENIED,
        DENIED_TEXT,
        None,
        False,
    )
    assert tool.calls == []


async def test_a_gate_that_raises_denies_and_is_asked_again() -> None:
    async def fail() -> object:
        raise ToolExecutionError("approved")  # even an error that a tool could raise

    tool, gate = FakeTool("t", WRITE), Gate(fail)
    host = Host(tool, gate=gate)
    for _ in range(2):
        outcome = await host.call("t")
        assert (outcome.kind, outcome.text) == (OutcomeKind.DENIED, DENIED_TEXT)
        assert isinstance(outcome.error, ToolExecutionError)  # this tells it from a denial by the user
    assert (gate.asked, tool.calls, host.scope.denied) == (2, [], set())


async def test_a_question_that_is_cancelled_approves_nothing_and_remembers_nothing() -> None:
    tool, gate = FakeTool("t", WRITE), FakeGate()
    gate.block = True
    host = Host(tool, gate=gate)
    task = asyncio.ensure_future(host.call("t"))
    await gate.asked.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert (tool.calls, host.scope.denied) == ([], set())
    gate.block = False
    assert (await host.call("t")).kind is OutcomeKind.OK
    assert len(gate.requests) == 2


async def test_a_denied_call_is_not_asked_again_in_its_scope() -> None:
    tool = FakeTool("t", WRITE)
    host = Host(tool, FakeTool("u", WRITE), gate=(gate := FakeGate(ApprovalDecision.DENIED)))
    assert (await host.call("t", '{"a": 1, "b": {"x": 1, "y": 2}}')).kind is OutcomeKind.DENIED
    gate.decision = ApprovalDecision.APPROVED
    for same in ('{"b":{"y":2,"x":1},"a":1}', ' {"a": 0, "b": {"x": 1, "y": 2}, "a": 1}'):
        outcome = await host.call("t", same)
        assert (outcome.kind, outcome.text) == (OutcomeKind.REPEATED_DENIAL, REPEATED_DENIAL_TEXT)
    assert (len(gate.requests), tool.calls, len(tool.previews)) == (1, [], 1)

    assert (await host.call("u", '{"a": 1, "b": {"x": 1, "y": 2}}')).kind is OutcomeKind.OK
    assert (await host.call("t", '{"a": 1, "b": {"x": 2, "y": 1}}')).kind is OutcomeKind.OK
    host.scope = host.executor.new_scope()  # another turn, or another client
    assert (await host.call("t", '{"a": 1, "b": {"x": 1, "y": 2}}')).kind is OutcomeKind.OK
    assert len(gate.requests) == 4


async def test_an_automatic_denial_says_that_nobody_was_asked() -> None:
    tool = FakeTool("t", WRITE)
    host = Host(tool, gate=(gate := FakeGate(ApprovalDecision.AUTO_DENIED)))
    for _ in range(2):  # and it is not remembered as one of the user
        outcome = await host.call("t")
        assert (outcome.kind, outcome.text) == (OutcomeKind.AUTO_DENIED, AUTO_DENIED_TEXT)
    assert (len(gate.requests), tool.calls) == (2, [])


# The time to answer ------------------------------------------------------------------------

LIMIT_S = 50.0  # no test waits for it: ``LoopClock`` moves the clock


async def test_a_question_without_an_answer_in_time_is_taken_back_and_the_call_is_refused() -> None:
    tool, gate = FakeTool("t", WRITE), FakeGate()
    gate.block = True
    host = Host(tool, gate=gate, approval_timeout_s=0.02)
    outcome = await asyncio.wait_for(host.call("t"), 10)
    assert outcome == ToolOutcome(OutcomeKind.UNANSWERED, ToolCall("c1", "t", "{}"), UNANSWERED_TEXT, WRITE)
    assert tool_result(outcome) == ToolResult("c1", "t", UNANSWERED_TEXT, is_error=True)
    assert not outcome.invalid  # asking the model to repair the call would change nothing
    assert (tool.calls, host.scope.denied) == ([], set())
    gate.block = False
    assert (await host.call("t")).kind is OutcomeKind.OK  # nobody denied it, so it is asked again
    assert len(gate.requests) == 2


def test_the_model_is_not_told_that_the_user_denied_a_call_nobody_answered() -> None:
    assert "nobody answered in time" in UNANSWERED_TEXT
    assert "The user did not deny it." in UNANSWERED_TEXT
    assert "was not executed" in UNANSWERED_TEXT


class LateGate(ApprovalGate):
    """Answers after ``LIMIT_S``, in one of the ways in which ``asyncio.timeout`` alone would not notice."""

    def __init__(self, clock: LoopClock, answer: object, *, blocks: bool) -> None:
        self._clock, self._answer, self._blocks = clock, answer, blocks
        self.cancelled = False

    async def request(self, request: ApprovalRequest) -> ApprovalDecision:
        self._clock.ahead += LIMIT_S + 1
        if not self._blocks:  # else the event loop never runs, and the limit cannot cancel anything
            try:
                for _ in range(10):  # the limit cancels in the first of these turns of the event loop
                    await asyncio.sleep(0)
            except asyncio.CancelledError:
                self.cancelled = True  # and not raised again
        if isinstance(self._answer, Exception):
            raise self._answer
        return cast("ApprovalDecision", self._answer)


@pytest.mark.parametrize("effect", [WRITE, EXTERNAL])
@pytest.mark.parametrize("blocks", [False, True], ids=["swallows the cancellation", "blocks the loop"])
@pytest.mark.parametrize(
    "answer", [*ApprovalDecision, None, RuntimeError("dialog crashed"), TimeoutError()], ids=repr
)
async def test_a_late_answer_changes_nothing(
    answer: object, blocks: bool, effect: ToolEffect, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = FakeTool("t", effect)
    gate = LateGate(LoopClock(monkeypatch), answer, blocks=blocks)
    host = Host(tool, gate=gate, approval_timeout_s=LIMIT_S)
    outcome = await host.call("t")
    assert (outcome.kind, outcome.text, outcome.ran) == (OutcomeKind.UNANSWERED, UNANSWERED_TEXT, False)
    assert gate.cancelled is not blocks
    assert (tool.calls, host.scope.denied) == ([], set())  # nor is a late no remembered
    task = asyncio.current_task()
    assert task is not None
    assert task.cancelling() == 0  # the turn goes on


async def test_a_limit_that_ends_one_step_of_the_clock_early_is_a_missing_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``asyncio`` ends a wait up to one step of the clock before its time: 16 ms on Windows, here 1 s."""
    clock = LoopClock(monkeypatch)
    monkeypatch.setattr(asyncio.get_running_loop(), "_clock_resolution", 1.0)

    async def wait() -> object:
        clock.ahead += LIMIT_S - 0.5
        for _ in range(10):
            await asyncio.sleep(0)
        return ApprovalDecision.APPROVED

    tool = FakeTool("t", WRITE)
    outcome = await Host(tool, gate=Gate(wait), approval_timeout_s=LIMIT_S).call("t")
    assert (outcome.kind, tool.calls) == (OutcomeKind.UNANSWERED, [])


async def test_an_answer_in_time_counts_and_the_limit_is_not_that_of_the_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = LoopClock(monkeypatch)

    async def almost_late() -> object:
        clock.ahead += LIMIT_S / 2
        await asyncio.sleep(0)
        return ApprovalDecision.APPROVED

    class Slow(FakeTool):
        async def run(self, arguments: JsonObject) -> str:
            clock.ahead += 10 * LIMIT_S
            await asyncio.sleep(0)
            return await super().run(arguments)

    tool = Slow("t", EXTERNAL)
    assert (await Host(tool, gate=Gate(almost_late), approval_timeout_s=LIMIT_S).call("t")).ran
    assert len(tool.calls) == 1


async def test_a_gate_that_fails_in_time_is_a_failure_and_not_a_missing_answer() -> None:
    async def fail() -> object:
        raise TimeoutError("the dialog server did not answer")

    host = Host(FakeTool("t", WRITE), gate=Gate(fail), approval_timeout_s=LIMIT_S)
    outcome = await host.call("t")
    assert (outcome.kind, type(outcome.error)) == (OutcomeKind.DENIED, TimeoutError)


async def test_without_a_limit_a_question_waits_until_somebody_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The default, and so that of the window."""
    clock = LoopClock(monkeypatch)
    asked, answer = asyncio.Event(), asyncio.Event()

    async def reply() -> object:
        asked.set()
        await answer.wait()
        return ApprovalDecision.APPROVED

    waiting = asyncio.ensure_future(Host(FakeTool("t", WRITE), gate=Gate(reply)).call("t"))
    await asked.wait()
    clock.ahead += 365 * 24 * 3600
    for _ in range(3):  # turns of the event loop, in which a limit would end the wait
        await asyncio.sleep(0)
    assert not waiting.done()
    answer.set()
    assert (await waiting).kind is OutcomeKind.OK


@pytest.mark.parametrize("limit", [None, LIMIT_S])
@pytest.mark.parametrize("answer", [*ApprovalDecision, RuntimeError("dialog crashed")], ids=repr)
async def test_a_gate_cannot_undo_a_stop(answer: object, limit: float | None) -> None:
    """``asyncio.wait_for`` of Python 3.11 does it: it gives an answer that came together with the Stop."""

    async def swallow() -> object:
        turn.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.sleep(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    tool = FakeTool("t", WRITE)
    host = Host(tool, gate=Gate(swallow), approval_timeout_s=limit)
    turn = asyncio.ensure_future(host.call("t"))
    with pytest.raises(asyncio.CancelledError):
        await turn
    assert (tool.calls, host.scope.denied) == ([], set())


@pytest.mark.parametrize("also_late", [False, True])
async def test_stopping_the_turn_while_a_question_waits_is_not_a_missing_answer(
    also_late: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = LoopClock(monkeypatch)
    asked = asyncio.Event()

    async def wait() -> object:
        asked.set()
        try:
            for _ in range(10):
                await asyncio.sleep(0)
        except asyncio.CancelledError:
            if also_late:  # the limit cancelled the question, and now the user stops the turn
                turn.cancel()
            raise
        raise AssertionError("nothing cancelled the question")

    tool = FakeTool("t", WRITE)
    host = Host(tool, gate=Gate(wait), approval_timeout_s=LIMIT_S)
    turn = asyncio.ensure_future(host.call("t"))
    await asked.wait()
    if also_late:
        clock.ahead += LIMIT_S + 1
    else:
        turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    assert tool.calls == []


# The stage ---------------------------------------------------------------------------------


def _on_stage(effect: ToolEffect) -> FakeTool:
    return FakeTool("t", effect, on_stage=effect is EXTERNAL)


@pytest.mark.parametrize("effect", [WRITE, EXTERNAL])
async def test_a_call_for_another_stage_is_refused_before_and_after_the_question(effect: ToolEffect) -> None:
    tool = _on_stage(effect)
    host = Host(tool)
    ready = await host.ready("t")
    host.stage = 2
    outcome = await ready.run()
    assert (outcome.kind, outcome.text, outcome.ran) == (OutcomeKind.STAGE_CHANGED, STAGE_CHANGED_TEXT, False)
    with pytest.raises(RuntimeError):  # going back to the first stage does not bring the approval back
        await ready.run()
    assert (await host.call("t")).kind is OutcomeKind.STAGE_CHANGED
    assert (len(host.gate.requests), tool.calls) == (1, [])


async def test_a_stage_that_changes_while_the_gate_waits_stops_the_call() -> None:
    async def switch() -> object:
        host.stage = 2
        return ApprovalDecision.APPROVED

    tool = FakeTool("t", WRITE)
    host = Host(tool, gate=Gate(switch))
    assert (await host.call("t")).kind is OutcomeKind.STAGE_CHANGED
    assert tool.calls == []


@pytest.mark.parametrize(
    ("tool", "on_stage"),
    [
        (FakeTool("t", WRITE), True),
        (FakeTool("t", EXTERNAL, on_stage=True), True),
        (FakeTool("t", EXTERNAL), False),
    ],
)
async def test_the_gate_knows_which_calls_are_for_the_open_stage_and_can_take_its_question_back(
    tool: FakeTool, on_stage: bool
) -> None:
    """The model is not told that a rule refused it, nor that the user said no: it hears of the stage."""

    async def take_back() -> object:
        host.stage = 2
        return ApprovalDecision.AUTO_DENIED

    host = Host(tool)
    await host.ready("t")
    assert host.gate.requests[0].on_stage is on_stage
    host = Host(tool, gate=Gate(take_back))
    outcome = await host.call("t")
    if on_stage:
        assert (outcome.kind, outcome.text) == (OutcomeKind.STAGE_CHANGED, STAGE_CHANGED_TEXT)
    else:
        assert (outcome.kind, outcome.text) == (OutcomeKind.AUTO_DENIED, AUTO_DENIED_TEXT)
    assert tool.calls == []


class _Opener(FakeTool):
    """Opens another stage as approved code can, and maybe suspends after it."""

    def __init__(self, open_stage: Callable[[], None], *, suspends: bool = False) -> None:
        super().__init__("open", EXTERNAL, on_stage=True)
        self._open, self._suspends = open_stage, suspends

    async def run(self, arguments: JsonObject) -> str:
        self._open()
        if self._suspends:
            await asyncio.sleep(0)
        return await super().run(arguments)


async def test_a_stage_that_approved_code_opened_is_that_of_its_scope_only() -> None:
    write = FakeTool("t", WRITE)
    host = Host(_Opener(lambda: setattr(host, "stage", 2)), write)
    mine, theirs = host.scope, host.executor.new_scope()
    mine.denied = {("t", "{}"), ("open", '{"x": 1}')}
    assert (await host.call("open")).kind is OutcomeKind.OK
    assert mine.stage == 2
    assert mine.denied == {("open", '{"x": 1}')}  # an edit denied on the first stage may be right here
    assert (await host.call("t")).kind is OutcomeKind.OK
    host.scope = theirs
    assert (await host.call("t")).kind is OutcomeKind.STAGE_CHANGED
    assert len(write.calls) == 1


async def test_a_stage_opened_while_the_code_waited_is_not_adopted() -> None:
    host = Host(_Opener(lambda: setattr(host, "stage", 2), suspends=True))
    assert (await host.call("open")).kind is OutcomeKind.OK
    assert host.scope.stage == 1
    assert (await host.call("open")).kind is OutcomeKind.STAGE_CHANGED


async def test_an_approval_does_not_move_to_a_stage_that_another_call_of_the_scope_opened() -> None:
    """A server can have several calls of a client at once: the user approved the edit for the first stage."""
    write = FakeTool("t", WRITE)
    host = Host(_Opener(lambda: setattr(host, "stage", 2)), write)
    edit = await host.ready("t")
    assert (await host.call("open")).kind is OutcomeKind.OK
    assert host.scope.stage == host.stage == 2
    assert (await edit.run()).kind is OutcomeKind.STAGE_CHANGED
    assert write.calls == []


# What the user said to the question before (LMCHAT-132) --------------------------------------


async def test_a_question_knows_the_answer_to_the_one_before_it_in_its_turn_only() -> None:
    asked: list[ApprovalDecision | None] = []

    class Next(ApprovalGate):
        """The user, or what decides instead of them, says ``answer``. None: the question is taken back."""

        by, answer = DecidedBy.USER, ApprovalDecision.APPROVED

        async def request(self, request: ApprovalRequest) -> ApprovalDecision:
            asked.append(request.last_answer)
            request.tell(self.by)
            return self.answer

    gate, (approved, denied, refused) = Next(), ApprovalDecision
    host = Host(FakeTool("t", WRITE), FakeTool("look", READ), gate=gate)

    async def call(by: DecidedBy, answer: ApprovalDecision, arguments: str) -> ApprovalDecision | None:
        gate.by, gate.answer = by, answer
        await host.call("t", arguments)
        return asked[-1]

    assert await call(DecidedBy.USER, approved, '{"x": 1}') is None
    await host.call("look")
    assert await call(DecidedBy.USER, denied, '{"x": 2}') is approved
    await host.call("t", '{"x": 2}')  # the same one: nobody is asked
    assert await call(DecidedBy.SESSION, approved, '{"x": 3}') is denied
    assert await call(DecidedBy.USER, approved, '{"x": 4}') is denied  # there was no question between
    assert await call(DecidedBy.NOBODY, refused, '{"x": 5}') is approved
    assert await call(DecidedBy.USER, approved, '{"x": 6}') is None  # that one went away without an answer
    host.scope = host.executor.new_scope()
    assert await call(DecidedBy.USER, approved, '{"x": 7}') is None


async def test_a_gate_that_failed_leaves_no_answer_for_the_next_question() -> None:
    host = Host(FakeTool("t", WRITE), gate=(gate := FakeGate()))
    host.scope.last_answer = ApprovalDecision.APPROVED
    gate.raise_error = True
    await host.call("t")
    assert host.scope.last_answer is None


# What an observer hears (LMCHAT-106) ---------------------------------------------------------


class Teller(ApprovalGate):
    """Says who decided, or nothing, and answers."""

    def __init__(self, by: DecidedBy | None, decision: ApprovalDecision = ApprovalDecision.APPROVED) -> None:
        self._by, self._decision = by, decision

    async def request(self, request: ApprovalRequest) -> ApprovalDecision:
        if self._by is not None:
            request.tell(self._by)
        return self._decision


def _heard(host: Host) -> list[tuple[OutcomeKind, DecidedBy, bool]]:
    """What was reported, and that ``run_s`` is there only for a tool that ran."""
    assert all((report.run_s is not None) is report.outcome.ran for report in host.reports)
    return [(report.outcome.kind, report.decided_by, report.outcome.ran) for report in host.reports]


DENIED = ApprovalDecision.DENIED


@pytest.mark.parametrize(
    ("name", "gate", "heard"),
    [
        ("read", Teller(None, DENIED), (OutcomeKind.OK, DecidedBy.NOT_NEEDED, True)),
        ("nothing", Teller(None), (OutcomeKind.UNKNOWN_TOOL, DecidedBy.NOT_ASKED, False)),
        ("edit", Teller(DecidedBy.USER), (OutcomeKind.OK, DecidedBy.USER, True)),
        ("edit", Teller(DecidedBy.SESSION), (OutcomeKind.OK, DecidedBy.SESSION, True)),
        ("edit", Teller(DecidedBy.USER, DENIED), (OutcomeKind.DENIED, DecidedBy.USER, False)),
        ("edit", Teller(None), (OutcomeKind.OK, DecidedBy.UNKNOWN, True)),
        ("edit", RuleApproval(), (OutcomeKind.AUTO_DENIED, DecidedBy.RULE_DENY_ALL, False)),
        (
            "edit",
            RuleApproval(ApprovalRule.APPROVE_WRITES),
            (OutcomeKind.OK, DecidedBy.RULE_APPROVE_WRITES, True),
        ),
        (
            "code",
            RuleApproval(ApprovalRule.APPROVE_WRITES),
            (OutcomeKind.AUTO_DENIED, DecidedBy.RULE_APPROVE_WRITES, False),
        ),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
async def test_an_observer_hears_once_how_a_call_ended_and_who_decided(
    name: str, gate: ApprovalGate, heard: tuple[OutcomeKind, DecidedBy, bool]
) -> None:
    host = Host(FakeTool("read", READ), FakeTool("edit", WRITE), FakeTool("code", EXTERNAL), gate=gate)
    outcome = await host.call(name)
    assert _heard(host) == [heard]
    assert host.reports[0].outcome is outcome


async def test_an_observer_hears_that_a_repeated_call_was_not_asked_again() -> None:
    host = Host(FakeTool("t", WRITE), gate=Teller(DecidedBy.USER, DENIED))
    await host.call("t")
    await host.call("t")
    assert _heard(host) == [
        (OutcomeKind.DENIED, DecidedBy.USER, False),
        (OutcomeKind.REPEATED_DENIAL, DecidedBy.NOT_ASKED, False),
    ]


@pytest.mark.parametrize("blocks", [False, True])
async def test_an_answer_that_came_too_late_is_nobody_s(
    blocks: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Late(LateGate):
        async def request(self, request: ApprovalRequest) -> ApprovalDecision:
            answer = await super().request(request)
            request.tell(DecidedBy.USER)
            return answer

    gate = Late(LoopClock(monkeypatch), ApprovalDecision.APPROVED, blocks=blocks)
    host = Host(FakeTool("t", WRITE), gate=gate, approval_timeout_s=LIMIT_S)
    await host.call("t")
    assert _heard(host) == [(OutcomeKind.UNANSWERED, DecidedBy.NOBODY, False)]


async def test_a_gate_that_fails_is_told_from_the_user() -> None:
    host = Host(FakeTool("t", WRITE), gate=(gate := FakeGate()))
    gate.raise_error = True
    await host.call("t")
    assert _heard(host) == [(OutcomeKind.DENIED, DecidedBy.GATE_FAILED, False)]


async def test_what_a_gate_says_after_its_answer_does_not_count() -> None:
    asked: list[ApprovalRequest] = []

    class Keeps(Teller):
        async def request(self, request: ApprovalRequest) -> ApprovalDecision:
            asked.append(request)
            return await super().request(request)

    host = Host(FakeTool("t", WRITE), gate=Keeps(DecidedBy.USER))
    ready = await host.ready("t")
    asked[0].tell(DecidedBy.RULE_DENY_ALL)
    await ready.run()
    assert _heard(host) == [(OutcomeKind.OK, DecidedBy.USER, True)]


async def test_an_approved_call_that_the_stage_stopped_keeps_who_approved_it() -> None:
    host = Host(FakeTool("t", WRITE), gate=Teller(DecidedBy.USER))
    ready = await host.ready("t")
    assert host.reports == []  # it has not ended
    host.stage = 2
    await ready.run()
    assert _heard(host) == [(OutcomeKind.STAGE_CHANGED, DecidedBy.USER, False)]


async def test_an_observer_hears_of_a_call_that_was_cancelled_while_it_waited_or_ran() -> None:
    waits, runs = FakeGate(), FakeTool("t", EXTERNAL, sleep_s=60)
    waits.block = True
    asked = Host(runs, gate=waits)
    started = Host(runs, gate=Teller(DecidedBy.USER))
    for host, begun in ((asked, waits.asked), (started, runs.started)):
        task = asyncio.ensure_future(host.call("t"))
        await begun.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert _heard(asked) == [(OutcomeKind.CANCELLED, DecidedBy.NOBODY, False)]
    assert _heard(started) == [(OutcomeKind.CANCELLED, DecidedBy.USER, True)]


async def test_the_time_of_a_call_is_that_of_the_tool_and_not_of_the_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = LoopClock(monkeypatch)

    async def slowly() -> object:
        clock.ahead += 1000
        return ApprovalDecision.APPROVED

    class Slow(FakeTool):
        async def run(self, arguments: JsonObject) -> str:
            clock.ahead += 3
            return await super().run(arguments)

    host = Host(Slow("t", WRITE), gate=Gate(slowly))
    await host.call("t")
    run_s = host.reports[0].run_s
    assert run_s is not None
    assert 2.9 < run_s < 900  # a slow machine adds to it, and never as much as the question took


async def test_an_observer_that_fails_changes_nothing(caplog: pytest.LogCaptureFixture) -> None:
    def fail(_report: CallReport) -> None:
        raise RuntimeError("the text of the call")

    tool = FakeTool("t", WRITE)
    executor = ToolExecutor([tool], FakeGate(), lambda: 1, timeout_s=None, on_call=fail)
    ready = await executor.prepare(ToolCall("c1", "t", "{}"), executor.new_scope())
    assert isinstance(ready, ReadyCall)
    assert (await ready.run()).kind is OutcomeKind.OK
    assert caplog.messages == ["a tool call could not be recorded: RuntimeError"]


# No host has another way --------------------------------------------------------------------


def _loop(provider: FakeProvider, tool: FakeTool, gate: FakeGate) -> ToolCallingAgentLoop:
    return ToolCallingAgentLoop(provider, [tool], gate, None, AgentSettings("m", "p"))


async def test_the_loop_runs_nothing_that_the_executor_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    async def refuse(_self: object, call: ToolCall, _scope: CallScope) -> ToolOutcome:
        return ToolOutcome(OutcomeKind.AUTO_DENIED, call, "refused by the executor")

    monkeypatch.setattr(ToolExecutor, "prepare", refuse)
    tool, gate = FakeTool("read", READ), FakeGate()
    loop = _loop(FakeProvider(tool_round(("c1", "read", "{}")), text_round("ok")), tool, gate)
    events = [event async for event in loop.run_turn((), Message.user("go"))]
    assert tool.calls == []
    assert not any(isinstance(event, ToolCallStarted) for event in events)
    [finished] = [event for event in events if isinstance(event, ToolCallFinished)]
    assert finished.result.content == "refused by the executor"


async def test_an_error_lets_go_of_what_the_tool_worked_on() -> None:
    """Such as a stage: the user can close it while the next call of the round waits for them."""

    class Stage:
        pass

    opened: list[weakref.ref[Stage]] = []

    class Failing(FakeTool):
        async def run(self, arguments: JsonObject) -> str:
            stage = Stage()
            opened.append(weakref.ref(stage))
            raise ToolExecutionError(f"{type(stage).__name__} is broken")

    async def answer() -> object:
        assert opened[0]() is None
        return ApprovalDecision.APPROVED

    gate, write = Gate(answer), FakeTool("write", WRITE)
    provider = FakeProvider(tool_round(("c1", "fails", "{}"), ("c2", "write", "{}")), text_round("ok"))
    settings = AgentSettings("m", "p")
    loop = ToolCallingAgentLoop(provider, [Failing("fails"), write], gate, None, settings)
    async for _ in loop.run_turn((), Message.user("go")):
        pass
    assert len(write.calls) == 1


@pytest.mark.parametrize("where", ["preview", "gate", "run"])
async def test_the_error_of_an_outcome_holds_no_stage(where: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Its traceback would: it has the variables of the code that failed, and those of its callers."""
    logger = logging.getLogger(ToolExecutor.__module__)
    monkeypatch.setattr(logger, "disabled", True)  # pytest keeps what is logged, traceback included

    class Stage:
        pass

    opened: list[weakref.ref[Stage]] = []

    def fail(here: str) -> None:
        if here != where:
            return
        stage = Stage()
        opened.append(weakref.ref(stage))
        try:
            raise SceneError(f"{type(stage).__name__} is broken")
        except SceneError as exc:
            raise ToolExecutionError("failed") from exc

    class Failing(FakeTool):
        def preview(self, arguments: JsonObject) -> str:
            fail("preview")
            return "shown"

        async def run(self, arguments: JsonObject) -> str:
            fail("run")
            return "ok"

    async def answer() -> object:
        fail("gate")
        return ApprovalDecision.APPROVED

    outcome = await Host(Failing("t", EXTERNAL, on_stage=True), gate=Gate(answer)).call("t")
    assert isinstance(outcome.error, ToolExecutionError)
    assert isinstance(outcome.error.__cause__, SceneError)  # what went wrong is still there
    [stage] = opened
    assert stage() is None


async def test_a_loop_that_its_host_drops_does_not_wait_for_the_garbage_collector() -> None:
    """In Kit a new connection replaces the loop, which leads to the provider, the tools and the window."""
    provider = FakeProvider(tool_round(("c1", "t", "{}")), text_round("ok"))
    left = weakref.ref(provider)
    gc.collect()
    gc.disable()
    try:
        loop = _loop(provider, FakeTool("t", WRITE), FakeGate())
        async for _ in loop.run_turn((), Message.user("go")):
            pass
        del loop, provider
        assert left() is None
    finally:
        gc.enable()


def test_the_loop_holds_no_tool() -> None:
    tool = FakeTool("t", WRITE)
    loop = _loop(FakeProvider(), tool, FakeGate())
    held = held_by(loop)
    assert tool.spec in held  # it does look inside
    assert not any(item is tool for item in held)


_TOOL_METHODS = {"preview", "must_ask", "run"}
# Everything else in the package with one of those names. A new entry must not be a ``Tool``.
_NOT_A_TOOL = {
    ("agent.approval", "request.must_ask"),
    ("agent.tool_calling_loop", "outcome.run"),  # a ReadyCall
    ("app.window_approval", "request.must_ask"),
    ("cli.main", "asyncio.run"),
    ("cli.main", "runner.run"),
    ("live_server.calls", "prepared.run"),  # a PreparedCall of the host, right after the call started
    ("live_server.host", "ready.run"),  # a ReadyCall
    ("live_server.protocol", "self._calls.run"),  # it asks the LiveStage of the host
    ("live_server.questions", "request.must_ask"),
    ("mcp_server.main", "asyncio.run"),
    ("mcp_server.main", "server.server.run"),
    ("mcp_server.server", "ready.run"),  # a ReadyCall
}


def test_only_the_executor_uses_the_methods_of_a_tool() -> None:
    used: set[tuple[str, str]] = set()
    makers: set[str] = set()
    for module in scan():
        name = module.name.removeprefix(f"{PACKAGE}.")
        if name.startswith("kit.tests"):
            continue
        for node in ast.walk(ast.parse(module.path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and node.attr in _TOOL_METHODS:
                used.add((name, ast.unparse(node)))
            elif isinstance(node, ast.Constant) and node.value in _TOOL_METHODS:
                used.add((name, f"getattr or a name: {node.value}"))
            elif isinstance(node, ast.Call) and ast.unparse(node.func).endswith("ReadyCall"):
                makers.add(name)
    executor = {(name, use) for name, use in used if name == "agent.tool_executor"}
    assert {use for _, use in executor} == {"tool.preview", "tool.must_ask", "prepared.tool.run"}
    assert used - executor == _NOT_A_TOOL
    assert makers == {"agent.tool_executor"}
