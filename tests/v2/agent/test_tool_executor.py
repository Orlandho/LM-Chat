# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The one piece that asks about a tool call and runs it, and attempts to get around it (LMCHAT-89)."""

from __future__ import annotations

import ast
import asyncio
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
    CallScope,
    OutcomeKind,
    ReadyCall,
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
    tool_result,
)
from orlandodorival.lm_chat.agent.untrusted import wrap_untrusted
from orlandodorival.lm_chat.domain import (
    JsonObject,
    Message,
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
from .fakes import FakeGate, FakeProvider, FakeTool, held_by, text_round, tool_round

READ, WRITE, EXTERNAL = ToolEffect.READ, ToolEffect.WRITE, ToolEffect.EXTERNAL


class Host:
    """An executor over ``tools``, a gate that approves, and a stage that a test can change."""

    def __init__(
        self, *tools: FakeTool, gate: ApprovalGate | None = None, timeout_s: float | None = None
    ) -> None:
        self.stage: object = 1
        self.gate = FakeGate()
        self.executor = ToolExecutor(tools, gate or self.gate, lambda: self.stage, timeout_s=timeout_s)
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
    ("cli.main", "asyncio.run"),
    ("cli.main", "runner.run"),
    ("kit.approval", "request.must_ask"),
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
