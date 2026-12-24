# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What approves without asking: the opt-in for the session (LMCHAT-83), and a rule (LMCHAT-103)."""

from __future__ import annotations

import json

import pytest

from orlandodorival.lm_chat.agent import (
    AgentSettings,
    ApprovalDecision,
    ApprovalGate,
    ApprovalRequest,
    ApprovalRule,
    RuleApproval,
    SessionApproval,
    ToolCallFinished,
    ToolCallingAgentLoop,
)
from orlandodorival.lm_chat.agent.tool_executor import AUTO_DENIED_TEXT, DENIED_TEXT
from orlandodorival.lm_chat.domain import JsonObject, Message, ToolEffect
from orlandodorival.lm_chat.tools.scene_tools import make_scene_tools

from ..tools.fake_scene import FakeScene
from .fakes import FakeGate, FakeProvider, FakeTool, text_round, tool_round

EDIT = ApprovalRequest("c1", "apply_scene_ops", ToolEffect.WRITE, "summary", "{}")


class Host:
    """What a window has: an open stage, an opt-in, and a count of the times it was told to redraw."""

    def __init__(self) -> None:
        self.stage: object = 1
        self.redrawn: list[bool] = []
        self.approval = SessionApproval(lambda: self.stage)
        self.approval.on_change = lambda: self.redrawn.append(self.approval.active)


@pytest.fixture
def host() -> Host:
    return Host()


@pytest.fixture
def opted_in(host: Host) -> Host:
    host.approval.remember(host.stage)
    return host


def test_nothing_is_covered_before_the_user_opts_in(host: Host) -> None:
    assert not host.approval.active
    assert not host.approval.covers(EDIT)


def test_the_opt_in_covers_stage_changes_only(opted_in: Host) -> None:
    assert opted_in.approval.covers(EDIT)
    code = ApprovalRequest("c2", "run_python", ToolEffect.EXTERNAL, "print()", "{}")
    assert not opted_in.approval.covers(code)


def test_a_request_with_a_reason_to_ask_is_never_covered(opted_in: Host) -> None:
    request = ApprovalRequest("c1", "apply_scene_ops", ToolEffect.WRITE, "summary", "{}", "it sets code")
    assert not opted_in.approval.covers(request)
    assert opted_in.approval.active  # the other changes stay approved


@pytest.mark.parametrize("now", [2, None])
def test_the_opt_in_ends_with_the_stage_even_if_nobody_tells_it(opted_in: Host, now: object) -> None:
    opted_in.stage = now
    assert not opted_in.approval.active
    assert not opted_in.approval.covers(EDIT)


def test_ticking_remember_for_a_stage_that_is_gone_approves_neither(host: Host) -> None:
    asked_about = host.stage
    host.stage = 2
    host.approval.remember(asked_about)
    assert not host.approval.active
    host.stage = asked_about
    assert not host.approval.active


def test_forgetting_asks_again(opted_in: Host) -> None:
    opted_in.approval.forget()
    assert not opted_in.approval.active
    assert not opted_in.approval.covers(EDIT)


def test_a_noticed_stage_change_ends_the_opt_in_for_good(opted_in: Host) -> None:
    opted_in.approval.check_stage()
    assert opted_in.approval.active  # the same stage: nothing ends
    opted_in.stage = 2
    opted_in.approval.check_stage()
    opted_in.stage = 1
    assert not opted_in.approval.active


def test_the_window_hears_of_each_change_once(host: Host) -> None:
    host.approval.forget()
    host.approval.check_stage()
    assert host.redrawn == []
    host.approval.remember(host.stage)
    host.approval.remember(host.stage)
    host.approval.check_stage()
    assert host.redrawn == [True]
    host.stage = 2
    host.approval.check_stage()
    host.approval.check_stage()
    assert host.redrawn == [True, False]
    host.approval.remember(host.stage)
    host.approval.forget()
    assert host.redrawn == [True, False, True, False]


# A rule, where there is nobody to ask --------------------------------------------------------

CODE = ApprovalRequest("c2", "run_python", ToolEffect.EXTERNAL, "print()", "{}")
MCP_CALL = ApprovalRequest("c3", "mcp__files__write", ToolEffect.EXTERNAL, "Call tool", "{}")
EDIT_OF_CODE = ApprovalRequest("c4", "apply_scene_ops", ToolEffect.WRITE, "summary", "{}", "it sets code")


@pytest.mark.parametrize("request_", [EDIT, CODE, MCP_CALL, EDIT_OF_CODE], ids=lambda r: r.call_id)
async def test_the_default_rule_refuses_everything_and_says_that_nobody_was_asked(
    request_: ApprovalRequest,
) -> None:
    gate = RuleApproval()
    assert gate.rule is ApprovalRule.DENY_ALL
    assert await gate.request(request_) is ApprovalDecision.AUTO_DENIED


@pytest.mark.parametrize("request_", [EDIT, CODE, MCP_CALL, EDIT_OF_CODE], ids=lambda r: r.call_id)
async def test_the_rule_for_edits_approves_what_the_opt_in_covers_and_nothing_else(
    request_: ApprovalRequest, opted_in: Host
) -> None:
    decision = await RuleApproval(ApprovalRule.APPROVE_WRITES).request(request_)
    covered = opted_in.approval.covers(request_)
    assert covered is (request_ is EDIT)
    assert decision is (ApprovalDecision.APPROVED if covered else ApprovalDecision.AUTO_DENIED)


# With the loop and the real tool --------------------------------------------------------------


class OptedInGate(ApprovalGate):
    """The user opted in; what still asks is recorded and denied."""

    def __init__(self) -> None:
        self.approval = SessionApproval()
        self.approval.remember(None)
        self.asked: list[ApprovalRequest] = []

    async def request(self, request: ApprovalRequest) -> ApprovalDecision:
        if self.approval.covers(request):
            return ApprovalDecision.APPROVED
        self.asked.append(request)
        return ApprovalDecision.DENIED


def _set(name: str, value: object) -> JsonObject:
    text = json.dumps(
        {"ops": [{"action": "set_attribute", "path": "/World/N", "name": name, "value": value}]}
    )
    parsed: JsonObject = json.loads(text)
    return parsed


EDITS = [
    (_set("size", 2), False),
    (_set("inputs:file", "./textures/wood.png"), False),
    (_set("inputs:file", "https://host.invalid/a.png"), True),
    (_set("inputs:file", r"\\host.invalid\share\a.png"), True),
    (_set("inputs:script", "print(1)"), True),
]
"""The arguments of an edit, and whether it can run code or reach another machine."""


@pytest.mark.parametrize(("arguments", "asks"), EDITS)
async def test_an_opted_in_user_is_still_asked_about_hosts_and_code(
    arguments: JsonObject, asks: bool
) -> None:
    scene, gate = FakeScene(), OptedInGate()
    provider = FakeProvider(tool_round(("c1", "apply_scene_ops", json.dumps(arguments))), text_round("ok"))
    loop = ToolCallingAgentLoop(provider, make_scene_tools(scene), gate, scene, AgentSettings("m", "p"))
    events = [event async for event in loop.run_turn((), Message.user("go"))]
    (result,) = [e.result for e in events if isinstance(e, ToolCallFinished)]
    assert len(gate.asked) == int(asks)
    assert len(scene.applied) == int(not asks)
    assert (result.content == DENIED_TEXT) is asks


@pytest.mark.parametrize(("arguments", "refused"), EDITS)
async def test_the_rule_for_edits_refuses_hosts_and_code(arguments: JsonObject, refused: bool) -> None:
    scene, gate = FakeScene(), RuleApproval(ApprovalRule.APPROVE_WRITES)
    provider = FakeProvider(tool_round(("c1", "apply_scene_ops", json.dumps(arguments))), text_round("ok"))
    loop = ToolCallingAgentLoop(provider, make_scene_tools(scene), gate, scene, AgentSettings("m", "p"))
    events = [event async for event in loop.run_turn((), Message.user("go"))]
    (result,) = [e.result for e in events if isinstance(e, ToolCallFinished)]
    assert len(scene.applied) == int(not refused)
    assert (result.content == AUTO_DENIED_TEXT) is refused


async def test_a_call_whose_reason_cannot_be_told_does_not_run() -> None:
    class Broken(FakeTool):
        def must_ask(self, arguments: JsonObject) -> str:
            raise RuntimeError("bug")

    tool, gate = Broken("write", ToolEffect.WRITE), FakeGate()
    provider = FakeProvider(tool_round(("c1", "write", "{}")), text_round("ok"))
    loop = ToolCallingAgentLoop(provider, [tool], gate, None, AgentSettings("m", "p"))
    events = [event async for event in loop.run_turn((), Message.user("go"))]
    assert gate.requests == []
    assert tool.calls == []
    assert [e.result.is_error for e in events if isinstance(e, ToolCallFinished)] == [True]
