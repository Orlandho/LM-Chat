# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What decides without asking: the opt-in for the session (LMCHAT-83), a rule where there is nobody to ask
(LMCHAT-103), and the setting ``stage_changes`` where there is somebody (LMCHAT-124)."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from orlandodorival.lm_chat.agent import (
    STAGE_CHANGES_NOTES,
    AgentSettings,
    ApprovalDecision,
    ApprovalGate,
    ApprovalRequest,
    ApprovalRule,
    DecidedBy,
    RuleApproval,
    SessionApproval,
    StageChanges,
    ToolCallFinished,
    ToolCallingAgentLoop,
)
from orlandodorival.lm_chat.agent.tool_executor import AUTO_DENIED_TEXT, DENIED_TEXT, SETTING_DENIED_TEXT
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


# The setting, where there is somebody to ask ---------------------------------------------------

ALL_REQUESTS = [EDIT, CODE, MCP_CALL, EDIT_OF_CODE]


def _decided(approval: SessionApproval, request: ApprovalRequest) -> tuple[ApprovalDecision | None, str]:
    """What is decided about ``request`` without asking, and who is told to have decided it."""
    told: list[DecidedBy] = []
    decision = approval.decide(replace(request, tell=told.append))
    assert len(told) == (decision is not None)  # the gate says it when the user is asked
    return decision, "".join(told)


@pytest.mark.parametrize("request_", ALL_REQUESTS, ids=lambda r: r.call_id)
def test_without_the_setting_only_the_opt_in_decides(host: Host, request_: ApprovalRequest) -> None:
    assert host.approval.rule is StageChanges.ASK
    assert _decided(host.approval, request_) == (None, "")
    host.approval.remember(host.stage)
    covered = (ApprovalDecision.APPROVED, "session")
    assert _decided(host.approval, request_) == (covered if request_ is EDIT else (None, ""))


@pytest.mark.parametrize("request_", ALL_REQUESTS, ids=lambda r: r.call_id)
def test_the_setting_approves_what_the_opt_in_covers_and_nothing_else(
    host: Host, opted_in: Host, request_: ApprovalRequest
) -> None:
    covered = opted_in.approval.covers(request_)
    other = Host()
    other.approval.follow(StageChanges.APPROVE_WRITES)
    assert other.approval.covers(request_) is covered is (request_ is EDIT)
    expected = (ApprovalDecision.APPROVED, "setting:approve-writes") if covered else (None, "")
    assert _decided(other.approval, request_) == expected
    assert other.approval.why_ask(request_) == ("it sets code" if request_ is EDIT_OF_CODE else "")
    assert Host().approval.why_ask(request_) == ""  # it asks as any other does


def test_the_setting_holds_for_every_stage_and_chat(host: Host) -> None:
    host.approval.follow(StageChanges.APPROVE_WRITES)
    host.approval.end_session()  # another chat
    for stage in (2, None, 1):
        host.stage = stage
        host.approval.check_stage()
        assert host.approval.active
    assert host.redrawn == [True]


@pytest.mark.parametrize("request_", ALL_REQUESTS, ids=lambda r: r.call_id)
def test_the_setting_that_denies_refuses_everything_also_what_the_user_had_approved(
    opted_in: Host, request_: ApprovalRequest
) -> None:
    approval = opted_in.approval
    approval.follow(StageChanges.DENY_ALL)
    assert not approval.active
    assert not approval.covers(request_)
    assert _decided(approval, request_) == (ApprovalDecision.AUTO_DENIED, "setting:deny-all")
    approval.forget()  # to be asked again is not to be allowed again
    assert _decided(approval, request_)[0] is ApprovalDecision.AUTO_DENIED
    approval.follow(StageChanges.ASK)
    assert _decided(approval, request_) == (None, "")  # the opt-in does not come back


def test_an_approval_for_the_session_ends_for_good_when_the_setting_denies(opted_in: Host) -> None:
    opted_in.approval.follow(StageChanges.DENY_ALL)
    opted_in.approval.follow(StageChanges.ASK)
    assert not opted_in.approval.active
    assert _decided(opted_in.approval, EDIT) == (None, "")


def test_who_wants_to_be_asked_again_is_asked_until_the_next_start(host: Host) -> None:
    host.approval.follow(StageChanges.APPROVE_WRITES)
    host.approval.forget()
    assert (host.approval.rule, host.approval.active) == (StageChanges.ASK, False)
    host.approval.follow(StageChanges.APPROVE_WRITES)  # it connects again
    assert (host.approval.rule, host.approval.active) == (StageChanges.ASK, False)
    assert _decided(host.approval, EDIT) == (None, "")
    host.approval.remember(host.stage)  # the box of the prompt still works
    assert _decided(host.approval, EDIT) == (ApprovalDecision.APPROVED, "session")
    host.approval.follow(StageChanges.DENY_ALL)  # what takes away always counts
    assert _decided(host.approval, EDIT) == (ApprovalDecision.AUTO_DENIED, "setting:deny-all")


def test_who_chooses_it_again_with_a_click_is_not_asked_any_more(host: Host) -> None:
    host.approval.follow(StageChanges.APPROVE_WRITES)
    host.approval.forget()
    host.approval.choose_again()
    assert _decided(host.approval, EDIT) == (None, "")  # by itself it approves nothing
    host.approval.follow(StageChanges.ASK)
    assert _decided(host.approval, EDIT) == (None, "")
    host.approval.follow(StageChanges.APPROVE_WRITES)
    assert _decided(host.approval, EDIT) == (ApprovalDecision.APPROVED, "setting:approve-writes")
    host.approval.forget()  # and this counts again
    host.approval.follow(StageChanges.APPROVE_WRITES)
    assert _decided(host.approval, EDIT) == (None, "")


def test_a_setting_that_allows_less_ends_the_opt_in_and_another_one_does_not(opted_in: Host) -> None:
    approval = opted_in.approval
    approval.follow(StageChanges.ASK)  # as before: the settings changed somewhere else
    assert _decided(approval, EDIT) == (ApprovalDecision.APPROVED, "session")
    approval.follow(StageChanges.APPROVE_WRITES)
    approval.follow(StageChanges.ASK)
    assert _decided(approval, EDIT) == (None, "")


def test_a_click_that_asks_more_counts_at_once_and_one_that_asks_less_waits(host: Host) -> None:
    approval = host.approval
    approval.follow(StageChanges.APPROVE_WRITES)
    approval.allow_less(StageChanges.ASK, chosen=True, python_off=False)
    assert _decided(approval, EDIT) == (None, "")
    approval.remember(host.stage)  # the box of the next question: it is later than the click
    assert _decided(approval, EDIT) == (ApprovalDecision.APPROVED, "session")
    approval.allow_less(StageChanges.ASK, chosen=True, python_off=False)
    assert _decided(approval, EDIT) == (None, "")
    approval.remember(host.stage)
    approval.allow_less(StageChanges.ASK, chosen=False, python_off=False)  # a click on something else
    assert _decided(approval, EDIT) == (ApprovalDecision.APPROVED, "session")
    approval.allow_less(StageChanges.DENY_ALL, chosen=True, python_off=False)
    for rule in (StageChanges.ASK, StageChanges.APPROVE_WRITES):
        approval.allow_less(rule, chosen=True, python_off=False)
        assert _decided(approval, EDIT) == (ApprovalDecision.AUTO_DENIED, "setting:deny-all")
    assert host.redrawn[-1] is False


@pytest.mark.parametrize("rule", [StageChanges.ASK, StageChanges.DENY_ALL])
def test_a_stricter_rule_counts_at_a_click_also_if_another_program_wrote_it(
    host: Host, rule: StageChanges
) -> None:
    host.approval.follow(StageChanges.APPROVE_WRITES)
    host.approval.allow_less(rule, chosen=False, python_off=False)
    assert host.approval.rule is rule


def test_python_that_the_user_turned_off_is_refused_until_the_settings_are_used_again(host: Host) -> None:
    approval = host.approval
    approval.follow(StageChanges.APPROVE_WRITES)
    approval.allow_less(StageChanges.APPROVE_WRITES, chosen=False, python_off=True)
    refused = (ApprovalDecision.AUTO_DENIED, "setting:python-off")
    assert approval.python_off
    assert _decided(approval, CODE) == refused
    assert _decided(approval, EDIT) == (ApprovalDecision.APPROVED, "setting:approve-writes")
    assert _decided(approval, MCP_CALL) == (None, "")
    approval.allow_less(StageChanges.ASK, chosen=True, python_off=False)  # the user turned it on again
    assert _decided(approval, CODE) == refused
    approval.follow(StageChanges.ASK)
    assert not approval.python_off
    assert _decided(approval, CODE) == (None, "")


def test_the_rules_have_an_order() -> None:
    deny, ask, approve = StageChanges.DENY_ALL, StageChanges.ASK, StageChanges.APPROVE_WRITES
    more = {(one, other) for one in StageChanges for other in StageChanges if one.allows_more_than(other)}
    assert more == {(approve, ask), (approve, deny), (ask, deny)}


def test_the_window_hears_of_each_change_of_the_setting_once(host: Host) -> None:
    host.approval.follow(StageChanges.ASK)
    assert host.redrawn == []
    for _ in range(2):
        host.approval.follow(StageChanges.APPROVE_WRITES)
    host.approval.forget()
    host.approval.forget()
    assert host.redrawn == [True, False]


def test_only_what_decides_without_the_user_has_a_note() -> None:
    assert set(StageChanges) - set(STAGE_CHANGES_NOTES) == {StageChanges.ASK}
    assert all("stage_changes in the settings file" in note for note in STAGE_CHANGES_NOTES.values())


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


class SettingsGate(ApprovalGate):
    """As the gate of a window: the setting first, then the user, who says no."""

    def __init__(self, rule: StageChanges) -> None:
        self.approval = SessionApproval()
        self.approval.follow(rule)
        self.asked: list[ApprovalRequest] = []

    async def request(self, request: ApprovalRequest) -> ApprovalDecision:
        decided = self.approval.decide(request)
        if decided is None:
            self.asked.append(request)
        return decided or ApprovalDecision.DENIED


@pytest.mark.parametrize(("arguments", "asks"), EDITS)
@pytest.mark.parametrize("rule", StageChanges)
async def test_the_setting_with_the_real_edits(rule: StageChanges, arguments: JsonObject, asks: bool) -> None:
    scene, gate = FakeScene(), SettingsGate(rule)
    provider = FakeProvider(tool_round(("c1", "apply_scene_ops", json.dumps(arguments))), text_round("ok"))
    loop = ToolCallingAgentLoop(provider, make_scene_tools(scene), gate, scene, AgentSettings("m", "p"))
    events = [event async for event in loop.run_turn((), Message.user("go"))]
    (result,) = [e.result for e in events if isinstance(e, ToolCallFinished)]
    asked = rule is StageChanges.ASK or (rule is StageChanges.APPROVE_WRITES and asks)
    applied = rule is StageChanges.APPROVE_WRITES and not asks
    assert (len(gate.asked), len(scene.applied)) == (int(asked), int(applied))
    if rule is StageChanges.DENY_ALL:
        assert (result.content, result.is_error) == (SETTING_DENIED_TEXT, True)
        assert "stage_changes is deny-all" in result.content  # what the model can tell the user
    else:
        assert (result.content == DENIED_TEXT) is asked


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
