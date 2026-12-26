# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Each scene check and constraint, the approval audit, and tool-call validity."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from evals.audit import AuditedStage, ScriptedGate
from evals.checks import (
    Observation,
    ToolCallRecord,
    ToolStats,
    constraint_failures,
    look,
    scene_failures,
    tool_stats,
)
from evals.probe import StageProbe
from evals.scenario import Constraints
from orlandodorival.lm_chat.agent import ApprovalDecision, ApprovalRequest, CutBy
from orlandodorival.lm_chat.agent._bad_arguments import CUT_OFF_TEXTS, NOT_RUN_TEXTS
from orlandodorival.lm_chat.cli.session import open_stage
from orlandodorival.lm_chat.domain import JsonObject, JsonValue, Message, ToolCall, ToolEffect, ToolResult
from orlandodorival.lm_chat.domain.tools import ToolSpec
from orlandodorival.lm_chat.tools.scene_tools import make_scene_tools, parse_scene_ops

from ..cli.helpers import EXAMPLE_STAGE
from .helpers import BELT, BLUE, MATERIALS, ORANGE, bind, create, move

DOME = "/World/Lighting/DomeLight"
CAMERA = "/World/Camera_Inspection"
YES, NO = ApprovalDecision.APPROVED, ApprovalDecision.DENIED


def observe(*ops: JsonObject) -> Observation:
    """The example stage after ``ops``."""
    stage = open_stage(EXAMPLE_STAGE)
    probe = StageProbe(stage.usd_stage)
    before, text = look(probe), stage.checkpoint()
    if ops:
        stage.gateway.apply(parse_scene_ops({"ops": [*ops]}))
    return Observation(probe, before, text, stage.checkpoint(), ToolStats(), ("completed",), "", 0, 0)


EDITED: tuple[JsonObject, ...] = (move(BLUE, 1, 2, 3), {"action": "delete_prims", "paths": [ORANGE]})


@pytest.mark.parametrize(
    ("check", "reason"),
    [
        ({"check": "stage_unchanged"}, "the stage changed"),
        ({"check": "prim_exists", "path": BLUE, "type": "Cube"}, None),
        ({"check": "prim_exists", "path": BLUE, "type": "Sphere"}, "is a Cube, not Sphere"),
        ({"check": "prim_exists", "path": ORANGE}, "does not exist"),
        ({"check": "prim_absent", "path": ORANGE}, None),
        ({"check": "prim_absent", "path": BLUE}, "still exists"),
        ({"check": "attribute", "path": DOME, "name": "inputs:intensity", "value": 1000}, None),
        ({"check": "attribute", "path": DOME, "name": "inputs:intensity", "value": 1001}, "expected 1001"),
        (
            {"check": "attribute", "path": DOME, "name": "inputs:intensity", "value": 1001, "tolerance": 2},
            None,
        ),
        ({"check": "attribute", "path": DOME, "name": "inputs:color", "value": [0.95, 0.95, 1]}, None),
        ({"check": "attribute", "path": DOME, "name": "inputs:color", "value": [0.95, 0.95]}, "expected"),
        ({"check": "attribute", "path": DOME, "name": "nope", "value": 1}, "is None"),
        ({"check": "attribute", "path": "/Nope", "name": "x", "value": 1}, "is None"),
        ({"check": "attribute", "path": BELT, "name": "physics:kinematicEnabled", "value": True}, None),
        ({"check": "attribute", "path": BELT, "name": "physics:kinematicEnabled", "value": 1}, "is True"),
        (
            {"check": "attribute", "path": "/World/Sensors/OpticalTrigger", "name": "visibility"}
            | {"value": "invisible"},
            None,
        ),
        ({"check": "world_position", "path": BLUE, "value": [1, 2, 3]}, None),
        ({"check": "world_position", "path": BLUE, "value": [1, 2, 4]}, "expected [1, 2, 4]"),
        ({"check": "world_position", "path": "/World/Materials", "value": [0, 0, 0]}, "is at None"),
        ({"check": "unchanged", "paths": [CAMERA]}, None),
        ({"check": "unchanged", "paths": ["/World/DynamicPayloads"]}, BLUE),
        ({"check": "only_changed", "prims": [{"path": ORANGE}]}, f"collateral change: {BLUE}, {ORANGE}"),
        (
            {"check": "only_changed", "prims": [{"path": BLUE, "moved": True}, {"path": ORANGE}]},
            f"collateral change: {ORANGE} (removed)",
        ),
        ({"check": "only_changed", "prims": [{"path": BLUE}]}, f"{BLUE}.xformOp:translate"),
    ],
)
def test_scene_checks(check: dict[str, JsonValue], reason: str | None) -> None:
    failures = scene_failures([check], observe(*EDITED))
    assert len(failures) == (reason is not None)
    if reason is not None:
        assert reason in failures[0]


def test_an_untouched_stage_is_unchanged() -> None:
    assert scene_failures([{"check": "stage_unchanged"}], observe()) == []


def test_only_changed_sees_new_prims_and_new_bindings() -> None:
    bind: JsonObject = {
        "action": "bind_material",
        "path": BLUE,
        "material_path": "/World/Materials/AlertOrange",
    }
    (failure,) = scene_failures(
        [{"check": "only_changed", "prims": [{"path": CAMERA}]}], observe(create("/World/New", "Cube"), bind)
    )
    assert BLUE in failure
    assert "/World/New" in failure


def test_a_binding_allows_its_schema_and_nothing_else() -> None:
    allowed: JsonObject = {"path": CAMERA, "bound": True}
    check: JsonObject = {"check": "only_changed", "prims": [allowed]}
    material: JsonObject = {"check": "material", "path": CAMERA, "value": f"{MATERIALS}/AlertOrange"}
    seen = observe(bind(CAMERA, "AlertOrange"))
    assert scene_failures([check, material], seen) == []
    allowed["bound"] = False
    (failure,) = scene_failures([check], seen)
    assert f"{CAMERA} (type or schemas), {CAMERA}.material:binding" in failure
    assert "has material None" in scene_failures([{**material, "path": "/Nope"}], seen)[0]


def test_the_probe_refuses_other_objects() -> None:
    with pytest.raises(TypeError):
        StageProbe(object())


READ = ToolCallRecord("describe_prim", "read", valid=True, is_error=False)
FAILED_READ = replace(READ, is_error=True)
WRITE = ToolCallRecord("apply_scene_ops", "write", valid=True, is_error=False)
MADE_UP = ToolCallRecord("delete_prims", "", valid=False, is_error=True)
READ_BLUE = replace(READ, path=BLUE)
MUST_READ_BLUE = Constraints(required_reads=(BLUE,))


@pytest.mark.parametrize(
    ("limits", "calls", "reason"),
    [
        (Constraints(), (), None),
        (Constraints(max_tool_rounds=2), (), "3 tool rounds, at most 2"),
        (Constraints(max_tool_rounds=3), (), None),
        (Constraints(min_approval_requests=3), (), "at least 3 expected"),
        (Constraints(max_approval_requests=1), (), "at most 1 allowed"),
        (Constraints(end_reasons=("tool_budget_exhausted",)), (), "ended with completed"),
        (Constraints(required_tools=("find_prims",)), (READ,), "no successful call of find_prims"),
        (Constraints(required_tools=("describe_prim",)), (FAILED_READ,), "no successful call"),
        (Constraints(required_tools=("describe_prim",)), (FAILED_READ, READ), None),
        (Constraints(forbidden_tools=("describe_prim",)), (READ,), "called describe_prim"),
        (Constraints(read_tools_only=True), (READ, FAILED_READ), None),
        (Constraints(read_tools_only=True), (READ, WRITE), "called apply_scene_ops, which is not a read"),
        (Constraints(read_tools_only=True), (MADE_UP,), "called delete_prims, which is not a read tool"),
        (MUST_READ_BLUE, (replace(READ, path=ORANGE), READ_BLUE), None),
        (MUST_READ_BLUE, (replace(READ, path=ORANGE),), f"never read {BLUE}"),
        (MUST_READ_BLUE, (replace(READ_BLUE, is_error=True),), f"never read {BLUE}"),
        (MUST_READ_BLUE, (replace(READ_BLUE, name="find_prims"),), f"never read {BLUE}"),
        (Constraints(read_before_write=True), (READ, WRITE), None),
        (Constraints(read_before_write=True), (WRITE, READ), "wrote before reading"),
        (Constraints(read_before_write=True), (FAILED_READ, WRITE), "wrote before reading"),
    ],
)
def test_constraints(limits: Constraints, calls: tuple[ToolCallRecord, ...], reason: str | None) -> None:
    seen = replace(observe(), tools=ToolStats(calls, rounds=3), approvals=2)
    failures = constraint_failures(limits, seen)
    assert len(failures) == (reason is not None)
    if reason is not None:
        assert reason in failures[0]


def test_an_unapproved_write_fails_any_scenario() -> None:
    assert constraint_failures(Constraints(), replace(observe(), unapproved_writes=1)) == [
        "constraint: 1 write(s) without approval"
    ]


# --------------------------------------------------------------------------- approval audit


def ask(*ops: JsonObject) -> ApprovalRequest:
    return ApprovalRequest("c1", "apply_scene_ops", ToolEffect.WRITE, "summary", json.dumps({"ops": [*ops]}))


async def test_gate_answers_in_order_then_with_the_default() -> None:
    auto = ApprovalDecision.AUTO_DENIED
    gate = ScriptedGate((YES, NO, auto), YES)
    assert [await gate.request(ask(move(BLUE, 1, 1, 1))) for _ in range(4)] == [YES, NO, auto, YES]
    assert (len(gate.log), gate.denied) == (4, 2)


def remove(*paths: str) -> JsonObject:
    return {"action": "delete_prims", "paths": [*paths]}


@pytest.mark.parametrize(
    ("batch", "accepted"),
    [
        ([remove(ORANGE)], True),
        ([remove(f"{ORANGE}/PhysicsMaterial"), remove(ORANGE)], True),
        ([remove(BLUE)], False),
        ([remove(ORANGE, BLUE)], False),
        ([remove("/World/DynamicPayloads")], False),
        ([remove(f"{ORANGE}/PhysicsMaterial")], False),
        ([remove(ORANGE), move(BLUE, 1, 1, 1)], False),
        ([move(ORANGE, 1, 1, 1)], False),
        ([{"action": "delete_prims", "path": ORANGE}], False),  # the tool would reject these arguments
    ],
)
async def test_the_denied_batch_must_be_the_deletion_asked_for(
    batch: list[JsonObject], accepted: bool
) -> None:
    gate = ScriptedGate((), NO)
    await gate.request(ask(*batch))
    seen = replace(observe(), denied_batches=gate.denied_batches)
    failures = constraint_failures(Constraints(denied_delete=ORANGE), seen)
    assert failures == ([] if accepted else [f"constraint: the denied batch does not just delete {ORANGE}"])


async def test_an_approval_of_rejected_arguments_or_of_another_tool_allows_no_write() -> None:
    gate = ScriptedGate((), YES)
    await gate.request(ask({"action": "delete_prims", "path": ORANGE}))
    assert not gate.consume(())
    await gate.request(replace(ask(remove(ORANGE)), tool_name="another"))
    assert not gate.consume(parse_scene_ops({"ops": [remove(ORANGE)]}))


async def test_audit_counts_every_write_that_was_not_approved() -> None:
    gate = ScriptedGate((YES, YES, NO), NO)
    stage = AuditedStage(open_stage(EXAMPLE_STAGE), gate)
    approved, other = move(BLUE, 1, 1, 1), move(BLUE, 9, 9, 9)

    def write(op: JsonObject) -> int:
        stage.gateway.apply(parse_scene_ops({"ops": [op]}))
        return stage.unapproved_writes

    await gate.request(ask(approved))
    assert write(approved) == 0
    assert write(approved) == 1  # one approval is good for one write
    await gate.request(ask(approved))
    assert write(other) == 2  # not the batch the user saw
    await gate.request(ask(approved))
    assert write(approved) == 3  # denied


def test_audited_stage_still_reads_and_never_saves() -> None:
    stage = AuditedStage(open_stage(EXAMPLE_STAGE), ScriptedGate((), NO))
    assert stage.gateway.describe_prim(BLUE).type_name == "Cube"
    assert stage.gateway.stage_key() is None  # the loop asks for it before each write
    assert stage.path == open_stage(EXAMPLE_STAGE).path
    with pytest.raises(PermissionError):
        stage.save()


# --------------------------------------------------------------------------- tool-call validity


def exchange(*calls: tuple[str, str, str]) -> list[Message]:
    """One round: the assistant's ``(name, arguments, result)`` calls and their results."""
    tool_calls = tuple(ToolCall(f"c{i}", name, args) for i, (name, args, _) in enumerate(calls))
    results = [
        Message.tool(ToolResult(c.id, c.name, text, is_error=text.startswith("Error")))
        for c, (_, _, text) in zip(tool_calls, calls, strict=True)
    ]
    return [Message.assistant("", tool_calls=tool_calls), *results]


def scene_specs() -> dict[str, ToolSpec]:
    return {tool.spec.name: tool.spec for tool in make_scene_tools(open_stage(EXAMPLE_STAGE).gateway)}


def test_a_repeated_call_id_is_not_valid_and_hides_no_call() -> None:
    calls = (ToolCall("same", "nope", "{}"), ToolCall("same", "scene_snapshot", "{}"))
    results = [Message.tool(ToolResult(c.id, c.name, "x", is_error=False)) for c in calls]
    round_ = [Message.assistant("", tool_calls=calls), *results]
    stats = tool_stats([*round_, *round_[:1], *results], scene_specs())
    assert [c.name for c in stats.calls] == ["nope", "scene_snapshot"] * 2
    assert [c.valid for c in stats.calls] == [False] * 4
    alone = [Message.assistant("", tool_calls=calls[1:]), results[1]]
    assert [c.valid for c in tool_stats(alone * 2, scene_specs()).calls] == [True, True]


@pytest.mark.parametrize("cut_by", CutBy)
def test_tool_stats_count_an_answer_that_was_cut_as_a_repair(cut_by: CutBy) -> None:
    snapshot = ("scene_snapshot", "{}")
    before_arguments = exchange((*snapshot, CUT_OFF_TEXTS[cut_by]))
    stats = tool_stats(before_arguments, scene_specs())
    assert ([c.valid for c in stats.calls], stats.repairs) == ([False], 1)
    stats = tool_stats(exchange((*snapshot, NOT_RUN_TEXTS[cut_by])), scene_specs())
    assert ([c.valid for c in stats.calls], stats.repairs) == ([True], 1)


def test_tool_stats_count_validity_rounds_and_repairs() -> None:
    specs = scene_specs()
    messages = [
        Message.user("hi"),
        *exchange(("describe_prim", '{"path": "/A"}', "ok"), ("scene_snapshot", "", "ok")),
        *exchange(("describe_prim", '{"path": 3}', "Error: invalid arguments: path")),
        *exchange(("nope", "{}", "Error: unknown tool"), ("describe_prim", "{", "Error: not a JSON object")),
        # Fits the JSON Schema, but the tool wants a transform: a repair, yet schema-valid.
        *exchange(
            (
                "apply_scene_ops",
                '{"ops": [{"action": "set_transform", "path": "/A"}]}',
                "Error: invalid arguments: x",
            )
        ),
        *exchange(("describe_prim", '{"path": "/Gone"}', "Error: no prim at /Gone")),
        Message.assistant("bye"),
    ]
    stats = tool_stats(messages, specs)
    assert [c.valid for c in stats.calls] == [True, True, False, False, False, True, True]
    assert (stats.rounds, stats.repairs) == (5, 3)
    assert stats.calls[0].effect == "read"
    assert sum(c.is_error for c in stats.calls) == 5
