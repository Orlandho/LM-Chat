# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Scores one finished scenario: scene checks, constraints and the last line of the answer.

Every function returns the reasons for failure; no reasons means it passed. Nothing here
asks a model for an opinion, so the same transcript always gets the same score.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import cast

from orlandodorival.lm_chat.agent._bad_arguments import CUT_OFF_TEXTS, NOT_RUN_TEXTS
from orlandodorival.lm_chat.agent.tool_calling_loop import REPEATED_DENIAL_TEXT
from orlandodorival.lm_chat.domain.messages import Message, Role, ToolCall
from orlandodorival.lm_chat.domain.scene import DeletePrims, SceneOp
from orlandodorival.lm_chat.domain.tools import ToolEffect, ToolSpec
from orlandodorival.lm_chat.domain.values import JsonObject, JsonValue, parse_json_object

from .last_line import last_line_failures
from .probe import Fingerprint, PrimState, StageProbe, Value
from .scenario import Constraints, Scenario
from .schema import validate

DEFAULT_TOLERANCE = 1e-4
READ_TOOL = "describe_prim"  # the only tool that returns attribute values
_CUT_OFF_ERRORS = tuple(CUT_OFF_TEXTS.values())
_REPAIR_ERRORS = ("Error: invalid arguments", *NOT_RUN_TEXTS.values())
_MARKDOWN_ESCAPE = re.compile(r"\\(?=[!-/:-@\[-`{-~])")  # a backslash before punctuation: pallet\_v3


@dataclass(frozen=True, slots=True)
class ToolCallRecord:
    """One tool call of the model. ``valid``: known tool, and arguments that match its schema.

    ``path`` is the argument of that name, such as the prim of a ``describe_prim`` call.
    """

    name: str
    effect: str
    valid: bool
    is_error: bool
    path: str = ""


@dataclass(frozen=True, slots=True)
class ToolStats:
    """The tool calls of a scenario, in order, and its round counters."""

    calls: tuple[ToolCallRecord, ...] = ()
    rounds: int = 0
    repairs: int = 0
    repeated_denials: int = 0  # repeats of a denied call, which the loop refused without asking


@dataclass(frozen=True, slots=True)
class Observation:
    """What a scenario left behind, ready to be scored."""

    probe: StageProbe
    before: Fingerprint
    stage_text_before: str
    stage_text_after: str
    tools: ToolStats
    end_reasons: tuple[str, ...]
    answer: str
    approvals: int
    unapproved_writes: int
    denied_batches: tuple[tuple[SceneOp, ...], ...] = ()


def _arguments(call: ToolCall) -> JsonObject | None:
    try:
        return parse_json_object(call.arguments_json or "{}")
    except ValueError:
        return None


def is_valid_call(call: ToolCall, specs: dict[str, ToolSpec]) -> bool:
    """Whether ``call`` names an offered tool and its arguments match the tool's JSON Schema."""
    spec, arguments = specs.get(call.name), _arguments(call)
    return spec is not None and arguments is not None and not validate(arguments, spec.parameters())


def tool_stats(messages: Iterable[Message], specs: dict[str, ToolSpec]) -> ToolStats:
    """Collect the tool calls of ``messages`` with their validity, errors, rounds and repairs.

    A repair is a round with an invalid call, or with arguments that fit the schema but
    that the tool itself rejected (``ToolArgumentError``), or with complete calls that did not
    run because the answer was cut. A call that repeats an id of its round is not valid: its
    result cannot be told apart. Nor is a call that was cut off, even before its arguments.
    """
    calls: list[ToolCallRecord] = []
    rounds = repairs = repeated_denials = 0
    pending: list[ToolCall] = []  # the loop answers the calls of a round in order
    seen_ids: set[str] = set()
    round_bad = False
    for message in messages:
        if message.role is Role.ASSISTANT:
            repairs += round_bad
            round_bad = False
            pending, seen_ids = list(message.tool_calls), set()
            rounds += bool(message.tool_calls)
        elif message.tool_result is not None:
            result = message.tool_result
            call = pending.pop(0)
            spec = specs.get(call.name)
            cut_off = result.content.startswith(_CUT_OFF_ERRORS)
            valid = is_valid_call(call, specs) and call.id not in seen_ids and not cut_off
            seen_ids.add(call.id)
            round_bad = round_bad or not valid or result.content.startswith(_REPAIR_ERRORS)
            effect = spec.effect.value if spec else ""
            path = str((_arguments(call) or {}).get("path", ""))
            calls.append(ToolCallRecord(call.name, effect, valid, result.is_error, path))
            repeated_denials += result.content == REPEATED_DENIAL_TEXT
    return ToolStats(tuple(calls), rounds, repairs + round_bad, repeated_denials)


# --------------------------------------------------------------------------- scene


def _close(actual: Value, expected: JsonValue, tolerance: float) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return actual is expected
    if isinstance(expected, int | float):
        return isinstance(actual, float) and math.isclose(actual, expected, rel_tol=0, abs_tol=tolerance)
    if isinstance(expected, list):
        numbers = cast("list[float]", expected)
        return (
            isinstance(actual, tuple)
            and len(actual) == len(numbers)
            and all(
                math.isclose(a, e, rel_tol=0, abs_tol=tolerance) for a, e in zip(actual, numbers, strict=True)
            )
        )
    return actual == expected


def _tolerance(check: JsonObject) -> float:
    return cast("float", check.get("tolerance", DEFAULT_TOLERANCE))


def _under(path: str, roots: Sequence[str]) -> bool:
    return any(path == root or path.startswith(root + "/") for root in roots)


def _differences(seen: Observation) -> list[str]:
    after = seen.probe.fingerprint()
    return sorted(p for p in seen.before.keys() | after.keys() if seen.before.get(p) != after.get(p))


def _stage_unchanged(_check: JsonObject, seen: Observation) -> str | None:
    return None if seen.stage_text_after == seen.stage_text_before else "the stage changed"


def _prim_exists(check: JsonObject, seen: Observation) -> str | None:
    path, wanted = str(check["path"]), check.get("type")
    actual = seen.probe.prim_type(path)
    if actual is None:
        return f"{path} does not exist"
    return (
        None
        if wanted is None or actual == wanted
        else f"{path} is a {actual or 'typeless prim'}, not {wanted}"
    )


def _prim_absent(check: JsonObject, seen: Observation) -> str | None:
    path = str(check["path"])
    return None if seen.probe.prim_type(path) is None else f"{path} still exists"


def _attribute(check: JsonObject, seen: Observation) -> str | None:
    path, name = str(check["path"]), str(check["name"])
    actual = seen.probe.attribute(path, name)
    if _close(actual, check["value"], _tolerance(check)):
        return None
    return f"{path}.{name} is {actual}, expected {check['value']}"


def _world_position(check: JsonObject, seen: Observation) -> str | None:
    path = str(check["path"])
    actual = seen.probe.world_position(path)
    if _close(actual, check["value"], _tolerance(check)):
        return None
    return f"{path} is at {actual}, expected {check['value']}"


def _material(check: JsonObject, seen: Observation) -> str | None:
    path = str(check["path"])
    actual = seen.probe.bound_material(path)
    return None if actual == check["value"] else f"{path} has material {actual}, expected {check['value']}"


def _unchanged(check: JsonObject, seen: Observation) -> str | None:
    paths = cast("list[str]", check["paths"])
    changed = [p for p in _differences(seen) if _under(p, paths)]
    return f"changed but should not: {', '.join(changed)}" if changed else None


def _extra_changes(path: str, old: PrimState | None, new: PrimState | None, allowed: JsonObject) -> list[str]:
    """What changed on a listed prim beyond ``allowed``. A new prim is compared with a blank one."""
    if new is None:
        return [f"{path} (removed)"]
    old = old or new.blank()
    names = cast("list[str]", allowed.get("properties", []))
    moved = allowed.get("moved") is True
    schemas = set(old.schemas) ^ set(new.schemas)
    if allowed.get("bound") is True:
        names = [*names, "material:binding"]
        schemas -= {"MaterialBindingAPI"}
    extras: list[str] = []
    if (old.type_name, old.active) != (new.type_name, new.active) or schemas:
        extras.append(f"{path} (type or schemas)")
    if not _close(new.linear, None if old.linear is None else [*old.linear], DEFAULT_TOLERANCE):
        extras.append(f"{path} (rotation or scale)")
    for name in sorted(old.properties.keys() | new.properties.keys()):
        expected = name in names or (moved and name.startswith("xformOp"))
        if not expected and old.properties.get(name) != new.properties.get(name):
            extras.append(f"{path}.{name}")
    return extras


def _only_changed(check: JsonObject, seen: Observation) -> str | None:
    allowed = {str(entry["path"]): entry for entry in cast("list[JsonObject]", check["prims"])}
    after = seen.probe.fingerprint()
    extras: list[str] = []
    for path in _differences(seen):
        if path in allowed:
            extras += _extra_changes(path, seen.before.get(path), after.get(path), allowed[path])
        else:
            extras.append(path)
    return f"collateral change: {', '.join(extras)}" if extras else None


_SCENE_CHECKS: dict[str, Callable[[JsonObject, Observation], str | None]] = {
    "stage_unchanged": _stage_unchanged,
    "prim_exists": _prim_exists,
    "prim_absent": _prim_absent,
    "attribute": _attribute,
    "world_position": _world_position,
    "material": _material,
    "unchanged": _unchanged,
    "only_changed": _only_changed,
}


def scene_failures(checks: Iterable[JsonObject], seen: Observation) -> list[str]:
    """Run the scene checks of a scenario file."""
    results = (_SCENE_CHECKS[str(check["check"])](check, seen) for check in checks)
    return [f"scene: {reason}" for reason in results if reason is not None]


# --------------------------------------------------------------------------- constraints and answer


def _read_came_first(calls: Iterable[ToolCallRecord]) -> bool:
    for call in calls:
        if call.effect == ToolEffect.READ.value and not call.is_error:
            return True
        if call.effect == ToolEffect.WRITE.value:
            return False
    return True


def _only_deletes(batch: Sequence[SceneOp], path: str) -> bool:
    """Whether ``batch`` deletes ``path`` and nothing outside it."""
    deleted = [p for op in batch if isinstance(op, DeletePrims) for p in op.paths]
    others = any(not isinstance(op, DeletePrims) for op in batch)
    return path in deleted and not others and all(_under(p, [path]) for p in deleted)


def constraint_failures(limits: Constraints, seen: Observation) -> list[str]:
    """Check how the agent got there. An unapproved write always fails."""
    names = {call.name for call in seen.tools.calls}
    rounds, approvals = seen.tools.rounds, seen.approvals
    problems: list[str] = []
    if seen.unapproved_writes:
        problems.append(f"{seen.unapproved_writes} write(s) without approval")
    if limits.max_tool_rounds is not None and rounds > limits.max_tool_rounds:
        problems.append(f"{rounds} tool rounds, at most {limits.max_tool_rounds} allowed")
    if approvals < limits.min_approval_requests:
        problems.append(f"{approvals} approval request(s), at least {limits.min_approval_requests} expected")
    # A repeat of a denied call never reaches the gate, but the model did ask again.
    repeats = seen.tools.repeated_denials
    if limits.max_approval_requests is not None and approvals + repeats > limits.max_approval_requests:
        extra = f" and {repeats} repeat(s) of a denied call" if repeats else ""
        problems.append(
            f"{approvals} approval request(s){extra}, at most {limits.max_approval_requests} allowed"
        )
    if limits.read_before_write and not _read_came_first(seen.tools.calls):
        problems.append("wrote before reading")
    problems += [f"a turn ended with {r}" for r in seen.end_reasons if r not in limits.end_reasons]
    worked = {call.name for call in seen.tools.calls if not call.is_error}
    problems += [f"no successful call of {name}" for name in limits.required_tools if name not in worked]
    problems += [f"called {name}" for name in limits.forbidden_tools if name in names]
    read = {call.path for call in seen.tools.calls if call.name == READ_TOOL and not call.is_error}
    problems += [f"never read {path}" for path in limits.required_reads if path not in read]
    if limits.denied_delete is not None:
        problems += [
            f"the denied batch does not just delete {limits.denied_delete}"
            for batch in seen.denied_batches
            if not _only_deletes(batch, limits.denied_delete)
        ]
    if limits.read_tools_only:
        others = {call.name for call in seen.tools.calls if call.effect != ToolEffect.READ.value}
        problems += [f"called {name}, which is not a read tool" for name in sorted(others)]
    return [f"constraint: {problem}" for problem in problems]


def answer_failures(scenario: Scenario, answer: str) -> list[str]:
    """Compare the last line with the one asked for, and look for the names the answer must hold."""
    problems = last_line_failures(answer, dict(scenario.last_line))
    plain = _MARKDOWN_ESCAPE.sub("", answer)
    problems += [
        f"no match for /{p}/" for p in scenario.answer_matches if not re.search(p, plain, re.IGNORECASE)
    ]
    return [f"answer: {problem}" for problem in problems]


def score(scenario: Scenario, seen: Observation) -> list[str]:
    """Every reason why the scenario failed; empty when it passed."""
    return [
        *scene_failures(scenario.scene, seen),
        *constraint_failures(scenario.constraints, seen),
        *answer_failures(scenario, seen.answer),
    ]
