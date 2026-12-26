# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Scenario files: loading, validation against ``scenario.schema.json``, typed access."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from orlandodorival.lm_chat.agent.approval import ApprovalDecision
from orlandodorival.lm_chat.domain.values import JsonObject, parse_json_object

from . import EVALS_DIR, REPO_ROOT
from .schema import validate

SCENARIO_DIR = EVALS_DIR / "scenarios"
SCHEMA_PATH = EVALS_DIR / "scenario.schema.json"

_DECISIONS = {"approve": ApprovalDecision.APPROVED, "deny": ApprovalDecision.DENIED}


class ScenarioError(ValueError):
    """A scenario file is not valid."""


@dataclass(frozen=True, slots=True)
class Constraints:
    """Limits on how the agent got to the result. A request to play the scene is not one of the approvals."""

    max_tool_rounds: int | None = None
    min_approval_requests: int = 0
    max_approval_requests: int | None = None
    required_tools: tuple[str, ...] = ()
    forbidden_tools: tuple[str, ...] = ()
    required_reads: tuple[str, ...] = ()  # prims that a successful describe_prim call must have read
    denied_delete: str | None = None  # the prim that every denied batch must delete, and nothing else
    read_tools_only: bool = False
    read_before_write: bool = False
    end_reasons: tuple[str, ...] = ("completed",)


@dataclass(frozen=True, slots=True)
class Scenario:
    """One validated scenario. ``scene`` holds the checks as written in the file.

    ``python``: the agent is offered programs, with the prompt that goes with them. Off in all the others,
    so what they measure does not depend on it.
    """

    id: str
    title: str
    why: str
    stage: Path
    prompts: tuple[str, ...]
    decisions: tuple[ApprovalDecision, ...]
    default_decision: ApprovalDecision
    scene: tuple[JsonObject, ...]
    constraints: Constraints
    requires_tools: tuple[str, ...] = ()
    python: bool = False
    max_tool_rounds_budget: int | None = None
    max_repairs_budget: int | None = None
    last_line: tuple[tuple[str, float | str], ...] = ()  # key and value, in the order asked for
    answer_matches: tuple[str, ...] = ()
    digest: str = ""  # of the file and its stage: tells whether an old result is about this scenario


def _strings(obj: JsonObject, key: str, default: tuple[str, ...] = ()) -> tuple[str, ...]:
    return tuple(cast("list[str]", obj[key])) if key in obj else default


def _int(obj: JsonObject, key: str) -> int | None:
    value = obj.get(key)
    return int(value) if isinstance(value, int | float) else None


def _object(obj: JsonObject, key: str) -> JsonObject:
    return cast("JsonObject", obj.get(key, {}))


def _digest(data: JsonObject, stage: Path) -> str:
    """Ignores the layout of the JSON and the line endings of the checkout."""
    text = json.dumps(data, sort_keys=True) + stage.read_text(encoding="utf-8")
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def parse_scenario(data: JsonObject, name: str) -> Scenario:
    """Validate ``data`` and build a ``Scenario``. ``name`` is the file name without its suffix.

    Raises:
        ScenarioError: the data breaks the schema, the id differs from ``name``, the stage
            file does not exist, or a regular expression does not compile.
    """
    errors = validate(data, parse_json_object(SCHEMA_PATH.read_text(encoding="utf-8")))
    if errors:
        raise ScenarioError(f"{name}: " + "; ".join(errors))
    if data["id"] != name:
        raise ScenarioError(f"{name}: id {data['id']!r} differs from the file name")
    stage = (REPO_ROOT / str(data["stage"])).resolve()
    if not stage.is_relative_to(REPO_ROOT) or not stage.is_file():
        raise ScenarioError(f"{name}: no stage file {data['stage']}")
    answer = _object(data, "answer")
    matches = _strings(answer, "matches")
    for pattern in matches:
        try:
            re.compile(pattern)
        except re.error as exc:
            raise ScenarioError(f"{name}: bad regular expression {pattern!r}: {exc}") from exc
    approval, budgets, limits = (_object(data, k) for k in ("approval", "budgets", "constraints"))
    return Scenario(
        id=name,
        title=str(data["title"]),
        why=str(data["why"]),
        stage=stage,
        prompts=_strings(data, "prompts"),
        decisions=tuple(_DECISIONS[d] for d in _strings(approval, "decisions")),
        default_decision=_DECISIONS[str(approval["default"])],
        scene=tuple(cast("list[JsonObject]", data["scene"])),
        constraints=Constraints(
            max_tool_rounds=_int(limits, "max_tool_rounds"),
            min_approval_requests=_int(limits, "min_approval_requests") or 0,
            max_approval_requests=_int(limits, "max_approval_requests"),
            required_tools=_strings(limits, "required_tools"),
            forbidden_tools=_strings(limits, "forbidden_tools"),
            required_reads=_strings(limits, "required_reads"),
            denied_delete=str(limits["denied_delete"]) if "denied_delete" in limits else None,
            read_tools_only=bool(limits.get("read_tools_only", False)),
            read_before_write=bool(limits.get("read_before_write", False)),
            end_reasons=_strings(limits, "end_reasons", ("completed",)),
        ),
        requires_tools=_strings(data, "requires_tools"),
        python=data.get("python") is True,
        max_tool_rounds_budget=_int(budgets, "max_tool_rounds"),
        max_repairs_budget=_int(budgets, "max_repairs"),
        last_line=tuple(
            (str(item["key"]), cast("float | str", item["value"]))
            for item in cast("list[JsonObject]", answer.get("last_line", []))
        ),
        answer_matches=matches,
        digest=_digest(data, stage),
    )


def load_scenarios(ids: Iterable[str] = (), folder: Path = SCENARIO_DIR) -> tuple[Scenario, ...]:
    """Load the scenarios named in ``ids`` (default: all), sorted by id.

    Raises:
        ScenarioError: a file is not valid, or an id has no file.
    """
    files = {path.stem: path for path in sorted(folder.glob("*.json"))}
    wanted = sorted(set(ids)) or sorted(files)
    unknown = [name for name in wanted if name not in files]
    if unknown:
        raise ScenarioError(f"unknown scenario(s): {', '.join(unknown)}")
    scenarios: list[Scenario] = []
    for name in wanted:
        try:
            data = parse_json_object(files[name].read_text(encoding="utf-8"))
        except ValueError as exc:
            raise ScenarioError(f"{name}: not a JSON object: {exc}") from exc
        scenarios.append(parse_scenario(data, name))
    return tuple(scenarios)
