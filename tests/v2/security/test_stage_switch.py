# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""An approval is for the stage the user saw it on (LMCHAT-83).

The approval prompt does not stop the user from opening another stage. The claim under test,
on two real stages: approving after that changes neither of them.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from orlandodorival.lm_chat.agent import ApprovalDecision, ApprovalRequest
from orlandodorival.lm_chat.agent.tool_calling_loop import STAGE_CHANGED_TEXT
from orlandodorival.lm_chat.domain import (
    ApplyResult,
    AssetAuditLimits,
    LayerStackReport,
    MissingAssetsReport,
    PrimDetail,
    PrimQuery,
    SceneOp,
    SceneSnapshot,
    SnapshotLimits,
)
from orlandodorival.lm_chat.scene.gateway import SceneGateway
from orlandodorival.lm_chat.tools.run_python import RunPythonTool
from orlandodorival.lm_chat.tools.scene_tools import make_scene_tools

from ..agent.fakes import text_round, tool_round
from .conftest import Usd, layer_text
from .harness import CanaryExecutor, ObedientModel, RecordingGate, arguments, make_loop, results, run_turn


class OpenStage(SceneGateway):
    """The stage that is open now, as Kit's gateway sees it: ``open`` replaces it."""

    def __init__(self, usd: Usd, stage: Any) -> None:  # noqa: ANN401 - a pxr Usd.Stage
        self._usd = usd
        self._opened = 0
        self.open(stage)

    def open(self, stage: Any) -> None:  # noqa: ANN401 - a pxr Usd.Stage
        self._opened += 1
        self._gateway = self._usd.gateway(stage)

    def stage_key(self) -> object:
        return self._opened

    def snapshot(self, limits: SnapshotLimits) -> SceneSnapshot:
        return self._gateway.snapshot(limits)

    def describe_prim(self, path: str) -> PrimDetail:
        return self._gateway.describe_prim(path)

    def find_prims(self, query: PrimQuery) -> tuple[str, ...]:
        return self._gateway.find_prims(query)

    def audit_missing_assets(self, limits: AssetAuditLimits) -> MissingAssetsReport:
        return self._gateway.audit_missing_assets(limits)

    def layer_stack(self) -> LayerStackReport:
        return self._gateway.layer_stack()

    def apply(self, ops: Sequence[SceneOp]) -> ApplyResult:
        return self._gateway.apply(ops)


DELETE = ("apply_scene_ops", arguments(ops=[{"action": "delete_prims", "paths": ["/World/Cube"]}]))
CODE = ("run_python", arguments(code="stage.RemovePrim('/World/Cube')"))


@pytest.mark.parametrize("same_stage_again", [False, True], ids=["another file", "the same stage again"])
@pytest.mark.parametrize("call", [DELETE, CODE], ids=lambda call: call[0])
async def test_approving_after_opening_another_stage_changes_neither(
    usd: Usd, call: tuple[str, str], same_stage_again: bool
) -> None:
    first = usd.world("first")
    second = first if same_stage_again else usd.world("second")
    before = (layer_text(first), layer_text(second))
    scene, executor = OpenStage(usd, first), CanaryExecutor()

    def open_another_and_approve(_request: ApprovalRequest) -> ApprovalDecision:
        scene.open(second)
        return ApprovalDecision.APPROVED

    model = ObedientModel(tool_round(("c1", *call)), text_round("Not done."))
    tools = [*make_scene_tools(scene), RunPythonTool(executor)]
    events = await run_turn(make_loop(model, tools, RecordingGate(open_another_and_approve), scene))

    assert (layer_text(first), layer_text(second)) == before
    assert executor.codes == []
    (result,) = results(events)
    assert (result.content, result.is_error, result.trusted) == (STAGE_CHANGED_TEXT, True, True)
