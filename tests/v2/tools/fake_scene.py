# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""In-memory ``SceneGateway`` double for tool and agent tests."""

from __future__ import annotations

from collections.abc import Sequence

from orlandodorival.lm_chat.domain import (
    ApplyResult,
    AssetAuditLimits,
    AssetRefKind,
    AttributeInfo,
    CreatePrim,
    GroupPrims,
    LayerInfo,
    LayerStackReport,
    MissingAsset,
    MissingAssetsReport,
    MovePrim,
    PrimDetail,
    PrimNotFoundError,
    PrimQuery,
    PrimSummary,
    SceneError,
    SceneOp,
    SceneSnapshot,
    SnapshotLimits,
    ValuesBefore,
)
from orlandodorival.lm_chat.scene.gateway import SceneGateway

SNAPSHOT = SceneSnapshot(
    root_layer="anon:test.usda",
    up_axis="Y",
    meters_per_unit=0.01,
    default_prim="/World",
    prims=(
        PrimSummary("/World", "Xform", 1),
        PrimSummary("/World/Cube", "Cube", 0, (1.0, 2.0, 3.0)),
    ),
    truncated=True,
    selection=("/World/Cube",),
)

MISSING_ASSETS = MissingAssetsReport(
    missing=(
        MissingAsset(AssetRefKind.SUBLAYER, "./gone.usda", "C:/proj/scene.usda"),
        MissingAsset(AssetRefKind.REFERENCE, "./car.usd", "C:/proj/scene.usda", "/World/Car"),
        MissingAsset(
            AssetRefKind.ATTRIBUTE, "./tex/albedo.png", "C:/proj/looks.usda", "/Looks/Mat/Tex.inputs:file"
        ),
    ),
    layers_scanned=3,
    layers_total=3,
    specs_checked=40,
    paths_checked=9,
    modules_skipped=2,
)

LAYER_STACK = LayerStackReport(
    layers=(
        LayerInfo("anon:0001:scene-session.usda", 0, session=True, anonymous=True),
        LayerInfo("C:/proj/scene.usda", 0, dirty=True, edit_target=True),
        LayerInfo("C:/proj/looks.usda", 1),
        LayerInfo("C:/proj/lights.usda", 1, muted=True),
        LayerInfo("C:/proj/gone.usda", 1, missing=True),
    ),
    edit_target="C:/proj/scene.usda",
)


class FakeScene(SceneGateway):
    """Records calls; ``fail_with`` makes the next call raise."""

    def __init__(self) -> None:
        self.applied: list[tuple[SceneOp, ...]] = []
        self.snapshot_limits: list[SnapshotLimits] = []
        self.queries: list[PrimQuery] = []
        self.audit_limits: list[AssetAuditLimits] = []
        self.missing_assets = MISSING_ASSETS
        self.fail_with: SceneError | None = None
        self.before: tuple[ValuesBefore, ...] = ()
        self.before_fails: Exception | None = None
        self.read_before: list[tuple[SceneOp, ...]] = []

    def _maybe_fail(self) -> None:
        if self.fail_with is not None:
            error, self.fail_with = self.fail_with, None
            raise error

    def snapshot(self, limits: SnapshotLimits) -> SceneSnapshot:
        self._maybe_fail()
        self.snapshot_limits.append(limits)
        return SNAPSHOT

    def describe_prim(self, path: str) -> PrimDetail:
        self._maybe_fail()
        if path != "/World/Cube":
            raise PrimNotFoundError(path)
        return PrimDetail(
            path,
            "Cube",
            (AttributeInfo("size", "double", "2.0"),),
            (),
            "/World/Looks/Red",
            world_bbox=((0.0, 1.0, 2.0), (2.0, 3.0, 4.5)),
        )

    def find_prims(self, query: PrimQuery) -> tuple[str, ...]:
        self._maybe_fail()
        self.queries.append(query)
        return ("/World/Cube",)

    def audit_missing_assets(self, limits: AssetAuditLimits) -> MissingAssetsReport:
        self._maybe_fail()
        self.audit_limits.append(limits)
        return self.missing_assets

    def layer_stack(self) -> LayerStackReport:
        self._maybe_fail()
        return LAYER_STACK

    def values_before(self, ops: Sequence[SceneOp]) -> tuple[ValuesBefore, ...]:
        self._maybe_fail()
        if not ops:  # only whether a stage is open
            return ()
        self.read_before.append(tuple(ops))
        if self.before_fails is not None:
            raise self.before_fails
        return self.before

    def apply(self, ops: Sequence[SceneOp]) -> ApplyResult:
        self._maybe_fail()
        batch = tuple(ops)
        self.applied.append(batch)
        created: list[str] = []
        for op in batch:
            if isinstance(op, CreatePrim):
                created.append(op.path)
            elif isinstance(op, MovePrim):
                created.append(op.new_path)
            elif isinstance(op, GroupPrims):
                created.append("/World/Group")
        return ApplyResult(len(batch), tuple(created))
