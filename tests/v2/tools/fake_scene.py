# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""In-memory ``SceneGateway`` double for tool and agent tests."""

from __future__ import annotations

from collections.abc import Sequence

from orlandodorival.lm_chat.domain import (
    ApplyResult,
    AttributeInfo,
    CreatePrim,
    GroupPrims,
    MovePrim,
    PrimDetail,
    PrimNotFoundError,
    PrimQuery,
    PrimSummary,
    SceneError,
    SceneOp,
    SceneSnapshot,
    SnapshotLimits,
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


class FakeScene(SceneGateway):
    """Records calls; ``fail_with`` makes the next call raise."""

    def __init__(self) -> None:
        self.applied: list[tuple[SceneOp, ...]] = []
        self.snapshot_limits: list[SnapshotLimits] = []
        self.queries: list[PrimQuery] = []
        self.fail_with: SceneError | None = None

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
