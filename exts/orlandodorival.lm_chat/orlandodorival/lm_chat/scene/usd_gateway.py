# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``SceneGateway`` over a plain ``pxr.Usd.Stage`` (usd-core).

Used as the test double for everything above the scene layer and for headless
runs. Owner: work piece (b), scene.
"""

from __future__ import annotations

from collections.abc import Sequence

from pxr import Usd

from ..domain.scene import (
    ApplyResult,
    PrimDetail,
    PrimQuery,
    SceneOp,
    SceneSnapshot,
    SnapshotLimits,
)
from .gateway import SceneGateway


class UsdSceneGateway(SceneGateway):
    """Applies ops with the pxr API. All-or-nothing by restoring the root layer on failure."""

    def __init__(self, stage: Usd.Stage) -> None:
        self._stage = stage

    def snapshot(self, limits: SnapshotLimits) -> SceneSnapshot:
        """See ``SceneGateway.snapshot``."""
        raise NotImplementedError("work piece (b)")

    def describe_prim(self, path: str) -> PrimDetail:
        """See ``SceneGateway.describe_prim``."""
        raise NotImplementedError("work piece (b)")

    def find_prims(self, query: PrimQuery) -> tuple[str, ...]:
        """See ``SceneGateway.find_prims``."""
        raise NotImplementedError("work piece (b)")

    def apply(self, ops: Sequence[SceneOp]) -> ApplyResult:
        """See ``SceneGateway.apply``."""
        raise NotImplementedError("work piece (b)")
