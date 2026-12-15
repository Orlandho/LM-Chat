# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``SceneGateway`` for the stage of a Kit ``UsdContext``.

Reads delegate to ``scene.usd_read``. Writes run Kit commands inside
``kit.undo.atomic_undo_group``; a command returning ``(False, _)`` is a failure.
Owner: work piece (b), scene.
"""

from __future__ import annotations

from collections.abc import Sequence

import omni.usd

from ..domain.scene import (
    ApplyResult,
    PrimDetail,
    PrimQuery,
    SceneOp,
    SceneSnapshot,
    SnapshotLimits,
)
from ..scene.gateway import SceneGateway


class KitSceneGateway(SceneGateway):
    """Kit adapter. Main thread only."""

    def __init__(self, usd_context_name: str = "") -> None:
        self._context = omni.usd.get_context(usd_context_name)

    def snapshot(self, limits: SnapshotLimits) -> SceneSnapshot:
        """See ``SceneGateway.snapshot``. Includes the Kit selection."""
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
