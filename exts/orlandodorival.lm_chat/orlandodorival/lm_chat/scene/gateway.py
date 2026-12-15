# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Scene port: typed reads and atomic typed writes on the open USD stage."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from ..domain.scene import (
    ApplyResult,
    PrimDetail,
    PrimQuery,
    SceneOp,
    SceneSnapshot,
    SnapshotLimits,
)


class SceneGateway(Protocol):
    """Typed access to one USD stage.

    Every method is synchronous and must be called from the thread that owns the
    stage (in Kit, the main thread, which also runs the asyncio loop). Callers must
    not hold an ``await`` between reading and acting on a result.

    Raises (all methods):
        SceneUnavailableError: no stage is open.
    """

    def snapshot(self, limits: SnapshotLimits) -> SceneSnapshot:
        """Return a bounded, depth-first view of the stage."""
        ...

    def describe_prim(self, path: str) -> PrimDetail:
        """Return authored attributes, children and material binding of one prim.

        Raises:
            PrimNotFoundError: ``path`` does not exist.
        """
        ...

    def find_prims(self, query: PrimQuery) -> tuple[str, ...]:
        """Return paths matching ``query`` in depth-first order, at most ``query.limit``."""
        ...

    def apply(self, ops: Sequence[SceneOp]) -> ApplyResult:
        """Apply ``ops`` in order, all or nothing.

        In Kit the batch is one undo step. On the first failing op every op already
        applied is reverted and SceneApplyError is raised. An empty batch is a no-op.

        Raises:
            SceneApplyError: an op failed; see its ``rolled_back`` flag.
        """
        ...
