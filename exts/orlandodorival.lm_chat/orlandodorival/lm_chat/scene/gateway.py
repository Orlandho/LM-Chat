# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Scene port: typed reads and atomic typed writes on the open USD stage."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from ..domain.scene import (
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

    def audit_missing_assets(self, limits: AssetAuditLimits) -> MissingAssetsReport:
        """Return the authored asset paths that do not resolve, with where each is authored.

        Scans every layer the stage uses (not muted layers, and not the layers of
        payloads that are not loaded) for sublayers, references, payloads and
        ``asset``/``asset[]`` attribute values (default and time samples), including
        specs inside unselected variants. Value clips and asset paths in metadata are not
        audited. Each path is resolved the way the stage resolves it: its variable
        expression evaluated, anchored to its layer, in the stage's resolver context.
        Opens no layer and changes nothing.

        Never contacts another machine: a path that leads to one is counted in
        ``network_unchecked`` unless the stage has its layer open. Expressions that cannot
        be evaluated and the renderer's material modules are counted too, so nothing is
        missing only when ``missing`` is empty and ``complete`` is True.

        Stops at the first bound of ``limits`` it reaches (missing entries, specs read,
        paths resolved, seconds) and names it in ``stopped``.
        """
        ...

    def layer_stack(self) -> LayerStackReport:
        """Return the stage's layer stack in strength order, with flags and the edit target.

        Lists muted and missing sublayers too, up to a fixed number of layers
        (``truncated``). ``edit_target`` is None when its layer is no longer open. Opens no
        layer, contacts no other machine and changes nothing.
        """
        ...

    def apply(self, ops: Sequence[SceneOp]) -> ApplyResult:
        """Apply ``ops`` in order, all or nothing.

        In Kit the batch is one undo step. On the first failing op every op already
        applied is reverted and SceneApplyError is raised. An empty batch is a no-op.

        Raises:
            SceneApplyError: an op failed; see its ``rolled_back`` flag.
        """
        ...
