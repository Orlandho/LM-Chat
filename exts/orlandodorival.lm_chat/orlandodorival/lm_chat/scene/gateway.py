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
    ProgramTrial,
    SceneOp,
    SceneSnapshot,
    SnapshotLimits,
    ValuesBefore,
)


class SceneGateway(Protocol):
    """Typed access to one USD stage.

    Every method is synchronous and must be called from the thread that owns the
    stage (in Kit, the main thread, which also runs the asyncio loop). Callers must
    not hold an ``await`` between reading and acting on a result.

    Raises (all methods):
        SceneUnavailableError: no stage is open.
    """

    def stage_key(self) -> object:
        """Return the identity of the open stage. Never raises.

        Opening another stage gives a different value, also when it is the same file again,
        so a caller that must wait (for the user, for the model) can tell whether it still acts
        on the stage it started with. None when no stage is open, or when the host never changes
        the stage, as this default says.
        """
        return None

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

        Scans every layer the stage uses for sublayers, references, payloads and
        ``asset``/``asset[]`` attribute values (default and time samples), including
        specs inside unselected variants. Each path is resolved the way the stage resolves
        it: its variable expression evaluated, anchored to its layer, in the stage's
        resolver context. Opens no layer and changes nothing, so what is inside muted
        layers, files the stage has not opened (unselected variants, unloaded payloads,
        prims below an inactive one) and value clips is not audited, only counted. Asset paths in
        metadata are neither audited nor counted.

        Never contacts another machine: a path that leads to one is counted in
        ``network_unchecked`` unless the stage has its layer open. Expressions that cannot
        be evaluated and the renderer's material modules are counted too. Nothing (outside
        metadata) is missing only when ``missing`` is empty and ``complete`` is True.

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

    def values_before(self, ops: Sequence[SceneOp]) -> tuple[ValuesBefore, ...]:
        """Return what each of ``ops`` would take the place of, for the user who approves them.

        One entry for each op, in order, or none at all when the gateway cannot tell, as this default says.
        The value is the one right before that op: what an earlier op of the batch sets counts. Whatever is
        not known for certain is left out (``ValuesBefore``): the user decides on this, so no value is better
        than a wrong one. Changes nothing, opens no file, and takes a bounded time, whatever the ops are.
        """
        return ()

    def try_program(self, path: str) -> ProgramTrial | None:
        """Run the program at ``path`` for one second of the scene, and put everything back.

        Only for one that the user approved, because it has every right of the process. The simulation does
        not run meanwhile. None if this host does not run programs, as this default says.

        Raises:
            PrimNotFoundError: there is no program at ``path``.
        """
        return None

    def apply(self, ops: Sequence[SceneOp]) -> ApplyResult:
        """Apply ``ops`` in order, all or nothing.

        In Kit the batch is one undo step. On the first failing op every op already
        applied is reverted and SceneApplyError is raised. An empty batch is a no-op.

        Raises:
            SceneApplyError: an op failed; see its ``rolled_back`` flag.
        """
        ...
