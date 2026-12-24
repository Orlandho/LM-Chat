# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``SceneGateway`` over a plain ``pxr.Usd.Stage`` (usd-core).

Used as the test double for everything above the scene layer and for headless
runs. Owner: work piece (b), scene.

Writes go to the root layer and mirror the Kit commands closely enough for tests:

- ``SetTransform`` sets translate, rotate and scale ops in the type, and the rotation order,
  they already have. A prim whose op stack ``UsdGeom.XformCommonAPI`` cannot edit fails the
  batch.
- ``MovePrim`` and ``GroupPrims`` are namespace edits of the root layer. Like Kit, they
  keep world transforms and retarget what points to the prims; ``usd_reparent`` says how,
  when they fail instead, and the limits. Unlike Kit, they edit no other layer
  (``ApplyResult`` names those that still point to an old path) and fail for prims with no
  spec in the root layer.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

from pxr import Kind, Sdf, Tf, Usd, UsdGeom, UsdShade

from ..domain.errors import SceneApplyError, SceneError
from ..domain.scene import (
    ApplyResult,
    AssetAuditLimits,
    BindMaterial,
    CreatePrim,
    DeletePrims,
    GroupPrims,
    LayerStackReport,
    MissingAssetsReport,
    MovePrim,
    PrimDetail,
    PrimQuery,
    SceneOp,
    SceneSnapshot,
    SetAttribute,
    SetTransform,
    SnapshotLimits,
)
from ..domain.values import Vec3
from .gateway import SceneGateway
from .layer_history import Edits, LayerHistory, StageReport
from .session_argument import error_text, without_session_argument
from .usd_read import (
    audit_missing_assets,
    build_snapshot,
    describe_prim,
    existing_prims,
    find_prims,
    group_parent_path,
    layer_stack,
    validate_op,
    verify_op,
)
from .usd_reparent import PrimMover
from .usd_values import check_transform_fits, coerce_attribute_value, set_common_ops

_LOGGER = logging.getLogger(__name__)
_MAX_NAMES = 20  # stale layers, and followers, that a result names
_GROUP_NAME = "Group"
_INDEX_SUFFIX = re.compile(r"_(\d+)$")
_TRANSFORM = "xformOp"  # how the names of the transform attributes start, and that of their order
_BINDING = "material:binding"


class _OpFailedError(Exception):
    """Internal: carries the failing op's index and reason to ``apply``."""

    def __init__(self, index: int, reason: str) -> None:
        super().__init__(reason)
        self.index = index
        self.reason = reason


class UsdSceneGateway(SceneGateway):
    """Applies ops with the pxr API. All-or-nothing by restoring the root layer on failure."""

    def __init__(self, stage: Usd.Stage, history: LayerHistory | None = None) -> None:
        """Edit ``stage``. ``history`` is that of its root layer, when the host keeps one for undo."""
        self._stage = stage
        self._history = history or LayerHistory(stage.GetRootLayer())

    def snapshot(self, limits: SnapshotLimits) -> SceneSnapshot:
        """See ``SceneGateway.snapshot``. The selection is always empty."""
        return build_snapshot(self._stage, limits)

    def describe_prim(self, path: str) -> PrimDetail:
        """See ``SceneGateway.describe_prim``."""
        return describe_prim(self._stage, path)

    def find_prims(self, query: PrimQuery) -> tuple[str, ...]:
        """See ``SceneGateway.find_prims``."""
        return find_prims(self._stage, query)

    def audit_missing_assets(self, limits: AssetAuditLimits) -> MissingAssetsReport:
        """See ``SceneGateway.audit_missing_assets``."""
        return audit_missing_assets(self._stage, limits)

    def layer_stack(self) -> LayerStackReport:
        """See ``SceneGateway.layer_stack``."""
        return layer_stack(self._stage)

    def apply(self, ops: Sequence[SceneOp]) -> ApplyResult:
        """See ``SceneGateway.apply``.

        If an op fails, the root layer gets back the content that ``LayerHistory`` has of it. That is
        a copy of the layer and not its text: USD can write text that it cannot read back (see
        ``usd_file``).
        """
        if not ops:
            return ApplyResult(applied=0)
        layer = self._stage.GetRootLayer()
        created: list[str] = []
        edits, report = Edits(), StageReport()
        mover = PrimMover(self._stage, layer, edits)
        self._history.begin()
        listener = Tf.Notice.Register(Usd.Notice.ObjectsChanged, report, self._stage)
        try:
            with Usd.EditContext(self._stage, Usd.EditTarget(layer)):
                for index, op in enumerate(ops):
                    new_path = self._apply_checked(mover, index, op)
                    if new_path is not None:
                        created.append(new_path)
        except _OpFailedError as failure:
            rolled_back = self._history.roll_back()
            raise SceneApplyError(
                failure.index, failure.reason, rolled_back=rolled_back
            ) from failure.__cause__
        finally:
            listener.Revoke()
        self._history.commit(edits, report)
        stale, followers = mover.stale_layers(), mover.followers()
        return ApplyResult(
            applied=len(ops),
            created_paths=existing_prims(self._stage, created),
            stale_layers=tuple(without_session_argument(name) for name in stale[:_MAX_NAMES]),
            stale_layer_count=len(stale),
            followers=followers[:_MAX_NAMES],
            follower_count=len(followers),
            nested_default_prim=mover.nested_default_prim(),
        )

    def _apply_checked(self, mover: PrimMover, index: int, op: SceneOp) -> str | None:
        try:
            validate_op(self._stage, op)
            new_path = self._apply_one(mover, op)
            verify_op(self._stage, op, new_path)
        except (SceneError, ValueError) as error:
            raise _OpFailedError(index, str(error)) from error
        except Exception as error:
            _LOGGER.warning("scene op #%d raised unexpectedly", index, exc_info=True)
            reason = f"{type(error).__name__}: {error_text(error)}"
            raise _OpFailedError(index, reason) from error
        return new_path

    def _apply_one(self, mover: PrimMover, op: SceneOp) -> str | None:
        """Apply ``op``, and tell ``mover.edits`` every place in the root layer that it may change."""
        stage, edits = self._stage, mover.edits
        new_path: str | None = None
        match op:
            case CreatePrim(path=path, prim_type=prim_type):
                edits.prim(path)
                stage.DefinePrim(path, prim_type)
                new_path = path
            case DeletePrims(paths=paths):
                for path in Sdf.Path.RemoveDescendentPaths([Sdf.Path(p) for p in paths]):
                    edits.subtree(path)
                    stage.RemovePrim(path)
            case SetTransform(path=path, translate=translate, rotate_xyz_deg=rotate, scale=scale):
                edits.prim(path, _TRANSFORM)
                _set_transform(stage.GetPrimAtPath(path), translate, rotate, scale)
            case SetAttribute(path=path, name=name, value=value):
                edits.prim(path, name)
                converted = coerce_attribute_value(stage, path, name, value)
                if not stage.GetPrimAtPath(path).GetAttribute(name).Set(converted):
                    raise ValueError(f"could not set {path}.{name}")
            case BindMaterial(path=path, material_path=material_path):
                edits.prim(path, _BINDING)
                material = UsdShade.Material(stage.GetPrimAtPath(material_path))
                if not UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(path)).Bind(material):
                    raise ValueError(f"could not bind {material_path} to {path}")
            case GroupPrims(paths=paths):
                new_path = self._group(mover, paths)
            case MovePrim(path=path, new_path=target):
                mover.move({path: target})
                new_path = target
        return new_path

    def _group(self, mover: PrimMover, paths: tuple[str, ...]) -> str:
        sources = Sdf.Path.RemoveDescendentPaths([Sdf.Path(p) for p in paths])
        parent = Sdf.Path(group_parent_path([str(p) for p in sources]))
        group_path = _next_free_path(self._stage, parent.AppendChild(_GROUP_NAME))
        mover.edits.subtree(group_path)
        group = UsdGeom.Xform.Define(self._stage, group_path)
        Usd.ModelAPI(group.GetPrim()).SetKind(Kind.Tokens.group)
        moves: dict[str, str] = {}
        taken: dict[str, int] = {}
        for source in sources:
            # Same naming as Kit's GroupPrimsCommand when two prims share a name.
            name = source.name
            count = taken.get(name, -1) + 1
            taken[name] = count
            target = group_path.AppendChild(name if count == 0 else f"{name}_{count - 1}")
            moves[str(source)] = str(target)
        mover.move(moves)
        return str(group_path)


def _set_transform(prim: Usd.Prim, translate: Vec3 | None, rotate: Vec3 | None, scale: Vec3 | None) -> None:
    if not UsdGeom.XformCommonAPI(prim):
        raise ValueError(f"{prim.GetPath()} has an xformOp stack that XformCommonAPI cannot edit")
    if not set_common_ops(prim, translate, rotate, scale):
        check_transform_fits(prim, translate, rotate, scale)  # it may have added the op that is too narrow
        raise ValueError(f"could not set the transform of {prim.GetPath()}")


def _next_free_path(stage: Usd.Stage, path: Sdf.Path) -> Sdf.Path:
    """Return ``path`` or the first free ``<path>_01``, ``_02``... (Kit's naming)."""
    text = str(path)
    while stage.GetPrimAtPath(text):
        match = _INDEX_SUFFIX.search(text)
        number = int(match.group(1)) + 1 if match else 1
        text = _INDEX_SUFFIX.sub("", text) + f"_{number:02d}"
    return Sdf.Path(text)
