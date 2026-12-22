# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``SceneGateway`` over a plain ``pxr.Usd.Stage`` (usd-core).

Used as the test double for everything above the scene layer and for headless
runs. Owner: work piece (b), scene.

Writes go to the root layer and mirror the Kit commands closely enough for tests:

- ``SetTransform`` uses ``UsdGeom.XformCommonAPI`` (translate, rotateXYZ, scale), so a
  prim whose op stack the common API cannot edit fails the batch.
- ``MovePrim`` and ``GroupPrims`` are namespace edits of the root layer. Like Kit, they
  keep world transforms and retarget what points to the prims; ``usd_reparent`` says how,
  and when they fail instead. Unlike Kit, they edit no other layer (``ApplyResult`` names
  those that still point to an old path) and fail for prims with no spec in the root layer.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

from pxr import Gf, Kind, Sdf, Usd, UsdGeom, UsdShade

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
from .session_argument import without_session_argument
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
from .usd_reparent import move_prims
from .usd_values import coerce_attribute_value, to_vec3d

_LOGGER = logging.getLogger(__name__)
_GROUP_NAME = "Group"
_INDEX_SUFFIX = re.compile(r"_(\d+)$")


class _OpFailedError(Exception):
    """Internal: carries the failing op's index and reason to ``apply``."""

    def __init__(self, index: int, reason: str) -> None:
        super().__init__(reason)
        self.index = index
        self.reason = reason


class UsdSceneGateway(SceneGateway):
    """Applies ops with the pxr API. All-or-nothing by restoring the root layer on failure."""

    def __init__(self, stage: Usd.Stage) -> None:
        self._stage = stage
        self._stale: dict[str, None] = {}  # layers, in order, for the batch being applied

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

        The root layer is saved with ``ExportToString`` before the batch and restored
        with ``ImportFromString`` if an op fails.
        """
        if not ops:
            return ApplyResult(applied=0)
        layer = self._stage.GetRootLayer()
        saved = layer.ExportToString()
        created: list[str] = []
        self._stale = {}
        try:
            with Usd.EditContext(self._stage, Usd.EditTarget(layer)):
                for index, op in enumerate(ops):
                    new_path = self._apply_checked(layer, index, op)
                    if new_path is not None:
                        created.append(new_path)
        except _OpFailedError as failure:
            error = SceneApplyError(failure.index, failure.reason, rolled_back=self._restore(layer, saved))
            raise error from failure.__cause__
        return ApplyResult(len(ops), existing_prims(self._stage, created), tuple(self._stale))

    def _apply_checked(self, layer: Sdf.Layer, index: int, op: SceneOp) -> str | None:
        try:
            validate_op(self._stage, op)
            new_path = self._apply_one(layer, op)
            verify_op(self._stage, op, new_path)
        except (SceneError, ValueError) as error:
            raise _OpFailedError(index, str(error)) from error
        except Exception as error:
            _LOGGER.warning("scene op #%d raised unexpectedly", index, exc_info=True)
            reason = without_session_argument(f"{type(error).__name__}: {error}")
            raise _OpFailedError(index, reason) from error
        return new_path

    def _apply_one(self, layer: Sdf.Layer, op: SceneOp) -> str | None:
        stage = self._stage
        new_path: str | None = None
        match op:
            case CreatePrim(path=path, prim_type=prim_type):
                stage.DefinePrim(path, prim_type)
                new_path = path
            case DeletePrims(paths=paths):
                for path in Sdf.Path.RemoveDescendentPaths([Sdf.Path(p) for p in paths]):
                    stage.RemovePrim(path)
            case SetTransform(path=path, translate=translate, rotate_xyz_deg=rotate, scale=scale):
                _set_transform(stage.GetPrimAtPath(path), translate, rotate, scale)
            case SetAttribute(path=path, name=name, value=value):
                converted = coerce_attribute_value(stage, path, name, value)
                if not stage.GetPrimAtPath(path).GetAttribute(name).Set(converted):
                    raise ValueError(f"could not set {path}.{name}")
            case BindMaterial(path=path, material_path=material_path):
                material = UsdShade.Material(stage.GetPrimAtPath(material_path))
                if not UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(path)).Bind(material):
                    raise ValueError(f"could not bind {material_path} to {path}")
            case GroupPrims(paths=paths):
                new_path = self._group(layer, paths)
            case MovePrim(path=path, new_path=target):
                self._move(layer, {path: target})
                new_path = target
        return new_path

    def _group(self, layer: Sdf.Layer, paths: tuple[str, ...]) -> str:
        sources = Sdf.Path.RemoveDescendentPaths([Sdf.Path(p) for p in paths])
        parent = Sdf.Path(group_parent_path([str(p) for p in sources]))
        group_path = _next_free_path(self._stage, parent.AppendChild(_GROUP_NAME))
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
        self._move(layer, moves)
        return str(group_path)

    def _move(self, layer: Sdf.Layer, moves: dict[str, str]) -> None:
        stale = move_prims(self._stage, layer, moves)
        self._stale.update(dict.fromkeys(without_session_argument(name) for name in stale))

    def _restore(self, layer: Sdf.Layer, saved: str) -> bool:
        try:
            restored = bool(layer.ImportFromString(saved))
        except Exception:
            _LOGGER.exception("could not restore the root layer after a failed batch")
            return False
        return restored and layer.ExportToString() == saved


def _set_transform(prim: Usd.Prim, translate: Vec3 | None, rotate: Vec3 | None, scale: Vec3 | None) -> None:
    api = UsdGeom.XformCommonAPI(prim)
    if not api:
        raise ValueError(f"{prim.GetPath()} has an xformOp stack that XformCommonAPI cannot edit")
    ok = True
    if translate is not None:
        ok = api.SetTranslate(to_vec3d(translate)) and ok
    if rotate is not None:
        ok = api.SetRotate(Gf.Vec3f(*rotate), UsdGeom.XformCommonAPI.RotationOrderXYZ) and ok
    if scale is not None:
        ok = api.SetScale(Gf.Vec3f(*scale)) and ok
    if not ok:
        raise ValueError(f"could not set the transform of {prim.GetPath()}")


def _next_free_path(stage: Usd.Stage, path: Sdf.Path) -> Sdf.Path:
    """Return ``path`` or the first free ``<path>_01``, ``_02``... (Kit's naming)."""
    text = str(path)
    while stage.GetPrimAtPath(text):
        match = _INDEX_SUFFIX.search(text)
        number = int(match.group(1)) + 1 if match else 1
        text = _INDEX_SUFFIX.sub("", text) + f"_{number:02d}"
    return Sdf.Path(text)
