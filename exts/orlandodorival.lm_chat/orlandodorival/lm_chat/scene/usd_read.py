# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Read helpers over a ``pxr.Usd.Stage``, shared by the Kit and usd-core gateways.

Besides the typed reads, this module holds the checks both gateways run around each
``SceneOp``: ``validate_op`` before it is applied and ``verify_op`` after. Every prim
traversal uses ``Usd.PrimDefaultPredicate`` (active, loaded, defined, non-abstract
prims), the same set ``Usd.Stage.Traverse`` visits. ``audit_missing_assets`` and
``layer_stack`` read layers instead of the composed prims.

Pure pxr: no omni imports. Owner: work piece (b), scene.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, cast

from pxr import Ar, Sdf, Usd, UsdGeom, UsdShade

from ..domain.errors import PrimNotFoundError
from ..domain.scene import (
    AssetAuditLimits,
    AssetRefKind,
    AttributeInfo,
    BindMaterial,
    CreatePrim,
    DeletePrims,
    GroupPrims,
    LayerInfo,
    LayerStackReport,
    MissingAsset,
    MissingAssetsReport,
    MovePrim,
    PrimDetail,
    PrimQuery,
    PrimSummary,
    SceneOp,
    SceneSnapshot,
    SetAttribute,
    SetTransform,
    SnapshotLimits,
)
from ..domain.values import Vec3
from .usd_values import coerce_attribute_value, from_vec3

_LOGGER = logging.getLogger(__name__)

TRANSLATE_ATTRIBUTE = "xformOp:translate"
VALUE_REPR_LIMIT = 120
MAX_LAYER_STACK = 256
_SEQUENCE_ITEMS_SHOWN = 8
# Sdf variable expressions (`"./${NAME}.usd"`) are evaluated by the stage, not here.
_EXPRESSION_DELIMITER = "`"


def build_snapshot(stage: Usd.Stage, limits: SnapshotLimits, selection: Sequence[str] = ()) -> SceneSnapshot:
    """Traverse ``stage`` depth-first from ``limits.root`` within the limits.

    Depth counts from the root: the root's children are at depth 1. A root other
    than "/" is itself listed first, at depth 0. ``truncated`` is set when a prim was
    left out because of ``max_prims`` or ``max_depth``.

    Raises:
        PrimNotFoundError: ``limits.root`` does not exist.
    """
    root = _prim_or_raise(stage, limits.root)
    pending: list[tuple[Usd.Prim, int]] = (
        [(child, 1) for child in reversed(root.GetChildren())] if limits.root == "/" else [(root, 0)]
    )
    summaries: list[PrimSummary] = []
    truncated = False
    while pending:
        if len(summaries) >= limits.max_prims:
            truncated = True
            break
        prim, depth = pending.pop()
        children = prim.GetChildren()
        summaries.append(
            PrimSummary(
                path=str(prim.GetPath()),
                type_name=str(prim.GetTypeName()),
                child_count=len(children),
                translate=_authored_translate(prim),
            )
        )
        if children and depth >= limits.max_depth:
            truncated = True
        elif children:
            pending.extend((child, depth + 1) for child in reversed(children))
    default_prim = stage.GetDefaultPrim()
    return SceneSnapshot(
        root_layer=str(stage.GetRootLayer().identifier),
        up_axis=str(UsdGeom.GetStageUpAxis(stage)),
        meters_per_unit=float(UsdGeom.GetStageMetersPerUnit(stage)),
        default_prim=str(default_prim.GetPath()) if default_prim else None,
        prims=tuple(summaries),
        truncated=truncated,
        selection=tuple(selection),
    )


def describe_prim(stage: Usd.Stage, path: str) -> PrimDetail:
    """Describe one prim: authored attributes, children, bound material and world bounds.

    ``material_binding`` is the material ``UsdShade.MaterialBindingAPI`` resolves for
    the prim (all purposes), which may come from an ancestor. ``world_bbox`` is
    ``compute_world_bbox`` (None when the bounds are empty).

    Raises:
        PrimNotFoundError: ``path`` does not exist.
    """
    prim = _prim_or_raise(stage, path)
    attributes = tuple(
        AttributeInfo(
            name=str(attribute.GetName()),
            type_name=str(attribute.GetTypeName()),
            value_repr=format_value(attribute.Get(Usd.TimeCode.Default())),
        )
        for attribute in prim.GetAuthoredAttributes()
    )
    material, _relationship = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    return PrimDetail(
        path=str(prim.GetPath()),
        type_name=str(prim.GetTypeName()),
        attributes=attributes,
        children=tuple(str(child.GetPath()) for child in prim.GetChildren()),
        material_binding=str(material.GetPath()) if material else None,
        world_bbox=compute_world_bbox(stage, path),
    )


def find_prims(stage: Usd.Stage, query: PrimQuery) -> tuple[str, ...]:
    """Return prim paths matching ``query``, depth-first, at most ``query.limit``.

    ``type_name`` matches the prim type name (case-insensitive) or, for a typed schema
    name such as "Gprim" or "Boundable", every prim that ``IsA`` that schema.
    ``name_contains`` is a case-insensitive substring of the prim name. A root other
    than "/" is itself a candidate.

    Raises:
        PrimNotFoundError: ``query.root`` does not exist.
    """
    root = _prim_or_raise(stage, query.root)
    type_matches = _type_matcher(query.type_name)
    needle = query.name_contains.lower() if query.name_contains else None
    found: list[str] = []
    for prim in Usd.PrimRange(root, Usd.PrimDefaultPredicate):
        if prim.IsPseudoRoot():
            continue
        if needle is not None and needle not in str(prim.GetName()).lower():
            continue
        if not type_matches(prim):
            continue
        found.append(str(prim.GetPath()))
        if len(found) >= query.limit:
            break
    return tuple(found)


def compute_world_bbox(stage: Usd.Stage, path: str) -> tuple[Vec3, Vec3] | None:
    """Return the world-space axis-aligned bounds ``(min, max)`` of a prim, as numbers.

    Uses the default purpose at the default time. Returns None when the bounds are
    empty (for example, a prim with no geometry below it).

    Raises:
        PrimNotFoundError: ``path`` does not exist.
    """
    prim = _prim_or_raise(stage, path)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    aligned = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    if aligned.IsEmpty():
        return None
    low, high = from_vec3(aligned.GetMin()), from_vec3(aligned.GetMax())
    if low is None or high is None:
        return None
    return (low, high)


def audit_missing_assets(stage: Usd.Stage, limits: AssetAuditLimits) -> MissingAssetsReport:
    """Find authored asset paths that do not resolve, in every layer the stage uses.

    The layers are ``stage.GetLayerStack()`` (strongest first) and then the rest of
    ``stage.GetUsedLayers()`` by identifier, so muted layers and the layers of payloads
    that are not loaded are not scanned. In each layer it checks the unmuted sublayer
    paths, then every spec (``Sdf.Layer.Traverse``, so unselected variants too):
    references and payloads with an asset path, and ``asset``/``asset[]`` attribute
    values, default and time samples. Paths with an Sdf variable expression (in
    backquotes) are skipped.

    A path resolves when ``Ar`` resolves it anchored to its layer
    (``Sdf.Layer.ComputeAbsolutePath``) inside the stage's resolver context; an
    anonymous layer identifier resolves when that layer is open; a UDIM path resolves
    when one tile does (``UsdShade.UdimUtils.ResolveUdimPath``). Each distinct path is
    resolved once. Nothing is opened or changed. The scan stops once more than
    ``limits.max_missing`` entries are found.
    """
    audit = _AssetAudit(stage, limits.max_missing)
    with Ar.ResolverContextBinder(stage.GetPathResolverContext()):
        for layer in _layers_in_use(stage):
            if not audit.scan(layer):
                break
    return MissingAssetsReport(
        missing=tuple(audit.missing),
        truncated=audit.truncated,
        layers_scanned=audit.layers_scanned,
        paths_checked=audit.paths_checked,
    )


def layer_stack(stage: Usd.Stage, max_layers: int = MAX_LAYER_STACK) -> LayerStackReport:
    """Return the session and root layer trees in strength order, at most ``max_layers``.

    Each sublayer path is looked up with ``Sdf.Layer.FindRelativeToLayer``, which opens
    nothing: an unmuted path with no open layer is ``missing``. Muted (and missing)
    layers are listed without their sublayers, and a sublayer cycle is listed once
    without recursing.
    """
    edit_layer = stage.GetEditTarget().GetLayer()
    session = stage.GetSessionLayer()
    roots = [_StackEntry(session, str(session.identifier), 0, True)] if session else []
    roots.append(_StackEntry(stage.GetRootLayer(), str(stage.GetRootLayer().identifier), 0, False))
    pending = list(reversed(roots))
    listed: list[LayerInfo] = []
    while pending:
        if len(listed) >= max_layers:
            break
        entry = pending.pop()
        layer = entry.layer
        muted = bool(stage.IsLayerMuted(entry.identifier))
        listed.append(
            LayerInfo(
                identifier=entry.identifier,
                depth=entry.depth,
                session=entry.session,
                anonymous=bool(layer and layer.anonymous),
                dirty=bool(layer and layer.dirty),
                muted=muted,
                missing=layer is None and not muted,
                edit_target=layer is not None and layer == edit_layer,
            )
        )
        if layer is None or muted or entry.identifier in entry.ancestors:
            continue
        ancestors = entry.ancestors | {entry.identifier}
        children = [_sublayer_entry(layer, path, entry, ancestors) for path in layer.subLayerPaths]
        pending.extend(reversed(children))
    return LayerStackReport(
        layers=tuple(listed),
        edit_target=str(edit_layer.identifier),
        truncated=bool(pending),
    )


def format_value(value: object, limit: int = VALUE_REPR_LIMIT) -> str:
    """Return a short text form of an attribute value, cut at ``limit`` characters.

    Gf vectors and matrices and Vt arrays are written as numbers in brackets; long
    arrays show their first items and their length.
    """
    text = _format(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def validate_op(stage: Usd.Stage, op: SceneOp) -> None:
    """Check that ``op`` can be applied to ``stage`` as it is now.

    Raises:
        PrimNotFoundError: a prim the op needs does not exist.
        ValueError: the op would conflict with the stage (for example, the target
            path is taken, or the material is not a ``UsdShade.Material``).
    """
    for path in _op_paths(op):
        valid, problem = Sdf.Path.IsValidPathString(path)
        if not valid or not Sdf.Path(path).IsPrimPath():
            raise ValueError(f"not a valid prim path: {path!r} {problem}".rstrip())
    match op:
        case CreatePrim(path=path, prim_type=prim_type):
            _validate_create(stage, path, prim_type)
        case DeletePrims(paths=paths) | GroupPrims(paths=paths):
            for path in paths:
                _prim_or_raise(stage, path)
        case SetTransform(path=path):
            if not UsdGeom.Xformable(_prim_or_raise(stage, path)):
                raise ValueError(f"{path} is not transformable (not a UsdGeom.Xformable)")
        case SetAttribute(path=path, name=name, value=value):
            coerce_attribute_value(stage, path, name, value)
        case BindMaterial(path=path, material_path=material_path):
            _prim_or_raise(stage, path)
            if not _prim_or_raise(stage, material_path).IsA(UsdShade.Material):
                raise ValueError(f"{material_path} is not a UsdShade.Material")
        case MovePrim(path=path, new_path=new_path):
            _validate_move(stage, path, new_path)


def verify_op(stage: Usd.Stage, op: SceneOp, created_path: str | None = None) -> None:
    """Check that ``op`` had its effect. ``created_path`` is the new group path.

    Some Kit commands log and return instead of raising when they cannot act, so the
    gateways confirm the result. Transforms and attribute values are not re-read.

    Raises:
        ValueError: the stage does not show the effect of ``op``.
    """
    match op:
        case CreatePrim(path=path, prim_type=prim_type):
            prim = stage.GetPrimAtPath(path)
            if not prim or str(prim.GetTypeName()) != prim_type:
                raise ValueError(f"no {prim_type} prim at {path} after creating it")
        case DeletePrims(paths=paths):
            remaining = [path for path in paths if stage.GetPrimAtPath(path)]
            if remaining:
                raise ValueError(f"prims still exist after deleting them: {remaining}")
        case BindMaterial(path=path, material_path=material_path):
            binding = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(path)).GetDirectBinding()
            if str(binding.GetMaterialPath()) != material_path:
                raise ValueError(f"{path} is not bound to {material_path}")
        case GroupPrims(paths=paths):
            if created_path is None or not stage.GetPrimAtPath(created_path):
                raise ValueError("the group prim was not created")
            remaining = [path for path in paths if stage.GetPrimAtPath(path)]
            if remaining:
                raise ValueError(f"prims were not moved into {created_path}: {remaining}")
        case MovePrim(path=path, new_path=new_path):
            if stage.GetPrimAtPath(path) or not stage.GetPrimAtPath(new_path):
                raise ValueError(f"{path} was not moved to {new_path}")
        case SetTransform() | SetAttribute():
            pass


def existing_prims(stage: Usd.Stage, paths: Sequence[str]) -> tuple[str, ...]:
    """Return the paths in ``paths`` that name existing prims, in order, without repeats."""
    return tuple(dict.fromkeys(path for path in paths if stage.GetPrimAtPath(path)))


def group_parent_path(paths: Sequence[str]) -> str:
    """Return the path a new group of ``paths`` goes under: their common parent.

    Matches ``GroupPrimsCommand`` in Kit, which groups under the longest common
    prefix of the parents of the grouped prims.
    """
    parents = [Sdf.Path(path).GetParentPath() for path in paths]
    common = parents[0]
    for parent in parents[1:]:
        common = common.GetCommonPrefix(parent)
    return str(common)


# Every property Kit's TransformPrimSRT command may author on the prim it transforms.
TRANSFORM_PROPERTIES = (
    "xformOpOrder",
    "xformOp:translate",
    "xformOp:rotateX",
    "xformOp:rotateY",
    "xformOp:rotateZ",
    "xformOp:rotateXYZ",
    "xformOp:rotateXZY",
    "xformOp:rotateYXZ",
    "xformOp:rotateYZX",
    "xformOp:rotateZXY",
    "xformOp:rotateZYX",
    "xformOp:orient",
    "xformOp:scale",
    "xformOp:transform",
)


def transform_spec_paths(stage: Usd.Stage, path: str) -> tuple[tuple[Sdf.Layer, tuple[str, ...]], ...]:
    """Return, per layer, the spec paths a transform of the prim at ``path`` may author.

    Kit's ``TransformPrimSRT`` writes to the stage's edit target, or to the session
    layer (or one of its sublayers) that defines the prim or holds the xformOp. So the
    layers are the session layer stack plus the edit target's layer; in the edit
    target's layer, ``path`` is mapped with ``EditTarget.MapToSpecPath``.

    In a layer with a prim spec at ``path``, the spec paths are its
    ``TRANSFORM_PROPERTIES``. In a layer without one, authoring creates an ``over``
    (and ``over`` parents as needed), so the spec path is the highest missing ancestor.
    """
    stack = list(stage.GetLayerStack(includeSessionLayers=True))
    root = stage.GetRootLayer()
    session_layers = stack[: stack.index(root)] if root in stack else []
    edit_target = stage.GetEditTarget()
    targets: list[tuple[Sdf.Layer, Sdf.Path]] = [(layer, Sdf.Path(path)) for layer in session_layers]
    edit_layer = edit_target.GetLayer()
    if edit_layer not in session_layers:
        mapped = edit_target.MapToSpecPath(Sdf.Path(path))
        targets.append((edit_layer, mapped))
        # TransformPrimSRT sets values through GetEditTargetForLocalLayer, an identity
        # mapping, so a mapped (variant) edit target may also get specs at the plain path.
        if mapped != Sdf.Path(path):
            targets.append((edit_layer, Sdf.Path(path)))
    return tuple((layer, _transform_specs_in_layer(layer, spec_path)) for layer, spec_path in targets)


def _transform_specs_in_layer(layer: Sdf.Layer, prim_path: Sdf.Path) -> tuple[str, ...]:
    if layer.GetObjectAtPath(prim_path):
        return tuple(str(prim_path.AppendProperty(name)) for name in TRANSFORM_PROPERTIES)
    missing = prim_path
    parent = missing.GetParentPath()
    while not parent.IsAbsoluteRootPath() and not layer.GetObjectAtPath(parent):
        missing, parent = parent, parent.GetParentPath()
    return (str(missing),)


def _prim_or_raise(stage: Usd.Stage, path: str) -> Usd.Prim:
    prim = stage.GetPseudoRoot() if path == "/" else stage.GetPrimAtPath(path)
    if not prim:
        raise PrimNotFoundError(path)
    return prim


def _op_paths(op: SceneOp) -> tuple[str, ...]:
    match op:
        case DeletePrims(paths=paths) | GroupPrims(paths=paths):
            return paths
        case BindMaterial(path=path, material_path=other) | MovePrim(path=path, new_path=other):
            return (path, other)
        case CreatePrim(path=path) | SetTransform(path=path) | SetAttribute(path=path):
            return (path,)


def _validate_create(stage: Usd.Stage, path: str, prim_type: str) -> None:
    if stage.GetPrimAtPath(path):
        raise ValueError(f"a prim already exists at {path}")
    if Usd.SchemaRegistry.GetConcreteTypeFromSchemaTypeName(prim_type).isUnknown:
        raise ValueError(f"{prim_type!r} is not a concrete USD prim type")


def _validate_move(stage: Usd.Stage, path: str, new_path: str) -> None:
    _prim_or_raise(stage, path)
    source, target = Sdf.Path(path), Sdf.Path(new_path)
    if target.HasPrefix(source):
        raise ValueError(f"cannot move {path} to itself or below itself")
    if stage.GetPrimAtPath(new_path):
        raise ValueError(f"a prim already exists at {new_path}")
    parent = target.GetParentPath()
    if parent != Sdf.Path.absoluteRootPath and not stage.GetPrimAtPath(parent):
        raise ValueError(f"the new parent {parent} does not exist")


def _authored_translate(prim: Usd.Prim) -> Vec3 | None:
    attribute = prim.GetAttribute(TRANSLATE_ATTRIBUTE)
    if not attribute or not attribute.HasAuthoredValue():
        return None
    return from_vec3(attribute.Get(Usd.TimeCode.Default()))


def _type_matcher(type_name: str | None) -> Callable[[Usd.Prim], bool]:
    lowered = (type_name or "").lower()
    schema = Usd.SchemaRegistry.GetTypeFromSchemaTypeName(type_name or "")
    typed = not schema.isUnknown and Usd.SchemaRegistry.IsTyped(schema)

    def matches(prim: Usd.Prim) -> bool:
        if not lowered:
            return True
        return str(prim.GetTypeName()).lower() == lowered or (typed and prim.IsA(schema))

    return matches


def _format(value: object) -> str:
    scalar = _format_scalar(value)
    if scalar is not None:
        return scalar
    sequence = cast("Any", value)
    try:
        size = len(sequence)
        shown = [_format(sequence[index]) for index in range(min(size, _SEQUENCE_ITEMS_SHOWN))]
    except (TypeError, IndexError, KeyError):
        return str(value)
    body = ", ".join(shown)
    if size > _SEQUENCE_ITEMS_SHOWN:
        return f"[{body}, … ({size} items)]"
    return f"[{body}]"


def _format_scalar(value: object) -> str | None:
    if value is None or isinstance(value, bool | int):
        text = str(value)
    elif isinstance(value, float):
        text = f"{value:.6g}"
    elif isinstance(value, str):
        text = repr(value)
    elif isinstance(value, Sdf.AssetPath):
        text = f"@{value.path}@"
    else:
        text = None
    return text


# --------------------------------------------------------------------------- layers and assets

_ASSET_VALUE_TYPES = (Sdf.ValueTypeNames.Asset, Sdf.ValueTypeNames.AssetArray)


@dataclass(frozen=True, slots=True)
class _StackEntry:
    """A layer ``layer_stack`` has still to list. ``layer`` is None when it is not open."""

    layer: Sdf.Layer | None
    identifier: str
    depth: int
    session: bool
    ancestors: frozenset[str] = frozenset()


def _sublayer_entry(
    layer: Sdf.Layer, path: str, parent: _StackEntry, ancestors: frozenset[str]
) -> _StackEntry:
    sublayer = Sdf.Layer.FindRelativeToLayer(layer, path)
    identifier = str(sublayer.identifier) if sublayer else str(layer.ComputeAbsolutePath(path))
    return _StackEntry(
        sublayer if sublayer else None, identifier, parent.depth + 1, parent.session, ancestors
    )


class _AssetAudit:
    """Unresolved asset paths of one stage, collected layer by layer up to a limit."""

    def __init__(self, stage: Usd.Stage, max_missing: int) -> None:
        self._stage = stage
        self._max_missing = max_missing
        self._resolved: dict[str, bool] = {}
        self._seen: set[MissingAsset] = set()
        self.missing: list[MissingAsset] = []
        self.truncated = False
        self.layers_scanned = 0
        self.paths_checked = 0

    def scan(self, layer: Sdf.Layer) -> bool:
        """Check every asset path authored in ``layer``. False once past the limit: stop."""
        self.layers_scanned += 1
        distinct: set[str] = set()
        for kind, asset_path, spec_path in _authored_asset_paths(self._stage, layer):
            if asset_path not in distinct:
                distinct.add(asset_path)
                self.paths_checked += 1
            if self._resolves(layer, asset_path):
                continue
            entry = MissingAsset(kind, asset_path, str(layer.identifier), spec_path)
            if entry in self._seen:
                continue
            if len(self.missing) >= self._max_missing:
                self.truncated = True
                return False
            self._seen.add(entry)
            self.missing.append(entry)
        return True

    def _resolves(self, layer: Sdf.Layer, asset_path: str) -> bool:
        identifier = str(layer.ComputeAbsolutePath(asset_path))
        known = self._resolved.get(identifier)
        if known is None:
            known = _resolves(layer, asset_path, identifier)
            self._resolved[identifier] = known
        return known


def _layers_in_use(stage: Usd.Stage) -> list[Sdf.Layer]:
    """The stage's layer stack, strongest first, then its other used layers by identifier."""
    stack = list(stage.GetLayerStack(includeSessionLayers=True))
    in_stack = {str(layer.identifier) for layer in stack}
    others = [layer for layer in stage.GetUsedLayers() if str(layer.identifier) not in in_stack]
    return stack + sorted(others, key=_layer_identifier)


def _layer_identifier(layer: Sdf.Layer) -> str:
    return str(layer.identifier)


def _authored_asset_paths(stage: Usd.Stage, layer: Sdf.Layer) -> Iterator[tuple[AssetRefKind, str, str]]:
    """Yield ``(kind, asset path, spec path)`` for every asset path ``layer`` authors.

    Skips muted sublayers, empty paths and paths with an Sdf variable expression.
    """
    for kind, asset_path, spec_path in _all_asset_paths(stage, layer):
        if asset_path and not asset_path.startswith(_EXPRESSION_DELIMITER):
            yield kind, asset_path, spec_path


def _all_asset_paths(stage: Usd.Stage, layer: Sdf.Layer) -> Iterator[tuple[AssetRefKind, str, str]]:
    for path in layer.subLayerPaths:
        if not stage.IsLayerMuted(str(layer.ComputeAbsolutePath(path))):
            yield AssetRefKind.SUBLAYER, str(path), ""
    spec_paths: list[Sdf.Path] = []
    layer.Traverse(Sdf.Path.absoluteRootPath, spec_paths.append)
    for spec_path in reversed(spec_paths):  # Traverse visits children first; list parents first
        for kind, asset_path in _spec_asset_paths(layer, spec_path):
            yield kind, asset_path, str(spec_path)


def _spec_asset_paths(layer: Sdf.Layer, path: Sdf.Path) -> Iterator[tuple[AssetRefKind, str]]:
    """Asset paths of one spec: an asset-valued attribute, or a prim's references and payloads."""
    if path.IsPrimPropertyPath():
        attribute = layer.GetAttributeAtPath(path)
        if not attribute or attribute.typeName not in _ASSET_VALUE_TYPES:
            return
        samples = (layer.QueryTimeSample(path, time) for time in layer.ListTimeSamplesForPath(path))
        for value in (attribute.default, *samples):
            yield from ((AssetRefKind.ATTRIBUTE, asset_path) for asset_path in _asset_path_values(value))
    elif path.IsPrimPath() or path.IsPrimVariantSelectionPath():
        prim = layer.GetPrimAtPath(path)
        if not prim:
            return
        if prim.hasReferences:
            for reference in prim.referenceList.GetAddedOrExplicitItems():
                yield AssetRefKind.REFERENCE, str(reference.assetPath)
        if prim.hasPayloads:
            for payload in prim.payloadList.GetAddedOrExplicitItems():
                yield AssetRefKind.PAYLOAD, str(payload.assetPath)


def _asset_path_values(value: object) -> tuple[str, ...]:
    if isinstance(value, Sdf.AssetPath):
        return (str(value.path),)
    if isinstance(value, Sdf.AssetPathArray):
        return tuple(str(item.path) for item in cast("Any", value))
    return ()


def _resolves(layer: Sdf.Layer, asset_path: str, identifier: str) -> bool:
    """Whether the stage can find ``asset_path`` (``identifier`` is it anchored to ``layer``)."""
    try:
        if Sdf.Layer.IsAnonymousLayerIdentifier(identifier):
            return bool(Sdf.Layer.Find(identifier))
        if UsdShade.UdimUtils.IsUdimIdentifier(asset_path):
            return bool(UsdShade.UdimUtils.ResolveUdimPath(asset_path, layer))
        return bool(str(Ar.GetResolver().Resolve(identifier)))
    except Exception:
        # A resolver that raises for one path must not end the audit; report the path.
        _LOGGER.debug("could not resolve %r", identifier, exc_info=True)
        return False
