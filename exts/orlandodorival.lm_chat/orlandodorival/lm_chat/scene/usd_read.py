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

import itertools
import logging
import re
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple, TypeAlias, cast

from pxr import Ar, Sdf, Usd, UsdGeom, UsdShade

from ..domain.errors import PrimNotFoundError
from ..domain.scene import (
    AddJoint,
    Animate,
    AssetAuditLimits,
    AssetRefKind,
    AttributeInfo,
    AuditStop,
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
    React,
    SceneOp,
    SceneSnapshot,
    SetAttribute,
    SetLength,
    SetPhysics,
    SetScript,
    SetTransform,
    SnapshotLimits,
    UncheckedAsset,
    UncheckedReason,
    has_control_characters,
)
from ..domain.values import Vec3
from .session_argument import without_session_argument
from .usd_loops import check_move
from .usd_motion import motion_of
from .usd_network import NetworkPaths, is_search_path, names_host
from .usd_values import check_transform_fits, coerce_attribute_value, from_vec3, rotation_as_xyz

_LOGGER = logging.getLogger(__name__)

TRANSLATE_ATTRIBUTE = "xformOp:translate"
VALUE_REPR_LIMIT = 120
MAX_LAYER_STACK = 256
# Sublayer paths ``layer_stack`` reads at most, listed or not (an expression may name no layer).
MAX_SUBLAYER_PATHS = 4 * MAX_LAYER_STACK
UNCHECKED_EXAMPLES = 3
_SEQUENCE_ITEMS_SHOWN = 8
_GROUP_NAME = "Group"
_INDEX_SUFFIX = re.compile(r"_(\d+)$")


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
        root_layer=without_session_argument(str(stage.GetRootLayer().identifier)),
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
            value_repr=_attribute_text(prim, attribute),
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
        motion=motion_of(prim),
    )


def _attribute_text(prim: Usd.Prim, attribute: Usd.Attribute) -> str:
    """The default value. A rotate op that is not XYZ also gets its angles as ``set_transform`` takes them.

    Without them, a model that sends the angles it was shown back would turn the prim.
    """
    value = attribute.Get(Usd.TimeCode.Default())
    text = format_value(value)
    rotate_xyz = rotation_as_xyz(prim, str(attribute.GetName()), value)
    return text if rotate_xyz is None else f"{text} (rotate_xyz_deg: {format_value(rotate_xyz)})"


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


def audit_missing_assets(
    stage: Usd.Stage,
    limits: AssetAuditLimits,
    clock: Callable[[], float] = time.perf_counter,
    search_paths: Iterable[str] = (),
) -> MissingAssetsReport:
    """Find authored asset paths that do not resolve, in every layer the stage uses.

    The layers are ``stage.GetLayerStack()`` (strongest first, each layer once) and then
    the rest of ``stage.GetUsedLayers()`` by identifier, so muted layers and the layers
    of payloads that are not loaded are not scanned. In each layer it checks the unmuted
    sublayer paths, then every prim spec, parents first and unselected variants too:
    references and payloads with an asset path, and ``asset``/``asset[]`` attribute
    values, default and time samples.

    What it leaves out is counted where that is cheap: muted layers (``layers_muted``),
    files that a sublayer, reference or payload names and the stage has not opened, such
    as one behind an unselected variant (``layers_not_open``), and prim specs with value
    clips (``prims_with_clips``). Asset paths in metadata (such as ``customData``) are
    neither read nor counted: any spec can have them, in nested dictionaries.

    Three kinds of path are counted and not looked up:

    - Network paths (``UncheckedReason.NETWORK``; see ``usd_network``): a lookup could
      block on an unreachable host and would contact a machine a scene file chose. One
      whose layer the stage already has open counts as found. ``search_paths`` are the
      folders the resolver searches for bare paths, besides those ``pxr`` shows; when
      one is on a host, a bare path is looked up only next to its layer.
    - Sdf variable expressions (in backquotes) that cannot be evaluated
      (``UncheckedReason.EXPRESSION``). The others are evaluated with the stage's
      expression variables, and the result is checked like any path; an empty result
      names no asset.
    - Material modules (``modules_skipped``): ``info:*:sourceAsset`` values that are
      search paths (``OmniPBR.mdl``, ``nvidia/core_definitions.mdl``), which the renderer
      finds on its module search paths and ``Ar`` cannot resolve.

    A path resolves when ``Ar`` resolves it (without any file format arguments)
    anchored to its layer (``Sdf.Layer.ComputeAbsolutePath``) inside the stage's
    resolver context; an anonymous layer identifier resolves when that layer is open; a
    UDIM path resolves when one tile does (``UsdShade.UdimUtils.ResolveUdimPath``). Each
    distinct path is resolved once. Nothing is opened or changed.

    The audit stops at the first bound of ``limits`` it reaches (``stopped``): one more
    missing path than ``max_missing``, ``max_specs`` specs read, ``max_paths`` distinct
    paths resolved, or ``time_budget_s`` seconds by ``clock``.
    """
    audit = _AssetAudit(stage, limits, clock, search_paths)
    layers = _layers_in_use(stage)
    with Ar.ResolverContextBinder(stage.GetPathResolverContext()):
        for layer in layers:
            if not audit.scan(layer):
                break
    return MissingAssetsReport(
        missing=tuple(audit.missing),
        layers_scanned=audit.layers_scanned,
        layers_total=len(layers),
        specs_checked=audit.specs_checked,
        paths_checked=audit.paths_checked,
        modules_skipped=len(audit.modules),
        stopped=audit.stopped,
        network_unchecked=audit.unchecked[UncheckedReason.NETWORK],
        expressions_unchecked=audit.unchecked[UncheckedReason.EXPRESSION],
        unchecked_examples=tuple(audit.unchecked_examples),
        layers_muted=len(stage.GetMutedLayers()),
        layers_not_open=len(audit.not_open),
        prims_with_clips=audit.prims_with_clips,
    )


def layer_stack(
    stage: Usd.Stage, max_layers: int = MAX_LAYER_STACK, search_paths: Iterable[str] = ()
) -> LayerStackReport:
    """Return the session and root layer trees in strength order, at most ``max_layers``.

    A sublayer path written as an Sdf variable expression is evaluated with the stage's
    expression variables (the root layer's, overridden by the session layer's), as the
    stage does; one that evaluates to no path or an empty one is not listed, and one that
    cannot be evaluated is listed as authored and ``missing``. Each path is then looked up
    with ``Sdf.Layer.FindRelativeToLayer``, which opens nothing: an unmuted path with no
    open layer is ``missing``. A path that leads to another machine (see ``usd_network``;
    ``search_paths`` as in ``audit_missing_assets``) is not looked up but matched by name
    with the layers the stage has open. Muted (and missing) layers are listed without
    their sublayers, and a sublayer cycle is listed once without recursing.

    Sublayer paths are read one at a time, so the work is bounded by ``max_layers`` and
    ``MAX_SUBLAYER_PATHS``, not by how many paths the layers author.
    """
    edit_layer = stage.GetEditTarget().GetLayer()  # expired (falsy) once its layer is closed
    root = stage.GetRootLayer()
    session = stage.GetSessionLayer()
    network = NetworkPaths(stage, search_paths)
    variables = _expression_variables(stage)
    budget = _PathBudget(MAX_SUBLAYER_PATHS)
    roots = [_StackEntry(session, str(session.identifier), 0, True)] if session else []
    roots.append(_StackEntry(root, str(root.identifier), 0, False))
    pending: list[Iterator[_StackEntry]] = [iter(roots)]
    listed: list[LayerInfo] = []
    truncated = False
    while pending:
        entry = next(pending[-1], None)
        if entry is None:
            pending.pop()
            continue
        if len(listed) >= max_layers:
            truncated = True
            break
        layer = entry.layer
        muted = network.is_muted(root, entry.identifier)
        listed.append(
            LayerInfo(
                identifier=without_session_argument(entry.identifier),
                depth=entry.depth,
                session=entry.session,
                anonymous=bool(layer and layer.anonymous),
                dirty=bool(layer and layer.dirty),
                muted=muted,
                missing=layer is None and not muted,
                edit_target=bool(layer and edit_layer) and layer == edit_layer,
            )
        )
        if layer is not None and not muted and entry.identifier not in entry.ancestors:
            pending.append(_sublayer_entries(layer, entry, variables, network, budget))
    return LayerStackReport(
        layers=tuple(listed),
        edit_target=without_session_argument(str(edit_layer.identifier)) if edit_layer else None,
        truncated=truncated or budget.exceeded,
    )


def format_value(value: object, limit: int = VALUE_REPR_LIMIT) -> str:
    """Return a short text form of an attribute value, cut at ``limit`` characters.

    Gf vectors and matrices and Vt arrays are written as numbers in brackets; long
    arrays show their first items and their length.
    """
    text = _format(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def validate_op(stage: Usd.Stage, op: SceneOp) -> None:  # noqa: PLR0912 - one case for each kind
    """Check that ``op`` can be applied to ``stage`` as it is now.

    Raises:
        PrimNotFoundError: a prim the op needs does not exist.
        ValueError: the op would conflict with the stage (for example, the target
            path is taken, or the material is not a ``UsdShade.Material``).
    """
    for path in _op_paths(op):
        problem = path_fault(path)
        if problem or not Sdf.Path(path).IsPrimPath():
            raise ValueError(f"not a valid prim path: {path!r} {problem}".rstrip())
    match op:
        case CreatePrim(path=path, prim_type=prim_type):
            _validate_create(stage, path, prim_type)
        case DeletePrims(paths=paths):
            for path in paths:
                _prim_or_raise(stage, path)
        case GroupPrims(paths=paths):
            _validate_group(stage, paths)
        case SetTransform(path=path, translate=translate, rotate_xyz_deg=rotate, scale=scale):
            prim = _prim_or_raise(stage, path)
            if not UsdGeom.Xformable(prim):
                raise ValueError(f"{path} is not transformable (not a UsdGeom.Xformable)")
            check_transform_fits(prim, translate, rotate, scale)
        case SetAttribute(path=path, name=name, value=value):
            coerce_attribute_value(stage, path, name, value)
        case BindMaterial(path=path, material_path=material_path):
            _prim_or_raise(stage, path)
            if not _prim_or_raise(stage, material_path).IsA(UsdShade.Material):
                raise ValueError(f"{material_path} is not a UsdShade.Material")
        case MovePrim(path=path, new_path=new_path):
            _validate_move(stage, path, new_path)
        case Animate() | SetPhysics() | AddJoint() | React() | SetLength() | SetScript():
            pass  # ``usd_motion.plan_motion`` checks them, before it writes anything


def verify_op(  # noqa: PLR0912 - one case for each kind
    stage: Usd.Stage, op: SceneOp, created_path: str | None = None
) -> None:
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
        case Animate() | SetPhysics() | AddJoint() | React() | SetLength() | SetScript():
            pass  # they are written with the USD API, which raises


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


def group_moves(stage: Usd.Stage, paths: Sequence[str]) -> tuple[Sdf.Path, dict[str, str]]:
    """Return the path of a new group of ``paths``, and the old and the new path of each prim in it.

    The names are those of ``GroupPrimsCommand`` in Kit, also when two of the prims share one.
    """
    group = _next_free_path(stage, Sdf.Path(group_parent_path(paths)).AppendChild(_GROUP_NAME))
    moves: dict[str, str] = {}
    taken: dict[str, int] = {}
    for source in Sdf.Path.RemoveDescendentPaths([Sdf.Path(path) for path in paths]):
        name = source.name
        count = taken.get(name, -1) + 1
        taken[name] = count
        moves[str(source)] = str(group.AppendChild(name if count == 0 else f"{name}_{count - 1}"))
    return group, moves


def _next_free_path(stage: Usd.Stage, path: Sdf.Path) -> Sdf.Path:
    """Return ``path`` or the first free ``<path>_01``, ``_02``... (Kit's naming)."""
    text = str(path)
    while stage.GetPrimAtPath(text):
        match = _INDEX_SUFFIX.search(text)
        number = int(match.group(1)) + 1 if match else 1
        text = _INDEX_SUFFIX.sub("", text) + f"_{number:02d}"
    return Sdf.Path(text)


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


def path_fault(path: str) -> str:
    """Why ``path`` cannot be the path of a prim; empty if it can. To ask before USD gets a path from outside.

    USD reads a path inside another one (``/A.r[/B]``) by recursion: thousands of them, one in the other, end
    the process (LMCHAT-81). And it writes a path that it cannot read to the log, however long it is.
    """
    if "[" in path:
        return "a prim path has no '['"
    _, problem = Sdf.Path.IsValidPathString(path)
    return str(problem)


def _prim_or_raise(stage: Usd.Stage, path: str) -> Usd.Prim:
    if has_control_characters(path) or path_fault(path):  # USD would ignore the text after a newline
        raise PrimNotFoundError(path)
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
        case (
            CreatePrim(path=path)
            | SetTransform(path=path)
            | SetAttribute(path=path)
            | Animate(path=path)
            | SetPhysics(path=path)
            | SetScript(path=path)
        ):
            return (path,)
        case SetLength():
            return ()
        case AddJoint(path=path, body0=body0, body1=body1):
            return (path, body1) if body0 is None else (path, body0, body1)
        case React():
            others = (op.watch, op.near, op.click, op.follow)
            return (op.path, *(other for other in others if other is not None))


def _validate_create(stage: Usd.Stage, path: str, prim_type: str) -> None:
    if stage.GetPrimAtPath(path):
        raise ValueError(f"a prim already exists at {path}")
    if Usd.SchemaRegistry.GetConcreteTypeFromSchemaTypeName(prim_type).isUnknown:
        raise ValueError(
            f"{prim_type!r} is not a concrete USD prim type, such as Cube, Sphere, Cylinder or Xform"
        )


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
    check_move(stage, {path: new_path})


def _validate_group(stage: Usd.Stage, paths: Sequence[str]) -> None:
    for path in paths:
        _prim_or_raise(stage, path)
    _, moves = group_moves(stage, paths)
    check_move(stage, moves)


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


@dataclass(slots=True)
class _PathBudget:
    """How many more sublayer paths ``layer_stack`` may read."""

    left: int
    exceeded: bool = False

    def spend(self) -> bool:
        """Count one path; False when none was left."""
        if self.left <= 0:
            self.exceeded = True
            return False
        self.left -= 1
        return True


class _Evaluated(NamedTuple):
    """An asset path after evaluating it, if it is an Sdf variable expression.

    ``path`` is empty when the expression names no asset, and None when it cannot be
    evaluated. ``portable`` means the result is the same in every layer stack the stage
    composes, not only in its own.
    """

    path: str | None
    portable: bool = True


def _expression_variables(stage: Usd.Stage) -> dict[str, Any]:
    """The variables the stage's expressions see: the root layer's, overridden by the session layer's."""
    variables: dict[str, Any] = dict(stage.GetRootLayer().expressionVariables)
    session = stage.GetSessionLayer()
    if session:
        variables.update(session.expressionVariables)
    return variables


def _evaluate(path: str, variables: dict[str, Any]) -> _Evaluated:
    """``path`` as the stage sees it: evaluated with ``variables`` when it is an expression.

    An undefined variable is no error: USD leaves ``${NAME}`` in the path and looks that up.

    A referenced layer stack has variables of its own, but the stage's override them. So
    a result that used only variables of the stage is the same there too, unless the
    expression asks which variables are defined.
    """
    if not Sdf.VariableExpression.IsExpression(path):
        return _Evaluated(path)
    result = Sdf.VariableExpression(path).Evaluate(variables)
    value: object = result.value
    if result.errors or not (value is None or isinstance(value, str)):
        return _Evaluated(None)
    used = set(map(str, result.usedVariables))
    texts = [path, *(str(variables[name]) for name in used & variables.keys())]
    portable = used <= variables.keys() and not any("defined" in text for text in texts)
    return _Evaluated(value or "", portable)


def _sublayer_entries(
    layer: Sdf.Layer,
    parent: _StackEntry,
    variables: dict[str, Any],
    network: NetworkPaths,
    budget: _PathBudget,
) -> Iterator[_StackEntry]:
    """The sublayers ``layer`` authors, strongest first, looked up one at a time."""
    depth, session = parent.depth + 1, parent.session
    ancestors = parent.ancestors | {parent.identifier}
    for authored in map(str, layer.subLayerPaths):
        if not budget.spend():
            return
        path = _evaluate(authored, variables).path
        if path is None:
            yield _StackEntry(None, authored, depth, session, ancestors)
            continue
        if not path:
            continue  # the stage skips a sublayer whose expression names no layer
        if network.leads_to_host(layer, path):
            sublayer = network.open_layer(layer, path)
            identifier = network.anchored(layer, path)
        else:
            sublayer = Sdf.Layer.FindRelativeToLayer(layer, path)
            identifier = "" if sublayer else str(layer.ComputeAbsolutePath(path))
        if sublayer:
            yield _StackEntry(sublayer, str(sublayer.identifier), depth, session, ancestors)
        else:
            yield _StackEntry(None, identifier, depth, session, ancestors)


class _Authored(NamedTuple):
    """One asset path as a layer authors it; ``module`` marks an ``info:*:sourceAsset`` value."""

    kind: AssetRefKind
    asset_path: str
    spec_path: str = ""
    module: bool = False


# Found (or nothing to look for), missing, or why it was not looked up.
_Outcome: TypeAlias = bool | UncheckedReason


class _AssetAudit:
    """Unresolved asset paths of one stage, collected layer by layer within ``AssetAuditLimits``."""

    def __init__(
        self,
        stage: Usd.Stage,
        limits: AssetAuditLimits,
        clock: Callable[[], float],
        search_paths: Iterable[str] = (),
    ) -> None:
        self._limits = limits
        self._clock = clock
        self._deadline = clock() + limits.time_budget_s
        self._network = NetworkPaths(stage, search_paths)
        self._variables = _expression_variables(stage)
        self._stack = {str(layer.identifier) for layer in stage.GetLayerStack(includeSessionLayers=True)}
        self._in_use = self._stack | {str(layer.identifier) for layer in stage.GetUsedLayers()}
        self._resolved: dict[str, bool] = {}
        self._seen: set[MissingAsset] = set()
        self.modules: set[str] = set()
        self.not_open: set[str] = set()
        self.prims_with_clips = 0
        self.missing: list[MissingAsset] = []
        self.unchecked = dict.fromkeys(UncheckedReason, 0)
        self.unchecked_examples: list[UncheckedAsset] = []
        self.stopped: AuditStop | None = None
        self.layers_scanned = 0
        self.specs_checked = 0

    @property
    def paths_checked(self) -> int:
        """Distinct paths resolved so far."""
        return len(self._resolved)

    def scan(self, layer: Sdf.Layer) -> bool:
        """Check the asset paths ``layer`` authors. False when a bound stopped the audit."""
        self.layers_scanned += 1
        outcomes: dict[tuple[AssetRefKind, bool, str], _Outcome] = {}
        for authored in self._authored_paths(layer):
            if self._expired():
                return False
            key = (authored.kind, authored.module, authored.asset_path)
            outcome = outcomes.get(key)
            if outcome is None:
                outcome = self._check(layer, authored)
                if outcome is None:
                    return False
                outcomes[key] = outcome
                if isinstance(outcome, UncheckedReason):
                    self._count_unchecked(outcome, layer, authored)
            if outcome is False and not self._add_missing(layer, authored):
                return False
        return self.stopped is None

    def _add_missing(self, layer: Sdf.Layer, authored: _Authored) -> bool:
        identifier = without_session_argument(str(layer.identifier))
        entry = MissingAsset(authored.kind, authored.asset_path, identifier, authored.spec_path)
        if entry in self._seen:
            return True
        if len(self.missing) >= self._limits.max_missing:
            self.stopped = AuditStop.MAX_MISSING
            return False
        self._seen.add(entry)
        self.missing.append(entry)
        return True

    def _count_unchecked(self, reason: UncheckedReason, layer: Sdf.Layer, authored: _Authored) -> None:
        self.unchecked[reason] += 1
        if self.unchecked[reason] <= UNCHECKED_EXAMPLES:
            identifier = without_session_argument(str(layer.identifier))
            self.unchecked_examples.append(
                UncheckedAsset(reason, authored.kind, authored.asset_path, identifier, authored.spec_path)
            )

    def _expired(self) -> bool:
        """Whether the time budget ran out; sets ``stopped`` when it did."""
        if self.stopped is None and self._clock() > self._deadline:
            self.stopped = AuditStop.TIME_BUDGET
        return self.stopped is not None

    def _spend(self) -> bool:
        """Count one spec read; False, with ``stopped`` set, once a work bound is reached."""
        if self.stopped is None and self.specs_checked >= self._limits.max_specs:
            self.stopped = AuditStop.MAX_SPECS
        if self._expired():
            return False
        self.specs_checked += 1
        return True

    def _check(self, layer: Sdf.Layer, authored: _Authored) -> _Outcome | None:  # noqa: PLR0911 - one per case
        """Look one path up unless that could reach another machine; None when a bound stopped it."""
        path, portable = _evaluate(authored.asset_path, self._variables)
        if path is None or not (portable or str(layer.identifier) in self._stack):
            return UncheckedReason.EXPRESSION
        if not path:
            return True  # names no asset
        if authored.module and is_search_path(path):
            self.modules.add(path)
            return True
        if authored.kind is AssetRefKind.SUBLAYER and self._network.is_muted(layer, path):
            return True
        if not self._network.leads_to_host(layer, path):
            return self._look_up(layer, path, authored.kind)
        if self._network.open_layer(layer, path):
            return True
        if self._network.is_on_host(layer, path) or layer.anonymous:
            return UncheckedReason.NETWORK
        # A bare path that is also searched for on a host: only the file next to the layer is local.
        beside = self._look_up(layer, f"./{path}", authored.kind)
        return UncheckedReason.NETWORK if beside is False else beside

    def _look_up(self, layer: Sdf.Layer, path: str, kind: AssetRefKind) -> _Outcome | None:
        identifier = str(layer.ComputeAbsolutePath(path))
        if names_host(identifier):  # the resolver itself maps the path to a host
            return self._network.open_layer(layer, identifier) is not None or UncheckedReason.NETWORK
        known = self._resolved.get(identifier)
        if known is None:
            if len(self._resolved) >= self._limits.max_paths:
                self.stopped = AuditStop.MAX_PATHS
                return None
            known = self._resolved[identifier] = _resolves(layer, path, identifier)
        if known and kind is not AssetRefKind.ATTRIBUTE:
            self._note_if_not_open(layer, path, identifier)
        return known

    def _note_if_not_open(self, layer: Sdf.Layer, path: str, identifier: str) -> None:
        """Count a layer file that exists but is not in use, so its own paths are not scanned.

        Muted layers are left to ``layers_muted``. ``FindRelativeToLayer`` opens nothing;
        a layer it finds may be open for another stage only.
        """
        if identifier in self._in_use or identifier in self.not_open:
            return
        found = Sdf.Layer.FindRelativeToLayer(layer, path)
        if found and str(found.identifier) in self._in_use:
            return
        if not self._network.is_muted(layer, path):
            self.not_open.add(identifier)

    def _authored_paths(self, layer: Sdf.Layer) -> Iterator[_Authored]:
        """Yield the asset paths ``layer`` authors, empty ones too, until a bound.

        Sublayers first, then every prim spec, parents first, with its variants. Each
        prim and property spec read counts against the work bounds. Nothing is collected
        ahead, so the caller can stop between any two paths.
        """
        for path in map(str, layer.subLayerPaths):
            yield _Authored(AssetRefKind.SUBLAYER, path)
        pending = [_child_prim_paths(layer.pseudoRoot, Sdf.Path.absoluteRootPath)]
        while pending:
            path = next(pending[-1], None)
            if path is None:
                pending.pop()
                continue
            if not self._spend():
                return
            prim = layer.GetPrimAtPath(path)
            if not prim:
                continue
            yield from self._prim_asset_paths(layer, prim, path)
            pending.append(_child_prim_paths(prim, path))

    def _prim_asset_paths(self, layer: Sdf.Layer, prim: Sdf.PrimSpec, path: Sdf.Path) -> Iterator[_Authored]:
        spec_path = str(path)
        if prim.HasInfo("clips"):
            self.prims_with_clips += 1
        if prim.hasReferences:
            for reference in prim.referenceList.GetAddedOrExplicitItems():
                yield _Authored(AssetRefKind.REFERENCE, str(reference.assetPath), spec_path)
        if prim.hasPayloads:
            for payload in prim.payloadList.GetAddedOrExplicitItems():
                yield _Authored(AssetRefKind.PAYLOAD, str(payload.assetPath), spec_path)
        for name in map(str, prim.GetInfo("properties")):
            if not self._spend():
                return
            yield from self._attribute_asset_paths(layer, path.AppendProperty(name), name)

    def _attribute_asset_paths(self, layer: Sdf.Layer, path: Sdf.Path, name: str) -> Iterator[_Authored]:
        attribute = layer.GetAttributeAtPath(path)
        if not attribute or attribute.typeName not in _ASSET_VALUE_TYPES:
            return
        spec_path = str(path)
        module = name.startswith("info:") and name.endswith(":sourceAsset")
        samples = (layer.QueryTimeSample(path, sample) for sample in layer.ListTimeSamplesForPath(path))
        for value in itertools.chain((attribute.default,), samples):
            for asset_path in _asset_path_values(value):
                yield _Authored(AssetRefKind.ATTRIBUTE, asset_path, spec_path, module)


def _layers_in_use(stage: Usd.Stage) -> list[Sdf.Layer]:
    """The stage's layer stack, strongest first, then its other used layers by identifier.

    Each layer once: a layer reached through several sublayer paths (a diamond) is in
    ``GetLayerStack`` once per path.
    """
    stack: dict[str, Sdf.Layer] = {}
    for layer in stage.GetLayerStack(includeSessionLayers=True):
        stack.setdefault(str(layer.identifier), layer)
    others: dict[str, Sdf.Layer] = {}
    for layer in stage.GetUsedLayers():
        if str(layer.identifier) not in stack:
            others.setdefault(str(layer.identifier), layer)
    return [*stack.values(), *(others[identifier] for identifier in sorted(others))]


def _child_prim_paths(prim: Sdf.PrimSpec, path: Sdf.Path) -> Iterator[Sdf.Path]:
    """Paths of the prim specs right under ``prim``, one by one: its children, then its variants."""
    for name in prim.GetInfo("primChildren"):
        yield path.AppendChild(str(name))
    for set_name in map(str, prim.GetInfo("variantSetChildren")):
        names = prim.variantSets[set_name].variants.keys()
        for name in names:
            yield path.AppendVariantSelection(set_name, str(name))


def _asset_path_values(value: object) -> Iterator[str]:
    if isinstance(value, Sdf.AssetPath):
        yield str(value.path)
    elif isinstance(value, Sdf.AssetPathArray):
        for item in cast("Any", value):
            yield str(item.path)


def _resolves(layer: Sdf.Layer, asset_path: str, identifier: str) -> bool:
    """Whether the stage can find ``asset_path`` (``identifier`` is it anchored to ``layer``).

    File format arguments (``./a.usda:SDF_FORMAT_ARGS:k=v``) are not part of the file
    path, so they are split off before ``Ar`` resolves it.
    """
    try:
        file_path = str(Sdf.Layer.SplitIdentifier(identifier)[0])
        if Sdf.Layer.IsAnonymousLayerIdentifier(file_path):
            return bool(Sdf.Layer.Find(identifier))
        if UsdShade.UdimUtils.IsUdimIdentifier(asset_path):
            return bool(UsdShade.UdimUtils.ResolveUdimPath(asset_path, layer))
        return bool(str(Ar.GetResolver().Resolve(file_path)))
    except Exception:
        # A resolver that raises for one path must not end the audit; report the path.
        _LOGGER.debug("could not resolve %r", identifier, exc_info=True)
        return False
