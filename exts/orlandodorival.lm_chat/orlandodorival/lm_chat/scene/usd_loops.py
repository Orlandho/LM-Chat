# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Find a move that would make USD run without end, before it is made.

A prim takes what another one has through an arc: inherits, specializes, a reference or a payload.
When arcs lead from a prim back to itself, or to a prim above or below it, USD reports a cycle and
leaves out one arc. But with a specializes in such a loop, some versions sometimes never finish
composing the prim: usd-core 25.11 and 26.11, so Kit 110.4 too, use more and more memory until the
process ends. Python cannot stop that, so ``check_move`` looks for the loop in the arcs themselves.
Both gateways call it, through ``usd_read.validate_op``. A loop without a specializes is left to USD.

USD composes the moved prims again, and those that take something from them, so the check follows all
the arcs of these. It also refuses when the loop was there before: USD opened that scene, but it may
not compose it a second time, and then a rename or a group is enough. A loop elsewhere does not matter.

Limits: it takes a prim to lead to all that the prims above and below it lead to. So it can refuse a
move that USD could do, where a prim specializes one of another branch, and an arc below that one
leads back into the branch of the first. It does not see arcs of inactive prims, of variants that are
not selected, of a file that names the stage's own file, or that a file has inside an instance.
"""

from __future__ import annotations

import bisect
import itertools
from collections.abc import Iterable, Iterator, Mapping
from enum import Enum, auto
from typing import NamedTuple

from pxr import Pcp, Sdf, Usd

_FIELDS = (
    Sdf.PrimSpec.InheritPathsKey,
    Sdf.PrimSpec.SpecializesKey,
    Sdf.PrimSpec.ReferencesKey,
    Sdf.PrimSpec.PayloadKey,
)
_MAX_NAMES = 5


class _Place(Enum):
    """What has an arc, which says what a move does to it."""

    ROOT = auto()  # the root layer: the arc moves with its prim, and follows its target
    LAYER = auto()  # another layer of the stage: Kit edits it, usd-core does not
    FILE = auto()  # a file that a prim uses: its target stays as it is


class _Arc(NamedTuple):
    owner: Sdf.Path
    target: Sdf.Path
    specializes: bool
    place: _Place


class _Links:
    """Ways from one path to others. A way that starts above or below a path counts for it too."""

    def __init__(self, ways: Iterable[tuple[Sdf.Path, Sdf.Path]]) -> None:
        self._ends: dict[Sdf.Path, set[Sdf.Path]] = {}
        for start, end in ways:
            self._ends.setdefault(start, set()).add(end)
        self._starts = sorted(self._ends)  # so that those below one path are together

    def ends(self, path: Sdf.Path) -> Iterator[tuple[Sdf.Path, Sdf.Path]]:
        """Each way from ``path``: its start and its end."""
        starts = [start for start in path.GetPrefixes()[:-1] if start in self._ends]
        # Not ``Sdf.Path.FindPrefixedRange``: from Python it copies the whole list in each call.
        for index in range(bisect.bisect_left(self._starts, path), len(self._starts)):
            start = self._starts[index]
            if not start.HasPrefix(path):
                break
            starts.append(start)
        for start in starts:
            for end in self._ends[start]:
                yield start, end

    def reach(self, paths: Iterable[Sdf.Path]) -> set[Sdf.Path]:
        """``paths`` and every end that the ways lead to from them."""
        found = set(paths)
        todo = list(found)
        while todo:
            new = {end for _, end in self.ends(todo.pop())} - found
            found |= new
            todo += new
        return found


def check_move(stage: Usd.Stage, moves: Mapping[str, str]) -> None:
    """Check that moving prims from old to new path makes no loop that USD may never leave.

    Raises:
        ValueError: it may. Nothing was changed.
    """
    paths = {Sdf.Path(source): Sdf.Path(target) for source, target in moves.items()}
    after = {(owner, target, arc.specializes) for arc in _arcs(stage) for owner, target in _after(arc, paths)}
    leads = _Links((owner, target) for owner, target, _ in after)
    takers = _Links((target, owner) for owner, target, _ in after).reach((*paths, *paths.values()))
    specializes = _Links((owner, target) for owner, target, is_one in after if is_one)
    reached: dict[Sdf.Path, set[Sdf.Path]] = {}
    for path in sorted(leads.reach(takers)):
        for owner, target in specializes.ends(path):
            if target not in reached:
                reached[target] = leads.reach([target])
            if any(end.HasPrefix(owner) or owner.HasPrefix(end) for end in reached[target]):
                names = ", ".join(str(source) for source in list(paths)[:_MAX_NAMES])
                more = f" and {len(paths) - _MAX_NAMES} more" if len(paths) > _MAX_NAMES else ""
                raise ValueError(f"cannot move {names}{more}: {owner} would reference itself")


def _arcs(stage: Usd.Stage) -> list[_Arc]:
    """The arcs between prims of the stage itself; none when no prim specializes another one."""
    everything = Usd.PrimRange.AllPrims(stage.GetPseudoRoot())
    if not any(map(Usd.Prim.HasAuthoredSpecializes, everything)):  # most stages end here: keep it fast
        return []
    prims = [
        prim
        for prim in everything
        if prim.HasAuthoredSpecializes()
        or prim.HasAuthoredInherits()
        or prim.HasAuthoredReferences()
        or prim.HasAuthoredPayloads()
    ]
    root, local = stage.GetRootLayer(), set(stage.GetLayerStack())
    return [arc for prim in prims for arc in (*_own_arcs(prim, root, local), *_implied_arcs(prim))]


def _own_arcs(prim: Usd.Prim, root: Sdf.Layer, local: set[Sdf.Layer]) -> Iterator[_Arc]:
    """The arcs that a layer of the stage has on ``prim``, also where nothing is at their target."""
    path = prim.GetPath()
    for spec in prim.GetPrimStack():
        if spec.layer not in local or spec.path.StripAllVariantSelections() != path:
            continue
        for field in _FIELDS:
            if not spec.HasInfo(field):
                continue
            for item in spec.GetInfo(field).GetAddedOrExplicitItems():
                target = item if isinstance(item, Sdf.Path) else _target(item, spec.layer)
                if target:
                    place = _Place.ROOT if spec.layer == root else _Place.LAYER
                    yield _Arc(path, target, field == Sdf.PrimSpec.SpecializesKey, place)


def _target(item: Sdf.Reference | Sdf.Payload, layer: Sdf.Layer) -> Sdf.Path | None:
    """The prim that a reference or a payload in ``layer`` takes from that layer. None: from a file."""
    if item.assetPath:
        return None
    if item.primPath:
        return item.primPath
    return Sdf.Path(f"/{layer.defaultPrim.lstrip('/')}") if layer.defaultPrim else None


def _implied_arcs(prim: Usd.Prim) -> Iterator[_Arc]:
    """The arcs that ``prim`` gets because a file that it uses has them on its own prims."""
    root = prim.GetPrimIndex().rootNode
    nodes = [root]
    while nodes:
        node = nodes.pop()
        nodes += node.children
        if node.IsRootNode() or not node.layerStack == node.parent.layerStack == root.layerStack:
            continue
        if node.GetOriginRootNode().parent.layerStack != root.layerStack:
            owner, target = (
                path.StripAllVariantSelections()
                for path in (node.GetIntroPath(), node.GetPathAtIntroduction())
            )
            yield _Arc(owner, target, node.arcType == Pcp.ArcTypeSpecialize, _Place.FILE)


def _after(arc: _Arc, moves: Mapping[Sdf.Path, Sdf.Path]) -> Iterable[tuple[Sdf.Path, Sdf.Path]]:
    """The owner and the target of ``arc`` after the move: every pair that there may be."""
    owner, target = _moved(arc.owner, moves), _moved(arc.target, moves)
    if arc.place is _Place.ROOT:
        return [(owner, target)]
    targets = {arc.target} if arc.place is _Place.FILE else {arc.target, target}
    return itertools.product({arc.owner, owner}, targets)


def _moved(path: Sdf.Path, moves: Mapping[Sdf.Path, Sdf.Path]) -> Sdf.Path:
    source = next((prefix for prefix in path.GetPrefixes() if prefix in moves), None)
    return path if source is None else path.ReplacePrefix(source, moves[source])
