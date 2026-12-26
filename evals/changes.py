# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What changed in a stage, and whether the request allows it: the checks ``unchanged`` and ``only_changed``.

``only_changed`` lists every prim that may change or be new, and what may change on it. The operations that
make a scene move write a little more than what they are asked for, and a scenario says which of it is fine:

- ``physics`` of a prim: its body, its mass and its collisions, those of the shapes inside it, and the
  ``PhysicsMaterial`` that holds its friction and its bounce;
- ``reacts`` of a prim: its reactions, which are prims of its own inside it;
- ``also``, for the whole stage: ``length``, how long the scene plays, and one new ``physics_scene``,
  ``joint`` or ``program``, at any path.

Anything else is a failure, also what these prims have and the operation does not write.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import cast

from orlandodorival.lm_chat.domain.values import JsonObject

from .probe import Fingerprint, PrimState

_SAME_LINEAR = 1e-4
_LENGTH = frozenset({"startTimeCode", "endTimeCode"})
_BODY_SCHEMAS = frozenset({"PhysicsRigidBodyAPI", "PhysicsMassAPI"})
_SHAPE_SCHEMAS = frozenset({"PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "MaterialBindingAPI"})
_PHYSICS, _PHYSICS_BINDING, _DRIVE = "physics:", "material:binding:physics", "drive:"
_LOGIC, _LOGIC_KIND = "lmchat:", "lmchat:logic"


@dataclass(frozen=True, slots=True)
class Look:
    """The stage at one moment: its prims, and the metadata of the stage itself."""

    prims: Fingerprint
    settings: Mapping[str, str]


def is_under(path: str, roots: Sequence[str]) -> bool:
    """Whether the prim at ``path`` is one of ``roots`` or inside one."""
    return any(path == root or path.startswith(root + "/") for root in roots)


def _differences(before: Fingerprint, after: Fingerprint) -> list[str]:
    return sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))


def changed_under(paths: Sequence[str], before: Look, after: Look) -> list[str]:
    """The prims at or below ``paths`` that are new, gone or not as they were."""
    return [path for path in _differences(before.prims, after.prims) if is_under(path, paths)]


def collateral_changes(check: JsonObject, before: Look, after: Look) -> list[str]:
    """What changed beyond the fields ``prims`` and ``also`` of an ``only_changed`` check."""
    allowed = {str(entry["path"]): entry for entry in cast("list[JsonObject]", check["prims"])}
    also = cast("list[str]", check.get("also", []))
    along = _WrittenAlong(before.prims, after.prims, allowed, also)
    extras: list[str] = []
    for path in _differences(before.prims, after.prims):
        old, new = before.prims.get(path), after.prims.get(path)
        if path in allowed:
            extras += _extra_changes(path, old, new, allowed[path])
        elif not along.covers(path):
            extras.append(path)
    for name in sorted(before.settings.keys() | after.settings.keys()):
        if before.settings.get(name) != after.settings.get(name) and not (
            "length" in also and name in _LENGTH
        ):
            extras.append(f"the {name} of the stage")
    return extras


def _extra_changes(path: str, old: PrimState | None, new: PrimState | None, allowed: JsonObject) -> list[str]:
    """What changed on a listed prim beyond ``allowed``. A new prim is compared with a blank one."""
    if new is None:
        return [f"{path} (removed)"]
    old = old or new.blank()
    names = cast("list[str]", allowed.get("properties", []))
    moved, physics = allowed.get("moved") is True, allowed.get("physics") is True
    schemas = set(old.schemas) ^ set(new.schemas)
    if allowed.get("bound") is True:
        names = [*names, "material:binding"]
        schemas -= {"MaterialBindingAPI"}
    if physics:
        names = [*names, _PHYSICS_BINDING]
        schemas -= _BODY_SCHEMAS | _SHAPE_SCHEMAS
    extras: list[str] = []
    if (old.type_name, old.active) != (new.type_name, new.active) or schemas:
        extras.append(f"{path} (type or schemas)")
    if not _same_linear(old, new):
        extras.append(f"{path} (rotation or scale)")
    for name in _changed_properties(old, new):
        moves, simulates = moved and name.startswith("xformOp"), physics and name.startswith(_PHYSICS)
        if name not in names and not moves and not simulates:
            extras.append(f"{path}.{name}")
    return extras


def _changed_properties(old: PrimState, new: PrimState) -> list[str]:
    names = sorted(old.properties.keys() | new.properties.keys())
    return [name for name in names if old.properties.get(name) != new.properties.get(name)]


def _same_linear(old: PrimState, new: PrimState) -> bool:
    if old.linear is None or new.linear is None or old.turns != new.turns:
        return (old.linear, old.turns) == (new.linear, new.turns)
    pairs = zip(old.linear, new.linear, strict=True)
    return all(math.isclose(a, b, rel_tol=0, abs_tol=_SAME_LINEAR) for a, b in pairs)


class _WrittenAlong:
    """Which prims that no entry of the check names belong to what the entries allow."""

    def __init__(
        self,
        before: Fingerprint,
        after: Fingerprint,
        allowed: Mapping[str, JsonObject],
        also: Collection[str],
    ) -> None:
        self._before, self._after = before, after
        self._physics = [path for path, entry in allowed.items() if entry.get("physics") is True]
        self._reacts = [path for path, entry in allowed.items() if entry.get("reacts") is True]
        added = {path: state for path, state in after.items() if path not in before}
        kinds = [[path for path, state in added.items() if _NEW_PRIMS[name](state)] for name in _new(also)]
        # One of each: a second one was not asked for.
        self._new = {paths[0] for paths in kinds if len(paths) == 1}

    def covers(self, path: str) -> bool:
        old, new = self._before.get(path), self._after.get(path)
        if new is None:
            return False
        if path in self._new or (is_under(path, self._physics) and _has_only_physics(old, new)):
            return True
        if old is not None:
            return False
        if path.rpartition("/")[0] in self._reacts and _is_logic(new, "reaction"):
            return True
        # USD also makes the groups that a new prim is in.
        holds_a_new_one = any(is_under(one, [path]) for one in self._new)
        return holds_a_new_one and not (new.type_name or new.properties or new.schemas)


def _new(also: Collection[str]) -> list[str]:
    return [name for name in also if name in _NEW_PRIMS]


def _has_only_physics(old: PrimState | None, new: PrimState) -> bool:
    """Whether ``new`` is a new physics material, or differs from ``old`` only by the physics of a shape."""
    if old is None:
        only = new.type_name == "Material" and new.schemas == ("PhysicsMaterialAPI",)
        return only and all(name.startswith(_PHYSICS) for name in new.properties)
    return (
        (old.type_name, old.active) == (new.type_name, new.active)
        and _same_linear(old, new)
        and set(old.schemas) ^ set(new.schemas) <= _SHAPE_SCHEMAS
        and all(name.startswith(_PHYSICS) for name in _changed_properties(old, new))
    )


def _is_physics_scene(state: PrimState) -> bool:
    return state.type_name == "PhysicsScene" and not state.properties


def _is_joint(state: PrimState) -> bool:
    is_one = state.type_name.startswith("Physics") and state.type_name.endswith("Joint")
    return is_one and all(name.startswith((_PHYSICS, _DRIVE)) for name in state.properties)


def _is_program(state: PrimState) -> bool:
    return _is_logic(state, "program")


def _is_logic(state: PrimState, kind: str) -> bool:
    return (
        state.type_name == "Scope"
        and not state.schemas
        and f"'{kind}'" in state.properties.get(_LOGIC_KIND, "")
        and all(name.startswith(_LOGIC) for name in state.properties)
    )


_NEW_PRIMS: dict[str, Callable[[PrimState], bool]] = {
    "physics_scene": _is_physics_scene,
    "joint": _is_joint,
    "program": _is_program,
}
