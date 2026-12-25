# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The logic of a scene, kept in the scene: the operations ``React`` and ``SetScript`` (LMCHAT-143).

It is saved with the scene, and ``scene.scene_player`` runs it while the scene plays. Each piece is a prim
of its own, so it shows in the list of prims, and to delete it is to delete that prim:

- a reaction is a ``Scope`` with the name ``React_<name>``, inside the object that reacts. It has data only;
- a program is a ``Scope`` with Python code. The player runs it only if the user approved that very code.

``lmchat:logic`` says which of the two a prim is. What a reaction points to are relationships, so a prim that
is renamed, or a scene that another one references, keeps its reactions.

A scene can come from anybody, and its reactions run without a question. So a reaction can only change a
number, a truth value, or a token of the few that the schema of its attribute allows, such as visibility:
no text, no path of a file and no node of a graph, which could run code or contact another machine. The
player checks it again, because nothing says that LM Chat wrote the scene.

Pure pxr: no omni imports.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

from pxr import Sdf, Usd, UsdGeom

from ..domain.errors import PrimNotFoundError
from ..domain.scene import TRANSFORM_FIELDS, React, SetScript
from .layer_history import Edits
from .programs import Program
from .usd_author import (
    Plan,
    as_vec3,
    check_free_to_move,
    check_transformable,
    make_room,
    note_parents,
    prim_to_edit,
)
from .usd_values import check_transform_fits, coerce_attribute_value

LOGIC = "lmchat:logic"
_REACTION, _SCRIPT = "reaction", "program"
_PREFIX = "lmchat:"
_CODE = "lmchat:code"
_WATCH, _NEAR = "lmchat:watch", "lmchat:near"
_NAME, _VALUE = "lmchat:name", "lmchat:value"
_DISTANCE, _SECONDS = "lmchat:distance", "lmchat:seconds"
_NOT_A_NAME = re.compile(r"[^A-Za-z0-9_]+")
_NUMBERS = frozenset({"bool", "int", "uint", "int64", "uint64", "uchar", "half", "float", "double"})
_PARTS = {"translate": "translate", "rotate_xyz_deg": "rotate_xyz", "scale": "scale"}


@dataclass(frozen=True, slots=True)
class Reaction:
    """A reaction that a scene has. ``value`` is as pxr has it."""

    prim: Usd.Prim
    target: Usd.Prim
    watch: Usd.Prim
    near: Usd.Prim
    name: str
    value: object
    distance: float
    seconds: float


# --------------------------------------------------------------------------- React


def reaction_path(op: React) -> str:
    """Where ``op`` is kept."""
    return f"{op.path}/React_{_NOT_A_NAME.sub('_', op.name)}"


def plan_reaction(stage: Usd.Stage, op: React) -> Plan:
    """Check ``op`` and say what it would change. See ``Plan``.

    Raises:
        PrimNotFoundError: one of its prims does not exist.
        ValueError: that value cannot react, or the prims cannot be near each other.
    """
    target = prim_to_edit(stage, op.path)
    watch = _prim_to_watch(stage, op.watch)
    near = _prim_to_watch(stage, op.near) if op.near is not None else target
    if op.near is None and not UsdGeom.Xformable(target):  # a material, for example
        raise ValueError(f"{op.path} has no place in the scene: say in near which object counts")
    for prim in (watch, near):
        if not UsdGeom.Xformable(prim):
            raise ValueError(f"{prim.GetPath()} is not an object with a place in the scene")
    if near == target and watch.GetPath().HasPrefix(target.GetPath()):
        raise ValueError(f"{op.watch} is part of {op.path}, so it is always near")
    type_name = _check_can_react(target, op.name)
    if op.name in TRANSFORM_FIELDS:
        vector = as_vec3(op.name, op.value)
        check_transform_fits(target, **{**dict.fromkeys(_PARTS.values()), _PARTS[op.name]: vector})
        value: object = type_name.type.pythonClass(*vector)
    else:
        value = coerce_attribute_value(stage, op.path, op.name, op.value)
    path = reaction_path(op)
    _check_place(stage, path, _REACTION)
    edits = Edits()
    edits.subtree(path)
    note_parents(edits, stage, path)

    def write() -> str:
        prim = _new_logic_prim(stage, path, _REACTION)
        prim.CreateRelationship(_WATCH, custom=True).SetTargets([watch.GetPath()])
        if op.near is not None:
            prim.CreateRelationship(_NEAR, custom=True).SetTargets([near.GetPath()])
        types = Sdf.ValueTypeNames
        for name, kind, held in (
            (_DISTANCE, types.Double, op.distance),
            (_NAME, types.String, op.name),
            (_VALUE, type_name, value),
            (_SECONDS, types.Double, op.seconds),
        ):
            if not prim.CreateAttribute(name, kind, custom=True).Set(held):
                raise ValueError(f"could not set {path}.{name}")
        make_room(stage)
        return path

    return Plan(edits, write, stage_metadata=True)


def _prim_to_watch(stage: Usd.Stage, path: str) -> Usd.Prim:
    """The prim at ``path``, of which only the place is read. It can be inside an instance."""
    prim = stage.GetPrimAtPath(path)
    if not prim:
        raise PrimNotFoundError(path)
    return prim


def _check_can_react(target: Usd.Prim, name: str) -> Sdf.ValueTypeName:
    """The type of the value ``name`` of ``target``. ValueError if a reaction may not change it."""
    path = target.GetPath()
    if str(target.GetTypeName()).startswith("OmniGraph"):
        raise ValueError(f"{path} is a part of a graph, and a reaction cannot change one")
    if name in TRANSFORM_FIELDS:
        check_free_to_move(target, name)
        check_transformable(target)
        return Sdf.ValueTypeNames.Double3
    if name.startswith("xformOp"):
        raise ValueError(f"to move an object, use {', '.join(TRANSFORM_FIELDS)}, not {name}")
    attribute = target.GetAttribute(name) if name else None  # USD raises for an empty name
    if not attribute:
        raise ValueError(f"attribute not found: {path}.{name}")
    type_name = attribute.GetTypeName()
    has_choices = str(type_name) == "token" and bool(_allowed_tokens(target, name))
    if attribute.GetVariability() == Sdf.VariabilityUniform or not (has_choices or _has_numbers(type_name)):
        raise ValueError(
            f"{path}.{name} is a {type_name}, and a reaction can change numbers, true or false, "
            "and visibility"
        )
    return type_name


def _allowed_tokens(target: Usd.Prim, name: str) -> tuple[str, ...]:
    """The tokens that the schema of ``target`` allows. A scene file can say others, so it is not asked."""
    found = target.GetPrimDefinition().GetPropertyMetadata(name, "allowedTokens")
    return tuple(str(token) for token in found or ())


def _has_numbers(type_name: Sdf.ValueTypeName) -> bool:
    if str(type_name.scalarType) in _NUMBERS:
        return True
    python_class = type_name.scalarType.type.pythonClass
    return python_class is not None and python_class.__module__ == "pxr.Gf"


def reactions_in(stage: Usd.Stage) -> tuple[list[Reaction], list[str]]:
    """The reactions of the scene, and why some of them cannot run."""
    found: list[Reaction] = []
    faults: list[str] = []
    for prim in _logic_prims(stage, _REACTION):
        try:
            found.append(_read_reaction(prim))
        except ValueError as error:
            faults.append(f"{prim.GetPath()}: {error}")
    return found, faults


def _read_reaction(prim: Usd.Prim) -> Reaction:
    target, watch = prim.GetParent(), _target_of(prim, _WATCH)
    near = _target_of(prim, _NEAR) if prim.HasRelationship(_NEAR) else target
    name, value = prim.GetAttribute(_NAME).Get(), prim.GetAttribute(_VALUE).Get()
    distance, seconds = prim.GetAttribute(_DISTANCE).Get(), prim.GetAttribute(_SECONDS).Get()
    numbers = isinstance(distance, float) and isinstance(seconds, float)
    if not isinstance(name, str) or value is None or not numbers:
        raise ValueError("it is not complete")
    type_name = _check_can_react(target, name)
    if prim.GetAttribute(_VALUE).GetTypeName() != type_name:
        raise ValueError(f"its value is not a {type_name}, as {target.GetPath()}.{name} is")
    if str(type_name) == "token" and value not in _allowed_tokens(target, name):
        raise ValueError(f"{target.GetPath()}.{name} does not take {value!r}")
    return Reaction(prim, target, watch, near, name, value, distance, max(0.0, seconds))


def _target_of(prim: Usd.Prim, name: str) -> Usd.Prim:
    targets = prim.GetRelationship(name).GetTargets() if prim.HasRelationship(name) else []
    found = prim.GetStage().GetPrimAtPath(targets[0]) if targets else None
    if not found or not UsdGeom.Xformable(found):
        raise ValueError(f"the object of {name.removeprefix(_PREFIX)} is not in the scene")
    return found


# --------------------------------------------------------------------------- SetScript


def plan_script(stage: Usd.Stage, op: SetScript) -> Plan:
    """Say what ``op`` would change. See ``Plan``.

    Raises:
        ValueError: another prim is at its path.
    """
    _check_place(stage, op.path, _SCRIPT)
    edits = Edits()
    edits.subtree(op.path)
    note_parents(edits, stage, op.path)

    def write() -> str:
        prim = _new_logic_prim(stage, op.path, _SCRIPT)
        if not prim.CreateAttribute(_CODE, Sdf.ValueTypeNames.String, custom=True).Set(op.code):
            raise ValueError(f"could not set the code of {op.path}")
        if prim.GetAttribute(_CODE).Get() != op.code:
            raise ValueError(f"USD does not keep the code of {op.path} as it is")
        make_room(stage)
        return op.path

    return Plan(edits, write, stage_metadata=True)


def programs_in(stage: Usd.Stage) -> list[Program]:
    """The programs of the scene."""
    found: list[Program] = []
    for prim in _logic_prims(stage, _SCRIPT):
        code = prim.GetAttribute(_CODE).Get()
        if isinstance(code, str) and code.strip():
            found.append(Program(str(prim.GetPath()), code))
    return found


# --------------------------------------------------------------------------- both


def _check_place(stage: Usd.Stage, path: str, kind: str) -> None:
    there = stage.GetPrimAtPath(path)
    if there and _kind_of(there) != kind:
        raise ValueError(f"a prim already exists at {path}, and it is not a {kind}")


def _new_logic_prim(stage: Usd.Stage, path: str, kind: str) -> Usd.Prim:
    if stage.GetPrimAtPath(path):
        stage.RemovePrim(path)
        if stage.GetPrimAtPath(path):
            raise ValueError(f"the {kind} at {path} comes from another layer, so it cannot be replaced")
    prim = stage.DefinePrim(path, "Scope")
    prim.CreateAttribute(
        LOGIC, Sdf.ValueTypeNames.Token, custom=True, variability=Sdf.VariabilityUniform
    ).Set(kind)
    return prim


def _kind_of(prim: Usd.Prim) -> str:
    attribute = prim.GetAttribute(LOGIC)
    return str(attribute.Get() or "") if attribute else ""


def _logic_prims(stage: Usd.Stage, kind: str) -> Iterator[Usd.Prim]:
    for prim in stage.Traverse():
        if prim.GetTypeName() == "Scope" and _kind_of(prim) == kind:
            yield prim


def logic_of(prim: Usd.Prim) -> str:
    """The logic that ``prim`` is, in words, or empty."""
    kind = _kind_of(prim)
    if kind == _SCRIPT:
        code = prim.GetAttribute(_CODE).Get() or ""
        lines = len(str(code).splitlines())
        return f"program: {lines} line(s) of Python that LM Chat runs while the scene plays"
    if kind != _REACTION:
        return ""
    try:
        found = _read_reaction(prim)
    except ValueError as error:
        return f"reaction: it cannot run, {error}"
    place = found.near.GetPath() if found.near != found.target else "its first place"
    return (
        f"reaction: while {found.watch.GetPath()} is within {found.distance:g} of {place}, "
        f"{found.target.GetPath()} changes its {found.name} in {found.seconds:g} s"
    )
