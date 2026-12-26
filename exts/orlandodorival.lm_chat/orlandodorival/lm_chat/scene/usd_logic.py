# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The logic of a scene, kept in the scene: the operations ``React`` and ``SetScript`` (LMCHAT-143).

It is saved with the scene, and ``scene.scene_player`` runs it while the scene plays. Each piece is a prim
of its own, so it shows in the list of prims, and to delete it is to delete that prim:

- a reaction is a ``Scope`` with the name ``React_<name>``, inside the object that reacts. It has data only:
  what it changes, and one trigger, which is another object that comes near, a key, a click, or another object
  that reacts;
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

import math
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from typing import TypeAlias

from pxr import Sdf, Usd, UsdGeom

from ..domain.errors import PrimNotFoundError
from ..domain.scene import REACTION_KEYS, TRANSFORM_FIELDS, React, SetScript
from .layer_history import Edits
from .programs import Program
from .usd_author import (
    Plan,
    as_vec3,
    center_of,
    check_free_to_move,
    check_transformable,
    make_room,
    note_parents,
    prim_to_edit,
)
from .usd_values import check_transform_fits, coerce_attribute_value, transform_value

LOGIC = "lmchat:logic"
_REACTION, _SCRIPT = "reaction", "program"
_PREFIX = "lmchat:"
_CODE = "lmchat:code"
_WATCH, _NEAR, _DISTANCE = "lmchat:watch", "lmchat:near", "lmchat:distance"
_KEY, _CLICK, _FOLLOW = "lmchat:key", "lmchat:click", "lmchat:follow"
_NAME, _VALUE, _SECONDS = "lmchat:name", "lmchat:value", "lmchat:seconds"
_NOT_A_NAME = re.compile(r"[^A-Za-z0-9_]+")
_NUMBERS = frozenset({"bool", "int", "uint", "int64", "uint64", "uchar", "half", "float", "double"})
_PARTS = {"translate": "translate", "rotate_xyz_deg": "rotate_xyz", "scale": "scale"}


@dataclass(frozen=True, slots=True)
class Near:
    """The trigger "while ``watch`` is within ``distance`` of ``near``"."""

    watch: Usd.Prim
    near: Usd.Prim
    distance: float


@dataclass(frozen=True, slots=True)
class Key:
    """The trigger "each press of a key", one of ``REACTION_KEYS``."""

    name: str


@dataclass(frozen=True, slots=True)
class Click:
    """The trigger "each click on ``prim``"."""

    prim: Usd.Prim


@dataclass(frozen=True, slots=True)
class Follow:
    """The trigger "while a reaction of ``prim`` is on"."""

    prim: Usd.Prim


Trigger: TypeAlias = Near | Key | Click | Follow


@dataclass(frozen=True, slots=True)
class Reaction:
    """A reaction that a scene has. ``value`` is as pxr has it."""

    prim: Usd.Prim
    target: Usd.Prim
    trigger: Trigger
    name: str
    value: object
    seconds: float

    @property
    def is_whole(self) -> bool:
        """Whether nothing that it needs is gone. A program can take a prim away."""
        return bool(self.target) and all(map(bool, _prims_of(self.trigger)))


def _prims_of(trigger: Trigger) -> tuple[Usd.Prim, ...]:
    match trigger:
        case Near():
            return trigger.watch, trigger.near
        case Click() | Follow():
            return (trigger.prim,)
        case Key():
            return ()


# --------------------------------------------------------------------------- React


def reaction_path(op: React) -> str:
    """Where ``op`` is kept."""
    return f"{op.path}/React_{_NOT_A_NAME.sub('_', op.name)}"


def plan_reaction(stage: Usd.Stage, op: React) -> Plan:
    """Check ``op`` and say what it would change. See ``Plan``.

    Raises:
        PrimNotFoundError: one of its prims does not exist.
        ValueError: that value cannot react, or its trigger can never happen.
    """
    target = prim_to_edit(stage, op.path)
    write_trigger = _plan_trigger(stage, op, target)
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

    def write() -> str | None:
        is_new = not stage.GetPrimAtPath(path)
        prim = _new_logic_prim(stage, path, _REACTION)
        write_trigger(prim)
        types = Sdf.ValueTypeNames
        _hold(prim, _NAME, types.String, op.name)
        _hold(prim, _VALUE, type_name, value)
        _hold(prim, _SECONDS, types.Double, op.seconds)
        make_room(stage)
        return path if is_new else None

    return Plan(edits, write, stage_metadata=True)


def _plan_trigger(stage: Usd.Stage, op: React, target: Usd.Prim) -> Callable[[Usd.Prim], None]:
    """Check what starts the reaction ``op``. Returns what writes it to the prim of the reaction."""
    if op.key is not None:
        return partial(_hold, name=_KEY, kind=Sdf.ValueTypeNames.String, value=op.key)
    if op.click is not None or op.follow is not None:
        name, path = (_CLICK, op.click) if op.click is not None else (_FOLLOW, op.follow or "")
        other = _object_at(stage, path)
        if name == _FOLLOW and not any(_kind_of(child) == _REACTION for child in other.GetChildren()):
            raise ValueError(f"{path} has no reaction that {op.path} could follow: give it one first")
        return partial(_point_to, name=name, other=other)
    watch = _object_at(stage, op.watch or "")
    near = _object_at(stage, op.near) if op.near is not None else target
    if not UsdGeom.Xformable(near):  # a material, for example
        raise ValueError(f"{op.path} has no place in the scene: say in near which object counts")
    if near == target and watch.GetPath().HasPrefix(target.GetPath()):
        raise ValueError(f"{op.watch} is part of {op.path}, so it is always near")

    def write(prim: Usd.Prim) -> None:
        _point_to(prim, _WATCH, watch)
        if op.near is not None:
            _point_to(prim, _NEAR, near)
        _hold(prim, _DISTANCE, Sdf.ValueTypeNames.Double, op.distance)

    return write


def _hold(prim: Usd.Prim, name: str, kind: Sdf.ValueTypeName, value: object) -> None:
    if not prim.CreateAttribute(name, kind, custom=True).Set(value):
        raise ValueError(f"could not set {prim.GetPath()}.{name}")


def _point_to(prim: Usd.Prim, name: str, other: Usd.Prim) -> None:
    prim.CreateRelationship(name, custom=True).SetTargets([other.GetPath()])


def _object_at(stage: Usd.Stage, path: str) -> Usd.Prim:
    prim = _prim_to_watch(stage, path)
    if not UsdGeom.Xformable(prim):
        raise ValueError(f"{path} is not an object with a place in the scene")
    return prim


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
    target, trigger = prim.GetParent(), _read_trigger(prim)
    name, value, seconds = (prim.GetAttribute(one).Get() for one in (_NAME, _VALUE, _SECONDS))
    if not isinstance(name, str) or value is None or not isinstance(seconds, float):
        raise ValueError("it is not complete")
    type_name = _check_can_react(target, name)
    if prim.GetAttribute(_VALUE).GetTypeName() != type_name:
        raise ValueError(f"its value is not a {type_name}, as {target.GetPath()}.{name} is")
    if str(type_name) == "token" and value not in _allowed_tokens(target, name):
        raise ValueError(f"{target.GetPath()}.{name} does not take {value!r}")
    return Reaction(prim, target, trigger, name, value, max(0.0, seconds))


def _read_trigger(prim: Usd.Prim) -> Trigger:
    if prim.HasAttribute(_KEY):
        key = prim.GetAttribute(_KEY).Get()
        if key not in REACTION_KEYS:
            raise ValueError(f"it waits for a key that LM Chat does not know: {key!r}")
        return Key(str(key))
    if prim.HasRelationship(_CLICK):
        return Click(_target_of(prim, _CLICK))
    if prim.HasRelationship(_FOLLOW):
        return Follow(_target_of(prim, _FOLLOW))
    watch = _target_of(prim, _WATCH)
    near = _target_of(prim, _NEAR) if prim.HasRelationship(_NEAR) else prim.GetParent()
    distance = prim.GetAttribute(_DISTANCE).Get()
    if not isinstance(distance, float):
        raise ValueError("it is not complete")
    return Near(watch, near, distance)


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

    def write() -> str | None:
        is_new = not stage.GetPrimAtPath(op.path)
        prim = _new_logic_prim(stage, op.path, _SCRIPT)
        if not prim.CreateAttribute(_CODE, Sdf.ValueTypeNames.String, custom=True).Set(op.code):
            raise ValueError(f"could not set the code of {op.path}")
        if prim.GetAttribute(_CODE).Get() != op.code:
            raise ValueError(f"USD does not keep the code of {op.path} as it is")
        make_room(stage)
        return op.path if is_new else None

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
        other = ": use another path" if kind == _SCRIPT else ""  # that of a reaction is not chosen
        raise ValueError(f"a prim already exists at {path}, and it is not a {kind}{other}")


def _new_logic_prim(stage: Usd.Stage, path: str, kind: str) -> Usd.Prim:
    """The prim for a piece of logic. One that is there forgets its own, and keeps the prims inside it."""
    prim = stage.GetPrimAtPath(path)
    if prim:
        for name in _own_properties(prim):
            prim.RemoveProperty(name)
        if _own_properties(prim):
            raise ValueError(f"the {kind} at {path} comes from another layer, so it cannot be replaced")
    prim = stage.DefinePrim(path, "Scope")
    prim.CreateAttribute(
        LOGIC, Sdf.ValueTypeNames.Token, custom=True, variability=Sdf.VariabilityUniform
    ).Set(kind)
    return prim


def _own_properties(prim: Usd.Prim) -> list[str]:
    return [name for name in prim.GetPropertyNames() if name.startswith(_PREFIX)]


def _kind_of(prim: Usd.Prim) -> str:
    """Which piece of logic ``prim`` is, or empty. Another type of prim is none, whatever a file says."""
    attribute = prim.GetAttribute(LOGIC) if prim.GetTypeName() == "Scope" else None
    return str(attribute.Get() or "") if attribute else ""


def _logic_prims(stage: Usd.Stage, kind: str) -> Iterator[Usd.Prim]:
    for prim in stage.Traverse():
        if _kind_of(prim) == kind:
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
    return (
        f"reaction: {_when(found)}, {found.name} of {found.target.GetPath()} goes{_way(found)} in "
        f"{found.seconds:g} s, and back"
    )


def _when(reaction: Reaction) -> str:
    match reaction.trigger:
        case Near(watch, near, distance):
            place = near.GetPath() if near != reaction.target else "its first place"
            return f"while {watch.GetPath()} is within {distance:g} of {place}"
        case Key(name):
            return f"each time the user presses {name}"
        case Click(prim):
            return f"each time the user clicks {prim.GetPath()}"
        case Follow(prim):
            return f"while the reaction of {prim.GetPath()} is on"


def _way(reaction: Reaction) -> str:
    """From where to where the value goes. A model that sends how far, and not where to, can see it here."""
    rest = value_at_rest(reaction.target, reaction.name)
    start = f" from {_in_short(rest)}" if rest is not None else ""
    return f"{start} to {_in_short(reaction.value)}"


def _in_short(value: object) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= _MAX_VALUE else f"{text[:_MAX_VALUE]}..."


_MAX_VALUE = 60


def value_at_rest(target: Usd.Prim, name: str) -> object:
    """The value that a reaction changes, as the scene has it at its start."""
    start = Usd.TimeCode(target.GetStage().GetStartTimeCode())
    if name not in TRANSFORM_FIELDS:
        return target.GetAttribute(name).Get(start)
    return transform_value(target, name, start)


def reaction_at(prim: Usd.Prim) -> Reaction | None:
    """The reaction that ``prim`` is. None if it is another thing, or one that cannot run."""
    if _kind_of(prim) != _REACTION:
        return None
    try:
        return _read_reaction(prim)
    except ValueError:
        return None


def too_near(trigger: Near) -> str:
    """Why ``trigger`` happens as soon as the scene starts, or empty."""
    moment = Usd.TimeCode(trigger.watch.GetStage().GetStartTimeCode())
    here, there = center_of(trigger.watch, moment), center_of(trigger.near, moment)
    if here is None or there is None or math.dist(here, there) > trigger.distance:
        return ""
    return (
        f"{trigger.watch.GetPath()} is only {math.dist(here, there):.3g} from {trigger.near.GetPath()} at "
        "the start, so it is near from the beginning: use a smaller distance, or move one of them away"
    )
