# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The operations that make a scene move and interact, for both gateways, and what a scene has of them.

``plan_motion`` checks an operation and says what it would change (``usd_author.Plan``). ``motion_of`` says in
words what makes a prim move. After a batch, ``motion_report`` says what is ready and what is missing: small
models say that a scene is done when it is not (LMCHAT-144), and this is what they can compare with.

Pure pxr: no omni imports.
"""

from __future__ import annotations

from collections.abc import Sequence

from pxr import Usd, UsdPhysics

from ..domain.scene import AddJoint, Animate, MotionOp, React, SceneOp, SetPhysics, SetScript
from .usd_animation import has_keys, keyed_attributes, moves_by_keys, plan_animation
from .usd_author import Plan, is_kinematic, simulated_body
from .usd_logic import logic_of, plan_reaction, plan_script, reaction_path
from .usd_physics import nothing_holds, physics_of, plan_joint, plan_physics

_MAX_KEYED = 4  # attributes of one prim that ``motion_of`` names


def plan_motion(stage: Usd.Stage, op: MotionOp | SetScript) -> Plan:
    """Check ``op`` and say what it would change.

    Raises:
        PrimNotFoundError: a prim that it needs does not exist.
        ValueError: the scene cannot take it as it is now. The reason says what to do first.
    """
    match op:
        case Animate():
            return plan_animation(stage, op)
        case SetPhysics():
            return plan_physics(stage, op)
        case AddJoint():
            return plan_joint(stage, op)
        case React():
            return plan_reaction(stage, op)
        case SetScript():
            return plan_script(stage, op)


def motion_of(prim: Usd.Prim) -> tuple[str, ...]:
    """What makes ``prim`` move, or what it makes move: one line for each thing."""
    if logic := logic_of(prim):
        return (logic,)  # it is no object, also when it is inside one
    lines = [text for text in (physics_of(prim),) if text]
    lines.extend(f"reacts: see {child.GetPath()}" for child in prim.GetChildren() if logic_of(child))
    keyed = keyed_attributes(prim)
    stage = prim.GetStage()
    start, rate = stage.GetStartTimeCode(), stage.GetTimeCodesPerSecond()
    for attribute, codes in keyed[:_MAX_KEYED]:
        first, last = ((code - start) / rate for code in (codes[0], codes[-1]))
        lines.append(f"animated: {attribute.GetName()}, {len(codes)} keys from {first:g} to {last:g} s")
    if len(keyed) > _MAX_KEYED:
        lines.append(f"animated: {len(keyed) - _MAX_KEYED} more attribute(s)")
    return tuple(lines)


def moving_prims(stage: Usd.Stage) -> list[Usd.Prim]:
    """The bodies of the scene that are not static, and the prims with keys for their transform."""
    keys = has_keys(stage)
    return [
        prim
        for prim in stage.Traverse()
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) or (keys and moves_by_keys(prim))
    ]


def needs_physics(stage: Usd.Stage) -> bool:
    """Whether something in the scene moves only with a simulation."""
    return any(prim.HasAPI(UsdPhysics.RigidBodyAPI) and not is_kinematic(prim) for prim in stage.Traverse())


def motion_report(stage: Usd.Stage, ops: Sequence[SceneOp]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """What a batch that was applied left ready, one line for each prim, and why something may not move."""
    ready: dict[str, str] = {}
    fall: list[Usd.Prim] = []
    for op in ops:
        path = _result_path(op)
        prim = stage.GetPrimAtPath(path) if path else None
        if not prim:
            continue
        lines = motion_of(prim)
        if isinstance(op, Animate) and op.times:
            lines = tuple(line for line in lines if line.startswith("animated"))
        elif not isinstance(op, Animate):
            lines = tuple(line for line in lines if not line.startswith(("animated", "reacts")))
        ready[path] = "; ".join(lines) if lines else "it does not move by itself now"
        if isinstance(op, SetPhysics) and simulated_body(prim) == prim:  # a later operation can change it
            fall.append(prim)
    warnings: list[str] = []
    if fall and nothing_holds(stage, fall):
        warnings.append(
            "nothing holds the dynamic bodies, so they fall forever: give the floor set_physics with body "
            "static"
        )
    return tuple(f"{path}: {text}" for path, text in ready.items()), tuple(warnings)


def _result_path(op: SceneOp) -> str:
    """The prim that shows what ``op`` did. Empty for one that makes nothing move."""
    match op:
        case React():
            return reaction_path(op)
        case Animate(path=path) | SetPhysics(path=path) | AddJoint(path=path) | SetScript(path=path):
            return path
        case _:
            return ""
