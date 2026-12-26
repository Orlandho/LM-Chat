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

from pxr import Sdf, Usd, UsdPhysics

from ..domain.scene import (
    TRANSFORM_FIELDS,
    AddJoint,
    Animate,
    MotionOp,
    React,
    SceneOp,
    SetLength,
    SetPhysics,
    SetScript,
)
from .usd_animation import has_keys, keyed_attributes, moves_by_keys, plan_animation
from .usd_author import Plan, is_kinematic, plan_length, simulated_body
from .usd_logic import (
    Near,
    logic_of,
    plan_reaction,
    plan_script,
    programs_in,
    reaction_at,
    reaction_path,
    reactions_in,
    too_near,
)
from .usd_physics import meet_at, nothing_holds, physics_of, plan_joint, plan_physics, static_group
from .usd_physics_check import check_physics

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
        case SetLength():
            return plan_length(stage, op)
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
    start, rate = stage.GetStartTimeCode(), stage.GetTimeCodesPerSecond() or 1.0  # a file can say 0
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
    physics: list[Usd.Prim] = []
    meetings: dict[str, Near] = {}
    for op in ops:
        if isinstance(op, SetLength):
            ready["the scene"] = f"it lasts {_length_of(stage):g} s"  # a later operation can make it longer
            continue
        path = _result_path(op)
        prim = stage.GetPrimAtPath(path) if path else None
        if not prim:
            continue
        lines = motion_of(prim)
        if isinstance(op, Animate) and op.times:
            lines = tuple(line for line in lines if line.startswith("animated"))
        elif not isinstance(op, Animate):
            lines = tuple(line for line in lines if not line.startswith(("animated", "reacts")))
        ready[path] = "; ".join(lines) or static_group(prim) or "it does not move by itself now"
        if isinstance(op, SetPhysics):
            physics.append(prim)
            if simulated_body(prim) == prim:  # a later operation can change it
                fall.append(prim)
        reaction = reaction_at(prim) if isinstance(op, React) else None
        if reaction is not None and isinstance(reaction.trigger, Near):
            meetings[path] = reaction.trigger
    warnings: list[str] = []
    if fall and nothing_holds(stage, fall):
        warnings.append(
            "nothing holds the dynamic bodies, so they fall forever: give the floor set_physics with body "
            "static"
        )
    elif physics:
        warnings.extend(check_physics(stage, physics))
    if "the scene" in ready:
        warnings.extend(_keys_after_the_end(stage))
    movers = _what_moves(stage) if meetings else None
    for path, trigger in meetings.items():
        others = None if movers is None else [mover for by, mover in movers if by != path]
        warnings.extend(f"{path}: {why}" for why in _why_not_near(trigger, others))
    return tuple(f"{path}: {text}" for path, text in ready.items()), tuple(warnings)


def _length_of(stage: Usd.Stage) -> float:
    return (stage.GetEndTimeCode() - stage.GetStartTimeCode()) / stage.GetTimeCodesPerSecond()


def _keys_after_the_end(stage: Usd.Stage) -> list[str]:
    start, end, rate = stage.GetStartTimeCode(), stage.GetEndTimeCode(), stage.GetTimeCodesPerSecond()
    late = [
        (codes[-1], str(prim.GetPath()))
        for prim in (stage.Traverse() if has_keys(stage) else ())
        for _, codes in keyed_attributes(prim)
        if codes[-1] > end
    ]
    if not late:
        return []
    last, path = max(late)
    return [
        f"the animation of {path} goes on until {(last - start) / rate:g} s, and the scene ends before that"
    ]


def _what_moves(stage: Usd.Stage) -> list[tuple[str, Sdf.Path]] | None:
    """What moves while the scene plays, each with the path of the reaction that moves it, or "".

    None: a program can move anything.
    """
    if programs_in(stage):
        return None
    reactions, _ = reactions_in(stage)
    react = [
        (str(reaction.prim.GetPath()), reaction.target.GetPath())
        for reaction in reactions
        if reaction.name in TRANSFORM_FIELDS
    ]
    return [("", prim.GetPath()) for prim in moving_prims(stage)] + react


def _why_not_near(trigger: Near, movers: Sequence[Sdf.Path] | None) -> list[str]:
    """Why ``trigger`` may never happen, or happens at once. A small model does not work it out."""
    if text := too_near(trigger):
        return [text]
    watch, near = trigger.watch.GetPath(), trigger.near.GetPath()
    if movers is not None and not any(
        one.HasPrefix(mover) or mover.HasPrefix(one) for one in (watch, near) for mover in movers
    ):
        return [f"nothing moves {watch} yet, so it does not come near: animate it or make it dynamic"]
    touching = meet_at(trigger.watch, trigger.near)
    if trigger.distance < touching:
        return [
            f"{watch} and {near} collide when their middles are {touching:.3g} apart, so they never come "
            f"within {trigger.distance:g}: use a larger distance"
        ]
    return []


def _result_path(op: SceneOp) -> str:
    """The prim that shows what ``op`` did. Empty for one that makes nothing move."""
    match op:
        case React():
            return reaction_path(op)
        case Animate(path=path) | SetPhysics(path=path) | AddJoint(path=path) | SetScript(path=path):
            return path
        case _:
            return ""
