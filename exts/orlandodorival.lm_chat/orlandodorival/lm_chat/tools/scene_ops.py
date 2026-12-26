# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The operations of the scene tools: from the arguments of a call to ``SceneOp`` values, and into words.

``parse_scene_ops`` reads the batch of ``apply_scene_ops`` and that of ``apply_motion_ops``. The two tools
show the model different actions, so that each schema is short, and take each other's: a small model that
picks the wrong tool for an action loses nothing. ``describe_op`` and ``describe_change`` say what an
operation does, for the user who approves it, and ``must_ask_reasons`` why it asks in spite of an approval in
advance.

Owner: work piece (c), agent and tools.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence

from ..domain.errors import ToolArgumentError
from ..domain.scene import (
    AXES,
    TRANSFORM_FIELDS,
    AddJoint,
    Animate,
    AttrValue,
    BindMaterial,
    CreatePrim,
    DeletePrims,
    GroupPrims,
    JointKind,
    MotionOp,
    MovePrim,
    OldValue,
    PhysicsBody,
    React,
    SceneOp,
    SetAttribute,
    SetLength,
    SetPhysics,
    SetScript,
    SetTransform,
    ValuesBefore,
)
from ..domain.values import JsonObject, JsonValue, Vec3
from ..scene.host_names import names_host
from ._text import one_line, quote_line

MAX_OPS_PER_BATCH = 64
MAX_REPORTED_OPS = 8
_MAX_SHOWN_KEYS = 8
_MAX_SHOWN_KEY = 40
_MAX_FAULT = 800  # above the longest fault that quotes no path or value, so those are never cut
_PLAIN_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# The only characters that NFKC folds to "<" (see agent/untrusted.py).
_LESS_THAN_ESCAPES = str.maketrans(
    {char: f"\\u{ord(char):04x}" for char in "<\N{SMALL LESS-THAN SIGN}\N{FULLWIDTH LESS-THAN SIGN}"}
)
_SEND_OPS = (
    ". Nothing was applied: send {\"ops\": [...]}, with each operation as an object inside the 'ops' list."
)
_VEC3_LEN = 3
# Field names of an op that the schema, the parser and the error texts share. The name of
# the operation must sort before every required field: some chat templates (gemma) sort the
# fields by name, and the model then skipped the ones that came before it.
ACTION = "action"
_OLD_ACTION = "op"  # its name in old saved chats, which can teach it to the model
ATTRIBUTE = "name"
SCENE_ACTIONS = (
    "create_prim",
    "delete_prims",
    "set_transform",
    "set_attribute",
    "bind_material",
    "group_prims",
    "move_prim",
)
MOTION_ACTIONS = ("animate", "set_physics", "add_joint", "react", "set_length")
SCENE_TOOL = "apply_scene_ops"
MOTION_TOOL = "apply_motion_ops"
OP_TOOLS = (SCENE_TOOL, MOTION_TOOL)
"""The tools that take a batch of operations."""
SCRIPT_TOOL = "add_scene_script"
PLAY_TOOL = "play_scene"
RUN_PROGRAM = "run_scene_program"
"""No tool: how the question about a program that came with the scene names itself."""


def _exact_vec(vec: Sequence[float]) -> str:
    """Every digit of the numbers: ``_format_vec`` rounds, and the user approves what will be applied."""
    return "(" + ", ".join(repr(float(v)).removesuffix(".0") for v in vec) + ")"


def describe_op(op: SceneOp) -> str:
    """Return a one-line, human-readable form of ``op`` for the approval dialog.

    Hidden characters and line breaks in paths, names and values are shown as escapes, so
    an op cannot pass for another op of the list (LMCHAT-47).
    """
    return one_line(_op_text(op))


def _op_text(op: SceneOp) -> str:  # noqa: PLR0911 - one return per SceneOp kind
    match op:
        case CreatePrim():
            return f"create_prim {op.path} ({op.prim_type})"
        case DeletePrims():
            return "delete_prims " + ", ".join(op.paths)
        case SetTransform():
            parts = [
                f"{label}={_exact_vec(v)}"
                for label, v in (
                    ("translate", op.translate),
                    ("rotate_xyz_deg", op.rotate_xyz_deg),
                    ("scale", op.scale),
                )
                if v is not None
            ]
            return f"set_transform {op.path} " + " ".join(parts)
        case SetAttribute():
            return f"set_attribute {op.path}.{op.name} = {op.value!r}"
        case BindMaterial():
            return f"bind_material {op.path} <- {op.material_path}"
        case GroupPrims():
            return "group_prims " + ", ".join(op.paths)
        case MovePrim():
            return f"move_prim {op.path} -> {op.new_path}"
        case Animate() | SetPhysics() | AddJoint() | React() | SetLength() | SetScript():
            return f"{_motion_action(op)} {_motion_text(op)}"


# In ASCII, and not U+2192. Nobody has seen yet whether Omniverse's font has that one, and what a font lacks
# is drawn as "?". And between two texts in Hebrew or Arabic, a terminal that writes them from right to left
# turns this arrow around too, but not that one, which would point from the new value to the old one.
_BECOMES = "->"


def describe_change(op: SceneOp, before: ValuesBefore | None = None) -> str:
    """What ``op`` does, in words, for the question in which the user approves it.

    It has all that ``describe_op`` has. What happens comes before the paths, so a long one cannot push it out
    of sight. ``before`` is what the op takes the place of (``SceneGateway.values_before``), as far as that is
    known. Only that can be cut, and then it says so: the new values are whole.
    """
    return one_line(_change_text(op, before or {}))


def _change_text(op: SceneOp, before: ValuesBefore) -> str:  # noqa: PLR0911 - one return per SceneOp kind
    match op:
        case CreatePrim():
            return f"Create {op.path} ({op.prim_type})"
        case DeletePrims():
            return f"Delete, with everything inside: {', '.join(op.paths)}"
        case SetTransform():
            parts = [
                _replaced(label, before.get(field), _shown(v) + unit)
                for label, field, v, unit in (
                    ("translate", "translate", op.translate, ""),
                    ("rotate", "rotate_xyz_deg", op.rotate_xyz_deg, " degrees"),
                    ("scale", "scale", op.scale, ""),
                )
                if v is not None
            ]
            return f"Set {op.path}: {', '.join(parts)}{_what_is_missing(before)}"
        case SetAttribute():
            change = _replaced(op.name, before.get("value"), _shown(op.value))
            return f"Set {op.path}: {change}{_what_is_missing(before)}"
        case BindMaterial():
            material = before.get("material_path")
            if material is not None and isinstance(material.value, str):
                old = f"{material.value}{_cut_note(material)}"
                return f"Set {op.path}: material {old} {_BECOMES} {op.material_path}"
            own = " (it has none of its own now)" if material is not None else ""
            return f"Give {op.path} the material {op.material_path}{own}{_what_is_missing(before)}"
        case GroupPrims():
            return f"Group under a new Xform: {', '.join(op.paths)}"
        case MovePrim():
            return f"Move or rename {op.path} {_BECOMES} {op.new_path}{_what_is_missing(before)}"
        case Animate() | SetPhysics() | AddJoint() | React() | SetLength() | SetScript():
            text = _motion_text(op)
            return text[0].upper() + text[1:]


def _motion_action(op: MotionOp | SetScript) -> str:
    match op:
        case Animate():
            return "animate:"
        case SetPhysics():
            return "set_physics:"
        case AddJoint():
            return "add_joint:"
        case React():
            return "react:"
        case SetLength():
            return "set_length:"
        case SetScript():
            return "add_scene_script:"


def _motion_text(op: MotionOp | SetScript) -> str:  # noqa: PLR0911 - one return for each kind
    """What an operation that makes the scene move does, in words, with all that it says."""
    match op:
        case Animate():
            if not op.times:
                return f"stop the animation of {op.path}: {op.name}"
            keys = ", ".join(
                f"{_shown(value)} at {_digits(time)} s"
                for time, value in zip(op.times, op.values, strict=True)
            )
            return f"animate {op.path}: {op.name} {keys}"
        case SetPhysics():
            return _physics_text(op)
        case AddJoint():
            return _joint_text(op)
        case React():
            return (
                f"make {op.path} react: {_when(op)}, its {op.name} goes to {_shown(op.value)} in "
                f"{_digits(op.seconds)} s, and then back"
            )
        case SetLength():
            return f"make the scene last {_digits(op.seconds)} s"
        case SetScript():
            return f"keep a program of {len(op.code.splitlines())} line(s) at {op.path}"


def _when(op: React) -> str:
    """What starts and ends the change of a reaction."""
    if op.key is not None:
        return f"with each press of the key {op.key}"
    if op.click is not None:
        return f"with each click on {op.click}"
    if op.follow is not None:
        return f"while {op.follow} has changed too"
    place = op.near if op.near is not None else "its first place"
    return f"while {op.watch} is within {_digits(op.distance or 0.0)} of {place}"


_BODY_TEXT = {
    PhysicsBody.DYNAMIC: "a dynamic body: it falls, and others push it",
    PhysicsBody.STATIC: "static: others hit it, and it stays where it is",
    PhysicsBody.KINEMATIC: "a kinematic body: it moves only as it is told, and pushes others",
}


def _physics_text(op: SetPhysics) -> str:
    if op.body is PhysicsBody.NONE:
        return f"take the physics off {op.path}, with everything inside"
    values = (("mass", op.mass, " kg"), ("friction", op.friction, ""), ("bounce", op.bounce, ""))
    more = "".join(f", {name} {_digits(value)}{unit}" for name, value, unit in values if value is not None)
    return f"make {op.path} {_BODY_TEXT[op.body]}{more}"


def _joint_text(op: AddJoint) -> str:
    unit = " degrees" if op.kind is JointKind.HINGE else ""
    parts = [f"join {op.body1} to {op.body0 or 'the world'} with a {op.kind} joint at {op.path}"]
    if op.kind in (JointKind.HINGE, JointKind.SLIDER):
        parts.append(f"axis {op.axis or 'up'}")
    elif op.axis is not None:
        parts.append(f"axis {op.axis}, which changes nothing in this kind")
    if op.anchor is not None:
        parts.append(f"around the point {_exact_vec(op.anchor)}")
    if op.lower is not None:
        parts.append(f"not below {_digits(op.lower)}{unit}")
    if op.upper is not None:
        parts.append(f"not above {_digits(op.upper)}{unit}")
    if op.motor_speed is not None:
        parts.append(f"with a motor at {_digits(op.motor_speed)}{unit} per second")
    if op.motor_target is not None:
        parts.append(f"with a motor that takes it to {_digits(op.motor_target)}{unit}")
    return ", ".join(parts)


def _replaced(label: str, old: OldValue | None, new: str) -> str:
    """``label`` with the value of now, if it is known, and the new one."""
    if old is None:
        return f"{label} to {new}"
    if old.value is None:
        return f"{label} to {new} (no value now)"
    return f"{label} {_shown(old.value, old)} {_BECOMES} {new}"


def _shown(value: AttrValue, cut: OldValue | None = None) -> str:
    """``value`` with every digit. A text is in quotes, so nothing in it passes for what comes after them."""
    if isinstance(value, str):
        return repr(value) + (_cut_note(cut) if cut else "")
    if not isinstance(value, tuple):
        return _digits(value)
    if not value:
        return "(empty)"
    more = f", ... {cut.length} numbers in all" if cut and cut.length else ""
    return f"({', '.join(map(_digits, value))}{more})"


def _cut_note(old: OldValue) -> str:
    return f"... (cut: {old.length} characters in all)" if old.length else ""


def _digits(number: float) -> str:
    """Every digit of ``number``, which can be True or False."""
    return repr(number).removesuffix(".0")


def _what_is_missing(before: ValuesBefore) -> str:
    if "path" in before:
        return " (there is no such prim now)"
    return " (there is no such attribute now)" if "name" in before else ""


# --------------------------------------------------------------------------- always ask

# Attributes of OmniGraph's Script Node that hold its code or choose it, in lower case, and the
# type of a node, which can turn one into a Script Node. The parts of a name are a cautious
# guess for other nodes: a false match only asks once more.
_CODE_ATTRIBUTES = frozenset({"inputs:script", "inputs:scriptpath", "inputs:usepath", "node:type"})
_CODE_NAME_PARTS = ("script", "code")
# "description" contains "script". Only as a word of its own: "nodeScriptIOName" contains it too.
_DESCRIPTION = re.compile(r"(?:(?<![A-Za-z])d|D)escriptions?(?![a-z])")
_CODE_REASON = "sets an attribute that may hold code or choose which code runs"
_PROGRAM_REASON = "keeps code in the scene that runs while it plays"
_HOST_REASON = "sets a value that names another machine"
_EXPRESSION_REASON = "sets a USD variable expression, which can stand for any path"


def must_ask_reasons(op: SceneOp) -> list[str]:
    """Why ``op`` needs the user's own look: it can run code, or make USD contact another machine."""
    match op:
        case SetScript():
            return [_PROGRAM_REASON]
        case SetAttribute(name=name, value=value) | React(name=name, value=value):
            values: tuple[AttrValue, ...] = (value,)
        case Animate(name=name):
            values = op.values
        case _:
            return []
    reasons: list[str] = []
    last = _DESCRIPTION.sub(" ", name.rpartition(":")[2]).casefold()
    if name.casefold() in _CODE_ATTRIBUTES or any(part in last for part in _CODE_NAME_PARTS):
        reasons.append(_CODE_REASON)
    texts = [value for value in values if isinstance(value, str)]
    if any(map(names_host, texts)):
        reasons.append(_HOST_REASON)
    if any(text.startswith("`") for text in texts):
        reasons.append(_EXPRESSION_REASON)
    return reasons


# --------------------------------------------------------------------------- argument parsing


def clean_fault(text: str) -> str:
    """``text`` on one line for an error message, which the model reads as trusted text.

    Faults quote what the model sent, and that can come from an injected instruction.
    Hidden characters and line breaks are shown as escapes, and so is ``<``, which could
    imitate a tag of the untrusted-data envelope. At most ``_MAX_FAULT`` characters are
    shown (an escape is never split); a cut is stated.
    """
    shown = ""
    for char in text:
        piece = one_line(char).translate(_LESS_THAN_ESCAPES)
        if len(shown) + len(piece) > _MAX_FAULT:
            return f"{shown}... (cut: {len(text)} characters in all)"
        shown += piece
    return shown


def clean_op(op: SceneOp) -> str:
    """``op`` as in ``describe_op``, cleaned for an error message."""
    if isinstance(op, BindMaterial):  # the arrow is ours: only the paths are escaped
        return f"bind_material {clean_fault(op.path)} <- {clean_fault(op.material_path)}"
    return clean_fault(_op_text(op))


def json_escaped(text: str) -> str:
    """``text`` with hidden characters as JSON escapes, so that the model can send a path back."""
    return "".join(char if one_line(char) == char else json.dumps(char)[1:-1] for char in text)


def _field_names(names: Sequence[str]) -> str:
    """Field names the model made up: at most ``_MAX_SHOWN_KEYS``, quoted unless plain identifiers."""
    shown = [
        name
        if len(name) <= _MAX_SHOWN_KEY and _PLAIN_NAME.fullmatch(name)
        else quote_line(name, _MAX_SHOWN_KEY)
        for name in names[:_MAX_SHOWN_KEYS]
    ]
    more = len(names) - len(shown)
    return ", ".join(shown) + (f" and {more} more" if more else "")


def check_keys(arguments: JsonObject, allowed: frozenset[str], where: str, ending: str = "") -> None:
    """Raise with the fields of ``arguments`` that are not ``allowed``, and then ``ending``."""
    unknown = sorted(set(arguments) - allowed)
    if unknown:
        raise ToolArgumentError(clean_fault(f"{where}: unknown field(s) {_field_names(unknown)}") + ending)


def req_str(obj: JsonObject, key: str, where: str) -> str:
    """The text that ``key`` has, which cannot be empty."""
    value = obj.get(key)
    if not isinstance(value, str) or not value:
        raise ToolArgumentError(f"{where}: '{key}' must be a non-empty string")
    return value


def opt_str(obj: JsonObject, key: str, where: str) -> str | None:
    """The text that ``key`` has, or None if it is not there."""
    value = obj.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ToolArgumentError(f"{where}: '{key}' must be a string")
    return value


def opt_int(obj: JsonObject, key: str, where: str, low: int, high: int) -> int | None:
    """The integer that ``key`` has, from ``low`` to ``high``, or None if it is not there."""
    value = obj.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ToolArgumentError(f"{where}: '{key}' must be an integer from {low} to {high}")
    return value


def _number(value: JsonValue, where: str) -> float:
    if isinstance(value, int | float) and not isinstance(value, bool):
        try:
            number = float(value)
        except OverflowError:  # an integer beyond the range of a float, such as 10**400
            number = math.inf
        if math.isfinite(number):
            return number
    raise ToolArgumentError(f"{where}: expected a finite number, got {json.dumps(value)}")


def _opt_vec3(obj: JsonObject, key: str, where: str) -> Vec3 | None:
    value = obj.get(key)
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != _VEC3_LEN:
        raise ToolArgumentError(f"{where}: '{key}' must be an array of 3 numbers")
    x, y, z = (_number(v, f"{where}: '{key}'") for v in value)
    return (x, y, z)


def _paths(obj: JsonObject, where: str) -> tuple[str, ...]:
    value = obj.get("paths")
    if not isinstance(value, list) or not value:
        raise ToolArgumentError(f"{where}: 'paths' must be a non-empty array of strings")
    paths: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ToolArgumentError(f"{where}: 'paths' must be a non-empty array of strings")
        paths.append(item)
    return tuple(paths)


def _opt_number(obj: JsonObject, key: str, where: str) -> float | None:
    value = obj.get(key)
    return None if value is None else _number(value, f"{where}: '{key}'")


def _req_number(obj: JsonObject, key: str, where: str) -> float:
    return _number(obj.get(key), f"{where}: '{key}'")


def _attr_value(obj: JsonObject, where: str) -> AttrValue:
    value = obj.get("value")
    if isinstance(value, bool | str | int):  # bool before the number check: True is an int
        return value
    if isinstance(value, float):
        return _number(value, f"{where}: 'value'")
    if isinstance(value, list) and value:
        return tuple(_number(v, f"{where}: 'value'") for v in value)
    raise ToolArgumentError(f"{where}: 'value' must be a bool, number, string or non-empty number array")


def _choice(obj: JsonObject, key: str, where: str, choices: Mapping[str, str]) -> str:
    """The value of ``choices`` for the word that ``key`` has. The error names each value once."""
    word = obj.get(key)
    found = choices.get(word.casefold()) if isinstance(word, str) else None
    if found is None:
        raise ToolArgumentError(
            f"{where}: '{key}' must be one of {', '.join(dict.fromkeys(choices.values()))}"
        )
    return found


_BODIES = {body.value: body.value for body in PhysicsBody}
# Models also know the names that USD has for the joints.
_JOINTS = {kind.value: kind.value for kind in JointKind} | {
    "revolute": JointKind.HINGE.value,
    "prismatic": JointKind.SLIDER.value,
    "spherical": JointKind.BALL.value,
}
_AXES = {axis: axis for axis in AXES}


def _animate(obj: JsonObject, where: str) -> Animate:
    raw = obj.get("keys")
    if not isinstance(raw, list):
        raise ToolArgumentError(f"{where}: 'keys' must be an array of objects, each with a time and a value")
    times: list[float] = []
    values: list[AttrValue] = []
    for index, key in enumerate(raw):
        at = f"{where}: keys[{index}]"
        if not isinstance(key, dict) or set(key) != {"time", "value"}:
            raise ToolArgumentError(f"{at} must be an object with only 'time', in seconds, and 'value'")
        times.append(_req_number(key, "time", at))
        values.append(_attr_value(key, at))
    return Animate(req_str(obj, "path", where), req_str(obj, ATTRIBUTE, where), tuple(times), tuple(values))


def _set_physics(obj: JsonObject, where: str) -> SetPhysics:
    return SetPhysics(
        req_str(obj, "path", where),
        PhysicsBody(_choice(obj, "body", where, _BODIES)),
        mass=_opt_number(obj, "mass", where),
        friction=_opt_number(obj, "friction", where),
        bounce=_opt_number(obj, "bounce", where),
    )


def _add_joint(obj: JsonObject, where: str) -> AddJoint:
    return AddJoint(
        req_str(obj, "path", where),
        JointKind(_choice(obj, "joint", where, _JOINTS)),
        body1=req_str(obj, "body1", where),
        body0=opt_str(obj, "body0", where) or None,
        axis=_choice(obj, "axis", where, _AXES) if obj.get("axis") is not None else None,
        anchor=_opt_vec3(obj, "anchor", where),
        lower=_opt_number(obj, "lower", where),
        upper=_opt_number(obj, "upper", where),
        motor_speed=_opt_number(obj, "motor_speed", where),
        motor_target=_opt_number(obj, "motor_target", where),
    )


def _react(obj: JsonObject, where: str) -> React:
    # A small model fills in the fields that it does not need with "".
    seconds, key = _opt_number(obj, "seconds", where), opt_str(obj, "key", where) or None
    return React(
        req_str(obj, "path", where),
        watch=opt_str(obj, "watch", where) or None,
        distance=_opt_number(obj, "distance", where),
        name=req_str(obj, ATTRIBUTE, where),
        value=_attr_value(obj, where),
        near=opt_str(obj, "near", where) or None,
        seconds=1.0 if seconds is None else seconds,
        key=None if key is None else key.upper(),
        click=opt_str(obj, "click", where) or None,
        follow=opt_str(obj, "follow", where) or None,
    )


# The fields of each op besides ACTION: the required ones, then the optional ones.
_OP_FIELDS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "create_prim": (("path", "prim_type"), ()),
    "delete_prims": (("paths",), ()),
    "set_transform": (("path",), ("translate", "rotate_xyz_deg", "scale")),
    "set_attribute": (("path", ATTRIBUTE, "value"), ()),
    "bind_material": (("path", "material_path"), ()),
    "group_prims": (("paths",), ()),
    "move_prim": (("path", "new_path"), ()),
    "animate": (("path", ATTRIBUTE, "keys"), ()),
    "set_physics": (("path", "body"), ("mass", "friction", "bounce")),
    "add_joint": (
        ("path", "joint", "body1"),
        ("body0", "axis", "anchor", "lower", "upper", "motor_speed", "motor_target"),
    ),
    "react": (
        ("path", ATTRIBUTE, "value"),
        ("watch", "distance", "near", "key", "click", "follow", "seconds"),
    ),
    "set_length": (("seconds",), ()),
}

_OP_BUILDERS: dict[str, Callable[[JsonObject, str], SceneOp]] = {
    "create_prim": lambda o, w: CreatePrim(req_str(o, "path", w), req_str(o, "prim_type", w)),
    "delete_prims": lambda o, w: DeletePrims(_paths(o, w)),
    "set_transform": lambda o, w: SetTransform(
        req_str(o, "path", w),
        translate=_opt_vec3(o, "translate", w),
        rotate_xyz_deg=_opt_vec3(o, "rotate_xyz_deg", w),
        scale=_opt_vec3(o, "scale", w),
    ),
    "set_attribute": lambda o, w: SetAttribute(
        req_str(o, "path", w), req_str(o, ATTRIBUTE, w), _attr_value(o, w)
    ),
    "bind_material": lambda o, w: BindMaterial(req_str(o, "path", w), req_str(o, "material_path", w)),
    "group_prims": lambda o, w: GroupPrims(_paths(o, w)),
    "move_prim": lambda o, w: MovePrim(req_str(o, "path", w), req_str(o, "new_path", w)),
    "animate": _animate,
    "set_physics": _set_physics,
    "add_joint": _add_joint,
    "react": _react,
    "set_length": lambda o, w: SetLength(_req_number(o, "seconds", w)),
}

# What small models send when they want physics, before they know that there is an action for it. The next try
# is right if the error says which one (LMCHAT-141).
_PHYSICS_WORDS = re.compile(
    r"physic|gravity|rigid|collision|collider|kinematic|dynamic|friction|restitution|mass"
)
_PHYSICS_HINT = (
    "physics is the action set_physics {path, body: dynamic, static or kinematic, mass?, friction?, "
    "bounce?}, and it adds gravity by itself"
)


# The same for what moves: these are no attributes of a prim, and "xformOp:..." has a fault of its own.
_TRANSFORM_WORDS = re.compile(r"(?!xformop).*(?:position|location|translat|rotat|orient)")
_TRANSFORM_HINT = f"to move, turn or resize an object, '{ATTRIBUTE}' is {', '.join(TRANSFORM_FIELDS)}"


def hint_for(op: SceneOp, reason: str) -> str:
    """What to send in place of ``op``, which failed for ``reason``, if that shows what it was for."""
    if reason.startswith("prim not found"):
        return "create_prim makes a new one, and find_prims finds the path of one that exists"
    match op:
        case SetAttribute(name=word) | CreatePrim(prim_type=word):
            return _PHYSICS_HINT if _PHYSICS_WORDS.search(word.casefold()) else ""
        case Animate(name=word) | React(name=word) if word not in TRANSFORM_FIELDS:
            # Such as "open" for a door, or "position".
            made_up = reason.startswith("attribute not found") and not word.startswith("xformOp")
            return _TRANSFORM_HINT if made_up or _TRANSFORM_WORDS.match(word.casefold()) else ""
        case _:
            return ""


def _check_op_fields(raw: JsonObject, kind: str, where: str) -> None:
    """Raise with the fields ``kind`` accepts and which are missing or unknown in ``raw``."""
    required, optional = _OP_FIELDS[kind]
    missing = [key for key in required if key not in raw]
    unknown = sorted(set(raw) - {ACTION, *required, *optional})
    if not missing and not unknown:
        return
    parts = [f"{where} accepts {', '.join([*required, *(f'{key}?' for key in optional)])}"]
    if missing:
        parts.append(f"missing {', '.join(missing)}")
    if unknown:
        parts.append(f"unknown {_field_names(unknown)}")
        physics = [name for name in unknown if _PHYSICS_WORDS.search(name.casefold())]
        parts.extend(_where_they_go([name for name in unknown if name not in physics]))
        if physics:
            parts.append(_PHYSICS_HINT)
    raise ToolArgumentError("; ".join(parts))


def _where_they_go(unknown: Sequence[str]) -> list[str]:
    """Which other action takes the fields ``unknown``, for those of a single one that places or moves a prim.

    Small models send the place and the size of a new prim with ``create_prim``.
    """
    found: dict[str, list[str]] = {}
    for name in unknown:
        kinds = [kind for kind, fields in _OP_FIELDS.items() if name in (*fields[0], *fields[1])]
        if len(kinds) == 1 and kinds[0] in ("set_transform", *MOTION_ACTIONS):
            found.setdefault(kinds[0], []).append(name)
    return [f"for {', '.join(names)} send another operation, {kind}" for kind, names in found.items()]


def _old_action_fault(raw: JsonObject, index: int, where: str, tool: str) -> str:
    """The fault of an op that sends ``_OLD_ACTION``, followed by the error it would get with ``ACTION``."""
    fault = f"{where}: use '{ACTION}' instead of '{_OLD_ACTION}'"
    renamed = {ACTION: raw[_OLD_ACTION], **raw}  # an ACTION that was sent too wins
    del renamed[_OLD_ACTION]
    try:
        _parse_op(renamed, index, tool)
    except ToolArgumentError as exc:
        return f"{fault}. {exc}"
    return fault


def _parse_op(raw: JsonValue, index: int, tool: str = SCENE_TOOL) -> SceneOp:
    where = f"ops[{index}]"
    if not isinstance(raw, dict):
        raise ToolArgumentError(f"{where}: must be an object")
    if _OLD_ACTION in raw:
        raise ToolArgumentError(_old_action_fault(raw, index, where, tool))
    kind = raw.get(ACTION)
    if not isinstance(kind, str) or kind not in _OP_BUILDERS:
        # Those of the tool first: they are the ones that its schema shows.
        both = (MOTION_ACTIONS, SCENE_ACTIONS) if tool == MOTION_TOOL else (SCENE_ACTIONS, MOTION_ACTIONS)
        raise ToolArgumentError(f"{where}: '{ACTION}' must be one of {', '.join((*both[0], *both[1]))}")
    where = f"{where} ({kind})"
    _check_op_fields(raw, kind, where)
    try:
        return _OP_BUILDERS[kind](raw, where)
    except ValueError as exc:  # the domain constructors validate paths and fields
        raise ToolArgumentError(f"{where}: {exc}") from exc


def _undone_faults(ops: Sequence[SceneOp]) -> list[str]:
    """A fault for each operation that takes the place of an earlier one of the batch.

    The user would approve both, and only the last one happens. Small models send one reaction to open a door
    and another one to close it, or the keys of one value in two parts.
    """
    faults: list[str] = []
    seen: dict[tuple[type[SceneOp], str, str], int] = {}
    for index, op in enumerate(ops):
        if not isinstance(op, Animate | React):
            continue
        first = seen.setdefault((type(op), op.path, op.name), index)
        if first == index:
            continue
        there = f"ops[{first}] is for {op.name} of {op.path} too"
        if isinstance(op, React):
            faults.append(
                f"ops[{index}] (react): {there}, and a value has only one reaction. One is enough: the value "
                "goes back by itself when the trigger ends, or at the next press or click"
            )
        else:
            faults.append(
                f"ops[{index}] (animate): {there}, and only the last keys stay: send all of them "
                "in one operation"
            )
    return faults


def parse_scene_ops(arguments: JsonObject, tool: str = SCENE_TOOL) -> tuple[SceneOp, ...]:
    """Map ``{"ops": [{"action": ...}, ...]}`` to validated ``SceneOp`` values. ``tool``: the one called.

    Raises:
        ToolArgumentError: a field is missing, unknown, of the wrong type, or
            rejected by the op constructor. The message has one line per faulty op (at
            most ``MAX_REPORTED_OPS``), so one more round can fix them all, and says
            that nothing was applied: models have told the user otherwise. What it quotes
            from the arguments is cleaned and cut (``clean_fault``).
    """
    check_keys(arguments, frozenset({"ops"}), tool, _SEND_OPS)
    raw_ops = arguments.get("ops")
    if not isinstance(raw_ops, list) or not raw_ops:
        raise ToolArgumentError(f"{tool}: 'ops' must be a non-empty array{_SEND_OPS}")
    if len(raw_ops) > MAX_OPS_PER_BATCH:
        raise ToolArgumentError(f"{tool}: at most {MAX_OPS_PER_BATCH} ops per batch{_SEND_OPS}")
    ops: list[SceneOp] = []
    faults: list[str] = []
    for index, raw in enumerate(raw_ops):
        try:
            ops.append(_parse_op(raw, index, tool))
        except ToolArgumentError as exc:
            faults.append(str(exc))
    faults = faults or _undone_faults(ops)
    if faults:
        more = len(faults) - MAX_REPORTED_OPS
        lines = [f"{clean_fault(fault)}." for fault in faults[:MAX_REPORTED_OPS]] + (
            [f"{more} more faulty op(s) not listed."] if more > 0 else []
        )
        lines[-1] += " Nothing in this batch was applied: fix it and send the whole batch again."
        raise ToolArgumentError("\n".join(lines))
    return tuple(ops)
