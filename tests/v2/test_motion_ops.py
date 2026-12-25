# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The operations that make a scene move, as values, and the programs that may run (LMCHAT-140)."""

from __future__ import annotations

from typing import Any

import pytest

from orlandodorival.lm_chat.domain.scene import (
    MAX_HINGE_LIMIT,
    MAX_KEYS,
    MAX_REACTION_SECONDS,
    MAX_SCRIPT_CHARS,
    AddJoint,
    Animate,
    JointKind,
    PhysicsBody,
    React,
    SetPhysics,
    SetScript,
)
from orlandodorival.lm_chat.scene.programs import ApprovedPrograms, Program, code_digest

HINGE, SLIDER, BALL, FIXED = JointKind.HINGE, JointKind.SLIDER, JointKind.BALL, JointKind.FIXED


@pytest.mark.parametrize(
    ("kind", "arguments", "reason"),
    [
        (Animate, ("Cube", "size", (), ()), "not an absolute prim path"),
        (Animate, ("/C", "", (0,), (1,)), "attribute name is required"),
        (Animate, ("/C", "size\0x", (0,), (1,)), "control characters are not allowed"),
        (Animate, ("/C", "size", (0, 1), (1,)), "times has 2 items and values has 1"),
        (Animate, ("/C", "size", (-1, 1), (1, 2)), "none can be negative"),
        (Animate, ("/C", "size", (0, 1, 1), (1, 2, 3)), "each time must be later than the one before"),
        (Animate, ("/C", "size", (1, 0), (1, 2)), "each time must be later than the one before"),
        (SetPhysics, ("/C", PhysicsBody.DYNAMIC, 0), "mass must be more than 0"),
        (SetPhysics, ("/C", PhysicsBody.STATIC, 1), "mass is for a dynamic body, not for a static one"),
        (SetPhysics, ("/C", PhysicsBody.STATIC, None, -0.1), "friction must not be negative"),
        (SetPhysics, ("/C", PhysicsBody.STATIC, None, None, 1.1), "bounce must be from 0 to 1"),
        (SetPhysics, ("/C", PhysicsBody.NONE, None, 1), "without physics has no friction or bounce"),
        (AddJoint, ("/J", HINGE, "/A", "/A"), "body0 and body1 must be two objects"),
        (AddJoint, ("/J", HINGE, "/A", None, "up"), "axis must be one of x, y, z"),
        (AddJoint, ("/J", BALL, "/A", None, None, None, 0), "are for a hinge or a slider, not for a ball"),
        (AddJoint, ("/J", HINGE, "/A", None, None, None, 9, 1), "lower must not be more than upper"),
        (AddJoint, ("/J", SLIDER, "/A", None, None, None, None, None, 1, 1), "a speed or a target, not both"),
        (AddJoint, ("/J", HINGE, "/A", None, None, None, 0, 360), "from -359 to 359 degrees; without limits"),
        (AddJoint, ("/J", HINGE, "/A", None, None, None, -720), "from -359 to 359 degrees; without limits"),
        (React, ("/A", "/A", 1, "size", 1), "watch must be another prim"),
        (React, ("/A", "/B", 1, "size", 1, "/B"), "watch must be another prim"),
        (React, ("/A", "/B", 0, "size", 1), "distance must be more than 0"),
        (React, ("/A", "/B", None, "size", 1), "watch needs a distance"),
        (React, ("/A", "/B", 1, "size", 1, None, -1), "seconds must be from 0 to 3600"),
        (React, ("/A", None, None, "size", 1), "say one of: watch with distance, key, click or follow"),
        (React, ("/A", "/B", 1, "size", 1, None, 1, "E"), "say one of: watch with distance, key, click or"),
        (React, ("/A", None, None, "size", 1, None, 1, "E", "/B"), "say one of: watch with distance"),
        (React, ("/A", None, 1, "size", 1, None, 1, "E"), "distance and near go with watch"),
        (React, ("/A", None, None, "size", 1, "/B", 1, "E"), "distance and near go with watch"),
        (React, ("/A", None, None, "size", 1, None, 1, "SPACE"), "key must be a letter, a digit or one of"),
        (React, ("/A", None, None, "size", 1, None, 1, None, None, "/A"), "follow must be another prim"),
        (SetScript, ("/P", " \n"), "the code is empty"),
        (SetScript, ("/P", "x\0y"), "the code has a NUL character"),
        (SetScript, ("/P", "x" * (MAX_SCRIPT_CHARS + 1)), "longer than 100000 characters"),
    ],
)
def test_an_operation_that_makes_no_sense_cannot_be_made(
    kind: type[Any], arguments: tuple[object, ...], reason: str
) -> None:
    with pytest.raises(ValueError, match=reason):
        kind(*arguments)


def test_the_limits_themselves_are_allowed() -> None:
    times = tuple(map(float, range(MAX_KEYS)))
    assert len(Animate("/C", "size", times, times).times) == MAX_KEYS
    with pytest.raises(ValueError, match="at most 1000 keys are allowed, not 1001"):
        Animate("/C", "size", (*times, 2e6), (*times, 1))
    joint = AddJoint("/J", HINGE, "/A", lower=-MAX_HINGE_LIMIT, upper=MAX_HINGE_LIMIT)
    assert joint.upper == -(joint.lower or 0) == MAX_HINGE_LIMIT
    assert AddJoint("/J", SLIDER, "/A", lower=-5000, upper=5000).lower == -5000  # units, not degrees
    assert AddJoint("/J", FIXED, "/A").body0 is None
    assert React("/A", "/A", 1, "size", 1, near="/B", seconds=MAX_REACTION_SECONDS).near == "/B"
    assert SetScript("/P", "x" * MAX_SCRIPT_CHARS).path == "/P"
    assert SetPhysics("/C", PhysicsBody.STATIC, friction=0, bounce=1).bounce == 1


def test_an_approval_is_for_one_code_at_any_path() -> None:
    approved = ApprovedPrograms()
    code = "def update(time, dt): pass"
    assert not approved.covers(Program("/A", code))
    approved.add(code)
    assert approved.covers(Program("/A", code))
    assert approved.covers(Program("/B", code))
    for other in (f"{code} ", code.upper(), ""):
        assert not approved.covers(Program("/A", other))
    assert not ApprovedPrograms().covers(Program("/A", code))


def test_each_code_has_its_own_digest() -> None:
    codes = ("a", "b", "a\n", "a\r\n", "ñ", "n\N{COMBINING TILDE}", "\ud800")  # the last one is no character
    assert len({code_digest(code) for code in codes}) == len(codes)
    assert Program("/A", "a").digest == code_digest("a")
