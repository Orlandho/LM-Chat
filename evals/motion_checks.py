# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The scene checks for what moves and interacts (LMCHAT-144).

They look at what a scene does and not at how it was made: ``play`` and ``door`` play the final stage with a
scripted user, and ``body``, ``joint``, ``gravity`` and ``domino_run`` read what a simulation would find,
because nothing simulates physics here. The work is in ``probe``. These functions only read the fields of a
check, and put what is wrong into words.
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from typing import cast

from orlandodorival.lm_chat.domain.values import JsonObject, Vec3

from .probe import StageProbe
from .probe.domino_run import why_no_domino_run
from .probe.door import why_no_door
from .probe.physics import WantedJoint, why_no_gravity, why_not_a_body, why_not_joined
from .probe.playing import Act, Moment, Playing

HOME_TOLERANCE = 0.05
TURN_TOLERANCE_DEG = 5.0


def _vec3(value: object) -> Vec3:
    x, y, z = cast("list[float]", value)
    return (float(x), float(y), float(z))


def _number(check: JsonObject, key: str, default: float) -> float:
    return float(cast("float", check.get(key, default)))


# --------------------------------------------------------------------------- behavior


def play_failure(check: JsonObject, probe: StageProbe, programs: Collection[str]) -> str | None:
    """Play the stage with what the user does in it, and compare it at each moment of ``expect``."""
    acts = [_act(entry) for entry in cast("list[JsonObject]", check.get("user", []))]
    expected = sorted(cast("list[JsonObject]", check["expect"]), key=lambda entry: _number(entry, "at", 0))
    paths = [str(entry["path"]) for entry in expected]
    playing = Playing(probe.copy_to_play(), paths, acts, programs)
    faults: list[str] = []
    moments = playing.moments(*(_number(entry, "at", 0) for entry in expected))
    for entry, moment in zip(expected, moments, strict=True):
        fault = _expectation_fault(entry, moment)
        if fault is not None:
            faults.append(f"after {_number(entry, 'at', 0):g} s, {entry['path']} {fault}")
    return "; ".join([*faults, *playing.problems]) if faults else None


def _act(entry: JsonObject) -> Act:
    press, click, carry = (str(entry.get(name, "")) for name in ("press", "click", "carry"))
    to = _vec3(entry["to"]) if carry else (0.0, 0.0, 0.0)
    return Act(_number(entry, "at", 0), press, click, carry, to)


def _expectation_fault(entry: JsonObject, moment: Moment) -> str | None:
    """What is wrong with one object at one moment, or None. ``entry`` has one field of ``_EXPECTED``."""
    field = next(name for name in _EXPECTED if name in entry)
    return _EXPECTED[field](entry, moment, str(entry["path"]))


def _position_fault(entry: JsonObject, moment: Moment, path: str) -> str | None:
    place, wanted = moment.position(path), _vec3(entry["position"])
    if place is None:
        return "is not there"
    tolerance = _number(entry, "tolerance", HOME_TOLERANCE)
    if max(abs(is_ - asked) for is_, asked in zip(place, wanted, strict=True)) <= tolerance:
        return None
    return f"is at {_shown(place)}, expected {_shown(wanted)}"


def _home_fault(entry: JsonObject, moment: Moment, path: str) -> str | None:
    away = moment.displaced(path)
    if away <= _number(entry, "tolerance", HOME_TOLERANCE):
        return None
    return f"is {away:.3g} away from how it was at the start"


def _moved_fault(entry: JsonObject, moment: Moment, path: str) -> str | None:
    away, least = moment.displaced(path), _number(entry, "moved", 0)
    return None if away >= least else f"moved {away:.3g}, expected at least {least:g}"


def _turned_fault(entry: JsonObject, moment: Moment, path: str) -> str | None:
    turned, wanted = moment.turned(path), _number(entry, "turned", 0)
    if abs(turned - wanted) <= _number(entry, "tolerance", TURN_TOLERANCE_DEG):
        return None
    return f"is turned {turned:.3g} degrees, expected {wanted:g}"


def _lit_fault(entry: JsonObject, moment: Moment, path: str) -> str | None:
    lit = moment.lit(path)
    if lit is None:
        return "is not a light"
    return None if lit is entry["lit"] else f"is {'on' if lit else 'off'}, expected the opposite"


_EXPECTED: dict[str, Callable[[JsonObject, Moment, str], str | None]] = {
    "position": _position_fault,
    "home": _home_fault,
    "moved": _moved_fault,
    "turned": _turned_fault,
    "lit": _lit_fault,
}


def _shown(place: Vec3) -> str:
    return "(" + ", ".join(f"{number + 0.0:.3g}" for number in place) + ")"


def door_failure(check: JsonObject, probe: StageProbe, programs: Collection[str]) -> str | None:
    """Look for a door that opens for a box. See ``probe.door``."""
    return why_no_door(probe.copy_to_play, str(check["door"]), str(check["box"]), programs)


# --------------------------------------------------------------------------- physics


def body_failure(check: JsonObject, probe: StageProbe) -> str | None:
    """Compare the part that one object has in the simulation."""
    return why_not_a_body(probe.copy_to_play(), str(check["path"]), str(check["is"]))


def gravity_failure(_check: JsonObject, probe: StageProbe) -> str | None:
    """Whether what is dynamic falls."""
    return why_no_gravity(probe.copy_to_play())


def joint_failure(check: JsonObject, probe: StageProbe) -> str | None:
    """Look for a joint between two objects, at any path."""
    limits = cast("list[float] | None", check.get("limits"))
    wanted = WantedJoint(
        kind=str(check["joint"]),
        body=str(check["body"]),
        to=str(check["to"]),
        axis=_vec3(check["axis"]) if "axis" in check else None,
        through=_vec3(check["through"]) if "through" in check else None,
        limits=(limits[0], limits[1]) if limits else None,
        motor_speed=_number(check, "motor_speed", 0) if "motor_speed" in check else None,
        tolerance=_number(check, "tolerance", HOME_TOLERANCE),
    )
    return why_not_joined(probe.copy_to_play(), wanted)


def domino_run_failure(check: JsonObject, probe: StageProbe) -> str | None:
    """Look for a ball, a ramp and a row of dominoes. See ``probe.domino_run``."""
    return why_no_domino_run(probe.copy_to_play(), int(_number(check, "dominoes", 3)))
