# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Runs the logic that a scene keeps (``usd_logic``) while the scene plays (LMCHAT-143).

The host says when the scene starts, each step, and when it stops (``ScenePlayer``). Nothing here needs Kit:
the same player runs in Omniverse, where the timeline and the simulation move the objects, and in the tests.

What it changes goes to a layer of its own, on top of the others, that is never saved. So Stop puts everything
back as it was, whatever a program did to the stage, the file does not change, and there is nothing to undo.
USD composes nothing again when an empty layer is added there or taken away.

A program is Python that defines ``update(time, dt)``: it is called for each step, with the seconds since the
start and since the step before. ``start()`` and ``stop()`` are optional. It has these names:

- ``scene``: see ``SceneForPrograms``, with where things are, also while the simulation moves them, and the
  way to change them;
- ``stage``: the open ``Usd.Stage``. What it changes there goes to the same layer;
- what the host adds, such as ``omni`` in Kit.

It has every right of the process, as ``run_python`` has. The host decides which programs may run
(``may_run``). One that fails is stopped, and the others go on.

Pure pxr: no omni imports.
"""

from __future__ import annotations

import contextlib
import inspect
import io
import logging
import math
import time
import traceback
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass
from typing import Any, TypeAlias, cast

from pxr import Gf, Sdf, Usd, UsdGeom

from ..domain.errors import PrimNotFoundError, SceneError
from ..domain.scene import TRANSFORM_FIELDS, AttrValue, ProgramTrial
from ..domain.values import Vec3
from .programs import Program
from .usd_author import as_vec3, center_of, simulated_body, size_of
from .usd_logic import Reaction, programs_in, reactions_in
from .usd_motion import moving_prims
from .usd_values import (
    coerce_attribute_value,
    from_vec3,
    rotation_as_xyz,
    set_common_ops,
    transform_attribute,
)

_LOGGER = logging.getLogger(__name__)
_LAYER_NAME = "lmchat-play"
_PARTS = {"translate": "translate", "rotate_xyz_deg": "rotate_xyz", "scale": "scale"}
_AT_REST: dict[str, Vec3] = {"translate": (0, 0, 0), "rotate_xyz_deg": (0, 0, 0), "scale": (1, 1, 1)}
_QUATERNIONS = (Gf.Quatd, Gf.Quatf, Gf.Quath)
_MAX_PRINTED = 4_000
TRY_STEPS = 60
TRY_DT = 1 / 60
TRY_BUDGET_S = 1.0
"""How long ``try_program`` may take. It runs on Kit's main thread."""

PoseOf: TypeAlias = Callable[[Any], Any]
"""Where the simulation has a body now: its rotation and its place in the world, without a scale. None if the
simulation does not have it, and then it is where USD says. It gets a ``Usd.Prim`` and returns a
``Gf.Matrix4d``: a host that does not import pxr has no names for them."""


def rigid_pose(position: Vec3, rotation_xyzw: tuple[float, float, float, float]) -> Gf.Matrix4d:
    """A ``PoseOf`` answer from numbers, for a host that does not import pxr."""
    x, y, z, w = rotation_xyzw
    return Gf.Matrix4d(Gf.Rotation(Gf.Quatd(w, Gf.Vec3d(x, y, z))), Gf.Vec3d(*position))


def _nowhere(_prim: Usd.Prim) -> Gf.Matrix4d | None:
    return None


def _nobody(_program: Program) -> bool:
    return False


class _Places:
    """Where the objects are at one moment. ``time`` is the time code of the stage."""

    def __init__(self, stage: Usd.Stage, pose_of: PoseOf) -> None:
        self._stage = stage
        self._pose_of = pose_of
        self._centers: dict[Sdf.Path, tuple[Usd.Prim, Gf.Vec3d]] = {}
        self.time = Usd.TimeCode(stage.GetStartTimeCode())

    def center(self, prim: Usd.Prim) -> Vec3:
        """The middle of ``prim`` in the world. Its shape is measured once: it moves with its body."""
        path = prim.GetPath()
        if path not in self._centers:
            carrier = simulated_body(prim) or prim
            middle = center_of(prim, self.time) or (0.0, 0.0, 0.0)
            pose = self._usd_pose(carrier)  # both as USD has them, so that they are of the same moment
            local = pose.GetInverse().Transform(Gf.Vec3d(*middle))
            self._centers[path] = carrier, local
        carrier, local = self._centers[path]
        x, y, z = (self._pose_of(carrier) or self._usd_pose(carrier)).Transform(local)
        return (float(x), float(y), float(z))

    def turn(self, prim: Usd.Prim) -> Gf.Rotation:
        """How ``prim``, or the body that it belongs to, is turned now."""
        carrier = simulated_body(prim) or prim
        return (self._pose_of(carrier) or self._usd_pose(carrier)).ExtractRotation()

    def _usd_pose(self, prim: Usd.Prim) -> Gf.Matrix4d:
        return UsdGeom.XformCache(self.time).GetLocalToWorldTransform(prim).RemoveScaleShear()


class SceneForPrograms:
    """What a program calls ``scene``. Paths are those of the stage, and positions are in the world.

    ``name`` is ``translate``, ``rotate_xyz_deg`` or ``scale``, which are local, or an attribute.
    """

    def __init__(self, stage: Usd.Stage, places: _Places) -> None:
        self._stage = stage
        self._places = places

    def position(self, path: str) -> Vec3:
        """The middle of the object now, also while the simulation moves it."""
        return self._places.center(self._prim(path))

    def distance(self, first: str, second: str) -> float:
        """How far apart the middles of two objects are."""
        return math.dist(self.position(first), self.position(second))

    def get(self, path: str, name: str) -> Any:  # noqa: ANN401 - whatever the attribute has
        """The value of now, with a vector as a tuple."""
        prim = self._prim(path)
        if name in TRANSFORM_FIELDS:
            return _transform_part(prim, name, self._places.time)
        attribute = prim.GetAttribute(name)
        if not attribute:
            raise ValueError(f"attribute not found: {path}.{name}")
        value = attribute.Get(self._places.time)
        return tuple(value) if isinstance(value, _VECTORS) else value

    def set(self, path: str, name: str, value: Any) -> None:  # noqa: ANN401
        """Change a value until the scene stops."""
        prim = self._prim(path)
        plain = tuple(value) if not isinstance(value, bool | int | float | str) else value
        if name in TRANSFORM_FIELDS:
            _set_transform_part(prim, name, as_vec3(name, cast("AttrValue", plain)))
        elif not prim.GetAttribute(name).Set(coerce_attribute_value(self._stage, path, name, plain)):
            raise ValueError(f"could not set {path}.{name}")

    def _prim(self, path: str) -> Usd.Prim:
        prim = self._stage.GetPrimAtPath(path)
        if not prim:
            raise PrimNotFoundError(path)
        return prim


_VECTORS = tuple(getattr(Gf, f"Vec{size}{kind}") for size in (2, 3, 4) for kind in "dfhi")


# --------------------------------------------------------------------------- reactions


@dataclass(slots=True)
class _Reacting:
    """A reaction while the scene plays. ``done`` goes from 0, at rest, to 1, all of the change."""

    reaction: Reaction
    near: Vec3
    rest: object
    done: float = 0.0
    written: float = 0.0

    def step(self, places: _Places, dt: float) -> None:
        reaction = self.reaction
        is_near = math.dist(places.center(reaction.watch), self.near) <= reaction.distance
        change = dt / reaction.seconds if reaction.seconds else 1.0
        self.done = min(1.0, self.done + change) if is_near else max(0.0, self.done - change)
        if self.done != self.written:
            self._write()
            self.written = self.done

    def _write(self) -> None:
        target, name = self.reaction.target, self.reaction.name
        # Slow at both ends, as a door that somebody opens.
        value = _between(self.rest, self.reaction.value, self.done * self.done * (3 - 2 * self.done))
        if name in TRANSFORM_FIELDS:
            _set_transform_part(target, name, from_vec3(value) or _AT_REST[name])
        elif self.done or self.rest is not None:
            target.GetAttribute(name).Set(value)
        else:
            target.GetAttribute(name).Clear()


def _between(rest: object, value: object, part: float) -> object:  # noqa: PLR0911 - one for each kind
    """The value that is ``part`` of the way from ``rest`` to ``value``. Without a middle: at once."""
    if part >= 1 or rest is None:
        return value if part > 0 else rest
    if part <= 0:
        return rest
    if isinstance(rest, bool | str) or type(rest) is not type(value):
        return value
    if isinstance(rest, int | float):
        middle = rest + (cast("float", value) - rest) * part
        return round(middle) if isinstance(rest, int) else middle
    if isinstance(rest, _QUATERNIONS):
        return Gf.Slerp(part, rest, cast("Any", value))
    first, second = cast("Any", rest), cast("Any", value)
    if type(rest).__module__ == "pxr.Vt":
        if len(first) != len(second):
            return value
        kind = cast("Callable[[list[object]], object]", type(rest))
        return kind([_between(a, b, part) for a, b in zip(first, second, strict=True)])
    if type(rest).__name__.endswith("i"):  # a vector of integers
        return type(rest)(*(round(a + (b - a) * part) for a, b in zip(first, second, strict=True)))
    return first * (1 - part) + second * part


def _transform_part(prim: Usd.Prim, name: str, moment: Usd.TimeCode) -> Vec3:
    attribute = transform_attribute(prim, name)
    value = attribute.Get(moment) if attribute is not None else None
    if value is None:
        return _AT_REST[name]
    angles = rotation_as_xyz(prim, str(attribute.GetName()), value) if attribute is not None else None
    return angles or from_vec3(value) or _AT_REST[name]


def _set_transform_part(prim: Usd.Prim, name: str, value: Vec3) -> None:
    if not set_common_ops(prim, **{_PARTS[name]: value}):
        raise ValueError(f"could not set the {name} of {prim.GetPath()}")


# --------------------------------------------------------------------------- programs


class _Running:
    """A program while the scene plays."""

    def __init__(self, program: Program, names: Mapping[str, object]) -> None:
        self.program = program
        self.fault = ""
        self.printed = io.StringIO()
        self._names: dict[str, object] = {"__name__": "lmchat_program", **names}
        self._calls: dict[str, tuple[Callable[..., object], int]] = {}

    def begin(self) -> None:
        self._guarded(self._load)
        self.call("start")

    def _load(self) -> None:
        # The user approved this very code, as for run_python.
        exec(compile(self.program.code, _file_name(self.program), "exec"), self._names)  # noqa: S102
        for name in ("start", "update", "stop"):
            found = self._names.get(name)
            if callable(found):
                self._calls[name] = found, _positional(found)
        if "update" not in self._calls:
            raise ValueError("a program must define update(time, dt), which LM Chat calls for each step")

    def call(self, name: str, *arguments: float) -> None:
        """Call one of its functions, if it has it, with the last ones of ``arguments`` that it takes."""
        if self.fault or name not in self._calls:
            return
        function, count = self._calls[name]
        self._guarded(lambda: function(*arguments[max(0, len(arguments) - count) :]))

    def _guarded(self, run: Callable[[], object]) -> None:
        try:
            with contextlib.redirect_stdout(self.printed):
                run()
        except Exception as error:
            self.fault = _fault_text(self.program, error)
        if self.printed.tell() > _MAX_PRINTED:  # it can print in every step
            kept = self.printed.getvalue()[:_MAX_PRINTED]
            self.printed = io.StringIO()
            self.printed.write(kept)


def _file_name(program: Program) -> str:
    return f"<{program.path}>"


def _positional(function: Callable[..., object]) -> int:
    """How many of (time, dt) the function takes."""
    try:
        parameters = inspect.signature(function).parameters.values()
    except (TypeError, ValueError):
        return 2
    if any(parameter.kind is parameter.VAR_POSITIONAL for parameter in parameters):
        return 2
    return sum(
        parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
        for parameter in parameters
    )


def _fault_text(program: Program, error: Exception) -> str:
    """What went wrong and in which line of the program, without the frames of LM Chat."""
    name = _file_name(program)
    lines = [frame.lineno for frame in traceback.extract_tb(error.__traceback__) if frame.filename == name]
    if isinstance(error, SyntaxError) and error.lineno:
        lines = [error.lineno]
    where = f"line {lines[-1]}: " if lines else ""
    message = error.msg if isinstance(error, SyntaxError) else str(error)
    return f"{where}{type(error).__name__}: {message}"


# --------------------------------------------------------------------------- the player


class ScenePlayer:
    """Runs the logic of one scene from its start to its stop. Single use: a new one for each start.

    ``may_run`` says whether a program was approved: without it none runs. ``pose_of``: see ``PoseOf``.

    ``names`` are more names for the programs, and without ``reacts`` only they run. ``problems`` has a line
    for each piece of logic that cannot run, or that failed and stopped. ``not_approved`` are the
    programs that do not run.
    """

    def __init__(
        self,
        stage: Usd.Stage,
        *,
        may_run: Callable[[Program], bool] = _nobody,
        pose_of: PoseOf = _nowhere,
        names: Mapping[str, object] | None = None,
        reacts: bool = True,
    ) -> None:
        self._stage = stage
        self._places = _Places(stage, pose_of)
        self._reacting: list[_Reacting] = []
        self._running: list[_Running] = []
        self._layer: Sdf.Layer | None = None
        self._time = 0.0
        self.problems: list[str] = []
        reactions, faults = reactions_in(stage) if reacts else ([], [])
        self.problems.extend(faults)
        for reaction in reactions:
            self._reacting.append(self._prepare(reaction))
        self.not_approved: list[Program] = []
        known = {"scene": SceneForPrograms(stage, self._places), "stage": stage, **(names or {})}
        for program in programs_in(stage):
            if may_run(program):
                self._running.append(_Running(program, known))
            else:
                self.not_approved.append(program)

    @property
    def has_work(self) -> bool:
        """Whether there is something to do in each step."""
        return bool(self._reacting or self._running)

    def _prepare(self, reaction: Reaction) -> _Reacting:
        moment, name = self._places.time, reaction.name
        if name in TRANSFORM_FIELDS:
            rest: object = Gf.Vec3d(*_transform_part(reaction.target, name, moment))
        else:
            rest = reaction.target.GetAttribute(name).Get(moment)
        return _Reacting(reaction, self._places.center(reaction.near), rest)

    def start(self) -> None:
        """The scene starts to play."""
        layer = Sdf.Layer.CreateAnonymous(_LAYER_NAME)
        self._stage.GetSessionLayer().subLayerPaths.insert(0, layer.identifier)
        self._layer = layer
        with self._editing():
            for running in self._running:
                running.begin()
        self._collect_faults()

    def step(self, dt: float, time_code: float | None = None) -> None:
        """``dt`` seconds went by. ``time_code`` is where the stage is now, if the host has a timeline."""
        self._time += dt
        if time_code is None:
            time_code = self._stage.GetStartTimeCode() + self._time * self._stage.GetTimeCodesPerSecond()
        self._places.time = Usd.TimeCode(time_code)
        with self._editing():
            for reacting in list(self._reacting):
                try:
                    reacting.step(self._places, dt)
                except Exception as error:  # an object of it can be gone
                    self._reacting.remove(reacting)
                    self.problems.append(f"{reacting.reaction.name}: {type(error).__name__}: {error}")
            for running in self._running:
                running.call("update", self._time, dt)
        self._collect_faults()

    def stop(self) -> None:
        """The scene stopped. Everything is again as it was."""
        layer = self._layer
        if layer is None:
            return
        try:
            with self._editing():
                for running in self._running:
                    running.call("stop")
            self._collect_faults()
        finally:
            self._layer = None
            layer.Clear()  # first, so that taking it away composes nothing again
            paths = self._stage.GetSessionLayer().subLayerPaths
            if layer.identifier in paths:
                paths.remove(layer.identifier)

    def changed(self) -> tuple[str, ...]:
        """The paths of the properties that the logic has changed so far."""
        found: list[str] = []
        if self._layer is not None:

            def note(path: Sdf.Path) -> None:
                if path.IsPropertyPath():
                    found.append(str(path))

            self._layer.Traverse(Sdf.Path.absoluteRootPath, note)
        return tuple(found)

    def printed(self) -> str:
        """What the programs printed, as far as it is kept."""
        return "".join(running.printed.getvalue() for running in self._running)

    def _collect_faults(self) -> None:
        for running in [running for running in self._running if running.fault]:
            self.problems.append(f"{running.program.path} stopped, {running.fault}")
            self._running.remove(running)

    @contextlib.contextmanager
    def _editing(self) -> Generator[None]:
        """Whatever is set on the stage goes to the player's own layer."""
        if self._layer is None:
            raise SceneError("the scene does not play")
        with Usd.EditContext(self._stage, Usd.EditTarget(self._layer)):
            yield


# --------------------------------------------------------------------------- a try


def try_program(
    stage: Usd.Stage,
    path: str,
    names: Mapping[str, object] | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> ProgramTrial:
    """See ``SceneGateway.try_program``. A model that wrote a program sees at once whether it runs."""
    if not any(program.path == path for program in programs_in(stage)):
        raise PrimNotFoundError(path)
    player = ScenePlayer(stage, may_run=lambda program: program.path == path, names=names, reacts=False)
    deadline = clock() + TRY_BUDGET_S
    try:
        player.start()
        for _ in range(TRY_STEPS):
            if player.problems or clock() > deadline:
                break
            player.step(TRY_DT)
        changed, printed = player.changed(), player.printed()
    finally:
        player.stop()
    return ProgramTrial("; ".join(player.problems), changed, printed)


# --------------------------------------------------------------------------- what moved

MAX_WATCHED = 60
"""The most objects that a ``Watcher`` looks at in each step."""
_MOVED = 1e-3  # of the size of the object, or of what it measures without one
_TURNED_DEG = 0.5


@dataclass(slots=True)
class _Seen:
    prim: Usd.Prim
    first: Vec3
    turn: Gf.Rotation
    still: float  # nearer to its first place than this, it did not move
    last: Vec3
    farthest: float = 0.0
    last_turn: float = 0.0
    most_turned: float = 0.0


class Watcher:
    """Looks at the objects that can move, from the start of the scene, and says which ones did.

    They are the bodies, what has keys for its transform, and what reacts. ``also`` are more of them: what a
    program changes is only known once it did.
    """

    def __init__(self, stage: Usd.Stage, pose_of: PoseOf = _nowhere) -> None:
        self._stage = stage
        self._places = _Places(stage, pose_of)
        self._seen: dict[Sdf.Path, _Seen] = {}
        self.left_out = 0
        reactions, _ = reactions_in(stage)
        for prim in (*moving_prims(stage), *(reaction.target for reaction in reactions)):
            self._note(prim)

    def _note(self, prim: Usd.Prim) -> None:
        path = prim.GetPath()
        if path in self._seen or not UsdGeom.Xformable(prim):
            return
        if len(self._seen) >= MAX_WATCHED:
            self.left_out += 1
            return
        place, turn = self._places.center(prim), self._places.turn(prim)
        self._seen[path] = _Seen(prim, place, turn, _MOVED * size_of(prim, self._places.time), place)

    def look(self, time_code: float) -> None:
        """Take the places of now."""
        self._places.time = Usd.TimeCode(time_code)
        for seen in self._seen.values():
            seen.last = self._places.center(seen.prim)
            seen.farthest = max(seen.farthest, math.dist(seen.first, seen.last))
            seen.last_turn = abs((seen.turn.GetInverse() * self._places.turn(seen.prim)).GetAngle())
            seen.last_turn = min(seen.last_turn, 360 - seen.last_turn)
            seen.most_turned = max(seen.most_turned, seen.last_turn)

    def report(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """The lines of what moved, and the paths of what did not."""
        moved: list[str] = []
        still: list[str] = []
        for path, seen in self._seen.items():
            parts: list[str] = []
            if seen.farthest > seen.still:
                parts.append(f"moved from {_numbers(seen.first)} to {_numbers(seen.last)}")
                if math.dist(seen.first, seen.last) < seen.farthest / 2:
                    parts[-1] = f"moved {seen.farthest:.3g} away from {_numbers(seen.first)} and came back"
            if seen.most_turned > _TURNED_DEG:
                parts.append(f"turned {seen.last_turn:.3g} degrees")
                if seen.last_turn < seen.most_turned / 2:
                    parts[-1] = f"turned {seen.most_turned:.3g} degrees and back"
            if parts:
                moved.append(f"{path} {', '.join(parts)}")
            else:
                still.append(str(path))
        return tuple(moved), tuple(still)


def _numbers(place: Vec3) -> str:
    return "(" + ", ".join(f"{number:.4g}" for number in place) + ")"
