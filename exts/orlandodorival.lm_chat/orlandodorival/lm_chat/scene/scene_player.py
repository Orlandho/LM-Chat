# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Runs the logic that a scene keeps (``usd_logic``) while the scene plays (LMCHAT-143).

The host says when the scene starts, each step, and when it stops (``ScenePlayer``). Nothing here needs Kit:
the same player runs in Omniverse, where the timeline and the simulation move the objects, and in the tests.

What it changes goes to a layer of its own that is never saved, below the session layer and above all the
others. So Stop puts everything back as it was, whatever a program did to the stage, the file does not change,
and there is nothing to undo. While a program runs, the other layers of the scene are locked, so one that
chooses to write there fails and says so. USD composes nothing again when an empty layer is added or taken
away. A value that the session layer itself holds stays as it is, and a reaction that it stops says so.

A program is Python that defines ``update(time, dt)``: it is called for each step, with the seconds since the
start and since the step before. ``start()`` and ``stop()`` are optional. It has these names:

- ``scene``: see ``SceneForPrograms``, with where things are, also while the simulation moves them, the way to
  change them, and what the user presses and clicks;
- ``stage``: the open ``Usd.Stage``. What it changes there goes to the same layer;
- what the host adds, such as ``omni`` in Kit.

It has every right of the process, as ``run_python`` has. The host decides which programs may run
(``may_run``). One that fails is stopped, and the others go on. ``sys.exit()``, ``exit()`` and ``quit()`` are
such a fault and do not close Omniverse (see ``kit/python_executor.py``).

Pure pxr: no omni imports.
"""

from __future__ import annotations

import contextlib
import inspect
import io
import itertools
import logging
import math
import numbers
import sys
import time
import traceback
from collections.abc import Callable, Generator, Iterator, Mapping, Set
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, NoReturn, TypeAlias, cast

from pxr import Gf, Sdf, Usd, UsdGeom, Vt

from ..domain.errors import PrimNotFoundError, SceneError
from ..domain.scene import MAX_SCRIPT_CHARS, REACTION_KEYS, TRANSFORM_FIELDS, AttrValue, ProgramTrial
from ..domain.values import Vec3
from .play_inputs import NOTHING, Awaited, PlayInputs, Rehearsal
from .programs import Program
from .usd_animation import TRANSFORM_PREFIX, has_keys, keyed_attributes, moves_by_keys
from .usd_author import as_vec3, center_of, reason_of, simulated_body, size_of
from .usd_logic import Click, Follow, Key, Near, Reaction, programs_in, reactions_in
from .usd_motion import moving_prims
from .usd_values import (
    TRANSFORM_AT_REST,
    coerce_attribute_value,
    from_vec3,
    set_common_ops,
    transform_attribute,
    transform_value,
)

_LOGGER = logging.getLogger(__name__)
_LAYER_NAME = "lmchat-play"
_PARTS = {"translate": "translate", "rotate_xyz_deg": "rotate_xyz", "scale": "scale"}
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


@dataclass(frozen=True, slots=True)
class _Carried:
    """Where the middle of an object is: what carries it, with a point in the frame of each one.

    The middle is the mean of these points, moved by ``offset``. ``by_simulation``: these are dynamic bodies,
    and only of them does the simulation know more than USD.
    """

    carriers: tuple[tuple[Usd.Prim, Gf.Vec3d], ...]
    by_simulation: bool
    offset: Gf.Vec3d

    @property
    def is_there(self) -> bool:
        """Whether nothing of it is gone. A program can take a prim away and bring it back."""
        return all(bool(carrier) for carrier, _ in self.carriers)


class _Places:
    """Where the objects are at one moment. ``time`` is the time code of the stage."""

    def __init__(self, stage: Usd.Stage, pose_of: PoseOf) -> None:
        self._stage = stage
        self._pose_of = pose_of
        self._carried: dict[Sdf.Path, _Carried] = {}
        self.time = Usd.TimeCode(stage.GetStartTimeCode())

    def center(self, prim: Usd.Prim) -> Vec3:
        """The middle of ``prim`` in the world. Its shape is measured once: it moves with its body.

        A group that only holds what moves, such as an Xform with a body inside it, is where these are.
        """
        path = prim.GetPath()
        carried = self._carried.get(path)
        if carried is None or not carried.is_there:
            carried = self._carried[path] = self._measure(prim)
        carriers, pose = carried.carriers, self._pose if carried.by_simulation else self._usd_pose
        place = pose(carriers[0][0]).Transform(carriers[0][1])
        if len(carriers) > 1:
            for carrier, point in carriers[1:]:
                place += pose(carrier).Transform(point)
            place = place / len(carriers) + carried.offset
        return (float(place[0]), float(place[1]), float(place[2]))

    def first_center(self, prim: Usd.Prim, pose: Gf.Matrix4d) -> Vec3:
        """The middle that ``prim`` had when it was at ``pose``, a transform to the world."""
        point = self._usd_pose(prim).GetInverse().Transform(Gf.Vec3d(*self.center(prim)))
        x, y, z = _rigid(pose).Transform(point)
        return (float(x), float(y), float(z))

    def turn(self, prim: Usd.Prim) -> Gf.Rotation:
        """How ``prim``, or the body that it belongs to, is turned now."""
        body = simulated_body(prim)
        return (self._usd_pose(prim) if body is None else self._pose(body)).ExtractRotation()

    def scale(self, prim: Usd.Prim) -> Vec3:
        """How large the units of ``prim`` are in the world now."""
        return scale_of(self._to_world(prim))

    def _measure(self, prim: Usd.Prim) -> _Carried:
        body = simulated_body(prim)
        parts = [body] if body is not None else _moving_parts(prim) or [prim]
        falls = any(simulated_body(part) is not None for part in parts)
        if len(parts) == 1:
            return _Carried(((parts[0], self._point_in(parts[0], prim)),), falls, Gf.Vec3d(0))
        middles = [Gf.Vec3d(*self._middle(part)) for part in parts]
        mean = sum(middles, Gf.Vec3d(0)) / len(middles)
        carriers = tuple((part, self._point_in(part, part)) for part in parts)
        return _Carried(carriers, falls, Gf.Vec3d(*self._middle(prim)) - mean)

    def _middle(self, prim: Usd.Prim) -> Vec3:
        return center_of(prim, self.time) or (0.0, 0.0, 0.0)

    def _point_in(self, carrier: Usd.Prim, prim: Usd.Prim) -> Gf.Vec3d:
        """The middle of ``prim`` as ``carrier`` sees it: both as USD has them, so of the same moment."""
        return self._usd_pose(carrier).GetInverse().Transform(Gf.Vec3d(*self._middle(prim)))

    def _pose(self, carrier: Usd.Prim) -> Gf.Matrix4d:
        return self._pose_of(carrier) or self._usd_pose(carrier)

    def _usd_pose(self, prim: Usd.Prim) -> Gf.Matrix4d:
        return _rigid(self._to_world(prim))

    def _to_world(self, prim: Usd.Prim) -> Gf.Matrix4d:
        return UsdGeom.XformCache(self.time).GetLocalToWorldTransform(prim)


def _rigid(pose: Gf.Matrix4d) -> Gf.Matrix4d:
    """``pose`` without its scale. With a scale of 0, as an object that is to appear has, only its place."""
    rigid = pose.RemoveScaleShear()
    if rigid.GetDeterminant3() > 0.5:  # noqa: PLR2004 - 1 for a rotation, and 0 without one
        return rigid
    return Gf.Matrix4d(1).SetTranslate(pose.ExtractTranslation())


def scale_of(pose: Gf.Matrix4d) -> Vec3:
    """The scale of a transform."""
    x, y, z = (pose.GetRow3(axis).GetLength() for axis in range(3))
    return (float(x), float(y), float(z))


def _moving_parts(prim: Usd.Prim) -> list[Usd.Prim]:
    """The parts of ``prim`` that move by themselves, if nothing else that shows is in it."""
    if moves_by_keys(prim):
        return []
    parts: list[Usd.Prim] = []
    walk = iter(Usd.PrimRange(prim))
    for part in walk:
        if part != prim and (simulated_body(part) == part or moves_by_keys(part)):
            parts.append(part)
            walk.PruneChildren()
        elif part.IsA(UsdGeom.Gprim):
            return []
    return parts


class SceneForPrograms:
    """What a program calls ``scene``. Paths are those of the stage, and positions are in the world.

    ``name`` is ``translate``, ``rotate_xyz_deg`` or ``scale``, which are local, or an attribute. ``state`` is
    a dict that all the programs of the scene share while it plays, for what one tells another.
    """

    def __init__(
        self,
        stage: Usd.Stage,
        places: _Places,
        inputs: Callable[[], PlayInputs],
        editing: Callable[[], AbstractContextManager[None]],
    ) -> None:
        self._stage = stage
        self._places = places
        self._inputs = inputs
        self._editing = editing
        self._awaited: dict[Awaited, None] = {}
        self.state: dict[str, Any] = {}

    def __getattr__(self, name: str) -> NoReturn:
        """A small model makes up names, such as ``get_position``. The error says which ones there are."""
        raise AttributeError(
            f"scene has no {name}: it has position, distance, get, set, pressed, clicked and state"
        )

    @property
    def awaited(self) -> Mapping[Awaited, None]:
        """What the programs asked for so far: which keys and which clicks."""
        return self._awaited

    def position(self, path: str) -> Vec3:
        """The middle of the object now, also while the simulation moves it."""
        return self._places.center(self._prim(path))

    def distance(self, first: str, second: str) -> float:
        """How far apart the middles of two objects are."""
        return math.dist(self.position(first), self.position(second))

    def pressed(self, key: str) -> bool:
        """Whether the user holds a key down: a letter, a digit, UP, DOWN, LEFT, RIGHT or ENTER."""
        name = str(key).upper()
        if name not in REACTION_KEYS:
            raise ValueError(f"no key is called {key!r}: use one of {', '.join(REACTION_KEYS)}")
        self._awaited[Awaited(name, is_key=True)] = None
        return name in self._inputs().held

    def clicked(self, path: str) -> bool:
        """Whether the user clicked the object, or a part of it, in this very step."""
        prim = self._prim(path)
        self._awaited[Awaited(str(prim.GetPath()), is_key=False)] = None
        return _is_clicked(prim, self._inputs())

    def get(self, path: str, name: str) -> Any:  # noqa: ANN401 - whatever the attribute has
        """The value of now, with a vector as a tuple."""
        prim = self._prim(path)
        if name in TRANSFORM_FIELDS:
            return transform_value(prim, name, self._places.time)
        attribute = prim.GetAttribute(name)
        if not attribute:
            raise ValueError(f"attribute not found: {path}.{name}")
        value = attribute.Get(self._places.time)
        return tuple(value) if isinstance(value, _VECTORS) else value

    def set(self, path: str, name: str, value: Any) -> None:  # noqa: ANN401
        """Change a value until the scene stops. It takes what ``get`` returns, and lists of vectors.

        Also when something else than LM Chat calls the program, such as an event of Omniverse that it listens
        to: else that would change the file. After Stop it raises.
        """
        with self._editing():
            self._set(path, name, value)

    def _set(self, path: str, name: str, value: Any) -> None:  # noqa: ANN401
        prim = self._prim(path)
        if name in TRANSFORM_FIELDS:
            _set_transform_part(prim, name, as_vec3(name, _plain(value)))
            return
        attribute = prim.GetAttribute(name)
        if not attribute or type(value) is not attribute.GetTypeName().type.pythonClass:
            value = coerce_attribute_value(self._stage, path, name, _plain(value))
        if not attribute.Set(value):
            raise ValueError(f"could not set {path}.{name}")

    def _prim(self, path: str) -> Usd.Prim:
        prim = self._stage.GetPrimAtPath(path)
        if not prim:
            raise PrimNotFoundError(path)
        return prim


def _is_clicked(prim: Usd.Prim, inputs: PlayInputs) -> bool:
    return any(Sdf.Path(path).HasPrefix(prim.GetPath()) for path in inputs.clicked)


def _plain(value: Any) -> AttrValue:  # noqa: ANN401 - whatever a program gives
    """``value`` as an operation has it: a number, a text, or one row of numbers."""
    if isinstance(value, bool | str):
        return value
    if isinstance(value, numbers.Integral):  # those of numpy too
        return int(value)
    if isinstance(value, numbers.Real):
        return float(value)
    if isinstance(value, Sdf.AssetPath):
        return str(value.path)
    if isinstance(value, _QUATERNIONS):
        return (float(value.GetReal()), *map(float, value.GetImaginary()))
    if value is None:
        raise ValueError("the value is None")
    row: list[Any] = []
    for item in value:
        plain = _plain(item)
        row.extend(plain if isinstance(plain, tuple) else (plain,))
    return tuple(row)


_SMOOTH_ARRAYS = tuple(
    getattr(Vt, f"{kind}Array")
    for kind in ("Half", "Float", "Double", *(f"Vec{size}{kind}" for size in (2, 3, 4) for kind in "hfd"))
)
_VECTORS = tuple(getattr(Gf, f"Vec{size}{kind}") for size in (2, 3, 4) for kind in "dfhi")


# --------------------------------------------------------------------------- reactions


@dataclass(slots=True)
class _Reacting:
    """A reaction while the scene plays. ``done`` goes from 0, at rest, to 1, all of the change.

    ``is_on`` is the state that it goes to. ``near`` is a place, or the object whose place counts, for the
    trigger ``Near``. ``rest`` is read each time that the change starts, because keys can have moved the value
    since. One that has keys gets them back in the end.
    """

    reaction: Reaction
    path: str  # of the reaction, also when its prim is gone
    near: Vec3 | Usd.Prim | None = None
    is_on: bool = False
    rest: object = None
    has_keys: bool = False
    seen: bool = False  # what it changes shows on the stage
    nearest: float = math.inf  # that the watched object came, for the trigger ``Near``
    done: float = 0.0
    written: float = 0.0

    def decide(self, places: _Places, inputs: PlayInputs, before: PlayInputs, on: Set[Sdf.Path]) -> None:
        """Which state it goes to. ``on`` are the objects that have a reaction that is on."""
        match self.reaction.trigger:
            case Near(watch, prim, distance):
                near = self.near if isinstance(self.near, tuple) else places.center(prim)
                now = math.dist(places.center(watch), near)
                self.nearest = min(self.nearest, now)
                self.is_on = now <= distance
            case Key(name):
                if name in inputs.held and name not in before.held:
                    self.is_on = not self.is_on
            case Click(prim):
                if _is_clicked(prim, inputs):
                    self.is_on = not self.is_on
            case Follow(prim):
                self.is_on = prim.GetPath() in on

    def why_not_yet(self) -> str:
        """Why it never started, if it waits for an object that did not come near. Else empty."""
        trigger = self.reaction.trigger
        if not isinstance(trigger, Near) or not trigger.distance < self.nearest < math.inf:
            return ""
        near, target = trigger.near.GetPath(), self.reaction.target.GetPath()
        place = f"the first place of {target}" if near == target else near
        return (
            f"{self.path} never started: {trigger.watch.GetPath()} came no nearer than {self.nearest:.4g} to "
            f"{place}, and it waits for {trigger.distance:g}"
        )

    def step(self, places: _Places, dt: float) -> None:
        reaction = self.reaction
        change = dt / reaction.seconds if reaction.seconds else 1.0
        self.done = min(1.0, self.done + change) if self.is_on else max(0.0, self.done - change)
        if self.done == self.written:
            return
        if not self.written:
            self._read_rest(places.time)
        self._write()
        self.written = self.done

    def _read_rest(self, moment: Usd.TimeCode) -> None:
        target, name = self.reaction.target, self.reaction.name
        attribute = _attribute_of(target, name)
        self.has_keys = attribute is not None and attribute.ValueMightBeTimeVarying()
        if name in TRANSFORM_FIELDS:
            self.rest = Gf.Vec3d(*transform_value(target, name, moment))
        else:
            self.rest = attribute.Get(moment) if attribute is not None else None

    def _write(self) -> None:
        target, name = self.reaction.target, self.reaction.name
        attribute = _attribute_of(target, name)
        if not self.done and attribute is not None and (self.has_keys or self.rest is None):
            attribute.Clear()
            return
        # Slow at both ends, as a door that somebody opens.
        value = _between(self.rest, self.reaction.value, self.done * self.done * (3 - 2 * self.done))
        if name in TRANSFORM_FIELDS:
            _set_transform_part(target, name, from_vec3(value) or TRANSFORM_AT_REST[name])
        elif attribute is not None:
            attribute.Set(value)
        if not self.seen:
            self._check_seen()
            self.seen = True

    def _check_seen(self) -> None:
        attribute = _attribute_of(self.reaction.target, self.reaction.name)
        held = attribute.GetPropertyStack(Usd.TimeCode.Default()) if attribute is not None else []
        if held and held[0].layer != self.reaction.target.GetStage().GetEditTarget().GetLayer():
            raise ValueError(f"the session layer hides the change of {held[0].path}")


def _attribute_of(prim: Usd.Prim, name: str) -> Usd.Attribute | None:
    """The attribute that ``name`` of a reaction stands for. None if that part of the transform is missing."""
    if name in TRANSFORM_FIELDS:
        return transform_attribute(prim, name)
    return prim.GetAttribute(name)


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
        if type(rest) in _SMOOTH_ARRAYS:  # by USD, because there can be many thousands
            return first * (1 - part) + second * part
        kind = cast("Callable[[list[object]], object]", type(rest))
        return kind([_between(a, b, part) for a, b in zip(first, second, strict=True)])
    if type(rest).__name__.endswith("i"):  # a vector of integers
        return type(rest)(*(round(a + (b - a) * part) for a, b in zip(first, second, strict=True)))
    return first * (1 - part) + second * part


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
        self._names: dict[str, object] = {
            "__name__": "lmchat_program",
            "exit": _contained_exit,
            "quit": _contained_exit,
            **names,
        }
        self._calls: dict[str, tuple[Callable[..., object], tuple[int, ...]]] = {}

    def begin(self) -> None:
        self._guarded(self._load)
        self.call("start")

    def _load(self) -> None:
        # Not with the "from __future__" of this module, which would break a dataclass in the program.
        code = compile(self.program.code, _file_name(self.program), "exec", dont_inherit=True)
        exec(code, self._names)  # noqa: S102 - the user approved this very code, as for run_python
        calls: dict[str, tuple[Callable[..., object], tuple[int, ...]]] = {}
        for name in ("start", "update", "stop"):
            found = self._names.get(name)
            if not callable(found):
                continue
            if inspect.iscoroutinefunction(found):
                raise ValueError(f"{name} is async, and nothing waits for it here: write it with a plain def")
            calls[name] = found, _what_it_takes(found)
        if "update" not in calls:
            raise ValueError("a program must define update(time, dt), which LM Chat calls for each step")
        self._calls = calls

    def forget(self) -> None:
        """Let go of the stage: what the program defined holds it, in a circle, until Python looks for one."""
        self._calls.clear()
        self._names.clear()

    def call(self, name: str, *arguments: float) -> None:
        """Call one of its functions, if it has it, with the ones of ``arguments`` that it takes.

        After a fault only ``stop`` is called: ``start`` can have left something that only it takes away.
        """
        if name not in self._calls or (self.fault and name != "stop"):
            return
        function, wanted = self._calls[name]
        given = [arguments[index] for index in wanted if index < len(arguments)]
        self._guarded(lambda: function(*given))

    def _guarded(self, run: Callable[[], object]) -> None:
        system_exit = sys.exit
        sys.exit = _contained_exit
        try:
            with contextlib.redirect_stdout(self.printed):
                run()
        except (Exception, SystemExit) as error:
            self.fault = self.fault or _fault_text(self.program, error)
        finally:
            sys.exit = system_exit
        if self.printed.tell() > _MAX_PRINTED:  # it can print in every step
            kept = self.printed.getvalue()[:_MAX_PRINTED]
            self.printed = io.StringIO()
            self.printed.write(kept)


def _contained_exit(status: object = None, /) -> NoReturn:
    """``sys.exit`` without what Kit adds to it, which closes Omniverse: it only raises ``SystemExit``."""
    raise SystemExit(status)


def _file_name(program: Program) -> str:
    return f"<{program.path}>"


def _what_it_takes(function: Callable[..., object]) -> tuple[int, ...]:
    """Which of (time, dt) to give to the function, as their places. With one parameter, its name says it."""
    both = (0, 1)
    try:
        parameters = inspect.signature(function).parameters.values()
    except (TypeError, ValueError):
        return both
    if any(parameter.kind is parameter.VAR_POSITIONAL for parameter in parameters):
        return both
    names = [
        parameter.name.lower()
        for parameter in parameters
        if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(names) != 1:
        return both if names else ()
    is_a_step = any(part in names[0] for part in ("delta", "step", "frame"))
    is_time = names[0] in _TIME_NAMES or ("time" in names[0] and not is_a_step)
    return (0,) if is_time else (1,)


_TIME_NAMES = frozenset({"t", "now", "seconds", "elapsed"})


def _fault_text(program: Program, error: Exception | SystemExit) -> str:
    """What went wrong and in which line of the program, without the frames of LM Chat."""
    name = _file_name(program)
    lines = [frame.lineno for frame in traceback.extract_tb(error.__traceback__) if frame.filename == name]
    # One from ``eval`` in the program names a line of another text.
    if isinstance(error, SyntaxError) and error.lineno and error.filename == name:
        lines = [error.lineno]
    where = f"line {lines[-1]}: " if lines else ""
    if isinstance(error, SystemExit | ValueError | SyntaxError):
        message = error.msg if isinstance(error, SyntaxError) else str(error)
        return f"{where}{type(error).__name__}: {message}".removesuffix(": ")
    return where + reason_of(error).removesuffix(": ")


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
        self._begun: list[_Running] = []  # with those that failed since
        self._layer: Sdf.Layer | None = None
        self._time = 0.0
        self._inputs = NOTHING
        self.problems: list[str] = []
        reactions, faults = reactions_in(stage) if reacts else ([], [])
        self.problems.extend(faults)
        self._awaited: dict[Awaited, None] = {}
        for reaction in reactions:
            self._reacting.append(self._prepare(reaction))
        self.not_approved: list[Program] = []
        self._scene = SceneForPrograms(stage, self._places, lambda: self._inputs, self._editing)
        known = {"scene": self._scene, "stage": stage, **(names or {})}
        for program in programs_in(stage):
            if len(program.code) > MAX_SCRIPT_CHARS:  # LM Chat keeps none like it, and nobody can read it
                self.problems.append(f"{program.path}: its code is longer than {MAX_SCRIPT_CHARS} characters")
            elif may_run(program):
                self._running.append(_Running(program, known))
            else:
                self.not_approved.append(program)

    @property
    def has_work(self) -> bool:
        """Whether there is something to do in each step."""
        return bool(self._reacting or self._running)

    @property
    def awaited(self) -> tuple[Awaited, ...]:
        """What the logic waits for the user to do. A program says it when it asks, so this can grow."""
        return tuple({**self._awaited, **self._scene.awaited})

    def _prepare(self, reaction: Reaction) -> _Reacting:
        reacting = _Reacting(reaction, str(reaction.prim.GetPath()))
        if isinstance(reaction.trigger, Near):
            near, watch = reaction.trigger.near, reaction.trigger.watch
            # The place that the target has now, or that of an object that can move too. A group that holds
            # what comes near, such as a room, would move with it.
            stays = near == reaction.target or watch.GetPath().HasPrefix(near.GetPath())
            reacting.near = self._places.center(near) if stays else near
        elif isinstance(reaction.trigger, Key):
            self._awaited[Awaited(reaction.trigger.name, is_key=True)] = None
        elif isinstance(reaction.trigger, Click):
            self._awaited[Awaited(str(reaction.trigger.prim.GetPath()), is_key=False)] = None
        return reacting

    def start(self) -> None:
        """The scene starts to play."""
        layer = Sdf.Layer.CreateAnonymous(_LAYER_NAME)
        self._attach(layer)
        self._layer = layer
        self._begun = list(self._running)
        for running in self._running:
            with self._for_a_program():
                running.begin()
        self._collect_faults()

    def step(self, dt: float, time_code: float | None = None, inputs: PlayInputs = NOTHING) -> None:
        """``dt`` seconds went by, in which the user did ``inputs``.

        ``time_code`` is where the stage is now, if the host has a timeline.
        """
        self._time += dt
        before, self._inputs = self._inputs, inputs
        if time_code is None:
            time_code = self._stage.GetStartTimeCode() + self._time * self._stage.GetTimeCodesPerSecond()
        self._places.time = Usd.TimeCode(time_code)
        with self._editing():
            targets = [one.reaction.target for one in self._reacting if one.is_on]
            on = {target.GetPath() for target in targets if target}
            for reacting in list(self._reacting):
                try:
                    reacting.decide(self._places, inputs, before, on)
                    reacting.step(self._places, dt)
                except Exception as error:
                    self._reacting.remove(reacting)
                    self.problems.append(f"{reacting.path} stopped, {_why_it_stopped(reacting, error)}")
        for running in self._running:
            with self._for_a_program():
                running.call("update", self._time, dt)
        self._collect_faults()

    def stop(self) -> None:
        """The scene stopped. Everything is again as it was."""
        layer = self._layer
        if layer is None:
            return
        try:
            for running in self._begun:
                with self._for_a_program():
                    running.call("stop")
            self._collect_faults()
        finally:
            for running in self._begun:
                running.forget()
            self._layer = None
            layer.Clear()  # first, so that taking it away composes nothing again
            paths = self._stage.GetSessionLayer().subLayerPaths
            if layer.identifier in paths:
                paths.remove(layer.identifier)

    def never_started(self) -> tuple[str, ...]:
        """The reactions whose object has not come near enough so far, each with how near it came."""
        waiting = [one for one in self._reacting if one.reaction.is_whole]
        return tuple(why for one in waiting if (why := one.why_not_yet()))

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
        """What the programs printed, as far as it is kept, also before one of them failed."""
        return "".join(running.printed.getvalue() for running in self._begun)

    def _collect_faults(self) -> None:
        for running in [running for running in self._running if running.fault]:
            self.problems.append(f"{running.program.path} stopped, {running.fault}")
            self._running.remove(running)

    @contextlib.contextmanager
    def _editing(self) -> Generator[None]:
        """Whatever is set on the stage goes to the player's own layer."""
        layer = self._layer
        if layer is None:
            raise SceneError("the scene does not play")
        self._attach(layer)
        with Usd.EditContext(self._stage, self._stage.GetEditTargetForLocalLayer(layer)):
            yield
        self._attach(layer)

    @contextlib.contextmanager
    def _for_a_program(self) -> Generator[None]:
        """``_editing`` for one program, which can choose another edit target.

        The other layers are locked, with those of the files that the scene references.
        """
        layers = {layer.identifier: layer for layer in self._stage.GetLayerStack()}
        layers.update((layer.identifier, layer) for layer in self._stage.GetUsedLayers())
        others = [layer for layer in layers.values() if layer != self._layer]
        locked = [layer for layer in others if layer.permissionToEdit]
        with self._editing():
            for layer in locked:
                layer.SetPermissionToEdit(False)
            try:
                yield
            finally:
                for layer in locked:
                    if layer:  # USD lets go of a file once the program took away what referenced it
                        layer.SetPermissionToEdit(True)

    def _attach(self, layer: Sdf.Layer) -> None:
        """Put the layer on the stage, also when another extension emptied the session layer meanwhile."""
        paths = self._stage.GetSessionLayer().subLayerPaths
        if layer.identifier not in paths:
            paths.insert(0, layer.identifier)


def _why_it_stopped(reacting: _Reacting, error: Exception) -> str:
    if not reacting.reaction.is_whole:
        return "an object that it needs is gone"
    return reason_of(error)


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
    user = Rehearsal(TRY_STEPS * TRY_DT)
    steps = 0
    try:
        player.start()
        begun = clock()
        while steps < TRY_STEPS and not player.problems and clock() - begun <= TRY_BUDGET_S:
            player.step(TRY_DT, inputs=user.at(steps * TRY_DT, player.awaited))
            steps += 1
        faults = list(player.problems)
        if not faults and steps < TRY_STEPS / 2:
            faults.append(
                f"update is too slow: it ran {steps} time(s) in {TRY_BUDGET_S:g} s. It is called for each "
                "step, and Omniverse stands still meanwhile, so it must not wait or compute for long"
            )
        written, printed = {one: _value_at(stage, one) for one in player.changed()}, player.printed()
    finally:
        player.stop()
    faults.extend(fault for fault in player.problems if fault not in faults)  # those of its stop()
    # Many programs write in each step what is there already, until something happens.
    changed = tuple(one for one, value in written.items() if value != _value_at(stage, one))
    return ProgramTrial("; ".join(faults), changed, printed, user.described())


def _value_at(stage: Usd.Stage, path: str) -> object:
    attribute = stage.GetAttributeAtPath(path)
    return attribute.Get() if attribute else None


# --------------------------------------------------------------------------- what moved

MAX_WATCHED = 60
"""The most objects that a ``Watcher`` looks at in each step."""
_MAX_PLACES = 20_000  # objects whose first place a ``Watcher`` keeps for a program
_MOVED = 1e-3  # of the size of the object, or of what it measures without one
_NOISE = 1e-6  # of its place: the simulation counts with 32 bits
_TURNED_DEG = 0.5
_SCALED = 1e-3
_ALL_ROUND_DEG = 350.0


@dataclass(slots=True)
class _Seen:
    prim: Usd.Prim
    first: Vec3
    first_turn: Gf.Rotation
    first_scale: Vec3
    still: float  # nearer to its first place than this, it did not move
    last: Vec3
    last_turn: Gf.Rotation
    last_scale: Vec3
    farthest: float = 0.0
    looks_away: int = 0  # one after another, in which it was clearly away from its first place
    jumps: int = 0  # how often it was there only for a moment
    most_turned: float = 0.0
    turned_in_all: float = 0.0
    most_scaled: float = 0.0


@dataclass(slots=True)
class _Keyed:
    """An attribute with keys that is not a part of a transform: a color, a size, a light."""

    attribute: Usd.Attribute
    path: str  # also when its prim is gone
    first: object
    changed: bool = False


class Watcher:
    """Looks at the objects that can move, from the start of the scene, and says which ones did.

    They are the bodies, what has keys for its transform, and what reacts. What a program moves is only known
    once it did (``_moved_by_logic``), so for a scene with one the first place of every object is kept. The
    other values that have keys are looked at too: a lamp that only changes its color does work.
    """

    def __init__(self, stage: Usd.Stage, pose_of: PoseOf = _nowhere, time_code: float | None = None) -> None:
        """``time_code``: where the stage is, if it plays already."""
        self._stage = stage
        self._places = _Places(stage, pose_of)
        if time_code is not None:
            self._places.time = Usd.TimeCode(time_code)
        self._seen: dict[Sdf.Path, _Seen] = {}
        self._left_out: set[Sdf.Path] = set()
        self._first_poses: dict[Sdf.Path, Gf.Matrix4d] = {}
        reactions, _ = reactions_in(stage)
        for prim in (*moving_prims(stage), *(reaction.target for reaction in reactions)):
            self._note(prim)
        others = itertools.islice(_other_keys(stage), MAX_WATCHED)
        self._keyed = [_Keyed(one, str(one.GetPath()), one.Get(self._places.time)) for one in others]
        self._has_programs = bool(programs_in(stage))
        if self._has_programs:
            cache = UsdGeom.XformCache(self._places.time)
            for prim in itertools.islice(filter(UsdGeom.Xformable, stage.Traverse()), _MAX_PLACES):
                self._first_poses[prim.GetPath()] = cache.GetLocalToWorldTransform(prim)

    @property
    def left_out(self) -> int:
        """How many objects can move or did, and were too many to look at."""
        return len(self._left_out)

    def _note(self, prim: Usd.Prim) -> None:
        path, places = prim.GetPath(), self._places
        if path in self._seen or not UsdGeom.Xformable(prim):
            return
        if len(self._seen) >= MAX_WATCHED:
            self._left_out.add(path)
            return
        first, turn, scale = places.center(prim), places.turn(prim), places.scale(prim)
        still = max(_MOVED * (size_of(prim, places.time) or 1.0), _NOISE * max(map(abs, first)))
        seen = _Seen(prim, first, turn, scale, still, first, turn, scale)
        pose = self._first_poses.get(path)
        if pose is not None:
            seen.first, seen.first_turn = places.first_center(prim, pose), _rigid(pose).ExtractRotation()
            seen.first_scale = scale_of(pose)
        self._seen[path] = seen

    def look(self, time_code: float) -> None:
        """Take the places of now."""
        places = self._places
        places.time = Usd.TimeCode(time_code)
        if self._has_programs:
            for path in _moved_by_logic(self._stage):
                if path not in self._seen and (prim := self._stage.GetPrimAtPath(path)):
                    self._note(prim)
        for keyed in self._keyed:
            if not keyed.changed and keyed.attribute:
                keyed.changed = keyed.attribute.Get(places.time) != keyed.first
        for path, seen in self._seen.items():
            if not seen.prim:  # a program can take a prim away and bring it back
                seen.prim = self._stage.GetPrimAtPath(path)
                if not seen.prim:
                    continue
            turn = places.turn(seen.prim)
            seen.turned_in_all += _angle(seen.last_turn, turn)
            seen.last, seen.last_turn = places.center(seen.prim), turn
            seen.last_scale = places.scale(seen.prim)
            self._note_jump(seen)
            seen.most_turned = max(seen.most_turned, _angle(seen.first_turn, turn))
            seen.most_scaled = max(seen.most_scaled, math.dist(seen.first_scale, seen.last_scale))

    def _note_jump(self, seen: _Seen) -> None:
        away = math.dist(seen.first, seen.last)
        seen.farthest = max(seen.farthest, away)
        if away > _CLEARLY * seen.still:
            seen.looks_away += 1
        else:
            seen.jumps += 0 < seen.looks_away <= _A_MOMENT
            seen.looks_away = 0

    def report(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """The lines of what moved or changed by its keys, and the paths of what did not move."""
        moved = [f"{keyed.path} changed with its keys" for keyed in self._keyed if keyed.changed]
        still: list[str] = []
        for path, seen in self._seen.items():
            parts = [part for part in (_move_text(seen), _turn_text(seen), _scale_text(seen)) if part]
            if parts:
                moved.append(f"{path} {', '.join(parts)}")
            else:
                still.append(str(path))
        return tuple(moved), tuple(still)


_BACK = 0.1  # of the farthest that it was: nearer to the start than this, it came back
_CLEARLY = 50  # times what counts as still
_A_MOMENT = 2  # looks: nothing that a user wants to see is that short
_FLICKERS = 3


def _move_text(seen: _Seen) -> str:
    if seen.farthest <= seen.still:
        return ""
    if seen.jumps >= _FLICKERS:
        return (
            f"FLICKERS: it jumped {seen.farthest:.3g} away from {_numbers(seen.first)} and back {seen.jumps} "
            "times. A program must not measure to what it moves itself"
        )
    if math.dist(seen.first, seen.last) < _BACK * seen.farthest:
        return f"moved {seen.farthest:.3g} away from {_numbers(seen.first)} and came back"
    return f"moved from {_numbers(seen.first)} to {_numbers(seen.last)}"


def _turn_text(seen: _Seen) -> str:
    if seen.most_turned <= _TURNED_DEG:
        return ""
    now = _angle(seen.first_turn, seen.last_turn)
    # What goes all the way round passes the half turn. What swings can turn as much in all, but does not.
    if seen.most_turned > _HALF_TURN_DEG and seen.turned_in_all > _ALL_ROUND_DEG:
        return f"turned {seen.turned_in_all:.3g} degrees in all"
    if now < _BACK * seen.most_turned:
        return f"turned {seen.most_turned:.3g} degrees and back"
    return f"turned {now:.3g} degrees"


_HALF_TURN_DEG = 170.0


def _scale_text(seen: _Seen) -> str:
    if seen.most_scaled <= _SCALED * max(seen.first_scale):
        return ""
    if math.dist(seen.first_scale, seen.last_scale) < _BACK * seen.most_scaled:
        return "changed its scale and back"
    return f"changed its scale from {_numbers(seen.first_scale)} to {_numbers(seen.last_scale)}"


def _angle(first: Gf.Rotation, second: Gf.Rotation) -> float:
    """How many degrees apart two rotations are, from 0 to 180."""
    angle = abs(float((first.GetInverse() * second).GetAngle())) % 360
    return min(angle, 360 - angle)


def _other_keys(stage: Usd.Stage) -> Iterator[Usd.Attribute]:
    """The attributes with keys that are not a part of a transform."""
    if not has_keys(stage):
        return
    for prim in stage.Traverse():
        for attribute, _ in keyed_attributes(prim):
            if not str(attribute.GetName()).startswith(TRANSFORM_PREFIX):
                yield attribute


def _moved_by_logic(stage: Usd.Stage) -> list[Sdf.Path]:
    """The prims whose transform the logic of the scene has changed, in the layer of its ``ScenePlayer``."""
    found: dict[Sdf.Path, None] = {}

    def note(path: Sdf.Path) -> None:
        if path.IsPropertyPath() and path.name.startswith(TRANSFORM_PREFIX):
            found[path.GetPrimPath()] = None

    for identifier in stage.GetSessionLayer().subLayerPaths:
        layer = Sdf.Layer.Find(identifier)
        if layer and layer.anonymous and layer.GetDisplayName() == _LAYER_NAME:
            layer.Traverse(Sdf.Path.absoluteRootPath, note)
    return list(found)


def _numbers(place: Vec3) -> str:
    return "(" + ", ".join(f"{round(number, 9) + 0.0:.4g}" for number in place) + ")"
