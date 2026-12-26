# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Runs the logic of the open scene from Play to Stop, whoever pressed it (LMCHAT-143). No omni imports.

``playback.py`` gives it Kit's timeline and simulation. It calls ``tick`` for each frame that Kit draws. While
nothing plays that costs one question to the timeline.

- When the scene starts, ``ScenePlayer`` gets the reactions and the programs that it has. If there are none,
  nothing else happens until it stops.
- A program that the user has not approved since Omniverse started does not run: a scene can come from
  anybody. The user is asked about it, with its code, the first time that the scene plays. A no holds until
  another stage is opened. Without a window there is nobody to ask, so it does not run.
- With Python off in the settings no program runs, also one that was approved before.
- What cannot run is said in the chat, once for each time that the scene plays, and at most ``MAX_TOLD`` lines
  of it: a scene can have thousands of broken reactions.
- An error of LM Chat itself stops the logic until the scene stops. It does not come back in each frame.
- The logic gets the keys and the clicks of the user (``_play_input``).

``control`` and ``play`` are what the tool ``play_scene`` does. ``control`` presses one of the buttons.
``play`` presses Play and Stop itself, and says what moved. While it runs, a ``Rehearsal`` presses the keys
and clicks the objects that the logic waits for, because the user does not know when to. A scene
that is shorter than that starts again at its end, as it does for the user: physics goes on through that, and
only Stop resets it. To make it longer instead would write to the user's stage.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import logging
import sys
import time
from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence
from enum import Enum, auto
from typing import TYPE_CHECKING, Any, NoReturn, Protocol, cast

from ..agent.approval import ApprovalDecision, ApprovalGate, ApprovalRequest, DecidedBy
from ..domain.errors import SceneUnavailableError
from ..domain.scene import PlayAction, PlayReport
from ..domain.tools import ToolEffect
from ..scene.play_inputs import NOTHING, Awaited, PlayInputs, Rehearsal
from ..scene.programs import ApprovedPrograms, Program
from ..tools._text import one_line
from ..tools.play_scene import ScenePlay
from ..tools.scene_ops import RUN_PROGRAM
from ..tools.scene_script import program_preview

if TYPE_CHECKING:  # what imports pxr is loaded when the first scene plays
    from ..scene.scene_player import PoseOf, ScenePlayer, Watcher

_LOG = logging.getLogger(__name__)
_SLOW = 4.0  # a scene can play slower than the clock. After this many times the seconds, the look ends.
_LONGEST = 90.0  # and after this many seconds in any case: a tool has 120 of them (``AgentBudgets``)
_START_FRAMES = 30  # how many frames Kit may take to start or to stop the timeline
_SETTLE_FRAMES = 3  # how many an engine that was just turned on gets, to look at the stage that is open
MAX_TOLD = 10
"""How many problems the chat, or the model, hears about each time that the scene plays."""
_MAX_TOLD_CHARS = 400

_FAILED = (
    "an error of LM Chat itself, which is in the log of Omniverse, stopped the reactions and the programs. "
    "Stop the scene and play it again to try once more"
)
_ENDED_ITSELF = "a program called exit, which stopped the reactions and the programs"


class PlayState(Enum):
    """What the timeline does."""

    STOPPED = auto()
    PAUSED = auto()
    PLAYING = auto()


class Engine(Enum):
    """The simulation of physics in this Omniverse."""

    ON = auto()
    OFF = auto()
    """It is there and nobody turned it on."""
    MISSING = auto()


class Timeline(Protocol):
    """The timeline of Kit. All calls happen on the main thread.

    What it is asked to do counts from the next frame, as in Kit.
    """

    def state(self) -> PlayState:
        """What it does now."""
        ...

    def seconds(self) -> float:
        """Where it is, from the time code 0 of the stage."""
        ...

    def play(self) -> None:
        """Press Play."""
        ...

    def pause(self) -> None:
        """Press Pause."""
        ...

    def stop(self) -> None:
        """Press Stop."""
        ...

    def to_start(self) -> None:
        """Go to the start of the scene: the user can have moved to another moment of it."""
        ...

    def loops(self) -> bool:
        """Whether it starts again at the end of the scene, and does not stop there."""
        ...

    def set_loops(self, loops: bool, /) -> None:
        """Press the Loop button until it says ``loops``."""
        ...

    def next_frame(self) -> Awaitable[None]:
        """Wait until Kit has drawn another frame."""
        ...


class Simulation(Protocol):
    """The physics engine of Kit."""

    def engine(self) -> Engine:
        """Whether there is one, and whether it is on."""
        ...

    def turn_on(self) -> bool:
        """Turn it on until Omniverse closes. False if it did not start."""
        ...

    def is_running(self) -> bool:
        """Whether it moves the bodies of the scene now."""
        ...

    @property
    def pose_of(self) -> PoseOf:
        """See ``scene.scene_player.PoseOf``."""
        ...


class PlayInput(Protocol):
    """What the user presses and clicks (``_play_input.UserInput``)."""

    def begin(self) -> None:
        """The scene starts to play."""
        ...

    def now(self, awaited: Sequence[Awaited]) -> PlayInputs:
        """What the user does in this frame, of what the scene waits for."""
        ...


class NoInput(PlayInput):
    """Nobody presses anything."""

    def begin(self) -> None:
        """See ``PlayInput.begin``."""

    def now(self, awaited: Sequence[Awaited]) -> PlayInputs:
        """See ``PlayInput.now``."""
        return NOTHING


ENGINE_NAME = "omni.physx"
_TURNS_ON = (
    f"It also turns on the physics engine of this Omniverse ({ENGINE_NAME}), which is off now, until "
    "Omniverse closes. If the engine needs an extension that is not on this computer, Omniverse downloads it."
)
_ENGINE_REASON = f"turns on the physics engine of this Omniverse, the extension {ENGINE_NAME}"
_WAS_PAUSED = "The scene is paused now. It starts again from its beginning, and it is stopped afterwards."
_ENGINE_OFF = (
    f"this scene has physics, and the physics engine of this Omniverse ({ENGINE_NAME}) is off, so nothing "
    "falls. Ask the AI to play the scene, which turns it on, or turn it on in the menu Window > Extensions"
)
_ENGINE_MISSING = (
    f"this Omniverse has no physics engine ({ENGINE_NAME}), so nothing falls, collides or turns on a joint. "
    "Keys, reactions and programs do run"
)
_ENGINE_DID_NOT_START = f"the physics engine ({ENGINE_NAME}) did not start, so nothing falls or collides"
_ENGINE_DID_NOT_RUN = (
    f"the physics engine ({ENGINE_NAME}) is on and did not simulate this scene. If it was turned on just "
    "now, stop the scene and play it again, or save the scene and open it again"
)

_NOT_DONE = "The timeline of Omniverse did not do it."
_GOES_ON = "It goes on until the user or the action stop stops it. Stop it before you change the scene."
_ENDS = "It plays once and stops at its end: the timeline does not loop. Stop it before you change the scene."
_NOT_YET = "the user has not approved its code"
_REFUSED = "the user did not allow its code"
_NOBODY_TO_ASK = "there is no window in which the user could approve its code"
_BY_SETTING = {
    DecidedBy.SETTING_DENY_ALL: "the settings of LM Chat refuse all changes and code (stage_changes)",
    DecidedBy.SETTING_PYTHON_OFF: "Python is off in the settings of LM Chat",
}


# --------------------------------------------------------------------------- the end of a program


def _exit(status: object = None, /) -> NoReturn:
    """``sys.exit`` without what Kit's does: it closes Omniverse."""
    raise SystemExit(status)


EXIT_NAMES: dict[str, object] = {"exit": _exit, "quit": _exit}
"""For the names of a program."""


@contextlib.contextmanager
def contained_exit() -> Generator[None]:
    """While a program of the scene runs, ``sys.exit`` ends the program, and not Omniverse."""
    own, sys.exit = sys.exit, _exit
    try:
        yield
    finally:
        sys.exit = own


# --------------------------------------------------------------------------- the playback


class _Report:
    """What ``play`` and ``control`` tell the model about the stage ``key``. The chat does not hear it then.

    ``user`` does what the logic waits for, in place of the user. None: the user does it.
    """

    def __init__(self, key: object, problems: list[str], user: Rehearsal | None = None) -> None:
        self.key = key
        self.problems = problems
        self.user = user
        self.elapsed = 0.0  # seconds that the logic ran
        self.changed: dict[str, None] = {}  # the attributes that the logic wrote, each once
        self.never_started: tuple[str, ...] = ()
        self.simulated = False


class Playback(ScenePlay):
    """See the module docstring.

    ``gate`` None: there is nobody to ask. ``no_python`` says why no program may run now, and is empty if they
    may. ``notify`` says something in the chat.
    """

    def __init__(
        self,
        timeline: Timeline,
        simulation: Simulation,
        *,
        stage: Callable[[], object],
        stage_key: Callable[[], object],
        gate: ApprovalGate | None,
        no_python: Callable[[], str],
        notify: Callable[[str], None],
        names: Mapping[str, object] | None = None,
        inputs: PlayInput | None = None,
        approved: ApprovedPrograms | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.approved = approved or ApprovedPrograms()
        """The programs that may run. The tool ``add_scene_script`` adds those that the user approves."""
        self._timeline = timeline
        self._simulation = simulation
        self._stage = stage
        self._stage_key = stage_key
        self._gate = gate
        self._no_python = no_python
        self._notify = notify
        self._names = {**EXIT_NAMES, **(names or {})}
        self._input = inputs or NoInput()
        self._clock = clock
        self._player: ScenePlayer | None = None
        self._key: object = None  # of the stage that played last
        self._last = 0.0
        self._failed = False  # an error of our own ended the logic, until the scene stops
        self._told: list[str] = []  # the problems that the user, or the model, knows since the scene plays
        self._not_run: dict[str, str] = {}  # the programs of the scene that do not run, and why
        self._refused: set[str] = set()  # the digests that the user said no to, on this stage
        self._refused_on: object = None
        self._asking: asyncio.Task[None] | None = None
        self._asking_on: object = None
        self._numbers = itertools.count(1)
        self._report: _Report | None = None  # while ``play`` runs

    # ------------------------------------------------------------------ each frame

    def tick(self) -> None:
        """A frame was drawn. Never raises: an error stops the logic of the scene, and not the frames."""
        try:
            self._tick()
        except (Exception, SystemExit) as error:
            player, self._player = self._player, None
            if player is not None:
                _put_back(player)
            if self._failed:  # the log has it already: this can happen in each frame
                return
            self._failed = True
            if isinstance(error, SystemExit):  # a mistake of the program, and not an error of LM Chat
                _LOG.warning("LM Chat: %s", _ENDED_ITSELF)
            else:
                _LOG.exception("LM Chat stopped the logic of the scene")
            with contextlib.suppress(Exception):
                self._tell([_ENDED_ITSELF if isinstance(error, SystemExit) else _FAILED])

    def _tick(self) -> None:
        state = self._timeline.state()
        if state is PlayState.STOPPED:
            self.end()
            self._forget_this_play()
            return
        key = self._stage_key()
        if key != self._key:  # another stage is open. The one before is gone or going, and nobody sees it
            self.end()
            self._forget_this_play()
            self._key = key
        if state is PlayState.PAUSED or self._failed:
            return
        now = self._timeline.seconds()
        if self._player is None:
            self._begin(now)
            return
        dt, self._last = now - self._last, now
        if dt > 0 and self._player.has_work:  # it is less when the scene came to its end and started again
            inputs = self._inputs_of(self._player, dt)
            with contained_exit():
                self._player.step(dt, _time_code(self._stage(), now), inputs)
            self._tell(self._player.problems)

    def _inputs_of(self, player: ScenePlayer, dt: float) -> PlayInputs:
        report = self._watched
        if report is None or report.user is None:
            return self._input.now(player.awaited)
        report.elapsed += dt
        return report.user.at(report.elapsed, player.awaited)

    def _forget_this_play(self) -> None:
        self._failed = False
        self._told.clear()

    def _begin(self, now: float) -> None:
        from ..scene.scene_player import ScenePlayer  # noqa: PLC0415 - see the top

        stage = self._stage()
        if stage is None:
            return
        no_python = self._no_python()
        player = ScenePlayer(
            stage,
            may_run=lambda program: not no_python and self.approved.covers(program),
            pose_of=self._simulation.pose_of,
            names=self._names,
        )
        self._player, self._last = player, now
        if player.has_work:
            self._input.begin()
            with contained_exit():
                player.start()
        self._tell(player.problems)
        self._not_run = {}
        if player.not_approved:
            self._ask_about(player.not_approved, no_python)
        if self._watched is None and self._simulation.engine() is not Engine.ON and _needs_physics(stage):
            self._tell([_ENGINE_MISSING if self._simulation.engine() is Engine.MISSING else _ENGINE_OFF])

    def end(self) -> None:
        """The scene stopped, or it closes: put everything back."""
        self._note_changes()
        player, self._player = self._player, None
        if player is not None:
            _put_back(player)

    def close(self) -> None:
        """The extension closes. Nothing is asked or run any more."""
        if self._asking is not None:
            self._asking.cancel()
            self._asking = None
        self.end()

    @property
    def _watched(self) -> _Report | None:
        """The report of ``play``, if it is about the stage that plays now."""
        report = self._report
        return report if report is not None and report.key == self._key else None

    def _tell(self, problems: Sequence[str]) -> None:
        """Say each of ``problems`` once: to the model if ``play`` runs, and otherwise in the chat."""
        for problem in problems:
            if len(self._told) > MAX_TOLD:
                return
            if problem in self._told:
                continue
            self._told.append(problem)
            text = problem if len(self._told) <= MAX_TOLD else "there are more problems than these"
            if self._watched is not None:
                self._watched.problems.append(text)
            else:
                self._notify(f"In this scene, {_for_the_chat(text)}.")

    def _note_changes(self) -> None:
        """Keep what the logic changed for ``play``, before it is put back."""
        if self._watched is not None and self._player is not None:
            self._watched.changed.update(dict.fromkeys(self._player.changed()))
            self._watched.never_started = self._player.never_started()

    # ------------------------------------------------------------------ a program that came with the scene

    def _ask_about(self, programs: Sequence[Program], no_python: str) -> None:
        """Say why ``programs`` do not run, or ask about those that the user has not said no to."""
        if self._refused_on != self._key:
            self._refused, self._refused_on = set(), self._key
        waiting = [program for program in programs if program.digest not in self._refused]
        why = no_python or ("" if self._gate is not None else _NOBODY_TO_ASK)
        for program in programs:
            self._not_run[program.path] = why or (_NOT_YET if program in waiting else _REFUSED)
        if why:
            self._say_not_run()
        elif self._gate is not None and waiting:
            if self._asking is not None and not self._asking.done():
                if self._asking_on == self._key:
                    return
                self._asking.cancel()  # it is about a stage that is not open any more
            self._asking_on = self._key
            asking = self._ask(self._gate, waiting[:MAX_TOLD], self._key)
            self._asking = asyncio.ensure_future(asking)

    def _say_not_run(self) -> None:
        self._tell([f"{path} did not run: {why}" for path, why in self._not_run.items()])

    async def _ask(self, gate: ApprovalGate, programs: Sequence[Program], key: object) -> None:
        """Ask about each program. With a yes, the logic of the scene starts again, with it."""
        added = False
        for program in programs:
            decided: list[DecidedBy] = []
            request = ApprovalRequest(
                f"play-{next(self._numbers)}",
                RUN_PROGRAM,
                ToolEffect.EXTERNAL,
                program_preview(program.path, program.code),
                "{}",
                tell=decided.append,
                on_stage=True,
            )
            try:
                decision = await gate.request(request)
            except Exception:
                _LOG.exception("LM Chat could not ask about a program of the scene")
                return
            if decision is ApprovalDecision.APPROVED:
                self.approved.add(program.code)
                added = True
            elif key != self._key:
                return
            elif decision is ApprovalDecision.DENIED:
                self._refused.add(program.digest)
                self._not_run[program.path] = _REFUSED
            elif decided and (why := _BY_SETTING.get(decided[-1])):  # nobody was asked, so it is no answer
                self._not_run[program.path] = why
                self._say_not_run()
        if added and key == self._key and self._player is not None:
            self.end()  # the next frame starts it again

    # ------------------------------------------------------------------ the tool play_scene

    def notes(self) -> tuple[str, ...]:
        """See ``ScenePlay.notes``."""
        stage = self._stage()
        if stage is None:
            return ()
        paused = (_WAS_PAUSED,) if self._timeline.state() is PlayState.PAUSED else ()
        off = self._simulation.engine() is Engine.OFF and _needs_physics(stage)
        return (*paused, _TURNS_ON) if off else paused

    def why_always_ask(self) -> str:
        """See ``ScenePlay.why_always_ask``: an extension that starts is more than a change of the scene."""
        stage = self._stage()
        off = stage is not None and self._simulation.engine() is Engine.OFF and _needs_physics(stage)
        return _ENGINE_REASON if off else ""

    async def control(self, action: PlayAction, *, loop: bool | None = None) -> tuple[str, tuple[str, ...]]:
        """See ``ScenePlay.control``."""
        if self._stage() is None:
            raise SceneUnavailableError("no stage is open")
        state = self._timeline.state()
        if action is PlayAction.START:
            if loop is not None:
                self._timeline.set_loops(loop)
                await self._timeline.next_frame()  # the timeline says it from then on
            return await self._start(state)
        if action is PlayAction.STEP:
            return await self._step(state)
        if action is PlayAction.PAUSE:
            if state is PlayState.STOPPED:
                return "The scene does not play, so there is nothing to pause.", ()
            done = await self._until(PlayState.PAUSED, self._timeline.pause)
            return ("The scene is paused. It goes on with the action start." if done else _NOT_DONE), ()
        done = await self._until(PlayState.STOPPED, self._timeline.stop)
        await self._timeline.next_frame()  # the engine puts the bodies back in this one
        return ("The scene is stopped, and everything is back at its start." if done else _NOT_DONE), ()

    async def _start(self, state: PlayState) -> tuple[str, tuple[str, ...]]:
        """Press Play, and look for a moment at what its logic says."""
        stage, key = self._stage(), self._stage_key()
        if state is PlayState.PLAYING:
            return f"The scene plays already. {self._until_when()}", tuple(self._told)
        problems = await self._ready_to_simulate() if _needs_physics(stage) else []
        self._report = report = _Report(key, problems)
        try:
            if not await self._until(PlayState.PLAYING, self._timeline.play):
                return _NOT_DONE, tuple(problems)
            for _ in range(_SETTLE_FRAMES):
                await self._timeline.next_frame()
        finally:
            self._report = None
        self._add_not_run(report)
        return f"The scene plays now. {self._until_when()}", tuple(report.problems)

    async def _step(self, state: PlayState) -> tuple[str, tuple[str, ...]]:
        """Play until the time of the scene is another one, and pause: physics and the logic do a step too."""
        if state is PlayState.PLAYING and not await self._until(PlayState.PAUSED, self._timeline.pause):
            return _NOT_DONE, ()
        problems = await self._ready_to_simulate() if _needs_physics(self._stage()) else []
        before, self._report = self._timeline.seconds(), _Report(self._stage_key(), problems)
        report = self._report
        try:
            done = await self._until(PlayState.PLAYING, self._timeline.play)
            for _ in range(_START_FRAMES):
                if self._timeline.seconds() != before:
                    break
                await self._timeline.next_frame()
            done = await self._until(PlayState.PAUSED, self._timeline.pause) and done
        finally:
            self._report = None
        self._add_not_run(report)
        now = f"The scene played one frame, and is paused at {self._timeline.seconds():.3g} s."
        return now if done else _NOT_DONE, tuple(report.problems)

    def _until_when(self) -> str:
        return f"{_GOES_ON if self._timeline.loops() else _ENDS}{self._what_it_waits_for()}"

    def _what_it_waits_for(self) -> str:
        awaited = self._player.awaited if self._player is not None else ()
        return f" It waits for the user: {', '.join(map(str, awaited[:MAX_TOLD]))}." if awaited else ""

    def _add_not_run(self, report: _Report) -> None:
        """Say which programs do not run, if ``report`` is about the stage that is still open."""
        if self._key == report.key:
            not_run = [f"{path} did not run: {reason}" for path, reason in self._not_run.items()]
            report.problems.extend(one for one in not_run[:MAX_TOLD] if one not in report.problems)

    async def play(self, seconds: float) -> PlayReport:
        """See ``ScenePlay.play``."""
        from ..scene.scene_player import Watcher  # noqa: PLC0415 - see the top

        stage, key = self._stage(), self._stage_key()
        if stage is None:
            raise SceneUnavailableError("no stage is open")
        needs_physics = _needs_physics(stage)
        was_playing = self._timeline.state() is PlayState.PLAYING
        problems = await self._ready_to_simulate() if needs_physics else []
        report = _Report(key, problems, None if was_playing else Rehearsal(seconds))
        simulates = needs_physics and self._simulation.engine() is Engine.ON
        loops = self._timeline.loops()
        if not loops:
            self._timeline.set_loops(True)  # a scene that is shorter goes on at its end
        self._report = report
        try:
            if was_playing:
                report.problems.extend(problem for problem in self._told if problem != _ENGINE_OFF)
            else:
                await self._until(PlayState.STOPPED, self._timeline.stop)
                self.end()
                self._not_run = {}
                self._timeline.to_start()
            first = _time_code(stage, self._timeline.seconds()) if was_playing else None
            watcher = Watcher(stage, self._simulation.pose_of, first)
            if not was_playing:
                await self._until(PlayState.PLAYING, self._timeline.play)
            played, why = await self._look(watcher, report, seconds)
            self._note_changes()
        finally:
            if not was_playing:
                self._timeline.stop()
            if not loops:
                self._timeline.set_loops(False)
            self._report = None
        if not was_playing:
            await self._until(PlayState.STOPPED, self._timeline.stop)
            await self._timeline.next_frame()  # the engine puts the bodies back in this one
        problems = report.problems
        self._add_not_run(report)
        problems.extend(report.never_started[:MAX_TOLD])
        if simulates and played and not report.simulated:
            problems.append(_ENGINE_DID_NOT_RUN)
        if why:
            problems.append(f"it played for {played:.3g} s only: {why}")
        if watcher.left_out:
            problems.append(f"{watcher.left_out} more object(s) can move, and nothing looked at them")
        moved, still = watcher.report()
        others = tuple(path for path in report.changed if ".xformOp" not in path)
        pressed = report.user.described() if report.user is not None else ()
        return PlayReport(played, moved, still, others, tuple(problems), pressed)

    async def _ready_to_simulate(self) -> list[str]:
        """Turn the engine on if it is off, as ``notes`` told the user. Returns why it cannot run."""
        match self._simulation.engine():
            case Engine.ON:
                return []
            case Engine.MISSING:
                return [_ENGINE_MISSING]
            case Engine.OFF:
                if not self._simulation.turn_on():
                    return [_ENGINE_DID_NOT_START]
        for _ in range(_SETTLE_FRAMES):
            await self._timeline.next_frame()
        return []

    async def _until(self, state: PlayState, press: Callable[[], None]) -> bool:
        """Press the button, and wait until the timeline did it. False: it did not."""
        if self._timeline.state() is state:
            return True
        press()
        for _ in range(_START_FRAMES):
            await self._timeline.next_frame()
            if self._timeline.state() is state:
                return True
        return False

    async def _look(self, watcher: Watcher, report: _Report, seconds: float) -> tuple[float, str]:
        """Look at the scene in each frame until it played for ``seconds``.

        Returns for how long it did, and why if that is less.
        """
        played, last = 0.0, self._timeline.seconds()
        if self._timeline.state() is not PlayState.PLAYING:
            return played, "it did not start"
        deadline = self._clock() + min(_SLOW * seconds, _LONGEST)
        while played < seconds:
            if self._clock() >= deadline:
                return played, "it plays more slowly than the clock here"
            await self._timeline.next_frame()
            if self._stage_key() != report.key:
                return played, "another stage was opened, or the stage was closed"
            if self._timeline.state() is not PlayState.PLAYING:
                return played, "it was stopped or paused"
            now = self._timeline.seconds()
            played, last = played + max(0.0, now - last), now
            report.simulated = report.simulated or self._simulation.is_running()
            watcher.look(_time_code(self._stage(), now))
        return played, ""


def _for_the_chat(problem: str) -> str:
    """``problem`` on one line. It can quote a scene file that comes from anybody, and the chat says it."""
    text = one_line(problem)
    return text if len(text) <= _MAX_TOLD_CHARS else f"{text[:_MAX_TOLD_CHARS]}..."


def _time_code(stage: object, seconds: float) -> float:
    """The time code of ``stage`` at which the timeline is at ``seconds``."""
    return seconds * float(cast("Any", stage).GetTimeCodesPerSecond())


def _needs_physics(stage: object) -> bool:
    from ..scene.usd_motion import needs_physics  # noqa: PLC0415 - see the top

    return needs_physics(stage)


def _put_back(player: ScenePlayer) -> None:
    try:
        with contained_exit():
            player.stop()
    except (Exception, SystemExit):  # its stage can be closed already
        _LOG.debug("could not put the scene back", exc_info=True)
