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
- What cannot run is said in the chat, once for each time that the scene plays.

``play`` is what the tool ``play_scene`` does: it presses Play and Stop itself, and says what moved.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from enum import Enum, auto
from typing import TYPE_CHECKING, Protocol

from ..agent.approval import ApprovalDecision, ApprovalGate, ApprovalRequest
from ..domain.errors import SceneUnavailableError
from ..domain.scene import PlayReport
from ..domain.tools import ToolEffect
from ..scene.programs import ApprovedPrograms, Program
from ..tools.play_scene import ScenePlay
from ..tools.scene_ops import RUN_PROGRAM
from ..tools.scene_script import program_preview

if TYPE_CHECKING:  # what imports pxr is loaded when the first scene plays
    from ..scene.scene_player import PoseOf, ScenePlayer, Watcher

_LOG = logging.getLogger(__name__)
_SLOW = 4.0  # a scene can play slower than the clock. After this many times the seconds, the look ends.
_START_FRAMES = 30  # how many frames Kit may take to start or to stop the timeline
_NO_PROGRAMS = "This scene has a program that did not run: {why}."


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
    """The timeline of Kit. All calls happen on the main thread."""

    def state(self) -> PlayState:
        """What it does now."""
        ...

    def seconds(self) -> float:
        """Where it is, from the time code 0 of the stage."""
        ...

    def play(self) -> None:
        """Press Play."""
        ...

    def stop(self) -> None:
        """Press Stop."""
        ...

    def hold_end(self, seconds: float) -> Callable[[], None]:
        """Do not come to the end, or start again, before ``seconds``. Returns what puts that back."""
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

    @property
    def pose_of(self) -> PoseOf:
        """See ``scene.scene_player.PoseOf``."""
        ...


ENGINE_NAME = "omni.physx"
_TURNS_ON = (
    f"It also turns on the physics engine of this Omniverse ({ENGINE_NAME}), which is off now, until "
    "Omniverse closes."
)
_ENGINE_OFF = (
    f"This scene has physics, and the physics engine of this Omniverse ({ENGINE_NAME}) is off, so nothing "
    "falls. Ask the AI to play the scene, which turns it on, or turn it on in the menu Window > Extensions."
)
_ENGINE_MISSING = (
    f"this Omniverse has no physics engine ({ENGINE_NAME}), so nothing falls, collides or turns on a joint. "
    "Keys, reactions and programs do run"
)


class Playback(ScenePlay):
    """See the module docstring.

    ``gate`` None: there is nobody to ask. ``notify`` says something in the chat.
    """

    def __init__(
        self,
        timeline: Timeline,
        simulation: Simulation,
        *,
        stage: Callable[[], object],
        stage_key: Callable[[], object],
        gate: ApprovalGate | None,
        may_use_python: Callable[[], bool],
        notify: Callable[[str], None],
        names: Mapping[str, object] | None = None,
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
        self._may_use_python = may_use_python
        self._notify = notify
        self._names = names
        self._clock = clock
        self._player: ScenePlayer | None = None
        self._key: object = None  # of the stage that the player is for
        self._last = 0.0
        self._said = 0  # how many of the player's problems the user knows
        self._refused: set[str] = set()  # the digests that the user said no to, on this stage
        self._refused_on: object = None
        self._asking: asyncio.Task[None] | None = None
        self._numbers = itertools.count(1)
        self._watched = False  # ``play`` runs, and tells the model what did not run

    # ------------------------------------------------------------------ each frame

    def tick(self) -> None:
        """A frame was drawn. Never raises: an error stops the logic of the scene, and not the frames."""
        try:
            self._tick()
        except Exception:
            _LOG.exception("LM Chat stopped the logic of the scene")
            player, self._player = self._player, None
            if player is not None:
                _put_back(player)

    def _tick(self) -> None:
        state = self._timeline.state()
        if state is PlayState.STOPPED:
            self.end()
            return
        if self._player is not None and self._key != self._stage_key():
            self.end()  # another stage is open. This one is gone or going, and nobody sees it
        if state is PlayState.PAUSED:
            return
        now = self._timeline.seconds()
        if self._player is None:
            self._begin(now)
            return
        dt, self._last = now - self._last, now
        if dt < 0:  # it came to its end and started again
            dt = 0.0
        if dt and self._player.has_work:
            self._player.step(dt)
            self._say_problems()

    def _begin(self, now: float) -> None:
        from ..scene.scene_player import ScenePlayer  # noqa: PLC0415 - see the top

        stage = self._stage()
        if stage is None:
            return
        python = self._may_use_python()
        player = ScenePlayer(
            stage,
            may_run=lambda program: python and self.approved.covers(program),
            pose_of=self._simulation.pose_of,
            names=self._names,
        )
        self._player, self._key, self._last, self._said = player, self._stage_key(), now, 0
        if player.has_work:
            player.start()
        self._say_problems()
        if player.not_approved:
            self._ask_about(player.not_approved, python=python)
        if not self._watched and self._simulation.engine() is not Engine.ON and _needs_physics(stage):
            missing = self._simulation.engine() is Engine.MISSING
            self._notify(f"In this scene, {_ENGINE_MISSING}." if missing else _ENGINE_OFF)

    def end(self) -> None:
        """The scene stopped, or it closes: put everything back."""
        player, self._player = self._player, None
        if player is not None:
            _put_back(player)

    def close(self) -> None:
        """The extension closes. Nothing is asked or run any more."""
        if self._asking is not None:
            self._asking.cancel()
            self._asking = None
        self.end()

    def _say_problems(self) -> None:
        player = self._player
        if player is None or self._watched:
            return
        for problem in player.problems[self._said :]:
            self._notify(f"In this scene, {problem}")
        self._said = len(player.problems)

    # ------------------------------------------------------------------ a program that came with the scene

    def _ask_about(self, programs: Sequence[Program], *, python: bool) -> None:
        if self._refused_on != self._key:
            self._refused, self._refused_on = set(), self._key
        waiting = [program for program in programs if program.digest not in self._refused]
        if not waiting or (self._asking is not None and not self._asking.done()):
            return
        if not python:
            self._refused.update(program.digest for program in waiting)
            self._notify(_NO_PROGRAMS.format(why="Python is off in the settings of LM Chat"))
        elif self._gate is None:
            self._refused.update(program.digest for program in waiting)
            self._notify(_NO_PROGRAMS.format(why="there is no window in which the user could approve it"))
        else:
            self._asking = asyncio.ensure_future(self._ask(self._gate, waiting, self._key))

    async def _ask(self, gate: ApprovalGate, programs: Sequence[Program], key: object) -> None:
        """Ask about each program. With a yes, the logic of the scene starts again, with it."""
        added = False
        for program in programs:
            request = ApprovalRequest(
                f"play-{next(self._numbers)}",
                RUN_PROGRAM,
                ToolEffect.EXTERNAL,
                program_preview(program.path, program.code),
                "{}",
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
            else:
                self._refused.add(program.digest)
        if added and key == self._key and self._player is not None:
            self.end()  # the next frame starts it again

    # ------------------------------------------------------------------ the tool play_scene

    def notes(self) -> tuple[str, ...]:
        """See ``ScenePlay.notes``."""
        stage = self._stage()
        off = stage is not None and self._simulation.engine() is Engine.OFF and _needs_physics(stage)
        return (_TURNS_ON,) if off else ()

    async def play(self, seconds: float) -> PlayReport:
        """See ``ScenePlay.play``."""
        from ..scene.scene_player import Watcher  # noqa: PLC0415 - see the top

        stage, key = self._stage(), self._stage_key()
        if stage is None:
            raise SceneUnavailableError("no stage is open")
        problems = self._ready_to_simulate(stage)
        was_playing = self._timeline.state() is PlayState.PLAYING
        put_back = self._timeline.hold_end(seconds + 1)
        self._watched = True
        try:
            if not was_playing:
                await self._until(PlayState.STOPPED, self._timeline.stop)
                self.end()
            watcher = Watcher(stage, self._simulation.pose_of)
            if not was_playing:
                await self._until(PlayState.PLAYING, self._timeline.play)
            played = await self._look(watcher, seconds, key)
            changed: tuple[str, ...] = ()
            if self._player is not None:
                problems.extend(self._player.problems)
                problems.extend(
                    f"{program.path} did not run: the user has not approved its code"
                    for program in self._player.not_approved
                )
                changed = self._player.changed()
        finally:
            if not was_playing:
                self._timeline.stop()
            put_back()
            self._watched = False
        if not was_playing:
            await self._until(PlayState.STOPPED, self._timeline.stop)
        if played < seconds / 2:
            problems.append(f"it played for {played:.3g} s only")
        moved, still = watcher.report()
        others = tuple(path for path in changed if ".xformOp" not in path)
        return PlayReport(played, moved, still, others, tuple(problems))

    def _ready_to_simulate(self, stage: object) -> list[str]:
        """Turn the engine on if the scene needs it, as ``notes`` told the user. Returns why it cannot run."""
        engine = self._simulation.engine()
        if engine is Engine.ON or not _needs_physics(stage):
            return []
        if engine is Engine.MISSING:
            return [_ENGINE_MISSING]
        return [] if self._simulation.turn_on() else [f"the physics engine ({ENGINE_NAME}) did not start"]

    async def _until(self, state: PlayState, press: Callable[[], None]) -> None:
        """Press the button, and wait until the timeline did it."""
        if self._timeline.state() is state:
            return
        press()
        for _ in range(_START_FRAMES):
            await self._timeline.next_frame()
            if self._timeline.state() is state:
                return

    async def _look(self, watcher: Watcher, seconds: float, key: object) -> float:
        """Look at the scene in each frame until it played for ``seconds``. Returns for how long it did."""
        played, last = 0.0, self._timeline.seconds()
        deadline = self._clock() + _SLOW * seconds
        while played < seconds and self._clock() < deadline:
            await self._timeline.next_frame()
            if self._timeline.state() is not PlayState.PLAYING or self._stage_key() != key:
                break  # the user pressed Stop, or opened another stage
            now = self._timeline.seconds()
            played, last = played + max(0.0, now - last), now
            watcher.look(now)
        return played


def _needs_physics(stage: object) -> bool:
    from ..scene.usd_motion import needs_physics  # noqa: PLC0415 - see the top

    return needs_physics(stage)


def _put_back(player: ScenePlayer) -> None:
    try:
        player.stop()
    except Exception:  # its stage can be closed already
        _LOG.debug("could not put the scene back", exc_info=True)
