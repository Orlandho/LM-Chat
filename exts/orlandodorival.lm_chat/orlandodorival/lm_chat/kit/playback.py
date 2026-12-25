# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Kit's timeline and physics engine for ``_playback.Playback``, and the task that calls it for each frame.

A frame is what ``next_update_async`` waits for, in every version of Kit. The events of the timeline are not
used: their names and their way to subscribe change between versions.

The physics engine is the extension ``omni.physx``. An app can have it on disk and not turned on. Since Kit
107, ``omni.physx.stageupdate`` is what runs it with the timeline. ``turn_on`` turns on what is on disk, for
as long as Kit runs, and installs nothing.

A body that the simulation moves is asked from ``omni.physx``, because it may not write each step to USD.
"""

from __future__ import annotations

import asyncio
import importlib
import logging
from collections.abc import Awaitable, Callable
from typing import Any, cast

import omni
import omni.kit.app
import omni.usd

from ..agent.approval import ApprovalGate
from ..scene.scene_player import PoseOf, rigid_pose
from ._playback import ENGINE_NAME, Engine, Playback, PlayState, Simulation, Timeline
from .scene_gateway import KitSceneGateway

_LOG = logging.getLogger(__name__)
_STEPPER = "omni.physx.stageupdate"


class KitTimeline(Timeline):
    """The timeline of the app."""

    def __init__(self) -> None:
        self._timeline: Any = importlib.import_module("omni.timeline").get_timeline_interface()

    def state(self) -> PlayState:
        """See ``Timeline.state``."""
        if self._timeline.is_playing():
            return PlayState.PLAYING
        return PlayState.STOPPED if self._timeline.is_stopped() else PlayState.PAUSED

    def seconds(self) -> float:
        """See ``Timeline.seconds``."""
        return float(self._timeline.get_current_time())

    def play(self) -> None:
        """See ``Timeline.play``."""
        self._timeline.play()

    def stop(self) -> None:
        """See ``Timeline.stop``."""
        self._timeline.stop()

    def hold_end(self, seconds: float) -> Callable[[], None]:
        """See ``Timeline.hold_end``."""
        timeline = self._timeline
        end, looping = float(timeline.get_end_time()), bool(timeline.is_looping())
        needed = float(timeline.get_start_time()) + seconds
        if end < needed:
            timeline.set_end_time(needed)
        timeline.set_looping(False)

        def put_back() -> None:
            timeline.set_looping(looping)
            if end < needed:
                timeline.set_end_time(end)

        return put_back

    def next_frame(self) -> Awaitable[None]:
        """See ``Timeline.next_frame``."""
        return cast("Awaitable[None]", omni.kit.app.get_app().next_update_async())


class KitSimulation(Simulation):
    """``omni.physx``, if this Omniverse has it."""

    def __init__(self) -> None:
        self._manager: Any = omni.kit.app.get_app().get_extension_manager()
        self._interface: Any = None

    def engine(self) -> Engine:
        """See ``Simulation.engine``."""
        if self._is_on(ENGINE_NAME) and (self._is_on(_STEPPER) or not self._is_on_disk(_STEPPER)):
            return Engine.ON
        return Engine.OFF if self._is_on(ENGINE_NAME) or self._is_on_disk(ENGINE_NAME) else Engine.MISSING

    def turn_on(self) -> bool:
        """See ``Simulation.turn_on``."""
        for name in (ENGINE_NAME, _STEPPER):
            if self._is_on(name) or not self._is_on_disk(name):
                continue
            try:
                self._manager.set_extension_enabled_immediate(name, True)
            except Exception:
                _LOG.warning("LM Chat could not turn on %s", name, exc_info=True)
        return self.engine() is Engine.ON

    @property
    def pose_of(self) -> PoseOf:
        """See ``Simulation.pose_of``."""
        return self._pose_of

    def _pose_of(self, prim: object) -> object:
        interface = self._physx()
        if interface is None:
            return None
        found = interface.get_rigidbody_transformation(str(cast("Any", prim).GetPath()))
        if not found or not found.get("ret_val"):
            return None
        x, y, z = (float(found["position"][index]) for index in range(3))
        a, b, c, w = (float(found["rotation"][index]) for index in range(4))
        return rigid_pose((x, y, z), (a, b, c, w))

    def _physx(self) -> Any:  # noqa: ANN401 - omni has no stubs
        if self._interface is None and self._is_on(ENGINE_NAME):
            try:
                self._interface = importlib.import_module(ENGINE_NAME).get_physx_interface()
            except Exception:
                _LOG.warning("LM Chat cannot ask %s where its bodies are", ENGINE_NAME, exc_info=True)
        return self._interface

    def _is_on(self, name: str) -> bool:
        return bool(self._manager.is_extension_enabled(name))

    def _is_on_disk(self, name: str) -> bool:
        return any(str(found.get("name")) == name for found in self._manager.get_extensions())


class PlaybackController:
    """Owns the ``Playback`` of the extension, and calls it for each frame until ``close``."""

    def __init__(
        self,
        *,
        gate: ApprovalGate | None,
        may_use_python: Callable[[], bool],
        notify: Callable[[str], None],
    ) -> None:
        self._timeline = KitTimeline()
        self.playback = Playback(
            self._timeline,
            KitSimulation(),
            stage=lambda: cast("object", omni.usd.get_context().get_stage()),
            stage_key=KitSceneGateway().stage_key,
            gate=gate,
            may_use_python=may_use_python,
            notify=notify,
            names={"omni": omni},
        )
        self._task: asyncio.Task[None] | None = asyncio.ensure_future(self._run())

    async def _run(self) -> None:
        while True:
            await self._timeline.next_frame()
            self.playback.tick()

    def close(self) -> None:
        """Stop, and put back what the logic of the scene changed. Idempotent."""
        if self._task is not None:
            self._task.cancel()
            self._task = None
            self.playback.close()


def make_playback(
    *,
    gate: ApprovalGate | None,
    may_use_python: Callable[[], bool],
    notify: Callable[[str], None],
) -> PlaybackController | None:
    """The playback of this app, or None, which the log explains, where Kit has no timeline."""
    try:
        return PlaybackController(gate=gate, may_use_python=may_use_python, notify=notify)
    except Exception:  # an app without omni.timeline, or a version with another one
        _LOG.warning("LM Chat cannot run the logic of a scene here: Kit has no timeline", exc_info=True)
        return None
