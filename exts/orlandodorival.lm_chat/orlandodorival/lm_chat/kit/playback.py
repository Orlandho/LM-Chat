# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Kit's timeline and physics engine for ``_playback.Playback``, and the task that calls it for each frame.

A frame is what ``next_update_async`` waits for, in every version of Kit. The events of the timeline are not
used: their names and their way to subscribe change between versions.

The timeline (``omni.timeline``). What it is asked to do counts from the next frame. ``set_end_time`` writes
to the stage, so it is not used: ``set_looping`` does not. The physics engine: see ``_physx``.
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
from ._physx import ExtensionManager, PhysxInterface, PhysxSimulation
from ._playback import ENGINE_NAME, Playback, PlayState, Timeline
from .scene_gateway import KitSceneGateway

_LOG = logging.getLogger(__name__)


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

    def to_start(self) -> None:
        """See ``Timeline.to_start``."""
        self._timeline.set_current_time(self._timeline.get_start_time())

    def keep_playing(self) -> Callable[[], None]:
        """See ``Timeline.keep_playing``."""
        timeline = self._timeline
        if timeline.is_looping():
            return _nothing
        timeline.set_looping(True)
        return lambda: timeline.set_looping(False)

    def next_frame(self) -> Awaitable[None]:
        """See ``Timeline.next_frame``."""
        return cast("Awaitable[None]", omni.kit.app.get_app().next_update_async())


def _nothing() -> None:
    """There is nothing to put back."""


def physx_simulation() -> PhysxSimulation:
    """The physics engine of the app, on, off or missing."""
    return PhysxSimulation(
        cast("ExtensionManager", omni.kit.app.get_app().get_extension_manager()),
        lambda: cast("PhysxInterface", importlib.import_module(ENGINE_NAME).get_physx_interface()),
    )


class PlaybackController:
    """Owns the ``Playback`` of the extension, and calls it for each frame until ``close``."""

    def __init__(
        self,
        *,
        gate: ApprovalGate | None,
        no_python: Callable[[], str],
        notify: Callable[[str], None],
    ) -> None:
        self._timeline = KitTimeline()
        self.playback = Playback(
            self._timeline,
            physx_simulation(),
            stage=lambda: cast("object", omni.usd.get_context().get_stage()),
            stage_key=KitSceneGateway().stage_key,
            gate=gate,
            no_python=no_python,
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
    no_python: Callable[[], str],
    notify: Callable[[str], None],
) -> PlaybackController | None:
    """The playback of this app, or None, which the log explains, where Kit has no timeline."""
    try:
        return PlaybackController(gate=gate, no_python=no_python, notify=notify)
    except Exception:  # an app without omni.timeline, or a version with another one
        _LOG.warning("LM Chat cannot run the logic of a scene here: Kit has no timeline", exc_info=True)
        return None
