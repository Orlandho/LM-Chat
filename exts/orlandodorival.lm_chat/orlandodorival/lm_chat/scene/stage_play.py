# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Plays a stage without Omniverse, for ``play_scene`` in the command line and in the evaluations.

Keys, reactions and approved programs run as in Omniverse, in the same ``ScenePlayer``. Nothing simulates
physics here, and the report says so. The time does not pass: each step is computed after the one before. So
nobody can press a key meanwhile, and a ``Rehearsal`` does it.

Pure pxr: no omni imports.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

from pxr import Usd

from ..domain.errors import SceneUnsupportedError
from ..domain.scene import PlayAction, PlayReport
from .play_inputs import Rehearsal
from .programs import ApprovedPrograms
from .scene_player import ScenePlayer, Watcher
from .usd_motion import needs_physics

STEPS_PER_SECOND = 30
NO_PHYSICS = (
    "physics does not run here: what falls, collides or hangs on a joint moves only in Omniverse. Keys, "
    "reactions and programs did run"
)


class StagePlay:
    """The ``ScenePlay`` of a host without Omniverse. ``stage`` returns the ``Usd.Stage`` of now."""

    def __init__(
        self,
        stage: Callable[[], object],
        approved: ApprovedPrograms | None = None,
        why_not_approved: str = "the user has not approved its code",
    ) -> None:
        self.approved = approved or ApprovedPrograms()
        """The programs that may run."""
        self._stage = stage
        self._why_not_approved = why_not_approved

    def notes(self) -> tuple[str, ...]:
        """See ``ScenePlay.notes``."""
        return ()

    def why_always_ask(self) -> str:
        """See ``ScenePlay.why_always_ask``."""
        return ""

    async def control(self, action: PlayAction, *, loop: bool | None = None) -> tuple[str, tuple[str, ...]]:
        """See ``ScenePlay.control``: nobody sees a scene that goes on playing here."""
        raise SceneUnsupportedError(
            f"nothing plays here for the user to see, so {action} works only in Omniverse. The action test "
            "does work: it shows what moves"
        )

    async def play(self, seconds: float) -> PlayReport:
        """See ``ScenePlay.play``."""
        stage = cast("Usd.Stage", self._stage())
        player, watcher = ScenePlayer(stage, may_run=self.approved.covers), Watcher(stage)
        start, rate = stage.GetStartTimeCode(), stage.GetTimeCodesPerSecond()
        steps, user = round(seconds * STEPS_PER_SECOND), Rehearsal(seconds)
        try:
            player.start()
            for step in range(1, steps + 1):
                code = start + step / STEPS_PER_SECOND * rate
                player.step(1 / STEPS_PER_SECOND, code, user.at(step / STEPS_PER_SECOND, player.awaited))
                watcher.look(code)
            changed, waiting = player.changed(), player.never_started()
        finally:
            player.stop()
        problems = [*player.problems, *waiting]
        problems += [
            f"{program.path} did not run: {self._why_not_approved}" for program in player.not_approved
        ]
        if needs_physics(stage):
            problems.append(NO_PHYSICS)
        if watcher.left_out:
            problems.append(f"{watcher.left_out} more object(s) can move, and nothing looked at them")
        moved, still = watcher.report()
        others = tuple(path for path in changed if ".xformOp" not in path)
        return PlayReport(steps / STEPS_PER_SECOND, moved, still, others, tuple(problems), user.described())
