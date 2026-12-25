# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``play_scene``: play the scene for some seconds and say what moved (LMCHAT-144).

A model cannot see the scene, and a small one says that it works when it does not. This tool lets it look: it
plays the scene, as the user does with Play, and returns which objects moved, from where to where, which did
not, and which logic failed. Then it stops, so the scene is again as it was.

It is a WRITE tool although nothing stays changed: Play can run what a scene file brought with it, so the user
decides. A program that they did not approve does not run because of it.

Owner: work piece (c), agent and tools.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Protocol

from ..domain.errors import (
    SceneUnavailableError,
    SceneUnsupportedError,
    ToolArgumentError,
    ToolExecutionError,
)
from ..domain.scene import PlayReport
from ..domain.tools import ToolEffect, ToolSpec
from ..domain.values import JsonObject
from .base import Tool
from .scene_ops import PLAY_TOOL, check_keys, clean_fault, json_escaped

DEFAULT_SECONDS = 5.0
MAX_SECONDS = 30.0
_MAX_SHOWN = 40
_MAX_PROBLEMS = 20

_SCHEMA: JsonObject = {
    "type": "object",
    "properties": {
        "seconds": {
            "type": "number",
            "minimum": 1,
            "maximum": MAX_SECONDS,
            "description": f"Default {DEFAULT_SECONDS:g}.",
        }
    },
    "additionalProperties": False,
}


class ScenePlay(Protocol):
    """Plays the open scene, where the host can."""

    def notes(self) -> tuple[str, ...]:
        """What else playing the scene now would do, in sentences for the user who approves it."""
        ...

    async def play(self, seconds: float) -> PlayReport:
        """Play the scene from its start for ``seconds``, stop it, and say what happened.

        A scene that plays already is only looked at, and goes on.

        Raises:
            SceneUnavailableError: no stage is open.
            SceneUnsupportedError: this host cannot play it.
        """
        ...


class PlaySceneTool(Tool):
    """WRITE tool ``play_scene`` with an optional number of seconds."""

    def __init__(self, play: ScenePlay) -> None:
        self._play = play
        self._spec = ToolSpec(
            PLAY_TOOL,
            "Play the scene for some seconds, stop it, and return which objects moved and which did not. Use "
            "it after you make something move, before you tell the user that it works. Stop puts everything "
            "back.",
            json.dumps(_SCHEMA, separators=(",", ":")),
            ToolEffect.WRITE,
            on_stage=True,
        )

    @property
    def spec(self) -> ToolSpec:
        """See ``Tool.spec``."""
        return self._spec

    def preview(self, arguments: JsonObject) -> str:
        """See ``Tool.preview``."""
        seconds = _seconds(arguments)
        text = f"Play the scene for {seconds:g} seconds and stop it. Then everything is back as it is now."
        return "\n".join([text, *self._play.notes()])

    async def run(self, arguments: JsonObject) -> str:
        """See ``Tool.run``. It waits while the scene plays."""
        seconds = _seconds(arguments)
        try:
            return play_text(await self._play.play(seconds))
        except SceneUnavailableError as exc:
            raise ToolExecutionError(clean_fault(f"no USD stage is available: {exc}")) from exc
        except SceneUnsupportedError as exc:
            raise ToolExecutionError(clean_fault(str(exc))) from exc


def _seconds(arguments: JsonObject) -> float:
    check_keys(arguments, frozenset({"seconds"}), PLAY_TOOL)
    value = arguments.get("seconds")
    if value is None:
        return DEFAULT_SECONDS
    if isinstance(value, bool) or not isinstance(value, int | float) or not 1 <= value <= MAX_SECONDS:
        raise ToolArgumentError(f"{PLAY_TOOL}: 'seconds' must be a number from 1 to {MAX_SECONDS:g}")
    return float(value)


def play_text(report: PlayReport) -> str:
    """What happened, for the model. The problems come first: a long result is cut at its end.

    A problem can quote a scene file that comes from anybody, and the model reads this result as trusted. So
    each one is cleaned and cut, as a fault (``clean_fault``), and only the first ones are there.
    """
    lines = [f"the scene played for {report.seconds:.3g} s."]
    lines.extend(f"PROBLEM: {clean_fault(problem)}" for problem in report.problems[:_MAX_PROBLEMS])
    if len(report.problems) > _MAX_PROBLEMS:
        lines.append(f"PROBLEM: and {len(report.problems) - _MAX_PROBLEMS} more")
    if report.moved:
        lines.append("moved:")
        lines.extend(f"- {line}" for line in _cut(report.moved))
    else:
        lines.append("NOTHING MOVED.")
    if report.still:
        lines.append("did not move: " + ", ".join(_cut(report.still)))
    if report.changed:
        lines.append("its logic also changed: " + ", ".join(_cut(report.changed)))
    return "\n".join(lines)


def _cut(lines: Sequence[str]) -> list[str]:
    shown = [json_escaped(line) for line in lines[:_MAX_SHOWN]]
    more = len(lines) - _MAX_SHOWN
    return [*shown, f"and {more} more"] if more > 0 else shown
