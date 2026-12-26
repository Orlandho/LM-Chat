# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``play_scene``: the buttons Play, Pause and Stop, and a look at what moves (LMCHAT-144).

A model cannot see the scene, and a small one says that it works when it does not. The action ``test`` lets it
look: it plays the scene, as the user does with Play, and returns which objects moved, from where to where,
which did not, and which logic failed. Then it stops, so the scene is again as it was. ``start``, ``pause``,
``step`` and ``stop`` are for a user who wants to watch: the scene goes on until somebody stops it.

It is a WRITE tool although nothing stays changed: Play can run what a scene file brought with it, so the user
decides. A program that they did not approve does not run because of it. If it has to turn the simulation on
too, it asks also a user who approved the changes in advance.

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
from ..domain.scene import PlayAction, PlayReport
from ..domain.tools import ToolEffect, ToolSpec
from ..domain.values import JsonObject
from .base import Tool
from .scene_ops import ACTION, MOTION_TOOL, PLAY_TOOL, check_keys, clean_fault, json_escaped

DEFAULT_SECONDS = 5.0
MAX_SECONDS = 30.0
_MAX_SHOWN = 40
_MAX_PROBLEMS = 20

_SCHEMA: JsonObject = {
    "type": "object",
    "properties": {
        ACTION: {
            "type": "string",
            "enum": [action.value for action in PlayAction],
            "description": f"Default {PlayAction.TEST}.",
        },
        "seconds": {
            "type": "number",
            "minimum": 1,
            "maximum": MAX_SECONDS,
            "description": f"Only for {PlayAction.TEST}. Default {DEFAULT_SECONDS:g}.",
        },
        "loop": {
            "type": "boolean",
            "description": f"Only for {PlayAction.START}: at the end of the scene, begin again.",
        },
    },
    "additionalProperties": False,
}


class ScenePlay(Protocol):
    """Plays the open scene, where the host can."""

    def notes(self) -> tuple[str, ...]:
        """What else playing the scene now would do, in sentences for the user who approves it."""
        ...

    def why_always_ask(self) -> str:
        """What ``Tool.must_ask`` says of playing the scene now."""
        ...

    async def play(self, seconds: float) -> PlayReport:
        """Play the scene from its start for ``seconds``, stop it, and say what happened.

        A scene that plays already is only looked at, and goes on.

        Raises:
            SceneUnavailableError: no stage is open.
            SceneUnsupportedError: this host cannot play it.
        """
        ...

    async def control(self, action: PlayAction, *, loop: bool | None = None) -> tuple[str, tuple[str, ...]]:
        """Press the button of ``action``, which is not ``TEST``.

        ``loop`` is for ``START``: whether the scene begins again at its end. None: as the host has it now.
        Returns what the scene does now, and why some of its logic does not run.

        Raises:
            SceneUnavailableError: no stage is open.
            SceneUnsupportedError: this host has no such button.
        """
        ...


_PREVIEWS = {
    PlayAction.START: "Play the scene. It goes on until somebody stops it.",
    PlayAction.PAUSE: "Pause the scene.",
    PlayAction.STEP: "Play one frame of the scene, and pause it.",
    PlayAction.STOP: "Stop the scene. What moved goes back to where it was.",
}


_LOOPS = (
    "Play the scene. It begins again at its end until somebody stops it. This turns the Loop button of the "
    "timeline on."
)
_ONCE = "Play the scene once. It stops at its end. This turns the Loop button of the timeline off."


class PlaySceneTool(Tool):
    """WRITE tool ``play_scene`` with an optional action, a number of seconds for ``test`` or a loop."""

    def __init__(self, play: ScenePlay) -> None:
        self._play = play
        self._spec = ToolSpec(
            PLAY_TOOL,
            f"Use the buttons of the timeline. {PlayAction.TEST}: play the scene for some seconds, stop "
            "it, and return which objects moved and which did not. Use it after you make something move, "
            f"before you tell the user that it works. {PlayAction.START}: play until {PlayAction.PAUSE} or "
            f"{PlayAction.STOP}, for the user to watch. {PlayAction.STEP}: play one frame and pause. "
            f"{PlayAction.STOP} puts everything back.",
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
        action, seconds, loop = _parse(arguments)
        if action is PlayAction.TEST:
            text = f"Play the scene for {seconds:g} seconds and stop it. Then it is again as it is now."
        elif loop is None:
            text = _PREVIEWS[action]
        else:
            text = _LOOPS if loop else _ONCE
        return "\n".join([text, *(self._play.notes() if _plays(action) else ())])

    def must_ask(self, arguments: JsonObject) -> str:
        """See ``Tool.must_ask``."""
        action = _parse(arguments)[0]
        return self._play.why_always_ask() if _plays(action) else ""

    async def run(self, arguments: JsonObject) -> str:
        """See ``Tool.run``. ``test`` waits while the scene plays."""
        action, seconds, loop = _parse(arguments)
        try:
            if action is PlayAction.TEST:
                return play_text(await self._play.play(seconds))
            now, problems = await self._play.control(action, loop=loop)
            return "\n".join([clean_fault(now), *_problem_lines(problems)])
        except SceneUnavailableError as exc:
            raise ToolExecutionError(clean_fault(f"no USD stage is available: {exc}")) from exc
        except SceneUnsupportedError as exc:
            raise ToolExecutionError(clean_fault(str(exc))) from exc


def _plays(action: PlayAction) -> bool:
    return action in (PlayAction.TEST, PlayAction.START, PlayAction.STEP)


def play_action(arguments: JsonObject) -> PlayAction:
    """The action that ``arguments`` name.

    Raises:
        ToolArgumentError: there is no such action.
    """
    word = arguments.get(ACTION)
    if word is None:
        return PlayAction.TEST
    try:
        return PlayAction(word.casefold() if isinstance(word, str) else "")
    except ValueError:
        raise ToolArgumentError(f"{PLAY_TOOL}: '{ACTION}' must be one of {', '.join(PlayAction)}") from None


def _parse(arguments: JsonObject) -> tuple[PlayAction, float, bool | None]:
    check_keys(arguments, frozenset({ACTION, "seconds", "loop"}), PLAY_TOOL)
    action, value, loop = play_action(arguments), arguments.get("seconds"), arguments.get("loop")
    if loop is not None and not isinstance(loop, bool):
        raise ToolArgumentError(f"{PLAY_TOOL}: 'loop' must be true or false")
    if loop is not None and action is not PlayAction.START:
        raise ToolArgumentError(f"{PLAY_TOOL}: 'loop' goes only with {PlayAction.START}")
    if value is None:
        return action, DEFAULT_SECONDS, loop
    if action is not PlayAction.TEST:
        raise ToolArgumentError(
            f"{PLAY_TOOL}: 'seconds' goes only with {PlayAction.TEST}, which stops the scene after them"
        )
    if isinstance(value, bool) or not isinstance(value, int | float) or not 1 <= value <= MAX_SECONDS:
        raise ToolArgumentError(f"{PLAY_TOOL}: 'seconds' must be a number from 1 to {MAX_SECONDS:g}")
    return action, float(value), loop


_NOTHING_CAN = f"NOTHING MOVED: no object has physics, an animation or a reaction. {MOTION_TOOL} gives them."


def play_text(report: PlayReport) -> str:
    """What happened, for the model. The problems come first: a long result is cut at its end.

    A problem can quote a scene file that comes from anybody, and the model reads this result as trusted. So
    each one is cleaned and cut, as a fault (``clean_fault``), and only the first ones are there.
    """
    lines = [f"the scene played for {report.seconds:.3g} s.", *_problem_lines(report.problems)]
    if report.inputs:
        lines.append("in place of the user, it pressed or clicked:")
        lines.extend(f"- {line}" for line in _cut(report.inputs))
    if report.moved:
        lines.append("moved:")
        lines.extend(f"- {line}" for line in _cut(report.moved))
    else:
        lines.append("NOTHING MOVED." if report.still or report.problems else _NOTHING_CAN)
    if report.still:
        lines.append("did not move: " + ", ".join(_cut(report.still)))
    if report.changed:
        lines.append("its logic also changed: " + ", ".join(_cut(report.changed)))
    return "\n".join(lines)


def _problem_lines(problems: Sequence[str]) -> list[str]:
    lines = [f"PROBLEM: {clean_fault(problem)}" for problem in problems[:_MAX_PROBLEMS]]
    more = len(problems) - _MAX_PROBLEMS
    return [*lines, f"PROBLEM: and {more} more"] if more > 0 else lines


def _cut(lines: Sequence[str]) -> list[str]:
    shown = [json_escaped(line) for line in lines[:_MAX_SHOWN]]
    more = len(lines) - _MAX_SHOWN
    return [*shown, f"and {more} more"] if more > 0 else shown
