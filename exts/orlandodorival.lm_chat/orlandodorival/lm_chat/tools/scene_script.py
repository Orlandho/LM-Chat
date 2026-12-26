# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``add_scene_script``: a program that the scene keeps and that runs while it plays (LMCHAT-143).

It is for the logic that no reaction can express. The code is Python with the full rights of the process, as
that of ``run_python``, so the tool is EXTERNAL: every call asks, with the whole code, and it is offered only
where ``run_python`` is. The difference is when it runs. ``run_python`` runs once, and what it leaves behind
is gone when Omniverse closes. This one is saved in the scene and runs each time that the scene plays, in the
way that ``scene.scene_player`` says.

A yes covers the code that was shown: the host keeps its digest (``ApprovedPrograms``) and runs no other. One
that came with a scene file asks when the scene plays (``kit._playback``).

After it is kept, the program is tried for one second, so the model learns at once whether it works.

Owner: work piece (c), agent and tools.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext

from ..domain.errors import (
    PrimNotFoundError,
    SceneApplyError,
    SceneUnavailableError,
    ToolArgumentError,
    ToolExecutionError,
)
from ..domain.scene import ApplyResult, ProgramTrial, SetScript
from ..domain.tools import ToolEffect, ToolSpec
from ..domain.values import JsonObject
from ..scene.gateway import SceneGateway
from ._text import reveal_hidden
from .base import Tool
from .run_python import lint
from .scene_ops import SCRIPT_TOOL, check_keys, clean_fault, json_escaped, req_str
from .scene_tools import failed_batch

_MAX_SHOWN_PATHS = 12

_SCHEMA: JsonObject = {
    "type": "object",
    "properties": {
        "code": {"type": "string", "description": "Python that defines update(time, dt)."},
        "path": {"type": "string", "description": "Where to keep it, e.g. /World/Logic/Door."},
    },
    "required": ["path", "code"],
    "additionalProperties": False,
}

_DESCRIPTION = (
    "Keep a Python program in the scene, for logic that react and animate cannot do. LM Chat runs it in "
    "Omniverse each time the scene plays, and it is saved with the scene. The user approves the exact code. "
    "It must define update(time, dt), called for each step with the seconds since the start and since the "
    "last step. Global scene: scene.position(path) and scene.distance(path, path) in the world, as they are "
    "now, so do not measure to what the program moves; "
    "scene.get(path, name) and scene.set(path, name, value), where name is translate, rotate_xyz_deg, scale "
    "or an attribute; scene.pressed('E') while the user holds that key; scene.clicked(path) in the step of a "
    "click; scene.state, a dict that all programs share. Globals also: stage, and omni in Omniverse. Stop "
    "puts everything back. The same path replaces the program. Example:\n"
    "def update(time, dt):\n"
    "    near = scene.distance('/World/Ball', '/World/Button') < 2\n"
    "    scene.set('/World/Door', 'translate', (0, 3, 0) if near else (0, 0, 0))"
)


class AddSceneScriptTool(Tool):
    """EXTERNAL tool ``add_scene_script`` with ``path`` and ``code``.

    ``approve`` gets the code that the user approved, once it is in the scene. ``trying`` is around the try
    of the program, for a host that can stop one that does not end.
    """

    def __init__(
        self,
        scene: SceneGateway,
        approve: Callable[[str], None],
        process: str = "Kit",
        *,
        trying: Callable[[], AbstractContextManager[None]] = nullcontext,
    ) -> None:
        self._scene = scene
        self._approve = approve
        self._process = process
        self._trying = trying
        self._spec = ToolSpec(
            SCRIPT_TOOL,
            _DESCRIPTION,
            json.dumps(_SCHEMA, separators=(",", ":")),
            ToolEffect.EXTERNAL,
            on_stage=True,
        )

    @property
    def spec(self) -> ToolSpec:
        """See ``Tool.spec``."""
        return self._spec

    def preview(self, arguments: JsonObject) -> str:
        """See ``Tool.preview``: the whole code, with hidden characters as escapes, and what to look at."""
        op = _parse(arguments)
        return program_preview(op.path, op.code, self._process, is_new=True)

    async def run(self, arguments: JsonObject) -> str:
        """See ``Tool.run``. Never suspends, as ``RunPythonTool.run``."""
        op = _parse(arguments)
        try:
            result = self._scene.apply([op])
        except SceneUnavailableError as exc:
            raise ToolExecutionError(clean_fault(f"no USD stage is available: {exc}")) from exc
        except SceneApplyError as exc:
            raise ToolExecutionError(failed_batch([op], exc)) from exc
        self._approve(op.code)
        try:
            with self._trying():
                trial = self._scene.try_program(op.path)
        except PrimNotFoundError:  # below a class, for example
            return (
                f"{_kept_text(op, result)}\nIt never runs there: that place is not a part of the scene that "
                "plays. Delete it, and send it again with another path, such as /World/Logic."
            )
        return _result_text(op, result, trial)


def program_preview(path: str, code: str, process: str = "Kit", *, is_new: bool = False) -> str:
    """What the user approves: where the program is, what running it means, and all of its code.

    ``is_new``: it is not in the scene yet, and a yes also tries it at once.
    """
    warnings = lint(code, process, keeps_state=True)
    when = "is tried for one second now, and it runs" if is_new else "runs"
    parts = [
        f"A program of the scene, at {json_escaped(path)}. It {when} each time the scene plays, with the "
        f"full rights of the {process} process (not sandboxed):",
        reveal_hidden(code),
    ]
    if warnings:
        parts.append("Lint warnings (a usability check, not a safety guarantee):")
        parts.extend(f"- {warning}" for warning in warnings)
    else:
        parts.append("Lint: no warnings (this does not mean the code is safe).")
    return "\n".join(parts)


def _parse(arguments: JsonObject) -> SetScript:
    check_keys(arguments, frozenset({"path", "code"}), SCRIPT_TOOL)
    path, code = req_str(arguments, "path", SCRIPT_TOOL), req_str(arguments, "code", SCRIPT_TOOL)
    try:
        return SetScript(path, code)
    except ValueError as exc:
        raise ToolArgumentError(clean_fault(f"{SCRIPT_TOOL}: {exc}")) from exc


def _kept_text(op: SetScript, result: ApplyResult) -> str:
    where = json_escaped(result.created_paths[0] if result.created_paths else op.path)
    return f"the program is in the scene at {where}, as one undo step."


def _result_text(op: SetScript, result: ApplyResult, trial: ProgramTrial | None) -> str:
    lines = [_kept_text(op, result)]
    if trial is not None and trial.inputs:
        done = ", ".join(line.partition(",")[0] for line in trial.inputs[:_MAX_SHOWN_PATHS])
        lines.append(f"In place of the user, the try pressed or clicked {json_escaped(done)}.")
    if trial is None:
        lines.append("It was not tried: it runs in Omniverse, while the scene plays.")
    elif trial.fault:
        lines.append(f"It FAILED when it was tried: {trial.fault}")
        lines.append("It does not work yet. Fix the code and send all of it again with the same path.")
    elif trial.changed:
        shown = ", ".join(trial.changed[:_MAX_SHOWN_PATHS])
        more = len(trial.changed) - _MAX_SHOWN_PATHS
        lines.append(f"Tried for one second, it changed {shown}" + (f" and {more} more" if more > 0 else ""))
    else:
        lines.append(
            "Tried for one second, it ran without an error and left everything as it was. That is right only "
            "if it waits for something."
        )
    if trial is not None and trial.printed:
        lines.append(f"It printed:\n{trial.printed}")
    return "\n".join(lines)
