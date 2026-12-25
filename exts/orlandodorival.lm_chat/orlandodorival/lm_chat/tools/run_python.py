# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``run_python``: user-approved Python executed in the Kit process.

This is trusted code with the full rights of the Kit process. It is not a sandbox.
Another host (the CLI) can run it elsewhere: it passes its own ``CodeExecutor`` and a
``PythonHost`` that tells the model and the user where the code runs.
Its effect is EXTERNAL, so every call asks the user, and its output is untrusted.
``lint`` is a usability check shown in the approval dialog, not a security control:
it looks for a fixed list of risky calls, and code can always reach the same
capabilities another way (``getattr``, ``importlib``, the ``omni`` APIs). There is
no import allowlist, because with ``omni`` and ``pxr`` reachable an allowlist would
not be a boundary (see ADR-006, security model).

Scene edits made through ``omni.kit.commands`` are one undo step. Edits made
directly through the USD API (``prim.GetAttribute(...).Set(...)``) bypass Kit's
undo stack: they can be neither undone nor rolled back. Prefer ``apply_scene_ops``.

Owner: work piece (c), agent and tools.
"""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from ..domain.errors import ToolArgumentError, ToolExecutionError
from ..domain.tools import ToolEffect, ToolSpec
from ..domain.values import JsonObject
from ._text import hidden_chars, reveal_hidden
from .base import Tool

MAX_CODE_CHARS = 100_000
MAX_HIDDEN_LINES = 20
"""Lines with hidden characters that ``lint`` lists; the rest are only counted."""
_MAX_HIDDEN_NAMES = 10  # different hidden characters named for one line
# One source line with its line break, as Python's tokenizer splits lines.
_PYTHON_LINE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+")


@dataclass(frozen=True, slots=True)
class ExecutionOutcome:
    """Result of one code execution. ``error`` is a formatted exception, or None."""

    stdout: str
    error: str | None
    duration_s: float


class CodeExecutor(Protocol):
    """Runs code where the stage lives. The Kit implementation is in ``kit/``."""

    def execute(self, code: str) -> ExecutionOutcome:
        """Run ``code`` synchronously on the main thread as one undo step.

        Exceptions raised by ``code`` are reported in ``ExecutionOutcome.error``.

        Raises:
            ToolExecutionError: this host cannot run code as one undo step, so nothing ran.
        """
        ...


# Calls and imports worth a second look before approving. Not exhaustive by design.
# ``{process}`` is the name of the process the code runs in (``PythonHost.process``).
_RISKY_CALLS: dict[str, str] = {
    "eval": "evaluates dynamic code",
    "exec": "executes dynamic code",
    "compile": "compiles dynamic code",
    "__import__": "imports a module dynamically",
    "open": "opens a file",
    "input": "waits for console input and blocks {process}",
    "breakpoint": "starts a debugger and blocks {process}",
    "exit": "exits the interpreter",
    "quit": "exits the interpreter",
    "os.system": "runs a shell command",
    "os.popen": "runs a shell command",
    "os.remove": "deletes a file",
    "os.unlink": "deletes a file",
    "os.rmdir": "deletes a directory",
    "os.removedirs": "deletes directories",
    "os.rename": "renames a file",
    "os.replace": "replaces a file",
    "os.kill": "signals a process",
    "os.chmod": "changes file permissions",
    "os.environ.update": "changes environment variables",
    "os._exit": "kills the {process} process",
    "sys.exit": "exits the interpreter",
    "shutil.rmtree": "deletes a directory tree",
    "shutil.move": "moves files",
    "shutil.copy": "copies files",
    "shutil.copytree": "copies a directory tree",
    "time.sleep": "blocks {process}'s main thread",
}

# Method names flagged on any receiver (``layer.Export(...)``, ``path.unlink()``).
_RISKY_METHODS: dict[str, str] = {
    "unlink": "deletes a file",
    "rmdir": "deletes a directory",
    "write_text": "writes a file",
    "write_bytes": "writes a file",
    "Export": "writes USD data to disk",
    "Save": "saves a USD layer to disk",
    "save_stage": "saves the stage to disk",
    "save_as_stage": "saves the stage to disk",
    "set_extension_enabled": "enables or disables a Kit extension",
    "set_extension_enabled_immediate": "enables or disables a Kit extension",
}

_RISKY_MODULES: dict[str, str] = {
    "subprocess": "runs other programs",
    "shutil": "copies, moves or deletes files",
    "socket": "opens network connections",
    "ctypes": "calls native code",
    "urllib": "accesses the network",
    "http": "accesses the network",
    "requests": "accesses the network",
    "aiohttp": "accesses the network",
    "pickle": "can execute code while loading data",
    "marshal": "loads code objects",
    "importlib": "imports modules dynamically",
    "multiprocessing": "starts processes",
    "threading": "starts threads that may touch the stage off the main thread",
    "asyncio": "async code does not run here: the code runs synchronously",
    "winreg": "changes the Windows registry",
}


def _dotted_name(node: ast.expr) -> str | None:
    """Return ``a.b.c`` for a Name/Attribute chain, else the last attribute name."""
    parts: list[str] = []
    current: ast.expr = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if isinstance(current, ast.Name):
        parts.append(current.id)
        return ".".join(reversed(parts))
    return parts[0] if parts else None


def _call_warning(name: str) -> str | None:
    if name in _RISKY_CALLS:
        return f"{name}() {_RISKY_CALLS[name]}"
    method = name.rsplit(".", 1)[-1]
    if "." in name and method in _RISKY_METHODS:
        return f"{name}() {_RISKY_METHODS[method]}"
    return None


def lint(code: str, process: str = "Kit") -> tuple[str, ...]:
    """Return warnings about ``code`` (syntax errors, risky calls) for the dialog.

    A usability aid, not a security control: an empty result does not mean the code
    is safe. Risky calls come first. Then come the lines with hidden characters: the
    first ``MAX_HIDDEN_LINES``, and how many more there are. A warning about a line starts
    with ``line N:``, with lines counted as Python counts them (a lone carriage return
    ends a line). Hidden characters in the warnings are shown as escapes. ``process``
    names the process the code runs in.
    """
    warnings = (*_risk_warnings(code, process), *_hidden_char_warnings(code))
    return tuple(dict.fromkeys(map(reveal_hidden, warnings)))


def _risk_warnings(code: str, process: str) -> list[str]:
    """Warnings about the syntax tree of ``code``, or its syntax error."""
    warnings: list[str] = []
    try:
        tree = ast.parse(code, "<run_python>", "exec")
    except SyntaxError as exc:
        return [f"line {exc.lineno or 0}: syntax error: {exc.msg}"]
    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        message: str | None = None
        if isinstance(node, ast.Import | ast.ImportFrom):
            names = [alias.name for alias in node.names]
            module = node.module if isinstance(node, ast.ImportFrom) and node.module else None
            for name in [module] if module else names:
                root = name.split(".")[0]
                if root in _RISKY_MODULES:
                    warnings.append(f"line {line}: imports {name}, which {_RISKY_MODULES[root]}")
        elif isinstance(node, ast.Call):
            name = _dotted_name(node.func)
            message = _call_warning(name) if name else None
        elif isinstance(node, ast.Await | ast.AsyncFunctionDef | ast.AsyncFor | ast.AsyncWith):
            message = "async code does not run here: the code runs synchronously"
        elif isinstance(node, ast.While) and _is_constant_true(node.test) and not _has_break(node):
            message = "'while True' without 'break' blocks {process}'s main thread forever"
        elif isinstance(node, ast.Global | ast.Nonlocal):
            message = "global state persists only for this run"
        if message:
            warnings.append(f"line {line}: {message.replace('{process}', process)}")
    return warnings


def _hidden_char_warnings(code: str) -> list[str]:
    """The lines that hold hidden characters (LMCHAT-20, "Trojan Source"), up to a limit.

    Lines are counted as Python counts them, so the numbers match the other warnings:
    a line ends at a line feed, a carriage return and line feed, or a lone carriage
    return. A lone carriage return is itself hidden and is reported on the line it ends.
    """
    warnings: list[str] = []
    more = 0
    for number, line in enumerate(_PYTHON_LINE.findall(code), start=1):
        found = hidden_chars(line)
        if not found:
            continue
        if len(warnings) == MAX_HIDDEN_LINES:
            more += 1
            continue
        names = ", ".join(found[:_MAX_HIDDEN_NAMES])
        if len(found) > _MAX_HIDDEN_NAMES:
            names += f" and {len(found) - _MAX_HIDDEN_NAMES} more"
        warnings.append(
            f"line {number}: hidden characters {names}: the code may not run as it looks; "
            "they are shown as escapes below"
        )
    if more:
        warnings.append(f"and {more} more line(s) with hidden characters")
    return warnings


def _is_constant_true(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and bool(node.value) is True


def _has_break(loop: ast.While) -> bool:
    return any(isinstance(node, ast.Break | ast.Return | ast.Raise) for node in ast.walk(loop))


PHYSICS_CODE = """\
from pxr import UsdPhysics
UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
for path in ("/World/Floor", "/World/Ball"):  # all that is hit
    UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath(path))
UsdPhysics.RigidBodyAPI.Apply(stage.GetPrimAtPath("/World/Ball"))  # what falls
"""
PHYSX_CODE = """\
import omni.kit.app
manager = omni.kit.app.get_app().get_extension_manager()
for e in manager.get_extensions():
    if e["name"] == "omni.physx.stageupdate":
        manager.set_extension_enabled_immediate(e["id"], True)  # can download what it needs
print(manager.is_extension_enabled("omni.physx.stageupdate"))
"""
ANIMATION_CODE = """\
stage.SetTimeCodesPerSecond(24)
stage.SetEndTimeCode(48)
turn = stage.GetPrimAtPath("/World/Door").GetAttribute("xformOp:rotateXYZ")
turn.Set((0, 0, 0), 0)
turn.Set((0, 90, 0), 48)
"""
FRAME_CODE = """\
import omni.kit.app, omni.timeline
from carb.eventdispatcher import get_eventdispatcher
move = stage.GetPrimAtPath("/World/Ball").GetAttribute("xformOp:translate")
def step(event):
    if move and omni.timeline.get_timeline_interface().is_playing():
        x, y, z = move.Get()
        move.Set((x + event["dt"], y, z))
omni.lm_chat_step = get_eventdispatcher().observe_event(
    event_name=omni.kit.app.GLOBAL_EVENT_UPDATE, on_event=step)
"""
"""Examples for the model, which invents calls of Omniverse without them (LMCHAT-138). They are short because
each request has them, and complete because the tests run them: in Kit all, with usd-core those of USD alone.
"""


@dataclass(frozen=True, slots=True)
class PythonHost:
    """How ``run_python`` describes the process its code runs in.

    ``description`` is the tool description the model reads, ``code_help`` describes
    the ``code`` field (the globals), and ``preview_title`` is what the approval preview
    says above the code, where the user reads it without scrolling. Each host states
    honestly that the code is not sandboxed, and Kit that Ctrl+Z may not undo what it does.
    ``process`` is the short name of the process, for the lint warnings. ``show_code``
    makes the code safe to show in the preview: it must leave no hidden character raw.
    """

    description: str
    code_help: str
    preview_title: str
    process: str = "Kit"
    show_code: Callable[[str], str] = reveal_hidden


KIT_HOST = PythonHost(
    description="Run Python inside the NVIDIA Omniverse Kit process, with the full rights of that process "
    "(it is not sandboxed). The user reviews and approves the exact code before every run. "
    "Globals: omni, stage. Output is what the code prints. Prefer apply_scene_ops for scene "
    "edits; use this only for what the typed tools cannot do. Examples that work here, with your own paths."
    "\nAnimation, which runs on Play. A prim that got a transform from apply_scene_ops has "
    f"xformOp:translate, xformOp:rotateXYZ and xformOp:scale:\n{ANIMATION_CODE}Physics:\n{PHYSICS_CODE}"
    "It moves things on Play only if this prints True; else say that physics is missing:\n"
    f"{PHYSX_CODE}Code on each frame, to react to something. It ends if omni.lm_chat_step is set to None:\n"
    f"{FRAME_CODE}",
    code_help="Python source. Globals: omni, stage (the open Usd.Stage or None). print() output is returned.",
    preview_title="Ctrl+Z does not undo changes that this code makes with the USD API (pxr) directly, "
    "nor changes to files, settings or the network.\n"
    "Python code to run in the Kit process (full process rights, not sandboxed):",
)


def run_python_spec(host: PythonHost = KIT_HOST) -> ToolSpec:
    """The ``run_python`` spec, described for ``host``."""
    schema: JsonObject = {
        "type": "object",
        "properties": {"code": {"type": "string", "description": host.code_help}},
        "required": ["code"],
        "additionalProperties": False,
    }
    return ToolSpec(
        "run_python",
        host.description,
        json.dumps(schema, separators=(",", ":")),
        ToolEffect.EXTERNAL,
        on_stage=True,
    )


def _code_argument(arguments: JsonObject) -> str:
    unknown = sorted(set(arguments) - {"code"})
    if unknown:
        raise ToolArgumentError(f"run_python: unknown field(s) {', '.join(unknown)}")
    code = arguments.get("code")
    if not isinstance(code, str) or not code.strip():
        raise ToolArgumentError("run_python: 'code' must be a non-empty string")
    if len(code) > MAX_CODE_CHARS:
        raise ToolArgumentError(f"run_python: 'code' is longer than {MAX_CODE_CHARS} characters")
    return code


class RunPythonTool(Tool):
    """EXTERNAL tool ``run_python`` with a single ``code`` string argument.

    ``host`` describes where ``executor`` runs the code (default: the Kit process).
    """

    def __init__(self, executor: CodeExecutor, host: PythonHost = KIT_HOST) -> None:
        self._executor = executor
        self._host = host
        self._spec = run_python_spec(host)

    @property
    def spec(self) -> ToolSpec:
        """See ``Tool.spec``."""
        return self._spec

    def preview(self, arguments: JsonObject) -> str:
        """See ``Tool.preview``. Returns the lint warnings and the code.

        What LM Chat says comes first and is never below the code, which can be long, or end with lines that
        look like ours.

        Hidden characters (the table in ``tools/_text.py``) are shown as escapes
        (LMCHAT-20), so none of them runs unseen; the code that runs is unchanged.
        """
        code = _code_argument(arguments)
        warnings = lint(code, self._host.process)
        lines = len(_PYTHON_LINE.findall(code))
        parts = [f"{lines} line{'' if lines == 1 else 's'} of code."]
        if warnings:
            parts.append("Lint warnings (a usability check, not a safety guarantee):")
            parts.extend(f"- {w}" for w in warnings)
        else:
            parts.append("Lint: no warnings (this does not mean the code is safe).")
        return "\n".join((*parts, self._host.preview_title, self._host.show_code(code)))

    async def run(self, arguments: JsonObject) -> str:
        """See ``Tool.run``. A failing run raises ``ToolExecutionError`` with its stdout.

        Never suspends, so the agent loop can tell a stage that the code opened from one that
        the user opened meanwhile.
        """
        code = _code_argument(arguments)
        outcome = self._executor.execute(code)
        if outcome.error is not None:
            text = f"the code raised an error after {outcome.duration_s:.2f}s:\n{outcome.error}"
            if outcome.stdout:
                text += f"\nstdout before the error:\n{outcome.stdout}"
            raise ToolExecutionError(text)
        return outcome.stdout or f"(no output; finished in {outcome.duration_s:.2f}s)"
