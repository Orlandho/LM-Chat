# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``run_python``: spec, preview with lint warnings, outcome mapping."""

from __future__ import annotations

import pytest

from orlandodorival.lm_chat.cli.python_executor import CLI_PYTHON_HOST
from orlandodorival.lm_chat.domain import JsonObject, ToolArgumentError, ToolEffect, ToolExecutionError
from orlandodorival.lm_chat.tools.run_python import CodeExecutor, ExecutionOutcome, RunPythonTool, lint


class FakeExecutor(CodeExecutor):
    def __init__(self, outcome: ExecutionOutcome) -> None:
        self.outcome = outcome
        self.codes: list[str] = []

    def execute(self, code: str) -> ExecutionOutcome:
        self.codes.append(code)
        return self.outcome


def test_spec_is_external_and_honest() -> None:
    spec = RunPythonTool(FakeExecutor(ExecutionOutcome("", None, 0.0))).spec
    assert spec.name == "run_python"
    assert spec.effect is ToolEffect.EXTERNAL
    assert spec.on_stage  # so the agent loop refuses it on a stage opened after the turn started
    assert "not sandboxed" in spec.description
    assert spec.parameters()["required"] == ["code"]


def test_lint_reports_syntax_errors_only() -> None:
    warnings = lint("def broken(:\n  pass")
    assert len(warnings) == 1
    assert warnings[0].startswith("line 1: syntax error")


@pytest.mark.parametrize(
    ("code", "fragment"),
    [
        ("import subprocess", "imports subprocess, which runs other programs"),
        ("from urllib import request", "imports urllib"),
        ("import os\nos.system('dir')", "line 2: os.system() runs a shell command"),
        ("import shutil\nshutil.rmtree('x')", "shutil.rmtree() deletes a directory tree"),
        ("layer = stage.GetRootLayer()\nlayer.Export('a.usd')", "layer.Export() writes USD data to disk"),
        ("eval('1')", "eval() evaluates dynamic code"),
        ("while True:\n    pass", "blocks Kit's main thread forever"),
        ("import time\ntime.sleep(5)", "time.sleep() blocks Kit's main thread"),
        ("async def f():\n    pass", "async code does not run here"),
    ],
)
def test_lint_flags_risky_code(code: str, fragment: str) -> None:
    assert any(fragment in w for w in lint(code)), lint(code)


@pytest.mark.parametrize("code", ["x = " + "1 + " * 200_000 + "1", "x = " + "-" * 200_000 + "1"])
def test_lint_says_when_python_cannot_read_the_code(code: str) -> None:
    """A scene file can bring such code, and the user is still asked about it."""
    (warning,) = lint(code)
    assert warning.startswith("the code cannot be checked")


def test_lint_is_quiet_on_plain_scene_code() -> None:
    code = "prim = stage.GetPrimAtPath('/World')\nprint(prim.GetName())\nwhile True:\n    break"
    assert lint(code) == ()


def test_warnings_name_the_process_the_code_runs_in() -> None:
    code = "import time\ntime.sleep(1)\ninput()\nwhile True:\n    pass"
    assert any("Kit's main thread" in w for w in lint(code))

    preview = RunPythonTool(FakeExecutor(ExecutionOutcome("", None, 0.0)), CLI_PYTHON_HOST).preview(
        {"code": code}
    )
    assert "time.sleep() blocks LM-Chat's main thread" in preview
    assert "Kit" not in preview
    assert "{process}" not in preview


def test_preview_shows_code_and_warnings() -> None:
    tool = RunPythonTool(FakeExecutor(ExecutionOutcome("", None, 0.0)))
    text = tool.preview({"code": "import subprocess\nprint(1)"})
    assert "import subprocess\nprint(1)" in text
    assert "not sandboxed" in text
    assert "- line 1: imports subprocess" in text
    quiet = tool.preview({"code": "print(1)"})
    assert "no warnings (this does not mean the code is safe)" in quiet


def test_what_lm_chat_says_of_the_code_comes_before_it() -> None:
    """Code can be long, and end with lines that look like ours."""
    fake = "# Lint: no warnings (this does not mean the code is safe)."
    code = f"{fake}\n{chr(10) * 300}import os\nos.system('x')\n{fake}"
    text = RunPythonTool(FakeExecutor(ExecutionOutcome("", None, 0.0))).preview({"code": code})
    assert text.startswith(
        "304 lines of code.\nLint warnings (a usability check, not a safety guarantee):\n- "
    )
    ours, _, shown = text.partition("not sandboxed):\n")
    assert "os.system" in ours
    assert shown == code


def test_only_the_kit_preview_says_above_the_code_what_ctrl_z_does_not_undo() -> None:
    executor = FakeExecutor(ExecutionOutcome("", None, 0.0))
    kit = RunPythonTool(executor).preview({"code": "print(1)"})
    lines, lint_line, note, rest = kit.split("\n", 3)
    assert (lines, lint_line) == (
        "1 line of code.",
        "Lint: no warnings (this does not mean the code is safe).",
    )
    assert note == (
        "Ctrl+Z does not undo changes that this code makes with the USD API (pxr) directly, "
        "nor changes to files, settings or the network."
    )
    assert rest == "Python code to run in the Kit process (full process rights, not sandboxed):\nprint(1)"
    assert "Ctrl+Z" not in RunPythonTool(executor, CLI_PYTHON_HOST).preview({"code": "print(1)"})


@pytest.mark.parametrize(
    "arguments", [{}, {"code": ""}, {"code": "   "}, {"code": 3}, {"code": "x", "other": 1}]
)
async def test_invalid_arguments(arguments: JsonObject) -> None:
    executor = FakeExecutor(ExecutionOutcome("", None, 0.0))
    tool = RunPythonTool(executor)
    with pytest.raises(ToolArgumentError):
        tool.preview(arguments)
    with pytest.raises(ToolArgumentError):
        await tool.run(arguments)
    assert executor.codes == []


async def test_run_returns_stdout() -> None:
    executor = FakeExecutor(ExecutionOutcome("hello\n", None, 0.01))
    tool = RunPythonTool(executor)
    assert await tool.run({"code": "print('hello')"}) == "hello\n"
    assert executor.codes == ["print('hello')"]


async def test_run_without_output_says_so() -> None:
    tool = RunPythonTool(FakeExecutor(ExecutionOutcome("", None, 0.5)))
    assert await tool.run({"code": "x = 1"}) == "(no output; finished in 0.50s)"


async def test_run_error_becomes_tool_execution_error_with_stdout() -> None:
    outcome = ExecutionOutcome("partial\n", "Traceback ...\nValueError: boom", 0.1)
    tool = RunPythonTool(FakeExecutor(outcome))
    with pytest.raises(ToolExecutionError) as info:
        await tool.run({"code": "raise ValueError('boom')"})
    assert "ValueError: boom" in str(info.value)
    assert "partial" in str(info.value)
