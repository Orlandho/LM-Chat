# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""LM Chat's own tools have names that several parts know by heart, because they cannot ask the tools.

A saved chat does not say what a tool does, a setting that refuses code gets only a name, and so does the
line that counts the changes to save. A new tool that one of them does not know would be shown or judged as
something else, without an error. So these tests build all the tools and compare.
"""

from __future__ import annotations

import pytest

from orlandodorival.lm_chat.agent import ApprovalDecision, ApprovalRequest, SessionApproval, StageChanges
from orlandodorival.lm_chat.app import window_approval
from orlandodorival.lm_chat.app.compose import build_tools
from orlandodorival.lm_chat.app.settings import AppSettings
from orlandodorival.lm_chat.app.window_approval import question_about
from orlandodorival.lm_chat.cli import console
from orlandodorival.lm_chat.domain import ToolEffect
from orlandodorival.lm_chat.kit._transcript import PYTHON_TOOL, SCENE_TOOLS
from orlandodorival.lm_chat.tools.play_scene import PlaySceneTool
from orlandodorival.lm_chat.tools.recording import output_schema
from orlandodorival.lm_chat.tools.run_python import ExecutionOutcome
from orlandodorival.lm_chat.tools.scene_ops import OP_TOOLS, PLAY_TOOL, RUN_PROGRAM, SCRIPT_TOOL
from orlandodorival.lm_chat.tools.scene_tools import make_scene_tools

from ..cli.helpers import scripted_settings
from .fake_scene import FakeScene
from .test_play_scene import Played


class Executor:
    def execute(self, code: str) -> ExecutionOutcome:
        raise AssertionError(f"nobody runs {code!r}")


@pytest.fixture
def settings() -> AppSettings:
    return scripted_settings()


async def test_every_part_that_knows_the_tools_by_name_knows_all_of_them(settings: AppSettings) -> None:
    tools, _ = await build_tools(
        settings, FakeScene(), Executor(), play=Played(), approve_program=lambda _code: None
    )
    effects = {tool.spec.name: tool.spec.effect for tool in tools}
    assert effects == {**SCENE_TOOLS, PYTHON_TOOL: ToolEffect.EXTERNAL}  # what a saved chat shows

    code = {name for name, effect in effects.items() if effect is ToolEffect.EXTERNAL}
    assert code == {PYTHON_TOOL, SCRIPT_TOOL}
    assert set(console._PYTHON_TOOLS) == code  # pyright: ignore[reportPrivateUsage]

    writes = {name for name, effect in effects.items() if effect is ToolEffect.WRITE}
    assert writes == {*OP_TOOLS, PLAY_TOOL}
    assert set(console._PUTS_BACK) == writes - set(OP_TOOLS)  # pyright: ignore[reportPrivateUsage]

    off, asks = SessionApproval(), SessionApproval()
    off.allow_less(StageChanges.ASK, chosen=False, python_off=True)
    for name, effect in {**effects, RUN_PROGRAM: ToolEffect.EXTERNAL}.items():
        if effect is ToolEffect.READ:
            continue
        request = ApprovalRequest("c1", name, effect, "the preview", "{}")
        runs_code = effect is ToolEffect.EXTERNAL
        assert off.decide(request) is (ApprovalDecision.AUTO_DENIED if runs_code else None), name
        assert asks.decide(request) is None, name
        has_title = name in window_approval._TITLES  # pyright: ignore[reportPrivateUsage]
        assert has_title is (name not in OP_TOOLS), name
        assert question_about(1, request, approved_in_advance=False).about.startswith(f"{name}: ")


def test_the_mcp_servers_describe_the_result_of_each_tool_that_they_offer() -> None:
    """They take the tools of ``make_scene_tools``: one without a schema of its own is as good as unknown."""
    unknown = output_schema("no_such_tool")
    for tool in make_scene_tools(FakeScene()):
        assert output_schema(tool.spec.name) != unknown, tool.spec.name
    assert output_schema(PlaySceneTool(Played()).spec.name) == unknown  # no MCP server offers it
