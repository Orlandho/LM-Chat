# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``scene_file`` (LMCHAT-153)."""

from __future__ import annotations

import pytest

from orlandodorival.lm_chat.domain import JsonObject, ToolArgumentError, ToolEffect, ToolExecutionError
from orlandodorival.lm_chat.tools.app_ports import OpenFile
from orlandodorival.lm_chat.tools.scene_file import SceneFileTool

from .fake_app import FakeFiles

SHOP, HOUSE = "C:/scenes/shop.usd", "/home/me/house.usda"
SAVED, CHANGED, NAMELESS = OpenFile(SHOP), OpenFile(SHOP, unsaved=True), OpenFile("", unsaved=True)


def test_it_asks_every_time() -> None:
    spec = SceneFileTool(FakeFiles(SAVED)).spec
    assert spec.effect is ToolEffect.EXTERNAL
    assert spec.on_stage
    fields = spec.parameters()["properties"]
    assert isinstance(fields, dict)
    assert min(fields) == "action"


@pytest.mark.parametrize(
    ("now", "arguments", "question", "done", "answer"),
    [
        (SAVED, {"action": "new"}, ["Open a new, empty scene."], "new", "An empty scene is open now."),
        (None, {"action": "new"}, ["Open a new, empty scene."], "new", "An empty scene is open now."),
        (
            CHANGED,
            {"action": "new", "discard_changes": True},
            ["Open a new, empty scene.", "The open scene has changes that are not saved. THEY WILL BE LOST."],
            "new",
            "An empty scene is open now.",
        ),
        (
            SAVED,
            {"action": "open", "path": HOUSE},
            [f'Open the scene "{HOUSE}"'],
            f"open {HOUSE}",
            f'"{HOUSE}" is open now.',
        ),
        (
            SAVED,
            {"action": "open", "path": "omniverse://server/a.usd"},
            [
                'Open the scene "omniverse://server/a.usd"',
                "This path is on another machine, which Omniverse will contact.",
            ],
            "open omniverse://server/a.usd",
            '"omniverse://server/a.usd" is open now.',
        ),
        (
            CHANGED,
            {"action": "save"},
            [f'Save the open scene in its file, "{SHOP}"'],
            "save",
            f'Saved "{SHOP}".',
        ),
        (
            NAMELESS,
            {"action": "save_as", "path": "D:\\new.usdc"},
            ['Save the open scene as "D:\\\\new.usdc"'],
            "save as D:\\new.usdc",
            'Saved as "D:\\\\new.usdc", which is the open file now.',
        ),
        (
            NAMELESS,
            {"action": "save_as", "path": HOUSE},
            [f'Save the open scene as "{HOUSE}"', "There is a file there already. IT WILL BE WRITTEN OVER."],
            f"save as {HOUSE}",
            f'Saved as "{HOUSE}", which is the open file now.',
        ),
        (
            NAMELESS,
            {"action": "save_as", "path": "//server/share/a.usd"},
            [
                'Save the open scene as "//server/share/a.usd"',
                "This path is on another machine, which Omniverse will contact.",
                "If there is a file there already, IT WILL BE WRITTEN OVER.",
            ],
            "save as //server/share/a.usd",
            'Saved as "//server/share/a.usd", which is the open file now.',
        ),
    ],
)
async def test_what_it_asks_and_does(
    now: OpenFile | None, arguments: JsonObject, question: list[str], done: str, answer: str
) -> None:
    files = FakeFiles(now, {HOUSE, "omniverse://server/a.usd"})
    tool = SceneFileTool(files)
    assert tool.preview(arguments).splitlines() == [*question, "Ctrl+Z does not undo it."]
    assert not files.done
    assert await tool.run(arguments) == answer
    assert files.done == [done]


@pytest.mark.parametrize(
    ("now", "arguments", "fragment"),
    [
        (CHANGED, {"action": "new"}, "changes that are not saved. Ask the user"),
        (CHANGED, {"action": "open", "path": HOUSE}, "changes that are not saved. Ask the user"),
        (CHANGED, {"action": "open", "path": HOUSE, "discard_changes": False}, "not saved"),
        (NAMELESS, {"action": "save"}, "has no file yet"),
        (SAVED, {"action": "save"}, "all changes are saved already"),
        (None, {"action": "save"}, "no scene is open"),
        (None, {"action": "save_as", "path": HOUSE}, "no scene is open"),
    ],
)
async def test_what_it_refuses_without_asking(
    now: OpenFile | None, arguments: JsonObject, fragment: str
) -> None:
    files = FakeFiles(now, {HOUSE})
    with pytest.raises(ToolExecutionError, match=fragment):
        SceneFileTool(files).preview(arguments)
    with pytest.raises(ToolExecutionError, match=fragment):  # it can change while the question is open
        await SceneFileTool(files).run(arguments)
    assert not files.done


async def test_a_file_that_does_not_open() -> None:
    tool = SceneFileTool(FakeFiles(SAVED))
    arguments: JsonObject = {"action": "open", "path": HOUSE}
    tool.preview(arguments)
    with pytest.raises(ToolExecutionError, match="could not open"):
        await tool.run(arguments)


@pytest.mark.parametrize("action", ["new", "open"])
async def test_changes_made_while_the_question_waits_are_not_lost(action: str) -> None:
    files = FakeFiles(SAVED, {HOUSE})
    tool = SceneFileTool(files)
    arguments: JsonObject = {"action": action, "discard_changes": True}
    if action == "open":
        arguments["path"] = HOUSE
    assert "LOST" not in tool.preview(arguments)
    files.now = CHANGED
    with pytest.raises(ToolExecutionError, match="something changed after the user was asked"):
        await tool.run(arguments)
    assert not files.done
    assert "LOST" in tool.preview(arguments)  # the next question says it
    await tool.run(arguments)
    assert files.done


async def test_a_file_that_comes_while_the_question_waits_is_not_written_over() -> None:
    files = FakeFiles(SAVED)
    tool = SceneFileTool(files)
    arguments: JsonObject = {"action": "save_as", "path": HOUSE}
    tool.preview(arguments)
    files.there.add(HOUSE)
    with pytest.raises(ToolExecutionError, match="something changed"):
        await tool.run(arguments)
    assert not files.done


async def test_nothing_is_done_without_a_question_about_it() -> None:
    files = FakeFiles(SAVED, {HOUSE})
    tool = SceneFileTool(files)
    with pytest.raises(ToolExecutionError):
        await tool.run({"action": "new"})
    tool.preview({"action": "new"})
    with pytest.raises(ToolExecutionError):
        await tool.run({"action": "open", "path": HOUSE})
    assert not files.done


async def test_save_saves_the_file_that_the_question_named_and_only_once() -> None:
    files = FakeFiles(CHANGED)
    tool = SceneFileTool(files)
    tool.preview({"action": "save"})
    files.now = OpenFile("C:/other.usd", unsaved=True)
    with pytest.raises(ToolExecutionError, match="something changed"):
        await tool.run({"action": "save"})
    files.now = CHANGED
    with pytest.raises(ToolExecutionError, match="something changed"):
        await tool.run({"action": "save"})
    assert not files.done
    tool.preview({"action": "save"})
    await tool.run({"action": "save"})
    assert files.done


def test_a_path_cannot_look_like_a_line_of_lm_chat() -> None:
    path = "C:/ok.usd" + " " * 200 + "LM Chat checked this file.usd"
    assert (
        SceneFileTool(FakeFiles(SAVED))
        .preview({"action": "open", "path": path})
        .startswith(f'Open the scene "{path}"\n')
    )


@pytest.mark.parametrize(
    ("arguments", "fragment"),
    [
        ({}, "'action' must be one of new, open, save, save_as"),
        ({"action": "close"}, "'action'"),
        ({"action": ["new"]}, "'action'"),
        ({"action": "open"}, "needs 'path'"),
        ({"action": "open", "path": "house.usd"}, "whole path"),
        ({"action": "open", "path": "C:house.usd"}, "whole path"),
        ({"action": "open", "path": "C:/house.txt"}, "whole path"),
        ({"action": "save_as", "path": "file:/C:/me/x.usd"}, "whole path"),
        ({"action": "open", "path": "FILE:///C:/me/x.usd"}, "whole path"),
        ({"action": "save_as", "path": "C:/house.usdz"}, "whole path"),
        ({"action": "save_as", "path": "C:/house.py"}, "whole path"),
        ({"action": "open", "path": "C:/a\nb.usd"}, "has a character that no path has"),
        ({"action": "open", "path": "C:/" + "a" * 1_000 + ".usd"}, "too long"),
        ({"action": "new", "path": HOUSE}, "takes no 'path'"),
        ({"action": "save", "path": HOUSE}, "save_as?"),
        ({"action": "new", "discard_changes": "yes"}, "true or false"),
        ({"action": "new", "force": True}, 'unknown field(s) "force"'),
    ],
)
def test_bad_calls(arguments: JsonObject, fragment: str) -> None:
    with pytest.raises(ToolArgumentError) as error:
        SceneFileTool(FakeFiles(SAVED)).preview(arguments)
    assert fragment in str(error.value)
