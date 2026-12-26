# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``run_omniverse_function`` (LMCHAT-150, LMCHAT-152, LMCHAT-153)."""

from __future__ import annotations

import pytest

from orlandodorival.lm_chat.domain import (
    JsonObject,
    JsonValue,
    ToolArgumentError,
    ToolEffect,
    ToolExecutionError,
)
from orlandodorival.lm_chat.tools.app_ports import RunReport
from orlandodorival.lm_chat.tools.omniverse_tools import MAX_PATHS
from orlandodorival.lm_chat.tools.run_function import RunFunctionTool

from .fake_app import FakeCatalog, FakeRunner, FakeView

OTHERS_REACH = "it can let other computers reach this Omniverse"
ISO = "/rtx/post/tonemap/filmIso"


class App:
    def __init__(self) -> None:
        self.catalog = FakeCatalog()
        self.runner = FakeRunner(self.catalog)
        self.view = FakeView(("/World", "/World/Cube"))
        self.tool = RunFunctionTool(self.catalog, self.runner, self.view)

    async def run(self, **arguments: JsonValue) -> str:
        """Ask, as the executor does before every call, and run."""
        self.tool.preview(arguments)
        return await self.tool.run(arguments)

    @property
    def is_untouched(self) -> bool:
        fresh = FakeCatalog()
        return (
            not self.runner.ran
            and self.catalog.settings.items() >= fresh.settings.items()
            and self.catalog.enabled == fresh.enabled
        )


@pytest.fixture
def app() -> App:
    return App()


def test_it_asks_every_time_and_only_for_the_scene_of_the_turn(app: App) -> None:
    assert app.tool.spec.effect is ToolEffect.EXTERNAL
    assert app.tool.spec.on_stage


def test_the_kind_and_the_name_sort_before_the_rest(app: App) -> None:
    fields = app.tool.spec.parameters()["properties"]
    assert isinstance(fields, dict)
    assert sorted(fields)[:2] == ["kind", "name"]


# --------------------------------------------------------------------------- what the user reads


@pytest.mark.parametrize(
    ("arguments", "lines"),
    [
        (
            {"kind": "action", "name": "omni.kit.window.file/save"},
            [
                "Run the action omni.kit.window.file/save of Omniverse.",
                'Its author says: "File->Save" "Save the current stage"',
                "Without parameters.",
                "Selected now: nothing.",
                "Omniverse does not say whether Ctrl+Z undoes it.",
            ],
        ),
        (
            {"kind": "command", "name": "SelectAllCommand", "parameters": {"value": [1]}},
            [
                "Run the command SelectAll of Omniverse.",
                'Its author says: "Select all prims."',
                "With: {",
                '  "value": [',
                "    1",
                "  ]",
                "}",
                "Selected now: nothing.",
                "Ctrl+Z undoes it.",
            ],
        ),
        (
            {"kind": "setting", "name": ISO, "value": 200},
            [f"Change the setting {ISO} of Omniverse.", "From: 100.0", "To: 200.0", "Ctrl+Z undoes it."],
        ),
        (
            {"kind": "setting", "name": "/persistent/app/stage/upAxis", "value": "Y"},
            [
                "Change the setting /persistent/app/stage/upAxis of Omniverse.",
                'From: "Z"',
                'To: "Y"',
                "Omniverse remembers it after it closes.",
                "Ctrl+Z undoes it.",
            ],
        ),
        (
            {"kind": "extension", "name": "omni.kit.window.script_editor", "value": True},
            [
                "Turn on the extension omni.kit.window.script_editor of Omniverse.",
                'Its author says: "Script Editor" "Python script editor"',
                "It turns on the extensions that this one needs too, and can download them. Omniverse can "
                "stand still meanwhile. An extension runs code of its author.",
                "Ctrl+Z does not undo it.",
            ],
        ),
        (
            {"kind": "extension", "name": "omni.physx.bundle", "value": False},
            [
                "Turn off the extension omni.physx.bundle of Omniverse.",
                'Its author says: "Physics" "Everything for simulating physics"',
                "It turns off the extensions that need this one too, which can be LM Chat itself.",
                "Ctrl+Z does not undo it.",
            ],
        ),
    ],
)
def test_the_question_says_all_that_it_does(app: App, arguments: JsonObject, lines: list[str]) -> None:
    assert app.tool.preview(arguments).splitlines() == lines
    assert app.is_untouched


def test_nothing_hidden_gets_past_the_user(app: App) -> None:
    text = app.tool.preview({"kind": "command", "name": "SelectAll", "parameters": {"path": "a\u202eb\nc"}})
    assert "\u202e" not in text
    assert "a\\u202eb\\nc" in text


@pytest.mark.parametrize(
    ("path", "words"),
    [
        ("/app/extensions/registryEnabled", "which extensions Omniverse runs"),
        ("/persistent/app/exts/enabled", "which extensions Omniverse runs"),
        ("/exts/omni.services.transport.server.http/port", "other computers reach this Omniverse"),
        ("/app/livestream/enabled", "other computers reach this Omniverse"),
        ("/exts/omni.kit.debug.python/host", "other computers reach this Omniverse"),
        ("/crashreporter/enabled", "what Omniverse reports"),
        ("/app/scripting/ignoreWarningDialog", "the scripts inside a scene, without a question"),
        ("/persistent/app/omni.graph.scriptnode/opt_in", "the scripts inside a scene, without a question"),
    ],
)
def test_the_question_says_what_to_look_at(app: App, path: str, words: str) -> None:
    app.catalog.settings[path] = 0
    assert words in app.tool.must_ask({"kind": "setting", "name": path, "value": 1})


@pytest.mark.parametrize(
    ("arguments", "reason"),
    [
        ({"kind": "setting", "name": ISO, "value": 1}, ""),
        ({"kind": "action", "name": "omni.kit.selection/all"}, ""),
        ({"kind": "command", "name": "SelectAll", "parameters": {"value": "description"}}, ""),
        (
            {
                "kind": "command",
                "name": "SelectAll",
                "parameters": {"path": "/A.inputs:script", "value": "x"},
            },
            "it has to do with code that runs",
        ),
        (
            {"kind": "command", "name": "SelectAll", "parameters": {"value": [{"file": "//server/a.usd"}]}},
            "it names another machine",
        ),
        (
            {"kind": "setting", "name": "/rtx/rendermode", "value": "\\\\server\\share\\a.usd"},
            "it names another machine",
        ),
        (
            {"kind": "setting", "name": "/rtx/rendermode", "value": "example.com:8080"},
            "it names another machine",
        ),
        ({"kind": "setting", "name": "/rtx/rendermode", "value": "0.0.0.0"}, OTHERS_REACH),  # noqa: S104
        (
            {
                "kind": "command",
                "name": "SelectAll",
                "parameters": {"path": "/persistent/app/livestream/port"},
            },
            OTHERS_REACH,
        ),
        (
            {"kind": "command", "name": "SelectAll", "parameters": {"value": "import os; os.system('x')"}},
            "it has to do with code that runs",
        ),
        (
            {"kind": "extension", "name": "omni.kit.window.script_editor", "value": True},
            "it has to do with code that runs",
        ),
    ],
)
def test_the_question_says_what_to_look_at_in_the_parameters(
    app: App, arguments: JsonObject, reason: str
) -> None:
    assert app.tool.must_ask(arguments) == reason


async def test_the_user_knows_what_is_selected_and_it_stays_like_that(app: App) -> None:
    """The model selects without asking, and many actions work on the selection."""
    app.view.selection = ("/World/Cube",)
    arguments: JsonObject = {"kind": "command", "name": "HideUnselected"}
    assert 'Selected now: "/World/Cube".' in app.tool.preview(arguments)
    app.view.selection = ()
    with pytest.raises(ToolExecutionError, match="the selection changed after the user was asked"):
        await app.tool.run(arguments)
    assert app.is_untouched


async def test_a_yes_is_for_one_run_of_that_call(app: App) -> None:
    select: JsonObject = {"kind": "action", "name": "omni.kit.selection/all"}
    change: JsonObject = {"kind": "setting", "name": ISO, "value": 200}
    for asked, sent in ((None, select), (None, change), (change, select), (select, change)):
        if asked is not None:
            app.tool.preview(asked)
        with pytest.raises(ToolExecutionError, match="not run"):
            await app.tool.run(sent)
        assert app.is_untouched
    await app.run(**select)
    with pytest.raises(ToolExecutionError, match="not run"):
        await app.tool.run(select)


def test_the_user_sees_all_that_the_model_can_select(app: App) -> None:
    app.view.selection = tuple(f"/World/{'x' * 300}_{number}" for number in range(MAX_PATHS))
    text = app.tool.preview({"kind": "action", "name": "omni.kit.selection/all"})
    assert all(path in text for path in app.view.selection)
    assert " more." not in text


async def test_the_model_gets_no_key_and_no_path_of_what_a_function_says(app: App) -> None:
    app.runner.report = RunReport("C:/Users/someone/a.usd api_key=abcd1234")
    answer = await app.run(kind="action", name="omni.kit.selection/all")
    assert answer.endswith("It returned: [a path] api_key=[redacted]")
    app.runner.fails = "no file C:/Users/someone/a.usd"
    with pytest.raises(ToolExecutionError) as error:
        await app.run(kind="action", name="omni.kit.selection/all")
    assert "someone" not in str(error.value)


def test_the_user_sees_the_old_value_and_the_model_no_path_of_theirs(app: App) -> None:
    app.catalog.settings["/app/folder"] = "C:/Users/someone/plans"
    arguments: JsonObject = {"kind": "setting", "name": "/app/folder", "value": "C:/Users/someone/plans"}
    with pytest.raises(ToolExecutionError) as error:
        app.tool.preview(arguments)
    assert "someone" not in str(error.value)
    assert 'From: "C:/Users/someone/plans"' in app.tool.preview({**arguments, "value": "D:/x"})


# --------------------------------------------------------------------------- what it does


async def test_an_action(app: App) -> None:
    app.runner.report = RunReport("done\u200b")
    answer = await app.run(kind="action", name="omni.kit.selection/all")
    assert answer == (
        "Ran the action omni.kit.selection/all. It left nothing for Ctrl+Z so far. It returned: done\\u200b"
    )
    assert app.runner.ran == [("omni.kit.selection/all", {})]


async def test_a_command(app: App) -> None:
    app.runner.report = RunReport(undo_step=True)
    parameters: JsonObject = {"path": "/World"}
    answer = await app.run(kind="command", name="HideUnselected", parameters=parameters)
    assert answer == "Ran the command HideUnselected. It left a step for Ctrl+Z."
    assert app.runner.ran == [("HideUnselected", {"path": "/World"})]


async def test_an_action_that_goes_on_promises_nothing_about_ctrl_z(app: App) -> None:
    app.runner.report = RunReport(undo_step=None)
    answer = await app.run(kind="action", name="omni.kit.selection/all")
    assert answer.endswith("It is still at work, so what it leaves for Ctrl+Z is not known yet.")


async def test_a_long_result_is_cut(app: App) -> None:
    app.runner.report = RunReport("x" * 10_000)
    assert len(await app.run(kind="action", name="omni.kit.selection/all")) < 2_200


async def test_a_setting_that_omniverse_does_not_keep(app: App) -> None:
    app.runner.keeps_settings = False
    with pytest.raises(ToolExecutionError, match=f"did not keep that value. {ISO} is 100.0 now"):
        await app.run(kind="setting", name=ISO, value=1e9)


async def test_a_setting(app: App) -> None:
    assert await app.run(kind="setting", name=ISO, value=200) == (
        f"{ISO} was 100.0, now 200.0. It left a step for Ctrl+Z."
    )
    assert app.catalog.settings[ISO] == 200.0


async def test_an_extension(app: App) -> None:
    name = "omni.kit.window.script_editor"
    assert await app.run(kind="extension", name=name, value="true") == (
        f"{name} is now on. Ctrl+Z does not undo it."
    )
    assert name in app.catalog.enabled


async def test_what_omniverse_says_about_a_failure_reaches_the_model(app: App) -> None:
    app.runner.fails = "the action x failed: it may have done a part of its work"
    with pytest.raises(ToolExecutionError, match="a part of its work"):
        await app.run(kind="action", name="omni.kit.selection/all")


@pytest.mark.parametrize(
    ("path", "value", "kept"),
    [
        ("/rtx/post/tonemap/op", 3, 3),
        ("/rtx/post/tonemap/op", 3.0, 3),
        ("/rtx/post/tonemap/op", "3", 3),
        ("/rtx/post/tonemap/op", 0.5, 0.5),  # a file can say 1 for a number that takes decimals
        (ISO, 1, 1.0),
        ("/app/viewport/grid/enabled", False, False),
        ("/app/viewport/grid/enabled", "false", False),
        ("/rtx/rendermode", "PathTracing", "PathTracing"),
        ("/rtx/rendermode", "3", "3"),
        ("/a/color", [1, 0, "0.5"], [1.0, 0.0, 0.5]),
    ],
)
async def test_a_setting_keeps_its_type(app: App, path: str, value: JsonValue, kept: JsonValue) -> None:
    app.catalog.settings["/a/color"] = [0.0, 0.0, 0.0]
    await app.run(kind="setting", name=path, value=value)
    assert app.catalog.settings[path] == kept
    assert type(app.catalog.settings[path]) is type(kept)


# --------------------------------------------------------------------------- what it does not do


@pytest.mark.parametrize(
    "arguments",
    [
        {"kind": "action", "name": "orlandodorival.lm_chat/toggle_window"},
        {"kind": "command", "name": "LMChatReserveTransformSpecs"},
        {"kind": "setting", "name": "/exts/orlandodorival.lm_chat/window", "value": "off"},
        {"kind": "setting", "name": "/exts/OrlandoDorival.LM_Chat/window", "value": "off"},
        {"kind": "setting", "name": "/rtx/rendermode", "value": "orlandodorival.lm_chat"},
        {"kind": "setting", "name": "/app/exts/enabled", "value": ["other.ext", "omni.a"]},
        {"kind": "extension", "name": "orlandodorival.lm_chat", "value": False},
        {"kind": "extension", "name": "orlandodorival.lm_chat-2.3.0", "value": False},
        {"kind": "command", "name": "SelectAll", "parameters": {"path": "/exts/orlandodorival.lm_chat"}},
        {
            "kind": "command",
            "name": "SelectAll",
            "parameters": {"value": {"orlandodorival.lm_chat": {"x": 1}}},
        },
    ],
)
async def test_lm_chat_does_not_touch_itself_and_does_not_ask(app: App, arguments: JsonObject) -> None:
    app.catalog.settings["/app/exts/enabled"] = ["orlandodorival.lm_chat", "omni.a"]
    for call in (app.tool.preview, app.tool.run):
        with pytest.raises(ToolExecutionError, match="LM Chat does not change itself"):
            result = call(arguments)
            if not isinstance(result, str):
                await result
    assert app.is_untouched


@pytest.mark.parametrize(
    ("arguments", "fragment"),
    [
        ({"kind": "action", "name": "omni.kit.selection/select_all"}, "The closest: omni.kit.selection/all"),
        ({"kind": "command", "name": "MakeCoffee"}, "Look for it with find_omniverse_functions"),
        ({"kind": "setting", "name": "/rtx/post/filmIso", "value": 1}, f"The closest: {ISO}"),
        ({"kind": "setting", "name": "/rtx/post/tonemap", "value": 1}, "has no setting"),
        ({"kind": "extension", "name": "omni.physx", "value": True}, "The closest: omni.physx.bundle"),
        ({"kind": "action", "name": "lm chat window"}, "has no action"),
        ({"kind": "command", "name": "SelectAll", "parameters": {"where": 1}}, "It takes path: str"),
        ({"kind": "command", "name": "ChangeSetting", "parameters": {"path": ISO}}, "use the kind 'setting'"),
        ({"kind": "setting", "name": ISO, "value": "bright"}, "must be a number"),
        ({"kind": "setting", "name": ISO, "value": True}, "must be a number"),
        ({"kind": "setting", "name": ISO, "value": "Infinity"}, "must be a number"),
        ({"kind": "setting", "name": "/rtx/post/aa/op", "value": [1]}, "must be a number"),
        ({"kind": "setting", "name": "/app/viewport/grid/enabled", "value": 1}, "must be true or false"),
        ({"kind": "setting", "name": "/rtx/rendermode", "value": 1}, "must be a text"),
        ({"kind": "extension", "name": "omni.physx.bundle", "value": "off"}, "must be true or false"),
        ({"kind": "setting", "name": ISO}, "needs 'value'"),
        ({"kind": "setting", "name": ISO, "parameters": {"value": 1}}, "takes 'value', not 'parameters'"),
        ({"kind": "action", "name": "omni.kit.selection/all", "value": 1}, "takes 'parameters', not 'value'"),
        ({"kind": "action", "name": "omni.kit.selection/all", "parameters": [1]}, "must be an object"),
        ({"kind": "action", "name": " "}, "'name' must be"),
        ({"kind": "menu", "name": "x"}, "'kind' must be one of"),
        ({"kind": "action", "name": "x", "why": 1}, 'unknown field(s) "why"'),
        (
            {"kind": "command", "name": "SelectAll", "parameters": {"path": "x" * 20_001}},
            "longer than 20000 characters",
        ),
        (
            {"kind": "setting", "name": "/rtx/rendermode", "value": "x" * 20_001},
            "longer than 20000 characters",
        ),
        ({"kind": "setting", "name": "/persistent/app/file/recentFiles/0", "value": "x"}, "has no setting"),
    ],
)
async def test_a_call_that_cannot_work_is_not_asked(app: App, arguments: JsonObject, fragment: str) -> None:
    with pytest.raises(ToolArgumentError) as error:
        app.tool.preview(arguments)
    assert fragment in str(error.value)
    assert "orlandodorival" not in str(error.value)
    assert app.is_untouched


@pytest.mark.parametrize(
    ("path", "value", "shown"), [(ISO, 100, "100.0"), ("/exts/some.cloud/apiKey", "abcdef", '"[redacted]"')]
)
def test_a_setting_that_is_like_that_already(app: App, path: str, value: JsonValue, shown: str) -> None:
    with pytest.raises(ToolExecutionError) as error:
        app.tool.preview({"kind": "setting", "name": path, "value": value})
    assert str(error.value).endswith(f"{path} is already {shown}")
