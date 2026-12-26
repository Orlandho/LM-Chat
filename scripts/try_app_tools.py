# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Use the tools about Omniverse itself in a real app, without a model, and write what each one said.

    kit.exe <app>.kit --portable-root <new folder> --ext-folder exts --enable orlandodorival.lm_chat \
        --exec "scripts/try_app_tools.py --folder C:/tmp/new-folder --out C:/tmp/tools-110.4.2.txt"

It runs inside Kit, so give it an app with menus and a 3D view: the Kit tests of the tools have neither. It works
on scenes of its own, in ``--folder``, and puts the settings back. The question of each call goes to the file and
is taken as approved, but for two settings that open the app to other programs: there it only asks. A line that starts with ``LOOK`` is not what LM Chat expects. Kit closes at the end, unless
``--stay`` is given. The file can have settings of the app in it: it is not for publishing.
"""

import argparse
import asyncio
import sys
import traceback
from importlib import import_module
from pathlib import Path

BASE = "orlandodorival.lm_chat."
LINES = []
QUERIES = (
    "play the timeline",
    "step one frame",
    "snap to grid",
    "toggle grid",
    "select all",
    "duplicate",
    "group prims",
    "create material",
    "assign material",
    "add a reference",
    "create a light",
    "undo",
    "film iso",
    "render mode path tracing",
    "depth of field",
    "motion blur",
    "camera speed",
    "physics",
    "script editor",
    "save as",
    "wireframe",
    "hide",
)


def note(text):
    LINES.append(text)
    print(f"[lm-chat] {text}")


def look(name, is_right, what=""):
    note(f"{'ok  ' if is_right else 'LOOK'} {name}{f': {what}' if what and not is_right else ''}")


async def frames(count=3):
    app = import_module("omni.kit.app").get_app()
    for _ in range(count):
        await app.next_update_async()


class Tools:
    """The tools of LM Chat with the adapters that the extension gives them."""

    def __init__(self):
        self.catalog = import_module(BASE + "kit.function_catalog").KitFunctionCatalog()
        tools = import_module(BASE + "tools.app_tools").make_app_tools(
            self.catalog,
            import_module(BASE + "kit.function_runner").KitFunctionRunner(),
            import_module(BASE + "kit.scene_view").KitSceneView(),
            import_module(BASE + "kit.stage_files").KitStageFiles(),
        )
        self.by_name = {tool.spec.name: tool for tool in tools}

    async def use(self, name, /, between=None, only_ask=False, **arguments):
        """Ask and run, with ``between`` in the time that the user takes. Returns the question and the answer.

        ``only_ask``: the question is what matters, and the call does not run.
        """
        tool = self.by_name[name]
        try:
            question = tool.preview(arguments)
            if reason := tool.must_ask(arguments):
                question += f"\n(look closely: {reason})"
        except Exception as error:
            question, answer = "", f"{type(error).__name__}: {error}"
        else:
            if between is not None:
                between()
                await frames()
            try:
                answer = "(not run)" if only_ask else await tool.run(arguments)
            except Exception as error:
                answer = f"{type(error).__name__}: {error}"
        note(f"\n> {name} {arguments}")
        for title, text in (("asks", question), ("says", answer)):
            for line in text.splitlines():
                note(f"  {title}: {line}")
        await frames()
        return question, answer


def cube(name):
    execute = import_module("omni.kit.commands").execute
    execute("CreatePrimWithDefaultXform", prim_type="Cube", prim_path=f"/World/{name}", select_new_prim=False)


async def what_kit_gives(tools):
    """What the documents of Kit do not say, and LM Chat had to guess."""
    context = import_module("omni.usd").get_context()
    note(f"new_stage() returns {context.new_stage()!r}")
    states = [context.has_pending_edit()]
    cube("First")
    for _ in range(4):
        states.append(context.has_pending_edit())
        await frames(1)
    note(f"has_pending_edit: before an edit, right after it, and in the next frames: {states}")
    registry = import_module("omni.kit.actions.core").get_action_registry()
    actions = registry.get_all_actions()
    kinds = {
        f"{type(a.parameters).__name__}, {'with' if a.parameters else 'without'} parameters" for a in actions
    }
    values = {type(value).__name__ for a in actions for value in dict(a.parameters or {}).values()}
    note(f"{len(actions)} actions. Their parameters: {sorted(kinds)}. The values: {sorted(values)}")
    kind = import_module(BASE + "domain.app_functions").FunctionKind
    is_offered = import_module(BASE + "tools.omniverse_tools").is_offered
    for each in kind:
        functions = list(tools.catalog.functions(each))
        note(f"{len(functions)} of the kind {each}, and {sum(map(is_offered, functions))} for the model")


async def searches(tools):
    for query in QUERIES:
        await tools.use("find_omniverse_functions", query=query)


async def view(tools):
    context = import_module("omni.usd").get_context()
    viewport = import_module("omni.kit.viewport.utility").get_active_viewport()
    for camera, path in (("top", "Top"), ("front", "Front"), ("right", "Right"), ("perspective", "Persp")):
        await tools.use("set_view", action="use_camera", camera=camera)
        look(f"the view is the {camera} one", str(viewport.camera_path) == f"/OmniverseKit_{path}")
    await tools.use("set_view", action="select", paths=["/World/First"])
    look("First is selected", context.get_selection().get_selected_prim_paths() == ["/World/First"])
    before = str(viewport.transform)
    _, answer = await tools.use("set_view", action="frame")
    look(
        "the view moved, and the answer knows",
        (str(viewport.transform) != before) == ("now frames" in answer),
    )
    entries = len(import_module("omni.kit.undo").get_undo_stack())
    await tools.use("set_view", action="frame", paths=["/World/First"])
    left = len(import_module("omni.kit.undo").get_undo_stack()) - entries
    note(f"to frame left {left} steps for Ctrl+Z")


async def functions(tools):
    settings = import_module("carb.settings").get_settings()
    undo = import_module("omni.kit.undo").undo
    path = "/rtx/post/tonemap/filmIso"
    old = settings.get(path)
    if old is not None:
        await tools.use("run_omniverse_function", kind="setting", name=path, value=old * 2)
        look("the setting changed", settings.get(path) == old * 2, repr(settings.get(path)))
        undo()
        look("Ctrl+Z put it back", settings.get(path) == old, repr(settings.get(path)))
    for name in ("omni.kit.viewport.actions/toggle_grid_visibility",) * 2 + ("omni.kit.selection/all",):
        await tools.use("run_omniverse_function", kind="action", name=name)
    select = import_module("omni.usd").get_context().get_selection().set_selected_prim_paths
    _, answer = await tools.use(
        "run_omniverse_function",
        between=lambda: select([], True),
        kind="action",
        name="omni.kit.selection/all",
    )
    look("it does not run when the selection changed", "selection changed" in answer)
    cube("Second")
    await tools.use("run_omniverse_function", kind="command", name="SelectAll")
    await tools.use("run_omniverse_function", kind="action", name="omni.kit.window.script_editor/open")
    for risky, value in (
        ("/exts/omni.kit.debug.python/host", "0.0.0.0"),
        ("/app/scripting/ignoreWarningDialog", True),
    ):
        if settings.get(risky) is not None:
            question, _ = await tools.use(
                "run_omniverse_function", only_ask=True, kind="setting", name=risky, value=value
            )
            look("the question warns", "look closely" in question)


async def files(tools, folder):
    context = import_module("omni.usd").get_context()
    first, second = str(folder / "first.usda"), str(folder / "second.usda")
    _, answer = await tools.use("scene_file", action="save_as", path=first)
    look("it saved the scene", Path(first).is_file() and "Saved" in answer)
    look("the file is the open one", Path(context.get_stage_url()) == Path(first), context.get_stage_url())
    cube("Third")
    await frames()
    _, answer = await tools.use("scene_file", action="new")
    look(
        "a new scene is refused with changes that are not saved",
        "not saved" in answer and "open now" not in answer,
    )
    question, _ = await tools.use("scene_file", action="save")
    look("nothing is left to save", not context.has_pending_edit())
    await tools.use("scene_file", action="save_as", path=second)
    question, _ = await tools.use("scene_file", action="save_as", path=first)
    look("the question says that a file is written over", "WRITTEN OVER" in question)
    _, answer = await tools.use(
        "scene_file", between=lambda: cube("Late"), action="open", path=second, discard_changes=True
    )
    look("it does not open when there is something new to lose", "changed after" in answer)
    question, answer = await tools.use("scene_file", action="open", path=second, discard_changes=True)
    look("the question says what is lost", "LOST" in question)
    look("the other scene is open", Path(context.get_stage_url()) == Path(second), context.get_stage_url())
    _, answer = await tools.use("scene_file", action="new")
    look("a new scene is open", bool(context.is_new_stage()) and "open now" in answer)


async def main():
    parser = argparse.ArgumentParser(description="Use the tools of LM Chat about Omniverse itself.")
    parser.add_argument("--folder", required=True, help="a new folder for the scenes of this script")
    parser.add_argument("--out", required=True, help="the text file to write")
    parser.add_argument("--stay", action="store_true", help="leave Kit open at the end")
    options = parser.parse_args(sys.argv[1:])
    folder = Path(options.folder)
    folder.mkdir(parents=True)  # it has to be new
    await frames(120)  # the extensions of the app add their menus during the first frames
    try:
        tools = Tools()
        for step in (what_kit_gives, searches, view, functions, lambda t: files(t, folder)):
            try:
                await step(tools)
            except Exception:
                note(f"LOOK this step stopped:\n{traceback.format_exc()}")
    finally:
        Path(options.out).write_text("\n".join(LINES) + "\n", encoding="utf-8")
        print(f"[lm-chat] done: {options.out}")
        if not options.stay:
            import_module("omni.kit.app").get_app().post_quit()


asyncio.ensure_future(main())
