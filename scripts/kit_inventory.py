# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""List what an Omniverse app lets a program do, and try the few functions that LM Chat would use.

    kit.exe <app>.kit --portable-root <new folder> --exec "scripts/kit_inventory.py --out C:/tmp/kit-110.4.2"

It runs inside Kit, so give it the app that the user normally opens: the menus and most actions come from the
extensions of that app. It writes two files:

- <out>.txt: how many actions, commands, settings and menu entries there are, how many menu entries run a
  registered action, and the result of each try;
- <out>.json: all of them, with names, descriptions and parameters.

The tries work on a new empty stage. Nothing is saved, and each setting is put back. Of the settings, only the
names and types are written, never the values, and neither the recent files nor any name that is a path: those
can say things about the user. Kit closes at the end, unless ``--stay`` is given.
"""


import argparse
import asyncio
import inspect
import json
import re
import sys
import traceback
from importlib import import_module

RESULT = {"errors": {}, "tries": {}}


def section(name):
    """Keep what the function returns under ``name``, or its error: one missing extension stops nothing."""

    def wrap(function):
        try:
            RESULT[name] = function()
        except Exception as error:
            RESULT[name] = None
            RESULT["errors"][name] = f"{type(error).__name__}: {error}"
        return function

    return wrap


def text(value, limit=200):
    return " ".join(str(value or "").split())[:limit]


def list_everything():
    @section("app")
    def _():
        app = import_module("omni.kit.app").get_app()
        return {"kit": app.get_kit_version(), "app": app.get_app_name(), "build": app.get_build_version()}

    @section("extensions")
    def _():
        manager = import_module("omni.kit.app").get_app().get_extension_manager()
        return sorted(ext["id"] for ext in manager.get_extensions() if ext.get("enabled"))

    @section("actions")
    def _():
        actions = import_module("omni.kit.actions.core").get_action_registry().get_all_actions()
        return [
            {
                "extension": a.extension_id,
                "id": a.id,
                "name": text(a.display_name),
                "description": text(a.description),
                "tag": text(a.tag),
                "parameters": {str(k): text(v, 80) for k, v in dict(a.parameters or {}).items()},
                "requires_parameters": bool(a.requires_parameters),
            }
            for a in sorted(actions, key=lambda a: (a.extension_id, a.id))
        ]

    @section("commands")
    def _():
        commands = {}
        for cls in import_module("omni.kit.commands").get_commands_list():
            try:
                signature = str(inspect.signature(cls.__init__))
            except (TypeError, ValueError):
                signature = "?"
            commands[f"{cls.__module__}.{cls.__name__}"] = {
                "name": cls.__name__.removesuffix("Command"),
                "undo": callable(getattr(cls, "undo", None)),
                "signature": text(signature, 400),
                "doc": text((cls.__doc__ or "").strip().split("\n")[0]),
            }
        return commands

    @section("settings")
    def _():
        settings = import_module("carb.settings").get_settings()
        names = {}

        def walk(value, path):
            if isinstance(value, dict):
                for key, inner in value.items():
                    # A key can be the path of a file of the user, and those stay out.
                    walk(inner, f"{path}/{'<path>' if re.search(r'[/:]|\\\\', str(key)) else key}")
            else:
                names[path] = type(value).__name__

        for root in ("/rtx", "/rtx-transient", "/omni", "/app", "/persistent", "/exts", "/physics"):
            walk(settings.get(root), root)
        return names

    @section("menus")
    def _():
        rows = []

        def walk(items, path, depth):
            for item in items or ():
                name = text(getattr(item, "name", ""))
                sub = getattr(item, "sub_menu", None)
                action = getattr(item, "onclick_action", None)
                if not name or "recent" in name.lower():  # the recent files are the user's
                    continue
                if sub and depth < 6:
                    walk(sub, f"{path}/{name}", depth + 1)
                else:
                    runs = "action" if action else "function" if getattr(item, "onclick", None) else "nothing"
                    rows.append({"entry": f"{path}/{name}", "runs": runs, "action": list(action or ())})

        merged = import_module("omni.kit.menu.utils").get_merged_menus()
        for menu, entry in dict(merged).items():
            walk(entry.get("items") if isinstance(entry, dict) else entry, str(menu), 0)
        return rows

    @section("hotkeys")
    def _():
        registry = import_module("omni.kit.hotkeys.core").get_hotkey_registry()
        return [
            {
                "keys": text(getattr(h, "key_text", "")),
                "extension": text(getattr(h, "action_extension_id", None) or getattr(h, "hotkey_ext_id", "")),
                "action": text(getattr(h, "action_id", "")),
            }
            for h in registry.get_all_hotkeys()
        ]

    @section("toolbar")
    def _():
        toolbar = import_module("omni.kit.widget.toolbar").get_instance()
        return {
            name: text(value, 2000)
            for name, value in vars(toolbar).items()
            if "widget" in name.lower() or "group" in name.lower()
        }


async def frames(count=3):
    app = import_module("omni.kit.app").get_app()
    for _ in range(count):
        await app.next_update_async()


async def attempt(name, coroutine):
    try:
        outcome = await coroutine
        RESULT["tries"][name] = "yes" if outcome is True else f"NO: {outcome!r}"
    except Exception as error:
        RESULT["tries"][name] = f"ERROR {type(error).__name__}: {error}"


async def try_functions():
    context = import_module("omni.usd").get_context()
    await context.new_stage_async()
    await frames()
    commands = import_module("omni.kit.commands")
    undo = import_module("omni.kit.undo")

    async def select():
        commands.execute("CreatePrimWithDefaultXform", prim_type="Cube", prim_path="/LmChatTry")
        selection = context.get_selection()
        selection.set_selected_prim_paths(["/LmChatTry"], True)
        await frames()
        return list(selection.get_selected_prim_paths()) == ["/LmChatTry"]

    async def select_with_command():
        old = context.get_selection().get_selected_prim_paths()
        commands.execute("SelectPrims", old_selected_paths=old, new_selected_paths=[], expand_in_stage=True)
        await frames()
        emptied = not context.get_selection().get_selected_prim_paths()
        undo.undo()
        await frames()
        return emptied and context.get_selection().get_selected_prim_paths() == old

    async def simulate():
        timeline = import_module("omni.timeline").get_timeline_interface()
        states = []
        for step in ("play", "pause", "stop"):
            getattr(timeline, step)()
            now = (timeline.is_playing(), timeline.is_stopped())
            await frames()
            states.append((step, now, (timeline.is_playing(), timeline.is_stopped())))
        RESULT["timeline_states"] = states  # (what, right after the call, some frames later)
        return [later for _, _, later in states] == [(True, False), (False, False), (False, True)]

    async def simulate_at_once():
        timeline = import_module("omni.timeline").get_timeline_interface()
        timeline.play()
        timeline.commit()
        playing = timeline.is_playing()
        timeline.stop()
        timeline.commit()
        return playing and timeline.is_stopped()

    async def render_setting():
        settings = import_module("carb.settings").get_settings()
        path = "/rtx/post/tonemap/filmIso"
        before = settings.get(path)
        settings.set(path, 123.0)
        await frames()
        changed = settings.get(path) == 123.0
        settings.set(path, before) if before is not None else settings.destroy_item(path)
        return changed and settings.get(path) == before

    async def setting_with_undo():
        settings = import_module("carb.settings").get_settings()
        path = "/exts/orlandodorival.lm_chat_try/value"
        settings.set(path, 1)
        commands.execute("ChangeSetting", path=path, value=2)
        changed = settings.get(path) == 2
        undo.undo()
        restored = settings.get(path) == 1
        settings.destroy_item(path)
        return changed and restored

    async def camera():
        view = import_module("omni.kit.viewport.utility").get_active_viewport()
        before = str(view.camera_path)
        view.camera_path = "/OmniverseKit_Top"
        await frames()
        changed = str(view.camera_path) == "/OmniverseKit_Top"
        view.camera_path = before
        return changed

    async def viewport_action():
        registry = import_module("omni.kit.actions.core").get_action_registry()
        view = import_module("omni.kit.viewport.utility").get_active_viewport()
        action = registry.get_action("omni.kit.viewport.actions", "top_camera")
        if action is None:
            return "this action is not registered here"
        before = str(view.camera_path)
        action.execute()
        await frames(10)
        after = str(view.camera_path)
        view.camera_path = before
        return "Top" in after or f"the camera is {after}"

    async def frame_selection():
        utility = import_module("omni.kit.viewport.utility")
        return bool(utility.frame_viewport_prims(utility.get_active_viewport(), ["/LmChatTry"]))

    for name, function in (
        ("select a prim", select),
        ("select with SelectPrims, and undo it", select_with_command),
        ("play, pause and stop", simulate),
        ("play and stop at once, with commit", simulate_at_once),
        ("change a render setting, and put it back", render_setting),
        ("change a setting with ChangeSetting, and undo it", setting_with_undo),
        ("change the camera of the viewport", camera),
        ("run a registered action: the top camera", viewport_action),
        ("frame a prim in the viewport", frame_selection),
    ):
        await attempt(name, function())
    await context.new_stage_async()


def summary():
    lines = [f"Kit: {RESULT.get('app')}"]
    for name in ("extensions", "actions", "commands", "settings", "menus", "hotkeys"):
        found = RESULT.get(name)
        lines.append(f"{name}: {len(found) if found is not None else 'could not be read'}")
    commands = (RESULT.get("commands") or {}).values()
    lines.append(f"commands with undo: {sum(c['undo'] for c in commands)}")
    actions = RESULT.get("actions") or ()
    lines.append(f"actions with a description: {sum(bool(a['description']) for a in actions)}")
    lines.append(f"actions that need parameters: {sum(a['requires_parameters'] for a in actions)}")
    known = {(a["extension"], a["id"]) for a in actions}
    menus = RESULT.get("menus") or ()
    for runs in ("action", "function", "nothing"):
        lines.append(f"menu entries that run {runs}: {sum(m['runs'] == runs for m in menus)}")
    lost = [m["entry"] for m in menus if m["action"] and tuple(m["action"][:2]) not in known]
    lines.append(f"menu entries whose action is not registered: {len(lost)}")
    lines += ["", "Tries:"] + [f"- {name}: {outcome}" for name, outcome in RESULT["tries"].items()]
    lines += ["", "Could not be read:"] + [f"- {name}: {error}" for name, error in RESULT["errors"].items()]
    return "\n".join(lines) + "\n"


async def main():
    parser = argparse.ArgumentParser(description="List what this Omniverse app lets a program do.")
    parser.add_argument("--out", required=True, help="where to write, without the .txt and .json")
    parser.add_argument("--stay", action="store_true", help="leave Kit open at the end")
    options = parser.parse_args(sys.argv[1:])
    await frames(120)  # the extensions of the app add their menus during the first frames
    list_everything()
    try:
        await try_functions()
    except Exception:
        RESULT["errors"]["tries"] = traceback.format_exc()
    with open(options.out + ".json", "w", encoding="utf-8") as file:
        json.dump(RESULT, file, indent=1, default=str)
    with open(options.out + ".txt", "w", encoding="utf-8") as file:
        file.write(summary())
    print(f"[lm-chat] done: {options.out}.txt")
    if not options.stay:
        import_module("omni.kit.app").get_app().post_quit()


asyncio.ensure_future(main())
