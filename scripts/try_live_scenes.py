# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Make scenes that move with the tools of LM Chat in a real app, without a model, and write what they said.

    kit.exe <app>.kit --portable-root <new folder> --ext-folder exts --enable orlandodorival.lm_chat \
        --exec "scripts/try_live_scenes.py --folder C:/tmp/new-folder --out C:/tmp/scenes-107.3.7.txt"

It runs inside Kit. Give it an app with a window, and with ``omni.physx`` on the disk for the parts on
physics. It opens scenes of its own, from ``--folder``, and leaves each one there. A line that starts with
``LOOK`` is not what LM Chat expects, and a line that starts with ``note`` is what the documents of Kit do not
say. Kit closes at the end, unless ``--stay`` is given.
"""

import argparse
import asyncio
import math
import sys
import time
import traceback
from importlib import import_module
from pathlib import Path

BASE = "orlandodorival.lm_chat."
LINES = []
FPS = 24
EMPTY = f"""#usda 1.0
(
    defaultPrim = "World"
    endTimeCode = {10 * FPS}
    metersPerUnit = 1
    startTimeCode = 0
    timeCodesPerSecond = {FPS}
    upAxis = "Z"
)

def Xform "World"
{{
    def DistantLight "Sun"
    {{
        float inputs:intensity = 3000
        double3 xformOp:rotateXYZ = (40, 20, 0)
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
    }}
}}
"""


def note(text):
    LINES.append(text)
    print(f"[lm-chat] {text}")


def look(name, is_right, what=""):
    note(f"{'ok  ' if is_right else 'LOOK'} {name}{f': {what}' if what and not is_right else ''}")


async def frames(count=3):
    app = import_module("omni.kit.app").get_app()
    for _ in range(count):
        await app.next_update_async()


async def until(condition, seconds):
    end = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > end:
            return False
        await frames(1)
    return True


def cube(name, place, half, kind="Cube", **more):
    """The operations for one object. ``half`` of each side, because a new shape is 2 units wide."""
    path = f"/World/{name}"
    return [
        {"action": "create_prim", "path": path, "prim_type": kind},
        {"action": "set_transform", "path": path, "translate": place, "scale": half, **more},
    ]


def body(kind, *names, **more):
    return [{"action": "set_physics", "path": f"/World/{name}", "body": kind, **more} for name in names]


FLOOR = cube("Floor", [0, 0, -0.1], [10, 10, 0.1])
DOOR = cube("Door", [0, 0, 1], [0.05, 0.5, 1])


class Scenes:
    """The tools of LM Chat, with the parts that the running extension gives them."""

    def __init__(self, folder):
        self.folder = folder
        self.context = import_module("omni.usd").get_context()
        self.timeline = import_module("omni.timeline").get_timeline_interface()
        self.playback = import_module(BASE + "kit.extension").get_extension().playback
        self.simulation = import_module(BASE + "kit.playback").physx_simulation()
        make = import_module(BASE + "tools.scene_tools").make_scene_tools
        tools = [*make(import_module(BASE + "kit.scene_gateway").KitSceneGateway())]
        tools.append(import_module(BASE + "tools.play_scene").PlaySceneTool(self.playback))
        self.by_name = {tool.spec.name: tool for tool in tools}
        self.number = 0

    @property
    def stage(self):
        return self.context.get_stage()

    @property
    def text(self):
        return self.stage.GetRootLayer().ExportToString()

    async def open(self, name):
        note(f"\n=== {name}")
        self.timeline.stop()
        await frames()
        file = self.folder / f"{name}.usda"
        file.write_text(EMPTY, encoding="utf-8")
        await self.context.open_stage_async(file.as_posix())
        await frames(5)

    async def use(self, name, /, **arguments):
        tool = self.by_name[name]
        if reason := tool.must_ask(arguments):
            note(f"  it always asks: {reason}")
        try:
            answer = await tool.run(arguments)
        except Exception as error:
            answer = f"{type(error).__name__}: {error}"
        note(f"> {name} {arguments if name == 'play_scene' else ''}")
        for line in answer.splitlines():
            note(f"  says: {line}")
        await frames()
        return answer

    async def make(self, *ops):
        """Two batches, as a model sends them: the objects, and what makes them move."""
        motion = [op for op in ops if op["action"] not in ("create_prim", "set_transform")]
        await self.use("apply_scene_ops", ops=[op for op in ops if op not in motion])
        before = self.text
        answer = await self.use("apply_motion_ops", ops=motion)
        import_module("omni.kit.undo").undo()
        look("one undo takes the whole batch back", self.text == before)
        import_module("omni.kit.undo").redo()
        await frames()
        self.stage.GetRootLayer().Save()
        return answer

    async def test(self, seconds):
        """``play_scene`` with the action ``test``, which must leave the file as it was."""
        before = self.text
        answer = await self.use("play_scene", seconds=seconds)
        look("the file is as it was before Play", self.text == before)
        return answer

    def height(self, name, axis=2):
        """Where an object is on the stage now, along one axis."""
        pxr = import_module("pxr")
        now = pxr.Usd.TimeCode(self.timeline.get_current_time() * FPS)
        prim = self.stage.GetPrimAtPath(f"/World/{name}")
        return pxr.UsdGeom.XformCache(now).GetLocalToWorldTransform(prim).ExtractTranslation()[axis]

    def state(self):
        now = self.timeline
        return "plays" if now.is_playing() else "is stopped" if now.is_stopped() else "is paused"


async def sizes(kit):
    await kit.open("sizes")
    for kind in ("Cube", "Sphere", "Cylinder", "Cone"):
        path = f"/World/{kind}"
        await kit.by_name["apply_scene_ops"].run(
            {"ops": [{"action": "create_prim", "path": path, "prim_type": kind}]}
        )
        await frames()
        low, high = kit.context.compute_path_world_bounding_box(path)
        size = [round(high[axis] - low[axis], 3) for axis in range(3)]
        look(f"a new {kind} is 2 units wide", size == [2, 2, 2], size)


async def door(kit):
    await kit.open("door")
    await kit.make(
        *FLOOR,
        *DOOR,
        *cube("Visitor", [5, 0, 0.25], [0.25, 0.25, 0.25]),
        {
            "action": "react",
            "path": "/World/Door",
            "name": "translate",
            "value": [0, 1.2, 1],
            "watch": "/World/Visitor",
            "distance": 1.5,
        },
        {
            "action": "animate",
            "path": "/World/Visitor",
            "name": "translate",
            "keys": [
                {"time": 0, "value": [5, 0, 0.25]},
                {"time": 3, "value": [0.8, 0, 0.25]},
                {"time": 5, "value": [0.8, 0, 0.25]},
                {"time": 8, "value": [5, 0, 0.25]},
            ],
        },
    )
    answer = await kit.test(10)
    look("the door opened and came back", "/World/Door moved 1.2 away" in answer and "came back" in answer)


async def switches(kit):
    """A key and a click, given to Kit as its own test tools do."""
    await kit.open("switches")
    await kit.make(
        *FLOOR,
        *DOOR,
        *cube("Button", [3, 0, 0.25], [0.25, 0.25, 0.25]),
        *cube("Lift", [0, 3, 0.5], [0.5, 0.5, 0.5]),
        {
            "action": "react",
            "path": "/World/Door",
            "name": "translate",
            "value": [0, 1.2, 1],
            "key": "L",
            "seconds": 0.2,
        },
        {
            "action": "react",
            "path": "/World/Lift",
            "name": "translate",
            "value": [0, 3, 2.5],
            "click": "/World/Button",
            "seconds": 0.2,
        },
    )
    await kit.test(6)
    before = kit.text
    await kit.use("play_scene", action="start")
    carb = import_module("carb.input")
    provider = carb.acquire_input_provider()
    keyboard = import_module("omni.appwindow").get_default_app_window().get_keyboard()
    for wanted in (1.2, 0):
        for kind in (carb.KeyboardEventType.KEY_PRESS, carb.KeyboardEventType.KEY_RELEASE):
            provider.buffer_keyboard_key_event(keyboard, kind, carb.KeyboardInput.L, 0)
            await frames(5)
        found = await until(lambda wanted=wanted: abs(kit.height("Door", 1) - wanted) < 0.01, 5)
        look(f"the key L took the door to {wanted}", found, kit.height("Door", 1))
    selection = kit.context.get_selection()
    for wanted in (2.5, 0.5):
        selection.set_selected_prim_paths(["/World/Button"], True)
        found = await until(lambda wanted=wanted: abs(kit.height("Lift") - wanted) < 0.01, 5)
        look(f"the click took the lift to {wanted}", found, kit.height("Lift"))
        look("nothing is selected after it", not selection.get_selected_prim_paths())
    await kit.use("play_scene", action="stop")
    look("the file is as it was before Play", kit.text == before)


async def buttons(kit):
    """Pause, one frame, the end of the scene with and without the loop."""
    await kit.open("buttons")
    was_looping = kit.timeline.is_looping()
    note(f"note: at the start the Loop button is {'on' if was_looping else 'off'}")
    path = [{"time": 0, "value": [0, 0, 1]}, {"time": 3, "value": [3, 0, 1]}]
    await kit.make(
        *cube("Box", [0, 0, 1], [0.5, 0.5, 0.5]),
        {"action": "animate", "path": "/World/Box", "name": "translate", "keys": path},
        {"action": "set_length", "seconds": 3},
    )
    end = kit.timeline.get_end_time()
    look("the timeline ends where the scene does", abs(end - 3) < 0.01, end)
    for _ in range(3):
        before = kit.timeline.get_current_time()
        await kit.use("play_scene", action="step")
        passed = (kit.timeline.get_current_time() - before) * FPS
        look("one step is about one frame", 0 < passed < 2.5, f"{passed:.2f} frames of the scene")
        note(f"note: a step was {passed:.2f} frames of the scene, and the scene {kit.state()}")
    await kit.use("play_scene", action="stop")
    for loop in (False, True):
        await kit.use("play_scene", action="start", loop=loop)
        await until(lambda: not kit.timeline.is_playing(), 6)
        now = kit.timeline.get_current_time()
        note(f"note: 6 s after start with loop {loop}, the scene {kit.state()}, at {now:.2f} s")
        look(f"with loop {loop} it {'goes on' if loop else 'ends'}", kit.timeline.is_playing() is loop)
        await kit.use("play_scene", action="stop")
    kit.timeline.set_looping(was_looping)


async def dominoes(kit):
    """The ball, the ramp and the dominoes. The engine can be off when the scene is opened."""
    await kit.open("dominoes")
    note(f"note: the physics engine is {kit.simulation.engine().name}")
    names = [f"Domino_{number}" for number in range(1, 6)]
    await kit.make(
        *FLOOR,
        *cube("Ramp", [-3, 0, 0.9], [1.6, 0.6, 0.05], rotate_xyz_deg=[0, 25, 0]),
        *cube("Ball", [-4.1, 0, 1.93], [0.4, 0.4, 0.4], kind="Sphere"),
        *(op for i, name in enumerate(names) for op in cube(name, [i * 0.5, 0, 0.4], [0.05, 0.25, 0.4])),
        *body("static", "Floor", "Ramp"),
        *body("dynamic", "Ball", mass=5),
        *body("dynamic", *names, mass=0.5),
    )
    answer = await kit.test(8)
    note(f"note: the physics engine is {kit.simulation.engine().name}")
    if kit.simulation.engine().name != "ON":
        note("note: without the engine there is nothing more to see here")
        return
    fell = [name for name in names if f"/World/{name} " in answer.partition("did not move")[0]]
    look("the five dominoes moved", fell == names, fell)
    await kit.test(4)  # the second time the engine was on from the start

    await kit.use("play_scene", action="start")
    await until(lambda: kit.timeline.get_current_time() > 1.5, 20)
    prim = kit.stage.GetPrimAtPath("/World/Ball")
    pose = kit.simulation.pose_of(prim)
    if pose is None:
        note("note: the engine gives no pose for a ball that is scaled")
    else:
        there = pose.ExtractTranslation()
        far = math.dist([kit.height("Ball", axis) for axis in range(3)], list(there))
        note(f"note: the ball of the engine and the one of the stage are {far:.3f} apart while it plays")
    await kit.use("play_scene", action="pause")
    note(f"note: during Pause the engine says that it runs: {kit.simulation.is_running()}")
    await kit.use("play_scene", action="stop")
    look("Stop put the ball back", abs(kit.height("Ball") - 1.93) < 0.01, kit.height("Ball"))


async def pushes(kit):
    """A door that a reaction moves has to push a box, and what starts inside the floor is thrown out."""
    if kit.simulation.engine().name != "ON":
        return
    await kit.open("pushes")
    sunk = {"Sunk_10": 0.1, "Sunk_25": 0.25, "Sunk_50": 0.5}
    await kit.make(
        *FLOOR,
        *DOOR,
        *cube("Crate", [0, 1, 0.25], [0.25, 0.25, 0.25]),
        *(
            op
            for i, (name, part) in enumerate(sunk.items())
            for op in cube(name, [4, i * 2 - 2, 0.4 - 0.8 * part], [0.05, 0.25, 0.4])
        ),
        *body("static", "Floor"),
        *body("kinematic", "Door"),
        *body("dynamic", "Crate", *sunk),
        {"action": "react", "path": "/World/Door", "name": "translate", "value": [0, 1.2, 1], "key": "L"},
    )
    answer = await kit.test(6)
    look("the door pushed the crate", "/World/Crate moved" in answer or "/World/Crate turned" in answer)


async def main():
    parser = argparse.ArgumentParser(description="Make scenes that move with the tools of LM Chat.")
    parser.add_argument("--folder", required=True, help="a new folder for the scenes of this script")
    parser.add_argument("--out", required=True, help="the text file to write")
    parser.add_argument("--stay", action="store_true", help="leave Kit open at the end")
    options = parser.parse_args(sys.argv[1:])
    folder = Path(options.folder)
    folder.mkdir(parents=True)  # it has to be new
    await frames(120)  # the extensions of the app start during the first frames
    try:
        kit = Scenes(folder)
        for step in (sizes, door, switches, buttons, dominoes, pushes):
            try:
                await step(kit)
            except Exception:
                note(f"LOOK this step stopped:\n{traceback.format_exc()}")
        kit.timeline.stop()
    except Exception:
        note(f"LOOK nothing ran:\n{traceback.format_exc()}")
    finally:
        Path(options.out).write_text("\n".join(LINES) + "\n", encoding="utf-8")
        print(f"[lm-chat] done: {options.out}")
        if not options.stay:
            import_module("omni.kit.app").get_app().post_quit()


asyncio.ensure_future(main())
