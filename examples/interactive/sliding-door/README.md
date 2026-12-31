# Sliding door

**It fails.** The door does not react to the ball in any of the six attempts. In attempts 1 to 4 nothing moves when you press **Play**. In attempt 5 the door slides to one side and does not stop, and the ball does not move. In attempt 6 the AI made no objects and wrote no code to run, so the stage is still empty.

The scene should have a door that opens when a ball comes near and closes when it goes away. Each `attempt-N.usda` is the scene at the end of that attempt. Each `attempt-N.py.txt` has all the Python that the AI wrote in that attempt, in order and as it wrote it. We added only the lines that number each piece of code. The code of attempts 1, 3 and 5 does not create the shapes of their scenes. The last code of attempt 3 was in its answer, and was not run.

Attempt 3, with two walls, the door and the ball:

![A blue door between two grey walls, and an orange ball in front of it](attempt-3.jpg)

Attempt 2, with the door and the frame as two flat plates:

![A blue plate that crosses a grey one, with an orange ball in the middle](attempt-2.jpg)

Attempt 1 has only the ball: its door has no shape. Attempt 4 has only one wall. Attempt 5 has two walls, the door and the ball, and no picture here. Attempt 6 has nothing to draw, and its `attempt-6.py.txt` has only a line that says so.

*Drawn from the shapes in the files, with colors that the scenes do not have. They are not screenshots of Omniverse.*

## Requests

Attempt 1, in an empty stage:

```text
In this empty stage make a small scene that reacts when I press Play. There is a doorway with a sliding door, and a ball called Visitor. When Visitor comes near the door, the door slides open; when Visitor goes away, the door closes. Visitor should go towards the door and come back again by itself, over and over, while it plays. The door must really react to how far Visitor is, so that it also opens if I move Visitor by hand. Use Python with an update callback, build it in small steps, and check each step.
```

Attempt 2, in the same chat and scene:

```text
I pressed Play and nothing moved. The door must slide open when Visitor is near and close when Visitor goes away, and Visitor must go back and forth by itself. Please find out why it does not work, fix it, and check that the callback really runs without errors. I also need to see the door, the frame and the ball, so they need real shapes.
```

Attempt 3, in a new chat and an empty stage:

```text
Make a small scene in this empty stage that reacts while it plays: a Cube called Door in a doorway made of cubes, and a Sphere called Visitor. While the timeline plays, Visitor goes towards the door and back again, over and over. When Visitor is near, Door slides open to the side; when Visitor is far, Door closes. It must depend on the real distance, so it also opens if I move Visitor by hand. First make the objects. Then write one short Python callback that runs on every update of the app and moves them, run it, and read any error before you go on.
```

Attempt 4, in small steps, each one in a new chat, starting with an empty stage:

Step 1:

```text
Use Python for one small step only. In this empty stage make three UsdGeom.Cube with CreateSizeAttr(1): /World/WallLeft with translate (-150,100,0) and scale (100,200,20), /World/WallRight with translate (150,100,0) and scale (100,200,20), and /World/Door with translate (0,100,0) and scale (200,200,10). Make a UsdGeom.Sphere at /World/Visitor with CreateRadiusAttr(20) and translate (0,20,400). Print the position of each.
```

Step 2:

```text
Use Python for one small step only. The stage has /World/Door at (0,100,0) and /World/Visitor at (0,20,400). Write a function on_update(event) that, only while the timeline of omni.timeline plays, moves Visitor along Z between 400 and 40 and back again, over and over, by setting the attribute xformOp:translate of its prim. Connect it with omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(on_update), and keep the subscription in a builtins variable so that it stays alive. Do not move Door yet. Print a line when it is connected.
```

Step 3:

```text
Use Python for one small step only. While the timeline plays, /World/Visitor moves already. Write one more function door_update(event), connected the same way and kept in another builtins variable, that reads xformOp:translate of /World/Visitor and of /World/Door on every update, measures the distance along Z between them, and slides Door along X: towards x = 180 when Visitor is nearer than 150, and towards x = 0 when it is farther. Move it a little on each update, so that it slides. Print a line when it is connected.
```

Attempt 5, in small steps, each one in a new chat, starting with an empty stage:

Step 1:

```text
Without Python, with one call of apply_scene_ops, make four objects in this empty stage: a Cube /World/WallLeft at (-150,100,0) with scale (50,100,10), a Cube /World/WallRight at (150,100,0) with scale (50,100,10), a Cube /World/Door at (0,100,0) with scale (100,100,5), and a Sphere /World/Visitor at (0,20,400) with scale (20,20,20).
```

Step 2:

```text
Use Python for one small step only. The stage has /World/Door at (0,100,0) and /World/Visitor at (0,20,400). Write a function on_update(event) that, only while the timeline of omni.timeline plays, moves Visitor along Z between 400 and 40 and back again, over and over, by setting the attribute xformOp:translate of its prim. Connect it with omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(on_update), and keep the subscription in a builtins variable so that it stays alive. Do not move Door yet. Print a line when it is connected.
```

Step 3:

```text
Use Python for one small step only. While the timeline plays, /World/Visitor moves already. Write one more function door_update(event), connected the same way and kept in another builtins variable, that reads xformOp:translate of /World/Visitor and of /World/Door on every update, measures the distance along Z between them, and slides Door along X: towards x = 180 when Visitor is nearer than 150, and towards x = 0 when it is farther. Move it a little on each update, so that it slides. Print a line when it is connected.
```

Attempt 6, in a new chat and an empty stage, with the same request as attempt 3:

```text
Make a small scene in this empty stage that reacts while it plays: a Cube called Door in a doorway made of cubes, and a Sphere called Visitor. While the timeline plays, Visitor goes towards the door and back again, over and over. When Visitor is near, Door slides open to the side; when Visitor is far, Door closes. It must depend on the real distance, so it also opens if I move Visitor by hand. First make the objects. Then write one short Python callback that runs on every update of the app and moves them, run it, and read any error before you go on.
```

## Model

Attempts 1 to 5: `google/gemma-4-12b-qat`, in LM Studio. Attempt 6: `qwen/qwen3.8-27b`, in LM Studio, with a context of 8192 tokens.

## Versions

LM Chat 2.2.0, before its release. Attempts 1 to 3: commit `de11dac` (2026-12-25). Attempts 4 and 5: commit `41d81d6` (2026-12-25). Attempt 6: commit `1280c93` (2026-12-30). Kit 110.4.2.
