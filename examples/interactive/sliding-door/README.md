# Sliding door

**It fails.** Nothing moves when you press **Play**, in any of the three attempts.

The scene should have a door that opens when a ball comes near and closes when it goes away. Each `attempt-N.usda` is the scene at the end of that attempt. Each `attempt-N.py.txt` has all the Python that the AI wrote in that attempt, in order and as it wrote it. We added only the lines that number each piece of code. The code of attempts 1 and 3 does not create the shapes of their scenes. The last code of attempt 3 was in its answer, and was not run.

Attempt 3, with two walls, the door and the ball:

![A blue door between two grey walls, and an orange ball in front of it](attempt-3.jpg)

Attempt 2, with the door and the frame as two flat plates:

![A blue plate that crosses a grey one, with an orange ball in the middle](attempt-2.jpg)

Attempt 1 has only the ball: its door has no shape.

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

## Model

`google/gemma-4-12b-qat`, in LM Studio

## Versions

LM Chat 2.2.0, before its release, commit `de11dac` (2026-12-25). Kit 110.4.2.
