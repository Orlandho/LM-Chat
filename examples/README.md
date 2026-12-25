# Example scenes

Scenes to open in NVIDIA Omniverse, with the code that builds them or makes them work. They come from trying
LM Chat. Test files are not here.

## Scenes

| Scene | What you see | Its code |
|---|---|---|
| [Industrial cell](stages/gemini_industrial_cell.usda) | A robot arm, a conveyor and two boxes on a factory floor | [Python](stages/gemini_industrial_cell.py) that builds it, written by Gemini 3.6 Flash and then corrected |

![A robot arm behind a long metal block, with a blue and an orange box above the block](stages/gemini_industrial_cell.jpg)

*Drawn from the shapes in the file. It is not a screenshot of Omniverse.*

## Edited scenes

Scenes from trying LM Chat. They are simple edits, and none was made to move or react. Each `prompt.md`
has the request and, when an AI made the change, a drawing of the result.

| Scene | What you see | Who made the change |
|---|---|---|
| [Add a 1 m orange crate](edits/add-1m-orange-crate/add-1m-orange-crate.usda) | The cell with a 1 m orange crate on the floor, beside the conveyor | Claude Haiku 5.5 ([request and drawing](edits/add-1m-orange-crate/prompt.md)) |
| [Add a 2 m orange crate](edits/add-2m-orange-crate/add-2m-orange-crate.usda) | The cell with a 2 m orange crate, partly below the floor and inside the conveyor | Claude Haiku 5.5 ([request and drawing](edits/add-2m-orange-crate/prompt.md)) |
| [Move the blue box](edits/move-blue-box/move-blue-box.usda) | The cell with its blue box in the air beside the conveyor, away from the robot | Claude Haiku 5.5 ([request and drawing](edits/move-blue-box/prompt.md)) |
| [Add a 1 m box](edits/add-1m-box/add-1m-box.usda) | The cell with a plain 1 m box that hides most of the robot | Gemma 4 12B ([request and drawing](edits/add-1m-box/prompt.md)) |
| [Add a 2 m box](edits/add-2m-box/add-2m-box.usda) | The cell with a plain 2 m box, partly below the floor, that hides the robot | No AI: a test server gave the answer ([request](edits/add-2m-box/prompt.md)) |
| [Add a cube at the origin](edits/add-cube-at-origin/add-cube-at-origin.usda) | The cell with a plain 2 m cube, half below the floor, that hides most of the robot and part of the conveyor | Gemma 4 12B ([request and drawing](edits/add-cube-at-origin/prompt.md)) |
| [Add a cube with Python](edits/add-cube-with-python/add-cube-with-python.usda) | The same change, made with `run_python` | Gemma 4 12B ([request and drawing](edits/add-cube-with-python/prompt.md)) |
| [A grid of 100 shapes](edits/grid-of-100-shapes/grid-of-100-shapes.usda) | Spheres, cylinders, cones and cubes in rows | No AI: a script wrote it, and LM Chat only read it ([request](edits/grid-of-100-shapes/prompt.md)) |

## Interactive scenes

Scenes that an AI makes through LM Chat and that move or react. There are none yet.

## Open a scene

1. Open its file in GitHub and press **Download raw file**.
2. In Omniverse, open it with **File > Open**.
3. To change it with LM Chat, [install the extension](../README.md#use-lm-chat-in-omniverse-kit) and ask in
   its window.

Without Omniverse, the [command line](../README.md#quick-start-without-omniverse) can read and edit it too.

## Run the code of the industrial cell

It needs Omniverse with its PhysX extensions, as in Isaac Sim.

1. Start with a new stage: the code changes the one that is open, and **Ctrl+Z** does not undo it.
2. Open **Window > Script Editor** and paste the code.
3. Press **Ctrl+Enter**. It prints a line when it starts and another when the cell is ready.

If it prints nothing, run `build_autonomous_cell()` in the same window.

## What to expect of the industrial cell

- **It does not work as a cell yet.** Nothing moves until you press **Play**. Then the floor and the robot
  should fall, because nothing holds them in place. The arm should also jump, because the two ends of its
  elbow and gripper joints are 0.5 m and 0.4 m apart.
- **The conveyor is out of place.** Its belt is at floor level, mostly inside the metal block, so the boxes
  should land on the block.
- **The code adds two things that have no effect yet.** The belt gets a speed of 0.6 m/s, but the boxes do not
  touch it. The sensor lets boxes pass, but none reaches it. In the file, it is an invisible solid block.

This comes from reading the file and the code. The cell was opened and edited in Omniverse Kit 107.3.7
([record](../docs/acceptance/kit-lm-studio.md)), but there is no record of pressing **Play**, or of running
the code in Omniverse.

The file stays as it is, because the [evaluations](../evals/README.md) are recorded with it.

## Add a scene

| Folder | What goes in it |
|---|---|
| `stages/` | A scene to start from. Its code and its picture have the same name. |
| `edits/<name>/` | A scene that an AI changed through LM Chat |
| `interactive/<name>/` | A scene that an AI made through LM Chat and that moves or reacts, with its code |

In the last two, add a `prompt.md` with the request word for word, the model, the version of LM Chat and what
was checked in Omniverse, and a drawing or a screenshot if you can. Then add a line for the scene above. Leave
out test files, private scenes, keys and personal data.
