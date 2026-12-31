# Example scenes

Scenes to open in NVIDIA Omniverse, with their code. They come from trying LM Chat, and some of them fail. Test
files are not here.

## Scenes

| Scene | What you see | Its code |
|---|---|---|
| [Industrial cell](stages/gemini_industrial_cell.usda) | A robot arm, a conveyor and two boxes on a factory floor | [Python](stages/gemini_industrial_cell.py) that builds it, written by Gemini 3.6 Flash and then corrected |

![A robot arm behind a long metal block, with a blue and an orange box above the block](stages/gemini_industrial_cell.jpg)

*Drawn from the shapes in the file. It is not a screenshot of Omniverse.*

## Edited scenes

Scenes from trying LM Chat, most of them simple changes to the industrial cell. Open one to see the request, the
model and, when an AI made the change, a drawing of the result. Two are not from an AI, and the table says so.

| Scene | What you see | Who made the change |
|---|---|---|
| [Add a 1 m orange crate](edits/add-1m-orange-crate) | The cell with a 1 m orange crate on the floor, beside the conveyor | Claude Haiku 5.5 |
| [Add a 2 m orange crate](edits/add-2m-orange-crate) | The cell with a 2 m orange crate, partly below the floor and inside the conveyor | Claude Haiku 5.5 |
| [Move the blue box](edits/move-blue-box) | The cell with its blue box in the air beside the conveyor, away from the robot | Claude Haiku 5.5 |
| [Add a 1 m box](edits/add-1m-box) | The cell with a plain 1 m box that hides most of the robot | Gemma 4 12B |
| [Add a cube at the origin](edits/add-cube-at-origin) | The cell with a plain 2 m cube, half below the floor, that hides most of the robot and part of the conveyor | Gemma 4 12B |
| [Add a cube with Python](edits/add-cube-with-python) | The same change, made with `run_python` | Gemma 4 12B |
| [Add a 2 m box](edits/add-2m-box) | The cell with a plain 2 m box, partly below the floor, that hides the robot | No AI: a test server gave the answer |
| [A grid of 100 shapes](edits/grid-of-100-shapes) | Spheres, cylinders, cones and cubes in rows | No AI: a script wrote it, and LM Chat only read it |

## Interactive scenes

Scenes that an AI makes through LM Chat and that should move or react. The ones that fail stay here too: they show
what an AI can do with LM Chat today, and an AI may fix them later.

| Scene | What it should do | Does it work? | Who made it |
|---|---|---|---|
| [Sliding door](interactive/sliding-door) | A door opens when a ball comes near and closes when it goes away | **No** | Gemma 4 12B, Qwen3.8 27B |
| [Ball and dominoes](interactive/ball-and-dominoes) | A ball rolls down a ramp and knocks over five dominoes | **No.** There is only code, no scene | Gemma 4 12B |

## Open a scene

1. Open its `.usda` file in GitHub and press **Download raw file**.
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

Keep here what an AI makes with LM Chat, whether it works or not, except in the [evaluations](../evals/README.md).
Do not make scenes only to fill this folder.

| Folder | What goes in it |
|---|---|
| `stages/` | A scene to start from. Its code and its picture have the same name. |
| `edits/<name>/` | A scene that an AI changed through LM Chat |
| `interactive/<name>/` | A scene that an AI made through LM Chat and that should move or react, with its code |

In the last two, add a `README.md` with the request word for word, the model and the version of LM Chat, and a
drawing or a screenshot if you can. If the scene fails, say so at the top. The reason is not needed.
Save the code as the AI wrote it. If it is not valid Python, use a `.py.txt` file.

Then add a line for the scene above. Leave out test files, private scenes, keys and personal data.
