# Example scenes

Scenes to open in NVIDIA Omniverse, with the code that builds them or makes them work. They come from trying
LM Chat. Test files are not here.

## Scenes

| Scene | What you see | Its code |
|---|---|---|
| [Industrial cell](stages/gemini_industrial_cell.usda) | A robot arm, a conveyor and two boxes on a factory floor | [Python](stages/gemini_industrial_cell.py) that builds it, written by Gemini 3.6 Flash and then corrected |

![A robot arm behind a long metal block, with a blue and an orange box above the block](stages/gemini_industrial_cell.jpg)

*Drawn from the shapes in the file. It is not a screenshot of Omniverse.*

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
was checked in Omniverse. Then add a line for the scene above. Leave out test files, private scenes, keys and
personal data.
