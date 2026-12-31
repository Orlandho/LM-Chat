# Add a cube with Python

The [industrial cell](../../stages/gemini_industrial_cell.usda) with a new cube, `/World/Cubo13`, at (0, 0, 0). It has the default size of USD, 2 m, so about half of it is below the level of the floor. The rest hides most of the robot and goes into the conveyor and the orange box.

![The cell with a big grey cube over the robot and part of the conveyor](add-cube-with-python.jpg)

*Drawn from the shapes in the file. It is not a screenshot of Omniverse.*

## Request

```text
Call run_python with exactly this code, once: stage.DefinePrim('/World/Cubo13', 'Cube'); stage.Save()
```

The comment at the end of the file, `# cambiado por fuera` (changed from outside), is not from the AI. The test added it to see whether LM Chat noticed.

## Model

`google/gemma-4-12b-qat`, in LM Studio

## LM Chat

2.1.0, command line, commit `5036c76`

## Checked in Omniverse

On 2026-12-25, Kit 107.3.7 opened it without a window and found 36 prims. Nobody looked at it on screen or pressed **Play**.
