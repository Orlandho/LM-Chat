# Add a cube at the origin

The [industrial cell](../../stages/gemini_industrial_cell.usda) with a new cube, `/World/Test`, at (0, 0, 0). It has the default size of USD, 2 m, so about half of it is below the level of the floor. The rest hides most of the robot and goes into the conveyor and the orange box.

![The cell with a big grey cube over the robot and part of the conveyor](add-cube-at-origin.jpg)

*Drawn from the shapes in the file. It is not a screenshot of Omniverse.*

## Request

```text
Create a cube at /World/Test
```

## Model

`google/gemma-4-12b-qat`, in LM Studio

## LM Chat

2.1.0, extension without a window, commit `5036c76`

## Checked in Omniverse

Kit 110.4.2 opened the cell, LM Chat added the cube there, and Kit saved this file. On 2026-12-25, Kit 107.3.7 opened it without a window and found 36 prims. Nobody looked at it on screen or pressed **Play**.
