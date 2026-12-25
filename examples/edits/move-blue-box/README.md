# Move the blue box

The [industrial cell](../../stages/gemini_industrial_cell.usda) with its blue box, `/World/DynamicPayloads/Payload_Blue`, moved from (1, -1.5, 0.8) to (2, 0.5, 1.2). It is in the air there, beside the conveyor, on the side away from the robot.

![The cell with the blue box in the air, away from the orange one](move-blue-box.jpg)

*Drawn from the shapes in the file. It is not a screenshot of Omniverse.*

## Request

```text
Move the blue payload to x=2, y=0.5, z=1.2.
```

## Model

`claude-haiku-5-5`

## LM Chat

Command line, commit `04cf632` (2026-12-22). Its files say version 1.2.0.

## Checked in Omniverse

On 2026-12-25, Kit 107.3.7 opened it without a window and found 35 prims. Nobody looked at it on screen or pressed **Play**.
