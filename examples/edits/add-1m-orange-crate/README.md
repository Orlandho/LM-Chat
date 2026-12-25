# Add a 1 m orange crate

The [industrial cell](../../stages/gemini_industrial_cell.usda) with a new 1 m cube, `/World/Crate`. It stands on the floor beside the conveyor, at (3, 0, 0.5), and has the orange material of the scene.

![The cell with an orange crate beside the conveyor](add-1m-orange-crate.jpg)

*Drawn from the shapes in the file. It is not a screenshot of Omniverse.*

## Request

```text
Create a cube named Crate under /World at translate (3, 0, 0.5) with size 1, and bind the material /World/Materials/AlertOrange to it.
```

## Model

`claude-haiku-5-5`. With the same request, `claude-sonnet-5-6` and `claude-opus-5-6` made an identical file.

## LM Chat

Command line, commit `04cf632` (2026-12-22). Its files say version 1.2.0.

## Checked in Omniverse

On 2026-12-25, Kit 107.3.7 opened it without a window and found 36 prims. Nobody looked at it on screen or pressed **Play**.
