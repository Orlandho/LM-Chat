# Add a 2 m orange crate

The [industrial cell](../../stages/gemini_industrial_cell.usda) with a new cube, `/World/Crate`, at (2, 1, 0.5), in the orange material of the scene. The request gave no size, so the cube has the default one of USD, 2 m, and goes 0.5 m below the level of the floor.

## Request

```text
Create a Cube prim at /World/Crate, move it to (2, 1, 0.5), bind the material /World/Materials/AlertOrange to it, and then save the stage.
```

## Model

`claude-haiku-5-5`. With the same request, `claude-sonnet-5-6` and `claude-opus-5-6` made an identical file.

## LM Chat

The TypeScript agent, whose commit was not recorded, with the MCP server of commit `04cf632` (2026-12-22). The files of the server say version 1.2.0.

## Checked in Omniverse

On 2026-12-25, Kit 107.3.7 opened it without a window and found 36 prims. Nobody looked at it on screen or pressed **Play**.
