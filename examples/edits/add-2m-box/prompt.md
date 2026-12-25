# Add a 2 m box

The [industrial cell](../../stages/gemini_industrial_cell.usda) with a new cube, `/World/Caja`, at (0, 0, 0.5). It has no size of its own, so it has the default one of USD, 2 m. It goes about 0.5 m below the level of the floor, and hides the robot and part of the conveyor. It has no material.

## Request

**No AI made this change.** A test server took the place of the model. It got this text, which says which tool to call:

```text
CALL apply_scene_ops {"ops": [{"action": "create_prim", "path": "/World/Caja", "prim_type": "Cube"}, {"action": "set_transform", "path": "/World/Caja", "translate": [0, 0, 0.5]}]}
```

## Model

None

## LM Chat

2.0.2, command line, commit `dbea9b0`

## Checked in Omniverse

On 2026-12-25, Kit 107.3.7 opened it without a window and found 36 prims. Nobody looked at it on screen or pressed **Play**.
