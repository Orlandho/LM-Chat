# Add a 1 m box

The [industrial cell](../../stages/gemini_industrial_cell.usda) with a new 1 m cube, `/World/Caja`, on the floor at the center. It hides most of the robot, and one side goes 0.1 m into the conveyor. It has no material.

![The cell with a grey box where the robot is](add-1m-box.jpg)

*Drawn from the shapes in the file. It is not a screenshot of Omniverse.*

## Request

```text
Crea un cubo de 1 m llamado Caja en /World/Caja, con el centro en (0, 0, 0.5). No cambies nada más.
```

In English: create a 1 m cube called Caja at /World/Caja, with its center at (0, 0, 0.5). Do not change anything else.

## Model

`google/gemma-4-12b-qat`, in LM Studio

## LM Chat

2.0.2, command line, commit `dbea9b0`

## Checked in Omniverse

On 2026-12-25, Kit 107.3.7 opened it without a window and found 36 prims. Nobody looked at it on screen or pressed **Play**.
