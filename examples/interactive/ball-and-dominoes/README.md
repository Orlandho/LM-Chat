# Ball and dominoes

**It fails.** The AI did not make a scene that works in any of the three attempts. The objects of attempt 1 were not saved, so only the code is here.

The scene should have a ball that rolls down a ramp and knocks over five dominoes. Each `attempt-N.py.txt` has all the Python that the AI wrote in that attempt, in order and as it wrote it. We added only the lines that number each piece of code.

## Requests

Attempt 1, in an empty stage:

```text
Build a small scene with physics that runs when I press Play: a ball rolls down a ramp and knocks over a row of five dominoes standing on the floor. Use real rigid body physics, with a ground, gravity and colliders. Add a light and place everything so that the ball really hits the first domino. Units are what the stage uses, look at it first.
```

Attempt 2, in the same chat and scene:

```text
I pressed Play and nothing moved. The objects are there but none of them has any physics: no rigid body, no collider and no physics scene. Please add the real physics, check that it was applied, and fix the places if the ball would not hit the first domino.
```

Attempt 3, in a new chat and an empty stage:

```text
Make a small physics scene in this empty stage: a ball rolls down a ramp and knocks over five dominoes standing in a row on the floor. It must work when I press Play. Work in small steps: first look at the units and the up axis, then make one object, give it physics with the UsdPhysics schemas of pxr, and check that they were applied before you go on with the next. It needs a physics scene with gravity, colliders on everything, and rigid bodies only on the ball and the dominoes.
```

## Model

`google/gemma-4-12b-qat`, in LM Studio

## Versions

LM Chat 2.2.0, before its release, commit `de11dac` (2026-12-25). Kit 107.3.7.
