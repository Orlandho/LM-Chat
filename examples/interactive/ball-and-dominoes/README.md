# Ball and dominoes

**It fails.** The AI did not make a scene that works in any of the five attempts. The objects of attempt 1 were not saved, so only the code is here.

Attempts 4 and 5 also have the scene, `attempt-N.usda`, as it was before **Play**:

- Attempt 4: the five dominoes fall through the ground, and the ball does not move.
- Attempt 5: the ball rolls down the ramp and then falls through the ground. There is only one domino, and it does not move.

The scene should have a ball that rolls down a ramp and knocks over five dominoes. Each `attempt-N.py.txt` has all the Python that the AI wrote in that attempt, in order and as it wrote it. We added only the lines that number each piece of code. In attempt 4 the AI also made objects without Python, so that code does not create all of its scene.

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

Attempt 4, in small steps, all in one new chat and an empty stage:

Step 1:

```text
Look at this empty stage: tell me its up axis and its units. Change nothing.
```

Step 2:

```text
Use Python for one small step only: with UsdPhysics of pxr, define a PhysicsScene at /World/PhysicsScene with gravity 9.81 m/s2 downwards in the units of this stage, and a big flat Cube at /World/Ground whose top is at height 0. Give Ground a collider with UsdPhysics.CollisionAPI and no rigid body. Print what was applied.
```

Step 3:

```text
Next small step: a row of five dominoes standing on Ground, as Cubes at /World/Domino1 to /World/Domino5, tall and thin, about 1 m high, 0.2 m thick along X and 0.5 m wide, 0.6 m apart along X, the bottom of each just touching Ground. Give each one UsdPhysics.CollisionAPI, UsdPhysics.RigidBodyAPI and a mass of 1 kg. Print the position, size and APIs of each.
```

Step 4:

```text
Next small step: a ramp, a long thin Cube at /World/Ramp with only a collider, on the side of Domino1 away from the others. It goes down along X towards Domino1, with a slope of about 25 degrees, and its low end is on Ground, about 0.5 m before Domino1. Print the height of its low end and of its high end.
```

Step 5:

```text
Next small step: a Sphere at /World/Ball with radius 0.3 m, just above the high end of the ramp and not inside it, with UsdPhysics.CollisionAPI, UsdPhysics.RigidBodyAPI and a mass of 10 kg. Then add a light. Print the position of the ball and the height of the top of the ramp under it.
```

Step 6:

```text
Last step: check with Python that the ball will roll down the ramp towards Domino1 and not away from it, that nothing overlaps, and that Ground, Ramp, Ball and the five dominoes have their physics APIs. Fix only what is wrong.
```

Attempt 5, in small steps, each one in a new chat, starting with an empty stage:

Step 1:

```text
Use Python for one small step only. In this empty stage, up is Y and one unit is 1 cm. Make a UsdPhysics.Scene at /World/PhysicsScene: CreateGravityDirectionAttr(Gf.Vec3f(0,-1,0)) and CreateGravityMagnitudeAttr(981). Make a UsdGeom.Cube at /World/Ground with CreateSizeAttr(1), translate (0,-5,0) and scale (2000,10,2000), and UsdPhysics.CollisionAPI.Apply to its prim. Print the types and the applied schemas.
```

Step 2:

```text
Use Python for one small step only. Up is Y and one unit is 1 cm. Make five UsdGeom.Cube at /World/Domino1 to /World/Domino5 with CreateSizeAttr(1), scale (20,100,50) and translate (x,50,0) with x = 0, 60, 120, 180, 240. To the prim of each one apply UsdPhysics.CollisionAPI, UsdPhysics.RigidBodyAPI and UsdPhysics.MassAPI, with a mass of 1. Print the position and the applied schemas of each.
```

Step 3:

```text
Use Python for one small step only. Up is Y and one unit is 1 cm. Make a UsdGeom.Cube at /World/Ramp with CreateSizeAttr(1), and in this order AddTranslateOp (-230,80,0), AddRotateZOp -25 and AddScaleOp (360,10,100). Apply only UsdPhysics.CollisionAPI to its prim. Print the world position of its two ends along its own X, so that we see that the end near x = 0 is the low one.
```

Step 4:

```text
Use Python for one small step only. Up is Y and one unit is 1 cm. Make a UsdGeom.Sphere at /World/Ball with CreateRadiusAttr(30) and translate (-360,190,0). To its prim apply UsdPhysics.CollisionAPI, UsdPhysics.RigidBodyAPI and UsdPhysics.MassAPI, with a mass of 10. Then make a UsdLux.DistantLight at /World/Light with an intensity of 1000. Print the applied schemas of the ball.
```

Step 5:

```text
Use Python for one small step only, to read and not to change. Print the type, the position and the applied schemas of every prim under /World. Then say in one line if something is missing: Ground and Ramp need only a collider; Ball and the five dominoes need a collider, a rigid body and a mass.
```

## Model

`google/gemma-4-12b-qat`, in LM Studio

## Versions

LM Chat 2.2.0, before its release. Attempts 1 to 3: commit `de11dac` (2026-12-25). Attempts 4 and 5: commit `41d81d6` (2026-12-25). Kit 107.3.7.
