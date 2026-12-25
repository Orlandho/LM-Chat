# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What the user reads about the value of now, against what is there when each operation runs (LMCHAT-132).

A wrong value of before is worse than none, so this makes batches at random, runs them one operation at a
time, and compares what was said with what was there.

It is not in ``test_usd_before`` because ``UsdSceneGateway`` runs them, which needs the usd-core of
``requirements-test.txt``: that of Kit 107.3.7 has no ``Sdf.Layer.GetDefaultPrimAsPath``.
"""

from __future__ import annotations

import random
from collections.abc import Mapping

import pytest

from orlandodorival.lm_chat.domain import OldValue, SceneApplyError, SceneOp, SetTransform

from .conftest import UsdApi
from .test_usd_before import BLUE, CUBE, RED, SPHERE, Stage, any_op, before


def _busy_stage(usd: UsdApi) -> Stage:
    """Prims that depend on each other in every way that this module knows."""
    stage = usd.new_world()
    outside = usd.Sdf.Layer.CreateAnonymous(".usda")
    inside = usd.Usd.Stage.Open(outside)
    usd.UsdGeom.Xform.Define(inside, "/World").AddTranslateOp().Set(usd.Gf.Vec3d(7, 7, 7))
    usd.UsdGeom.Cube.Define(inside, "/World/Part").CreateSizeAttr(3.0)
    usd.UsdShade.Material.Define(stage, BLUE)
    red = usd.UsdShade.Material.Get(stage, RED)
    usd.UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(CUBE)).Bind(red)
    stage.DefinePrim("/Proto", "Xform").GetReferences().AddReference(outside.identifier, "/World")
    stage.DefinePrim("/World/Copy", "Xform").GetReferences().AddInternalReference("/Proto")
    usd.UsdGeom.Cube.Define(stage, "/_class_Box").CreateSizeAttr(4.0)
    for name in ("Box1", "Box2"):
        box = stage.DefinePrim(f"/World/{name}", "Cube")
        box.GetInherits().AddInherit("/_class_Box")
    usd.UsdGeom.Camera.Define(stage, "/World/Camera").AddRotateYXZOp().Set(usd.Gf.Vec3f(30, 45, 10))
    animated = stage.GetPrimAtPath(SPHERE).GetAttribute("radius")
    animated.Set(2.0, usd.Usd.TimeCode(1))
    animated.Set(3.0, usd.Usd.TimeCode(2))
    with usd.Usd.EditContext(stage, stage.GetSessionLayer()):
        stage.GetPrimAtPath("/World/Box2").GetAttribute("size").Set(9.0)
        usd.UsdGeom.XformCommonAPI(stage.GetPrimAtPath("/World/Box2")).SetScale((9, 9, 9))
    return stage


def test_no_batch_gets_a_value_before_that_is_not_there_when_its_turn_comes(usd: UsdApi) -> None:
    """Each operation is run on a real stage, and right before it the stage is asked what there is.

    What the batch as a whole said before anything ran is the same, or nothing.
    """
    chance = random.Random(132)  # noqa: S311 - the same batches each time
    known, left_out = 0, 0
    for _ in range(150):
        stage = _busy_stage(usd)
        gateway = usd.gateway.UsdSceneGateway(stage)
        ops: list[SceneOp] = []
        really: list[Mapping[str, OldValue]] = []
        for _ in range(12):
            op = any_op(chance)
            [there] = before(usd, stage, op)
            try:
                gateway.apply([op])
            except SceneApplyError:  # then the batch would fail as a whole
                continue
            ops.append(op)
            really.append(there)
        said = before(usd, _busy_stage(usd), *ops)
        for op, old, there in zip(ops, said, really, strict=True):
            for field, value in old.items():
                assert field in there, (op, ops)
                assert value.value == (
                    pytest.approx(there[field].value, abs=2e-4)
                    if isinstance(op, SetTransform) and value.value is not None
                    else there[field].value
                ), (op, ops)
            known += len(old)
            left_out += len(there) - len(old)
    assert known > 2 * left_out > 0  # it says something, and it had reasons not to
