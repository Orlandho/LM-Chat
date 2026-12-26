# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``Animate``: keys over time, in every program that reads USD (LMCHAT-140)."""

from __future__ import annotations

import itertools
from typing import Any

import pytest

from orlandodorival.lm_chat.domain.scene import (
    TRANSFORM_FIELDS,
    Animate,
    AttrValue,
    PhysicsBody,
    SetPhysics,
)
from orlandodorival.lm_chat.domain.values import Vec3

from .conftest import UsdApi
from .motion_helpers import Stage, attribute, author, fault_of, value

CUBE = "/World/Cube"


@pytest.fixture
def stage(usd: UsdApi) -> Stage:
    """``/World/Cube``, on a stage with 24 time codes per second and no length."""
    stage = usd.Usd.Stage.CreateInMemory()
    usd.UsdGeom.Xform.Define(stage, "/World")
    usd.UsdGeom.Cube.Define(stage, CUBE)
    return stage


def plan(usd: UsdApi, stage: Stage, op: Animate) -> object:
    return usd.motion.plan_motion(stage, op)


def world(usd: UsdApi, stage: Stage, path: str, code: float) -> Any:  # noqa: ANN401 - a Gf.Matrix4d
    return usd.UsdGeom.XformCache(code).GetLocalToWorldTransform(stage.GetPrimAtPath(path))


# ------------------------------------------------------------------------------------ when


@pytest.mark.parametrize(("rate", "start"), [(24, 0), (60, 0), (60, 101), (25, -50), (29.97, 0)])
def test_seconds_count_from_the_start_of_the_scene_at_its_rate(
    usd: UsdApi, stage: Stage, rate: float, start: float
) -> None:
    root = stage.GetRootLayer()
    root.timeCodesPerSecond, root.startTimeCode, root.endTimeCode = rate, start, start + 10
    author(usd, stage, Animate(CUBE, "translate", (0, 0.5, 2), ((0, 0, 0), (0, 5, 0), (0, 0, 0))))
    codes = [start, start + 0.5 * rate, start + 2 * rate]
    assert attribute(stage, f"{CUBE}.xformOp:translate").GetTimeSamples() == pytest.approx(codes)
    middle = start + 0.25 * rate
    assert world(usd, stage, CUBE, middle).ExtractTranslation()[1] == pytest.approx(2.5)


def test_new_keys_take_the_place_of_all_the_old_ones(usd: UsdApi, stage: Stage) -> None:
    author(usd, stage, Animate(CUBE, "size", (0, 1, 2, 3), (1, 2, 3, 4)))
    author(usd, stage, Animate(CUBE, "size", (0.5, 1), (7, 8)))
    size = attribute(stage, f"{CUBE}.size")
    assert size.GetTimeSamples() == [12, 24]
    # Before the first key and without a time it has the first value, and after the last one the last.
    assert [size.Get(code) for code in (0, 12, 18, 24, 99)] == [7, 7, 7.5, 8, 8]
    assert size.Get() == 7


def test_a_value_that_stops_keeps_its_first_one(usd: UsdApi, stage: Stage) -> None:
    author(usd, stage, Animate(CUBE, "translate", (1, 2), ((1, 2, 3), (4, 5, 6))))
    author(usd, stage, Animate(CUBE, "translate", (), ()))
    move = attribute(stage, f"{CUBE}.xformOp:translate")
    assert move.GetNumTimeSamples() == 0
    assert (move.Get(), move.Get(48)) == ((1, 2, 3), (1, 2, 3))


@pytest.mark.parametrize("name", ["translate", "size", "xformOp:translate"])
def test_what_has_no_keys_cannot_stop(usd: UsdApi, stage: Stage, name: str) -> None:
    usd.UsdGeom.Cube(stage.GetPrimAtPath(CUBE)).AddTranslateOp().Set(usd.Gf.Vec3d(1, 1, 1))
    with pytest.raises(ValueError, match=f"{CUBE} has no keys for {name}, so there is nothing to stop"):
        plan(usd, stage, Animate(CUBE, name, (), ()))


def test_two_keys_in_one_time_code_are_refused(usd: UsdApi, stage: Stage) -> None:
    with pytest.raises(ValueError, match="too close to each other for 24 time codes per second"):
        plan(usd, stage, Animate(CUBE, "size", (0, 1e-9), (1, 2)))


@pytest.mark.parametrize(
    ("rate", "layer_rate", "offset", "scale"),
    [(60, 24, 0, 1), (24, 24, 7, 1.1), (24, 60, -3.3, 1 / 3), (30, 24, 1000, 0.7)],
)
def test_keys_in_a_layer_with_its_own_time_are_where_the_stage_has_them(
    usd: UsdApi, rate: float, layer_rate: float, offset: float, scale: float
) -> None:
    """USD gives these time codes back with the noise of the product, and that hides no key."""
    root, layer = usd.Sdf.Layer.CreateAnonymous(), usd.Sdf.Layer.CreateAnonymous()
    root.timeCodesPerSecond, layer.timeCodesPerSecond = rate, layer_rate
    root.subLayerPaths.append(layer.identifier)
    root.subLayerOffsets[0] = usd.Sdf.LayerOffset(offset, scale)
    stage = usd.Usd.Stage.Open(root)
    stage.SetEditTarget(stage.GetEditTargetForLocalLayer(layer))
    usd.UsdGeom.Cube.Define(stage, "/Cube")
    times = tuple(number / 7 for number in range(30))
    author(usd, stage, Animate("/Cube", "size", times, times))
    size = attribute(stage, "/Cube.size")
    assert [size.Get(time * rate) for time in times] == pytest.approx(list(times), abs=1e-6)


# ------------------------------------------------------------------------------------ transforms

ORDERS = ["".join(axes) for axes in itertools.permutations("XYZ")]
TURNS: list[tuple[Vec3, Vec3]] = [
    ((0, 0, 0), (0, 720, 0)),  # about one axis: each op can do it
    ((10, 0, 0), (10, 360, 0)),  # a full turn of what is tilted
    ((10, 20, 30), (40, -50, 60)),
    ((90, 0, 0), (0, 0, 90)),
]


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("precision", ["Float", "Double", "Half"])
def test_a_rotation_goes_as_with_an_op_of_the_order_xyz(
    usd: UsdApi, stage: Stage, order: str, precision: str
) -> None:
    kind = getattr(usd.UsdGeom.XformOp, f"Precision{precision}")
    for number, turn in enumerate(TURNS):
        path = f"/World/Turn{number}"
        xform = usd.UsdGeom.Xform.Define(stage, path)
        xform.AddTranslateOp().Set(usd.Gf.Vec3d(1, 2, 3))
        turned = getattr(xform, f"AddRotate{order}Op")(kind)
        turned.Set(turned.GetAttr().GetTypeName().type.pythonClass(5, 6, 7))
        xform.AddScaleOp().Set(usd.Gf.Vec3f(1, 2, 3))
        author(usd, stage, Animate(path, "rotate_xyz_deg", (0, 1), turn))
        for code in range(0, 25, 3):
            first, last = (usd.Gf.Vec3d(*angles) for angles in turn)
            angles = first + (last - first) * (code / 24)
            expected = usd.Gf.Matrix4d(1)
            for axis in (usd.Gf.Vec3d.XAxis(), usd.Gf.Vec3d.YAxis(), usd.Gf.Vec3d.ZAxis()):
                expected *= usd.Gf.Matrix4d().SetRotate(usd.Gf.Rotation(axis, usd.Gf.Dot(axis, angles)))
            expected = usd.Gf.Matrix4d().SetScale(usd.Gf.Vec3d(1, 2, 3)) * expected
            expected.SetTranslateOnly(usd.Gf.Vec3d(1, 2, 3))
            # A half has three digits.
            assert usd.Gf.IsClose(world(usd, stage, path, code), expected, 0.02), (order, turn, code)


def test_a_rotate_op_that_can_do_it_stays(usd: UsdApi, stage: Stage) -> None:
    camera = usd.UsdGeom.Camera.Define(stage, "/World/Camera")
    camera.AddRotateYXZOp().Set(usd.Gf.Vec3f(0, 30, 0))
    author(usd, stage, Animate("/World/Camera", "rotate_xyz_deg", (0, 1), ((0, 0, 0), (0, 90, 0))))
    assert camera.GetPrim().GetAttribute("xformOp:rotateYXZ").GetTimeSamples() == [0, 24]
    assert value(stage, "/World/Camera.xformOpOrder") == ["xformOp:rotateYXZ"]


@pytest.mark.parametrize("precision", ["Float", "Double", "Half"])
def test_each_part_of_the_transform_keeps_the_type_that_it_has(
    usd: UsdApi, stage: Stage, precision: str
) -> None:
    kind = getattr(usd.UsdGeom.XformOp, f"Precision{precision}")
    cube = usd.UsdGeom.Cube(stage.GetPrimAtPath(CUBE))
    ops = [cube.AddTranslateOp(kind), cube.AddRotateXYZOp(kind), cube.AddScaleOp(kind)]
    types = [op.GetAttr().GetTypeName() for op in ops]
    for name in TRANSFORM_FIELDS:
        author(usd, stage, Animate(CUBE, name, (0, 1), ((0, 0, 0), (1, 2, 4))))
    assert [op.GetAttr().GetTypeName() for op in ops] == types
    assert [tuple(op.GetAttr().Get(24)) for op in ops] == [(1, 2, 4)] * 3
    assert cube.GetOrderedXformOps() == ops


def test_a_part_of_the_transform_that_is_missing_is_added_in_its_place(usd: UsdApi, stage: Stage) -> None:
    usd.UsdGeom.Cube(stage.GetPrimAtPath(CUBE)).AddScaleOp().Set(usd.Gf.Vec3f(2, 2, 2))
    author(usd, stage, Animate(CUBE, "translate", (0, 1), ((0, 0, 0), (3, 0, 0))))
    assert value(stage, f"{CUBE}.xformOpOrder") == ["xformOp:translate", "xformOp:scale"]
    assert world(usd, stage, CUBE, 24).Transform(usd.Gf.Vec3d(1, 0, 0)) == usd.Gf.Vec3d(5, 0, 0)


def test_a_stack_of_ops_that_cannot_be_edited_is_refused(usd: UsdApi, stage: Stage) -> None:
    usd.UsdGeom.Cube(stage.GetPrimAtPath(CUBE)).AddTransformOp().Set(usd.Gf.Matrix4d(1))
    with pytest.raises(ValueError, match=f"{CUBE} has an xformOp stack that XformCommonAPI cannot edit"):
        plan(usd, stage, Animate(CUBE, "translate", (0, 1), ((0, 0, 0), (1, 0, 0))))
    wheel = usd.UsdGeom.Xform.Define(stage, "/World/Wheel")
    wheel.AddRotateXOp()  # its own name still works
    author(usd, stage, Animate("/World/Wheel", "xformOp:rotateX", (0, 1), (0, 360)))
    assert value(stage, "/World/Wheel.xformOp:rotateX", 12) == 180


def test_what_the_simulation_moves_takes_no_keys(usd: UsdApi, stage: Stage) -> None:
    up = ((0, 0, 0), (0, 1, 0))
    author(usd, stage, SetPhysics(CUBE, PhysicsBody.DYNAMIC))
    for path, name in ((CUBE, "translate"), (CUBE, "xformOp:translate"), ("/World", "rotate_xyz_deg")):
        with pytest.raises(ValueError, match=rf"{CUBE}\b.* is a dynamic body, so the simulation decides"):
            plan(usd, stage, Animate(path, name, (0, 1), up))
    author(usd, stage, Animate(CUBE, "visibility", (0, 1), ("inherited", "invisible")))
    author(usd, stage, SetPhysics(CUBE, PhysicsBody.KINEMATIC), Animate("/World", "translate", (0, 1), up))


# ------------------------------------------------------------------------------------ attributes


@pytest.mark.parametrize(
    ("kind", "values", "expected"),
    [
        ("Bool", (True, False), (True, False)),
        ("Int", (1, 2.0), (1, 2)),
        ("Float", (1, 2.5), (1, 2.5)),
        ("Half", (1, 2.5), (1, 2.5)),
        ("String", ("a", "b"), ("a", "b")),
        ("Token", ("a", "b"), ("a", "b")),
        ("Color4f", ((1, 2, 3, 4), (5, 6, 7, 8)), ((1, 2, 3, 4), (5, 6, 7, 8))),
        ("Int2", ((1, 2), (3, 4)), ((1, 2), (3, 4))),
        ("FloatArray", ((1, 2, 3), (4, 5)), ([1, 2, 3], [4, 5])),
        ("Color3fArray", ((1, 0, 0), (0, 1, 0)), ([(1, 0, 0)], [(0, 1, 0)])),
    ],
)
def test_keys_of_each_type(
    usd: UsdApi, stage: Stage, kind: str, values: tuple[AttrValue, ...], expected: tuple[object, object]
) -> None:
    stage.GetPrimAtPath(CUBE).CreateAttribute("mine", getattr(usd.Sdf.ValueTypeNames, kind))
    author(usd, stage, Animate(CUBE, "mine", (0, 1), values))
    found = [value(stage, f"{CUBE}.mine", code) for code in (0, 24)]
    assert found == [type(one)(other) for one, other in zip(found, expected, strict=True)]


def test_a_quaternion_goes_the_short_way(usd: UsdApi, stage: Stage) -> None:
    stage.GetPrimAtPath(CUBE).CreateAttribute("mine", usd.Sdf.ValueTypeNames.Quatf)
    author(usd, stage, Animate(CUBE, "mine", (0, 1), ((1, 0, 0, 0), (0, 0, 1, 0))))
    half = value(stage, f"{CUBE}.mine", 12)
    assert (half.GetReal(), half.GetImaginary()[1]) == pytest.approx((0.5**0.5, 0.5**0.5), abs=1e-3)


@pytest.mark.parametrize(
    ("name", "values", "reason"),
    [
        ("nothing", (1, 2), "attribute not found: /World/Cube.nothing"),
        ("material:binding", ("/A", "/B"), "attribute not found: /World/Cube.material:binding"),
        ("size", ("big", "small"), "expected a double value, got str"),
        ("visibility", ("inherited", "gone"), "'gone' is not an allowed token"),
        ("purpose", ("guide", "proxy"), "/World/Cube.purpose cannot change over time"),
        ("doubleSided", (True, False), "/World/Cube.doubleSided cannot change over time"),
        ("translate", ((0, 0, 0), 1), r"translate takes 3 numbers, such as \[0, 0, 1\]"),
        ("scale", ((1, 1, 1), (1, 1)), "scale takes 3 numbers"),
        ("translate", ("up", "down"), "translate takes 3 numbers"),
    ],
)
def test_a_value_that_does_not_fit_is_refused_before_anything_changes(
    usd: UsdApi, stage: Stage, name: str, values: tuple[AttrValue, ...], reason: str
) -> None:
    with pytest.raises(ValueError, match=reason):
        plan(usd, stage, Animate(CUBE, name, (0, 1), values))


def test_a_number_that_the_type_cannot_hold_is_refused(usd: UsdApi, stage: Stage) -> None:
    usd.UsdGeom.Cube(stage.GetPrimAtPath(CUBE)).AddScaleOp(usd.UsdGeom.XformOp.PrecisionHalf)
    with pytest.raises(ValueError, match="does not fit in half3"):
        plan(usd, stage, Animate(CUBE, "scale", (0, 1), ((1, 1, 1), (1e6, 1, 1))))


def test_what_is_inside_an_instance_cannot_be_animated(usd: UsdApi, stage: Stage) -> None:
    usd.UsdGeom.Cube.Define(stage, "/Robot/Arm")
    copy = usd.UsdGeom.Xform.Define(stage, "/World/Copy").GetPrim()
    copy.GetReferences().AddInternalReference("/Robot")
    copy.SetInstanceable(True)
    with pytest.raises(ValueError, match="/World/Copy/Arm is inside an instance"):
        plan(usd, stage, Animate("/World/Copy/Arm", "size", (0, 1), (1, 2)))


def test_what_the_session_layer_hides_is_a_fault(usd: UsdApi, stage: Stage) -> None:
    with usd.Usd.EditContext(stage, stage.GetSessionLayer()):
        attribute(stage, f"{CUBE}.size").Set(9.0)
    fault = fault_of(usd, stage, Animate(CUBE, "size", (0, 1), (1, 2)))
    assert fault == f"another layer hides the keys of {CUBE}.size"
