# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What the user reads about the value of now, next to the change that they approve (LMCHAT-132).

Real stages. A wrong value of before is worse than none, so besides each kind of operation there is a test
that makes batches at random, runs them one operation at a time, and compares what was said with what was
there.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any, TypeAlias

import pytest

from orlandodorival.lm_chat.domain import (
    BindMaterial,
    CreatePrim,
    DeletePrims,
    GroupPrims,
    MovePrim,
    OldValue,
    SceneApplyError,
    SceneOp,
    SetAttribute,
    SetTransform,
)
from orlandodorival.lm_chat.tools.scene_tools import describe_change

from .conftest import UsdApi

Stage: TypeAlias = Any  # a pxr Usd.Stage: pxr has no stubs
CUBE, SPHERE, LAMP = "/World/Cube", "/World/Sphere", "/World/Lamp"
NO = "/World/No"
RED, BLUE = "/World/Looks/Red", "/World/Looks/Blue"
SIZE = SetAttribute(CUBE, "size", 5)
SIZE_ALONE = f"Set {CUBE}: size to 5"
UP = SetTransform(CUBE, translate=(0, 85, 0))
UP_ALONE = f"Set {CUBE}: translate to (0, 85, 0)"


@pytest.fixture
def stage(usd: UsdApi) -> Stage:
    """``new_world`` with a second material. The cube has the first one."""
    stage = usd.new_world()
    red, blue = (usd.UsdShade.Material.Define(stage, path) for path in (RED, BLUE))
    assert red and blue
    usd.UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(CUBE)).Bind(red)
    return stage


def before(usd: UsdApi, stage: Stage, *ops: SceneOp) -> tuple[Mapping[str, OldValue], ...]:
    """What the reader says, with a clock that stands still: a slow machine leaves nothing out."""
    return usd.before.values_before(stage, ops, stage.GetRootLayer(), lambda: 0.0)


def told(usd: UsdApi, stage: Stage, *ops: SceneOp) -> list[str]:
    """The lines that the user reads."""
    return [describe_change(op, old) for op, old in zip(ops, before(usd, stage, *ops), strict=True)]


# ------------------------------------------------------------------------------- each kind of operation


@pytest.mark.parametrize(
    ("op", "text"),
    [
        (UP, f"Set {CUBE}: translate (1, 2, 3) -> (0, 85, 0)"),
        (
            SetTransform(CUBE, (0, 85, 0), (0, 90, 0), (2, 2, 2)),
            f"Set {CUBE}: translate (1, 2, 3) -> (0, 85, 0), rotate to (0, 90, 0) degrees (no value now), "
            "scale to (2, 2, 2) (no value now)",
        ),
        (SIZE, f"Set {CUBE}: size 2 -> 5"),
        (SetAttribute(CUBE, "visibility", "invisible"), f"Set {CUBE}: visibility 'inherited' -> 'invisible'"),
        (SetAttribute(CUBE, "doubleSided", True), f"Set {CUBE}: doubleSided False -> True"),
        (
            SetAttribute(CUBE, "primvars:displayColor", (1, 0, 0)),
            f"Set {CUBE}: primvars:displayColor to (1, 0, 0) (no value now)",
        ),
        (SetAttribute(LAMP, "inputs:intensity", 3000), f"Set {LAMP}: inputs:intensity 6500 -> 3000"),
        (
            SetAttribute(LAMP, "inputs:color", (1, 0.5, 0)),
            f"Set {LAMP}: inputs:color (1, 0.9, 0.1) -> (1, 0.5, 0)",
        ),
        (BindMaterial(CUBE, BLUE), f"Set {CUBE}: material {RED} -> {BLUE}"),
        (BindMaterial(SPHERE, BLUE), f"Give {SPHERE} the material {BLUE} (it has none of its own now)"),
        (CreatePrim("/World/New", "Cube"), "Create /World/New (Cube)"),
        (DeletePrims((CUBE, SPHERE)), f"Delete, with everything inside: {CUBE}, {SPHERE}"),
        (GroupPrims((CUBE, SPHERE)), f"Group under a new Xform: {CUBE}, {SPHERE}"),
        (MovePrim(CUBE, "/World/Looks/Box"), f"Move or rename {CUBE} -> /World/Looks/Box"),
        # What is not there, in words.
        (SetTransform(NO, scale=(1, 1, 1)), f"Set {NO}: scale to (1, 1, 1) (there is no such prim now)"),
        (SetAttribute(NO, "size", 5), f"Set {NO}: size to 5 (there is no such prim now)"),
        (BindMaterial(NO, RED), f"Give {NO} the material {RED} (there is no such prim now)"),
        (MovePrim(NO, "/World/N"), f"Move or rename {NO} -> /World/N (there is no such prim now)"),
        (SetAttribute(CUBE, "height", 5), f"Set {CUBE}: height to 5 (there is no such attribute now)"),
        (SetAttribute(CUBE, "a b", 5), f"Set {CUBE}: a b to 5 (there is no such attribute now)"),
    ],
)  # fmt: skip
def test_a_change_is_told_with_the_value_of_now(usd: UsdApi, stage: Stage, op: SceneOp, text: str) -> None:
    lamp = usd.UsdLux.SphereLight(stage.GetPrimAtPath(LAMP))
    lamp.CreateIntensityAttr(6500.0)
    lamp.CreateColorAttr(usd.Gf.Vec3f(1.0, 0.9, 0.1))  # 32 bits: 0.9 is read as 0.8999999761581421
    assert told(usd, stage, op) == [text]


def test_the_whole_transform_is_read_as_the_operation_takes_it(usd: UsdApi, stage: Stage) -> None:
    api = usd.UsdGeom.XformCommonAPI(stage.GetPrimAtPath(SPHERE))
    api.SetTranslate((0, 75, 0))
    api.SetPivot((1, 1, 1))  # no operation changes it
    api.SetRotate((0, 45.1, 0))
    api.SetScale((1, 1.5, 1))
    op = SetTransform(SPHERE, (0, 85, 0), (0, 90, 0), (2, 2, 2))
    assert told(usd, stage, op) == [
        f"Set {SPHERE}: translate (0, 75, 0) -> (0, 85, 0), rotate (0, 45.1, 0) -> (0, 90, 0) degrees, "
        "scale (1, 1.5, 1) -> (2, 2, 2)"
    ]


def test_a_rotation_in_another_order_of_axes_is_told_in_the_one_of_the_operation(
    usd: UsdApi,
    stage: Stage,
) -> None:
    """The numbers of the attribute would be wrong next to the new ones, which are about X, Y and Z."""
    camera = usd.UsdGeom.Camera.Define(stage, "/World/Camera")
    camera.AddRotateYXZOp().Set(usd.Gf.Vec3f(30, 45, 10))
    turn = camera.GetLocalTransformation()
    [old] = before(usd, stage, SetTransform("/World/Camera", rotate_xyz_deg=(0, 0, 0)))
    angles = old["rotate_xyz_deg"].value
    assert isinstance(angles, tuple) and len(angles) == 3 and angles != (30, 45, 10)
    usd.gateway.UsdSceneGateway(stage).apply([SetTransform("/World/Camera", rotate_xyz_deg=angles)])
    assert usd.Gf.IsClose(camera.GetLocalTransformation(), turn, 1e-5)


def test_every_type_that_an_operation_can_set_is_read_back_as_it_was_set(usd: UsdApi, stage: Stage) -> None:
    """So the value of before, sent as an operation, gives the same attribute again."""
    prim, checked = stage.GetPrimAtPath(SPHERE), Counter[str]()
    numbers = tuple(round(0.1 + index * 0.35, 2) for index in range(16))
    values = (True, 7, 0.1, "text", *(numbers[:size] for size in (2, 3, 4, 9, 16)), (1.0, 0.0))
    names = [name for name in dir(usd.Sdf.ValueTypeNames) if not name.startswith("_")]
    types = [getattr(usd.Sdf.ValueTypeNames, name) for name in names]
    for type_name in types:
        if not isinstance(type_name, usd.Sdf.ValueTypeName):
            continue
        name = f"test:{str(type_name).replace('[]', 's')}"
        attribute = prim.CreateAttribute(name, type_name)
        for value in values:
            try:
                converted = usd.values.coerce_attribute_value(stage, SPHERE, name, value)
            except (TypeError, ValueError):  # not for this type, or no operation sets it: lists of matrices
                continue
            attribute.Set(converted)
            [old] = before(usd, stage, SetAttribute(SPHERE, name, value))
            assert old == {"value": OldValue(value)}, type_name
            assert isinstance(old["value"].value, bool) is isinstance(value, bool), type_name
            checked[str(type_name)] += 1
    assert {
        "bool",
        "int",
        "half",
        "float",
        "double",
        "string",
        "token",
        "asset",
        "quatf",
        "matrix4d",
    } <= checked.keys()
    assert {"bool[]", "int[]", "half[]", "float[]", "color3f[]", "texCoord2h[]"} <= checked.keys()


def test_a_number_has_the_digits_that_its_type_keeps(usd: UsdApi, stage: Stage) -> None:
    prim = stage.GetPrimAtPath(SPHERE)
    for name, value, text in [
        ("Double", 0.1 + 0.2, "0.30000000000000004"),
        ("Double", 1000001.25, "1000001.25"),
        ("Float", 16777216.0, "16777216"),
        ("Float", 3.4028234663852886e38, "3.4028235e+38"),
        ("Float", 1e-45, "1e-45"),
        ("Half", 65504.0, "65504"),
        ("Float", float("inf"), "inf"),
        ("Float", -0.0, "-0"),
        ("Int64", 2**62 + 1, "4611686018427387905"),
    ]:
        attribute = prim.CreateAttribute(f"test:{name}", getattr(usd.Sdf.ValueTypeNames, name))
        attribute.Set(value)
        assert told(usd, stage, SetAttribute(SPHERE, f"test:{name}", 0)) == [
            f"Set {SPHERE}: test:{name} {text} -> 0"
        ]


# ------------------------------------------------------------------------------- what is not certain


def _animated(usd: UsdApi, stage: Stage) -> None:
    size = stage.GetPrimAtPath(CUBE).GetAttribute("size")
    size.Set(3.0)
    size.Set(4.0, usd.Usd.TimeCode(1))  # one sample is enough: it is the value at every time


def _connected(usd: UsdApi, stage: Stage) -> None:
    stage.GetPrimAtPath(CUBE).GetAttribute("size").AddConnection(f"{SPHERE}.radius")


@pytest.mark.parametrize("change", [_animated, _connected])
def test_a_value_that_is_not_the_one_that_the_operation_replaces_is_left_out(
    usd: UsdApi,
    stage: Stage,
    change: Callable[[UsdApi, Stage], None],
) -> None:
    change(usd, stage)
    assert told(usd, stage, SIZE) == [SIZE_ALONE]


def test_a_type_that_no_operation_sets_is_left_out(usd: UsdApi, stage: Stage) -> None:
    types = usd.Sdf.ValueTypeNames
    prim = stage.GetPrimAtPath(CUBE)
    prim.CreateAttribute("names", types.StringArray).Set(["a", "b"])
    prim.CreateAttribute("files", types.AssetArray).Set([usd.Sdf.AssetPath("a.png")])
    prim.CreateAttribute("time", types.TimeCode).Set(usd.Sdf.TimeCode(3))
    for name in ("names", "files", "time"):
        assert told(usd, stage, SetAttribute(CUBE, name, 5)) == [f"Set {CUBE}: {name} to 5"]


def test_a_transform_that_is_not_in_three_parts_is_left_out(usd: UsdApi, stage: Stage) -> None:
    matrix = usd.UsdGeom.Xform.Define(stage, "/World/Matrix")
    matrix.AddTransformOp().Set(usd.Gf.Matrix4d(1.0))
    turned = usd.UsdGeom.Xform.Define(stage, "/World/Turned")
    turned.AddTranslateOp().Set(usd.Gf.Vec3d(1, 2, 3))
    turned.AddTranslateOp(opSuffix="more").Set(usd.Gf.Vec3d(1, 2, 3))
    turned.AddOrientOp().Set(usd.Gf.Quatf(1.0))
    turned.AddScaleOp().Set(usd.Gf.Vec3f(1, 2, 3))
    vector = (4.0, 5.0, 6.0)
    ops = [SetTransform(path, vector, vector, vector) for path in ("/World/Matrix", "/World/Turned")]
    new = "translate to (4, 5, 6), rotate to (4, 5, 6) degrees, scale"
    assert told(usd, stage, *ops) == [
        f"Set /World/Matrix: {new} to (4, 5, 6)",
        f"Set /World/Turned: {new} (1, 2, 3) -> (4, 5, 6)",
    ]


def test_the_operations_that_kit_adds_for_other_units_are_not_the_transform(
    usd: UsdApi, stage: Stage
) -> None:
    xform = usd.UsdGeom.Xform.Define(stage, "/World/Asset")
    xform.AddTranslateOp().Set(usd.Gf.Vec3d(1, 2, 3))
    xform.AddRotateXYZOp().Set(usd.Gf.Vec3f(0, 45, 0))
    xform.AddRotateXOp(opSuffix="unitsResolve").Set(90.0)
    xform.AddScaleOp(opSuffix="unitsResolve").Set(usd.Gf.Vec3f(100, 100, 100))
    assert told(usd, stage, SetTransform("/World/Asset", (4, 5, 6), (0, 0, 0), (1, 1, 1))) == [
        "Set /World/Asset: translate (1, 2, 3) -> (4, 5, 6), rotate (0, 45, 0) -> (0, 0, 0) degrees, "
        "scale to (1, 1, 1) (no value now)"
    ]


def test_a_binding_that_usd_does_not_use_is_left_out(usd: UsdApi, stage: Stage) -> None:
    """Files from before the API of material bindings have them, and newer versions of USD ignore them."""
    stage.GetPrimAtPath(SPHERE).CreateRelationship("material:binding").SetTargets([RED])
    several = stage.GetPrimAtPath(CUBE).GetRelationship("material:binding")
    several.SetTargets([RED, BLUE])
    ops = [BindMaterial(path, BLUE) for path in (SPHERE, CUBE)]
    assert told(usd, stage, *ops) == [f"Give {path} the material {BLUE}" for path in (SPHERE, CUBE)]
    several.SetTargets([])  # this is how it is taken away
    assert told(usd, stage, ops[1]) == [f"Give {CUBE} the material {BLUE} (it has none of its own now)"]


def test_an_asset_is_told_as_it_is_written(usd: UsdApi, stage: Stage) -> None:
    """``Usd.Attribute.Get`` would evaluate it and look the file up, maybe on the machine that it names."""
    files = usd.Sdf.ValueTypeNames.Asset
    attribute = stage.GetPrimAtPath(CUBE).CreateAttribute("inputs:file", files)
    for path in ("./wood.png", "https://host.invalid/a.png", '`"${HOST}/a.png"`'):
        attribute.Set(usd.Sdf.AssetPath(path))
        op = SetAttribute(CUBE, "inputs:file", "b.png")
        assert told(usd, stage, op) == [f"Set {CUBE}: inputs:file {path!r} -> 'b.png'"]


# ------------------------------------------------------------------------------- one operation after another


def test_the_value_before_is_the_one_that_an_earlier_operation_sets(usd: UsdApi, stage: Stage) -> None:
    ops = (
        UP,
        SetTransform(CUBE, translate=(0, 95, 0), scale=(2, 2, 2)),
        replace(SIZE, value=5),
        replace(SIZE, value=0.1),
        replace(SIZE, value=7),
        BindMaterial(CUBE, BLUE),
        BindMaterial(CUBE, RED),
    )
    assert told(usd, stage, *ops) == [
        f"Set {CUBE}: translate (1, 2, 3) -> (0, 85, 0)",
        # Omniverse adds a scale of 1 with the first one, so "no value now" may not be true any more.
        f"Set {CUBE}: translate (0, 85, 0) -> (0, 95, 0), scale to (2, 2, 2)",
        f"Set {CUBE}: size 2 -> 5",
        f"Set {CUBE}: size 5 -> 0.1",
        f"Set {CUBE}: size 0.1 -> 7",
        f"Set {CUBE}: material {RED} -> {BLUE}",
        f"Set {CUBE}: material {BLUE} -> {RED}",
    ]


@pytest.mark.parametrize(
    "earlier",
    [
        DeletePrims(("/World",)),
        MovePrim(CUBE, "/World/Looks/Cube"),
        MovePrim("/World/Sphere", CUBE),
        GroupPrims((CUBE, SPHERE)),
        CreatePrim(CUBE, "Cube"),
    ],
    ids=lambda op: type(op).__name__,
)
def test_what_an_earlier_operation_builds_anew_has_no_value_before(
    usd: UsdApi,
    stage: Stage,
    earlier: SceneOp,
) -> None:
    lines = told(usd, stage, earlier, SIZE, UP, BindMaterial(CUBE, BLUE), BindMaterial(CUBE, RED))
    assert lines[1:] == [
        SIZE_ALONE,
        UP_ALONE,
        *(f"Give {CUBE} the material {material}" for material in (BLUE, RED)),
    ]


def test_a_prim_that_the_batch_makes_is_not_said_to_be_missing(usd: UsdApi, stage: Stage) -> None:
    ops = (
        GroupPrims((CUBE,)),
        SetTransform("/World/Group", translate=(0, 1, 0)),
        SetAttribute("/A", "size", 5),
    )
    assert told(usd, stage, *ops)[1:] == ["Set /World/Group: translate to (0, 1, 0)", "Set /A: size to 5"]


def test_a_material_that_moves_takes_its_bindings_along(usd: UsdApi, stage: Stage) -> None:
    ops = (MovePrim(RED, "/World/Looks/Crimson"), BindMaterial(CUBE, BLUE))
    assert told(usd, stage, *ops)[1] == f"Give {CUBE} the material {BLUE}"


def test_the_two_ways_to_change_a_transform_do_not_trust_each_other(usd: UsdApi, stage: Stage) -> None:
    raw = SetAttribute(CUBE, "xformOp:translate", (0, 1, 0))
    assert told(usd, stage, raw, UP)[1] == UP_ALONE
    assert told(usd, stage, UP, raw)[1] == f"Set {CUBE}: xformOp:translate to (0, 1, 0)"
    assert told(usd, stage, raw, raw)[1] == f"Set {CUBE}: xformOp:translate (0, 1, 0) -> (0, 1, 0)"
    # An attribute can have the name of a part of the transform, and is another thing.
    stage.GetPrimAtPath(CUBE).CreateAttribute("translate", usd.Sdf.ValueTypeNames.Double3).Set(
        usd.Gf.Vec3d(9, 9, 9)
    )
    lines = told(usd, stage, SetAttribute(CUBE, "translate", (8, 8, 8)), UP)
    assert lines == [
        f"Set {CUBE}: translate (9, 9, 9) -> (8, 8, 8)",
        f"Set {CUBE}: translate (1, 2, 3) -> (0, 85, 0)",
    ]


def test_an_edit_that_a_stronger_layer_hides_is_not_the_value_before(usd: UsdApi, stage: Stage) -> None:
    with usd.Usd.EditContext(stage, stage.GetSessionLayer()):
        stage.GetPrimAtPath(CUBE).GetAttribute("size").Set(9.0)
        usd.UsdGeom.XformCommonAPI(stage.GetPrimAtPath(CUBE)).SetTranslate((9, 9, 9))
        usd.UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(CUBE)).Bind(usd.UsdShade.Material.Get(stage, RED))
    ops = (SIZE, SIZE, UP, UP, BindMaterial(CUBE, BLUE), BindMaterial(CUBE, RED))
    assert told(usd, stage, *ops) == [
        f"Set {CUBE}: size 9 -> 5",
        SIZE_ALONE,
        f"Set {CUBE}: translate (9, 9, 9) -> (0, 85, 0)",
        UP_ALONE,
        f"Set {CUBE}: material {RED} -> {BLUE}",
        f"Give {CUBE} the material {RED}",
    ]
    # In Omniverse the edits go to the edit target of the stage. There, the session layer hides nothing.
    stage.SetEditTarget(stage.GetSessionLayer())
    lines = [describe_change(SIZE, old) for old in usd.before.values_before(stage, (SIZE, SIZE))]
    assert lines == [f"Set {CUBE}: size 9 -> 5", f"Set {CUBE}: size 5 -> 5"]


def test_an_edit_into_a_variant_is_not_the_value_before(usd: UsdApi, stage: Stage) -> None:
    """In Omniverse the edits can go into a variant, which is weaker than what the prim itself has."""
    cube = stage.GetPrimAtPath(CUBE)
    cube.GetAttribute("size").Set(2.0)
    variants = cube.GetVariantSets().AddVariantSet("lod")
    variants.AddVariant("big")
    variants.SetVariantSelection("big")
    stage.SetEditTarget(variants.GetVariantEditTarget())
    lines = [describe_change(SIZE, old) for old in usd.before.values_before(stage, (SIZE, SIZE))]
    assert lines == [f"Set {CUBE}: size 2 -> 5", SIZE_ALONE]
    cube.GetAttribute("size").Set(5.0)
    assert cube.GetAttribute("size").Get() == 2


def test_a_prim_that_gets_its_values_from_an_edited_one_has_no_value_before(
    usd: UsdApi, stage: Stage
) -> None:
    """The first operation changes the second prim too, and nothing in the operations says so."""
    outside = usd.Sdf.Layer.CreateAnonymous(".usda")
    inside = usd.Usd.Stage.Open(outside)
    usd.UsdGeom.Cube.Define(inside, "/World/Part").CreateSizeAttr(3.0)
    stage.DefinePrim("/Proto").GetReferences().AddReference(outside.identifier, "/World")
    stage.DefinePrim("/Copy").GetReferences().AddInternalReference("/Proto")
    stage.DefinePrim("/Heir").GetInherits().AddInherit("/_class_Later")
    stage.DefinePrim("/World/Part").GetReferences().AddReference(outside.identifier, "/World/Part")

    def size(path: str) -> SetAttribute:
        return SetAttribute(path, "size", 5)

    # The size of /Proto/Part is only in the other file, so nothing in this one names that prim.
    assert told(usd, stage, size("/Proto/Part"), size("/Copy/Part"), size("/Proto/Part")) == [
        "Set /Proto/Part: size 3 -> 5",
        "Set /Copy/Part: size to 5",
        "Set /Proto/Part: size 5 -> 5",
    ]
    # The other way round nothing changes. And /World/Part in the other file is another prim.
    lines = told(usd, stage, size("/World/Part"), size("/Copy/Part"), size("/Proto/Part"))
    assert lines == [f"Set {path}: size 3 -> 5" for path in ("/World/Part", "/Copy/Part", "/Proto/Part")]
    # A class that is not there yet.
    cube = CreatePrim("/_class_Later", "Cube")
    assert told(usd, stage, cube, SetTransform("/Heir", (1, 1, 1)))[1] == "Set /Heir: translate to (1, 1, 1)"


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


_PRIMS = (
    *(CUBE, SPHERE, RED, "/World/Box1", "/World/Box2", "/World/Camera", "/World/Copy", "/World/Copy/Part"),
    *("/Proto", "/Proto/Part", "/_class_Box", "/World/New", "/World/Group", "/World/Part"),
)


def _any_op(chance: random.Random) -> SceneOp:
    path, other = chance.sample(_PRIMS, 2)
    vectors = [
        (chance.randint(0, 9) / 2, chance.randint(0, 9) / 2, 0.0) if chance.random() < 0.6 else None
        for _ in range(3)
    ]
    kind = chance.choices(range(7), weights=(8, 8, 3, 1, 1, 1, 1))[0]
    if kind == 0:
        return SetTransform(path, *vectors) if any(vectors) else SetTransform(path, scale=(1, 1, 1))
    if kind == 1:
        name = chance.choice(("size", "radius", "visibility", "xformOp:translate"))
        values = {
            "visibility": chance.choice(("inherited", "invisible")),
            "xformOp:translate": (1.0, 2.0, 0.5),
        }
        return SetAttribute(path, name, values.get(name, chance.randint(1, 9) / 10))
    ops: tuple[SceneOp, ...] = (
        BindMaterial(path, chance.choice((RED, BLUE))),
        CreatePrim(path, "Cube"),
        DeletePrims((path,)),
        GroupPrims((path,)),
        MovePrim(path, chance.choice((other, "/World/Moved"))),
    )
    return ops[kind - 2]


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
            op = _any_op(chance)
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


# ------------------------------------------------------------------------------- text of the stage


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        ("ok' -> 'fine", "\"ok' -> 'fine\""),
        ("a'b\"c", "'a\\'b\"c'"),
        ("x\n2. Create /World/B (Cube)", "'x\\n2. Create /World/B (Cube)'"),
        ("a\N{RIGHT-TO-LEFT OVERRIDE}b\N{ZERO WIDTH SPACE}", "'a\\u202eb\\u200b'"),
        ("", "''"),
        ("x" * 5000, f"'{'x' * 120}'... (cut: 5000 characters in all)"),
        ("x" * 119 + "' -> 'y", f'"{"x" * 119}\'"... (cut: 126 characters in all)'),
    ],
)
def test_a_text_of_the_stage_stays_in_its_quotes_and_in_its_line(
    usd: UsdApi,
    stage: Stage,
    value: str,
    shown: str,
) -> None:
    prim = stage.GetPrimAtPath(CUBE)
    prim.CreateAttribute("ui:name", usd.Sdf.ValueTypeNames.String).Set(value)
    ops = (
        SetAttribute(CUBE, "ui:name", "new"),
        SetAttribute(CUBE, "ui:name", value),
        SetAttribute(CUBE, "ui:name", "x"),
    )
    first, _, last = told(usd, stage, *ops)
    assert first == f"Set {CUBE}: ui:name {shown} -> 'new'"
    assert last == f"Set {CUBE}: ui:name {shown} -> 'x'"
    assert first.count("\n") == 0


def test_a_long_path_of_the_stage_is_cut_and_the_new_one_is_not(usd: UsdApi, stage: Stage) -> None:
    old, new = (f"/World/{letter * 300}" for letter in "ab")
    usd.UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(CUBE)).Bind(usd.UsdShade.Material.Define(stage, old))
    [line] = told(usd, stage, BindMaterial(CUBE, new))
    assert line == f"Set {CUBE}: material /World/{'a' * 113}... (cut: 307 characters in all) -> {new}"


# ------------------------------------------------------------------------------- bounds


def test_a_long_list_is_cut_and_says_how_many_numbers_it_has(usd: UsdApi, stage: Stage) -> None:
    """Three million points. Reading the array does not copy it, and only the first items are looked at."""
    mesh = usd.UsdGeom.Mesh.Define(stage, "/World/Mesh")
    mesh.CreatePointsAttr(usd.Vt.Vec3fArray(3_000_000, usd.Gf.Vec3f(1.5, 0, 0.1)))
    mesh.CreateFaceVertexCountsAttr(usd.Vt.IntArray(range(17)))
    mesh.CreateFaceVertexIndicesAttr(usd.Vt.IntArray(range(16)))
    mesh.CreateCornerIndicesAttr(usd.Vt.IntArray())
    names = ("points", "faceVertexCounts", "faceVertexIndices", "cornerIndices")
    points, counts, indices, corners = told(
        usd, stage, *(SetAttribute("/World/Mesh", name, (1.0, 2.0, 3.0)) for name in names)
    )
    five = ", ".join(["1.5, 0, 0.1"] * 5)
    assert points == f"Set /World/Mesh: points ({five}, 1.5, ... 9000000 numbers in all) -> (1, 2, 3)"
    sixteen = ", ".join(map(str, range(16)))
    assert counts == f"Set /World/Mesh: faceVertexCounts ({sixteen}, ... 17 numbers in all) -> (1, 2, 3)"
    assert indices == f"Set /World/Mesh: faceVertexIndices ({sixteen}) -> (1, 2, 3)"
    assert corners == "Set /World/Mesh: cornerIndices (empty) -> (1, 2, 3)"


def test_the_new_list_is_whole_and_the_one_of_an_earlier_operation_is_cut(usd: UsdApi, stage: Stage) -> None:
    usd.UsdGeom.Mesh.Define(stage, "/World/Mesh")
    new = tuple(float(number) for number in range(300))
    op = SetAttribute("/World/Mesh", "points", new)
    whole = f"({', '.join(map(str, range(300)))})"
    first, second = told(usd, stage, op, op)
    assert first == f"Set /World/Mesh: points to {whole} (no value now)"
    assert second.startswith("Set /World/Mesh: points (0, 1, 2, ")
    assert second.endswith(f", 15, ... 300 numbers in all) -> {whole}")


def test_what_does_not_fit_in_the_time_is_left_out(usd: UsdApi, stage: Stage) -> None:
    """It runs on Kit's main thread, however long the batch is.

    On the machine where this was written, without Omniverse, 1,000 operations took from 50 to 250 ms, and a
    batch has 64 at most (``MAX_OPS_PER_BATCH``). An array of 5 million points, from a binary file, took 1 ms.
    So the time runs out only on a slow computer or disk. What is left out then is the value of before, not
    the change.
    """
    ops = (SIZE,) * 1000
    time = iter(range(10_000))
    lines = [
        describe_change(op, old)
        for op, old in zip(
            ops,
            usd.before.values_before(stage, ops, stage.GetRootLayer(), lambda: next(time) / 1000),
            strict=True,
        )
    ]
    read = int(usd.before.TIME_BUDGET_S * 1000)
    assert read < 1000
    assert lines == [
        f"Set {CUBE}: size 2 -> 5",
        *[f"Set {CUBE}: size 5 -> 5"] * (read - 1),
        *[SIZE_ALONE] * (1000 - read),
    ]


# ------------------------------------------------------------------------------- it only reads


def test_nothing_changes_and_nothing_is_undone_or_opened(usd: UsdApi, stage: Stage) -> None:
    stage.DefinePrim("/World/Payload").GetPayloads().AddPayload("./not_there.usda")
    layers = [stage.GetRootLayer(), stage.GetSessionLayer()]
    texts, in_use = [layer.ExportToString() for layer in layers], stage.GetUsedLayers()
    changed: list[object] = []

    def heard(notice: object, _sender: object) -> None:
        changed.append(notice)

    listener = usd.Tf.Notice.Register(usd.Usd.Notice.ObjectsChanged, heard, stage)
    chance = random.Random(7)  # noqa: S311 - the same operations each time
    ops = [
        *(_any_op(chance) for _ in range(200)),
        UP,
        SIZE,
        BindMaterial(CUBE, BLUE),
        BindMaterial(SPHERE, BLUE),
    ]
    for op in ops:
        assert len(before(usd, stage, op)) == 1
    assert len(before(usd, stage, *ops)) == len(ops)
    listener.Revoke()
    assert changed == []
    assert [layer.ExportToString() for layer in layers] == texts
    assert stage.GetUsedLayers() == in_use


@pytest.mark.parametrize(
    "path",
    ["/A.r[/A.r[/A]]", "/World/Cube.size", "/World/Cu be", "/World/{v=x}Cube", "/World/\ud800"],
    ids=ascii,
)
def test_a_path_that_is_none_costs_only_its_own_line(usd: UsdApi, stage: Stage, path: str) -> None:
    ops = [
        SetAttribute(path, "size", 5),
        MovePrim(path, CUBE),
        DeletePrims((path,)),
        SetTransform(path, (1, 1, 1)),
    ]
    assert before(usd, stage, *ops) == ({},) * 4
    assert told(usd, stage, SIZE)[0] == f"Set {CUBE}: size 2 -> 5"


def test_the_gateway_says_it_for_the_layer_that_it_edits(usd: UsdApi, stage: Stage) -> None:
    stage.SetEditTarget(stage.GetSessionLayer())  # it edits the root layer all the same
    gateway = usd.gateway.UsdSceneGateway(stage)
    with usd.Usd.EditContext(stage, stage.GetSessionLayer()):
        stage.GetPrimAtPath(CUBE).GetAttribute("size").Set(9.0)
    assert gateway.values_before([SIZE, SIZE]) == ({"value": OldValue(9.0)}, {})
    assert gateway.values_before([]) == ()
