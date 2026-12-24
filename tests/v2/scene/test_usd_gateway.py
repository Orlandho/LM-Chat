# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``UsdSceneGateway.apply`` on an in-memory usd-core stage."""

from __future__ import annotations

import json
from typing import Any

import pytest

from orlandodorival.lm_chat.domain.errors import SceneApplyError
from orlandodorival.lm_chat.domain.scene import (
    MAX_PATH_LEVELS,
    ApplyResult,
    BindMaterial,
    CreatePrim,
    DeletePrims,
    GroupPrims,
    MovePrim,
    SceneOp,
    SetAttribute,
    SetTransform,
)
from orlandodorival.lm_chat.scene.gateway import SceneGateway

from .conftest import UsdApi


def test_gateway_satisfies_the_port(usd: UsdApi) -> None:
    gateway: SceneGateway = usd.gateway.UsdSceneGateway(usd.new_world())
    assert isinstance(gateway, usd.gateway.UsdSceneGateway)
    assert gateway.stage_key() is None  # it never changes the stage


def test_create_prim(usd: UsdApi) -> None:
    stage = usd.new_world()
    result = usd.gateway.UsdSceneGateway(stage).apply([CreatePrim("/World/Box", "Cube")])
    assert result == ApplyResult(applied=1, created_paths=("/World/Box",))
    assert stage.GetPrimAtPath("/World/Box").GetTypeName() == "Cube"


def test_create_prim_at_the_deepest_level_that_is_allowed(usd: UsdApi) -> None:
    stage = usd.new_world()
    deepest = "/World" + "/Level" * (MAX_PATH_LEVELS - 1)
    result = usd.gateway.UsdSceneGateway(stage).apply([CreatePrim(deepest, "Cube")])
    assert result == ApplyResult(applied=1, created_paths=(deepest,))
    with pytest.raises(ValueError, match=f"{MAX_PATH_LEVELS + 1} levels, and at most {MAX_PATH_LEVELS}"):
        CreatePrim(f"{deepest}/Level", "Cube")


def test_delete_prims_with_descendants(usd: UsdApi) -> None:
    stage = usd.new_world()
    result = usd.gateway.UsdSceneGateway(stage).apply([DeletePrims(("/World/Looks", "/World/Looks/Red"))])
    assert result == ApplyResult(applied=1)
    assert not stage.GetPrimAtPath("/World/Looks")
    assert not stage.GetPrimAtPath("/World/Looks/Red")


def test_set_transform(usd: UsdApi) -> None:
    stage = usd.new_world()
    op = SetTransform(
        "/World/Sphere", translate=(1.0, 2.0, 3.0), rotate_xyz_deg=(0.0, 90.0, 0.0), scale=(2.0, 2.0, 2.0)
    )
    usd.gateway.UsdSceneGateway(stage).apply([op])
    prim = stage.GetPrimAtPath("/World/Sphere")
    assert tuple(prim.GetAttribute("xformOp:translate").Get()) == (1.0, 2.0, 3.0)
    assert tuple(prim.GetAttribute("xformOp:rotateXYZ").Get()) == (0.0, 90.0, 0.0)
    assert tuple(prim.GetAttribute("xformOp:scale").Get()) == (2.0, 2.0, 2.0)


@pytest.mark.parametrize("ordered", [True, False], ids=["in the op order", "not in the op order"])
@pytest.mark.parametrize("kind", ["double3", "float3", "half3"])
def test_set_transform_writes_each_op_in_its_own_type(usd: UsdApi, kind: str, ordered: bool) -> None:
    """Kit writes double3 for the three ops; ``XformCommonAPI`` only sets double3, float3, float3."""
    stage = usd.new_world()
    prim = stage.DefinePrim("/World/Kit", "Cube")
    names = ("xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale")
    for name in names:
        prim.CreateAttribute(name, usd.Sdf.ValueTypeNames.Find(kind), custom=False)
    order = prim.CreateAttribute("xformOpOrder", usd.Sdf.ValueTypeNames.TokenArray, custom=False)
    order.Set(names if ordered else ())
    op = SetTransform(
        "/World/Kit", translate=(1.0, 2.0, 3.0), rotate_xyz_deg=(0.0, 90.0, 0.0), scale=(2.0, 4.0, 2.0)
    )
    usd.gateway.UsdSceneGateway(stage).apply([op])
    attributes = [prim.GetAttribute(name) for name in names]
    assert tuple(order.Get()) == names
    assert [str(attribute.GetTypeName()) for attribute in attributes] == [kind] * 3
    assert [tuple(attribute.Get()) for attribute in attributes] == [(1, 2, 3), (0, 90, 0), (2, 4, 2)]


def test_set_transform_refuses_a_value_that_does_not_fit(usd: UsdApi) -> None:
    stage = usd.new_world()
    prim = stage.DefinePrim("/World/Half", "Cube")
    usd.UsdGeom.Xformable(prim).AddTranslateOp(usd.UsdGeom.XformOp.PrecisionHalf).Set((1, 2, 3))
    with pytest.raises(
        SceneApplyError, match=r"^[^:]*: 1e\+06 does not fit in half3: the largest half is 65504"
    ):
        usd.gateway.UsdSceneGateway(stage).apply([SetTransform("/World/Half", translate=(1e6, 0.0, 0.0))])
    assert tuple(prim.GetAttribute("xformOp:translate").Get()) == (1, 2, 3)


def test_validate_op_refuses_a_transform_that_does_not_fit(usd: UsdApi) -> None:
    """The Kit gateway relies on this call alone: its command would store infinity."""
    stage = usd.new_world()
    xformable = usd.UsdGeom.Xformable(stage.DefinePrim("/World/Half", "Cube"))
    half = usd.UsdGeom.XformOp.PrecisionHalf
    for op in (xformable.AddTranslateOp(half), xformable.AddRotateXYZOp(half), xformable.AddScaleOp(half)):
        op.Set((1, 1, 1))
    big, fits = (0.0, 0.0, 1e6), (0.0, 0.0, 65504.0)
    usd.read.validate_op(stage, SetTransform("/World/Half", fits, fits, fits))
    for refused in (
        SetTransform("/World/Half", translate=big),
        SetTransform("/World/Half", rotate_xyz_deg=big),
        SetTransform("/World/Half", scale=big),
    ):
        with pytest.raises(ValueError, match=r"^1e\+06 does not fit in half3: the largest half is 65504$"):
            usd.read.validate_op(stage, refused)


@pytest.mark.parametrize(
    "op",
    [
        SetTransform("/World/Bare", rotate_xyz_deg=(0.0, 1e39, 0.0)),
        SetTransform("/World/Bare", translate=(1.0, 2.0, 3.0), scale=(1.0, 1.0, -1e39)),
        SetAttribute("/World/Bare", "primvars:displayColor", (0.5, 0.5, 1e39)),
    ],
    ids=["new_rotate_op", "new_scale_op", "color3f_array"],
)
def test_a_value_too_large_for_a_float_is_refused_and_nothing_changes(usd: UsdApi, op: SceneOp) -> None:
    stage = usd.new_world()
    stage.DefinePrim("/World/Bare", "Cube")
    before = stage.GetRootLayer().ExportToString()
    with pytest.raises(SceneApplyError, match=r"1e\+39 does not fit in \w+: the largest float is") as info:
        usd.gateway.UsdSceneGateway(stage).apply([SetAttribute("/World/Bare", "size", 4), op])
    assert info.value.rolled_back
    assert stage.GetRootLayer().ExportToString() == before


def test_set_transform_keeps_unset_components(usd: UsdApi) -> None:
    stage = usd.new_world()
    usd.gateway.UsdSceneGateway(stage).apply([SetTransform("/World/Cube", scale=(3.0, 3.0, 3.0))])
    prim = stage.GetPrimAtPath("/World/Cube")
    assert tuple(prim.GetAttribute("xformOp:translate").Get()) == (1.0, 2.0, 3.0)
    assert tuple(prim.GetAttribute("xformOp:scale").Get()) == (3.0, 3.0, 3.0)


def test_set_attribute_scalar_and_array(usd: UsdApi) -> None:
    stage = usd.new_world()
    usd.gateway.UsdSceneGateway(stage).apply(
        [
            SetAttribute("/World/Cube", "size", 4),
            SetAttribute("/World/Cube", "primvars:displayColor", (1.0, 0.0, 0.0)),
            SetAttribute("/World/Cube", "purpose", "proxy"),
        ]
    )
    cube = stage.GetPrimAtPath("/World/Cube")
    assert cube.GetAttribute("size").Get() == 4.0
    assert [tuple(color) for color in cube.GetAttribute("primvars:displayColor").Get()] == [(1.0, 0.0, 0.0)]
    assert cube.GetAttribute("purpose").Get() == "proxy"


def test_bind_material(usd: UsdApi) -> None:
    stage = usd.new_world()
    gateway = usd.gateway.UsdSceneGateway(stage)
    gateway.apply([BindMaterial("/World/Cube", "/World/Looks/Red")])
    assert gateway.describe_prim("/World/Cube").material_binding == "/World/Looks/Red"


def test_group_prims_reports_the_group(usd: UsdApi) -> None:
    stage = usd.new_world()
    result = usd.gateway.UsdSceneGateway(stage).apply([GroupPrims(("/World/Cube", "/World/Sphere"))])
    assert result.created_paths == ("/World/Group",)
    assert stage.GetPrimAtPath("/World/Group").GetTypeName() == "Xform"
    assert stage.GetPrimAtPath("/World/Group/Cube")
    assert stage.GetPrimAtPath("/World/Group/Sphere")
    assert not stage.GetPrimAtPath("/World/Cube")


def test_group_name_follows_kit_when_taken(usd: UsdApi) -> None:
    stage = usd.new_world()
    stage.DefinePrim("/World/Group", "Xform")
    result = usd.gateway.UsdSceneGateway(stage).apply([GroupPrims(("/World/Cube",))])
    assert result.created_paths == ("/World/Group_01",)


def test_move_prim_renames_and_reparents(usd: UsdApi) -> None:
    stage = usd.new_world()
    result = usd.gateway.UsdSceneGateway(stage).apply(
        [MovePrim("/World/Cube", "/World/Box"), MovePrim("/World/Box", "/World/Looks/Box")]
    )
    assert result.created_paths == ("/World/Looks/Box",)
    assert stage.GetPrimAtPath("/World/Looks/Box").GetTypeName() == "Cube"
    assert not stage.GetPrimAtPath("/World/Box")


def test_created_paths_skip_prims_deleted_later_in_the_batch(usd: UsdApi) -> None:
    stage = usd.new_world()
    result = usd.gateway.UsdSceneGateway(stage).apply(
        [CreatePrim("/World/A", "Xform"), CreatePrim("/World/B", "Xform"), DeletePrims(("/World/A",))]
    )
    assert result == ApplyResult(applied=3, created_paths=("/World/B",))


def test_empty_batch_is_a_no_op(usd: UsdApi) -> None:
    stage = usd.new_world()
    before = stage.GetRootLayer().ExportToString()
    assert usd.gateway.UsdSceneGateway(stage).apply([]) == ApplyResult(applied=0)
    assert stage.GetRootLayer().ExportToString() == before


_GOOD_OPS: tuple[SceneOp, ...] = (
    CreatePrim("/World/New", "Cone"),
    SetTransform("/World/New", translate=(5.0, 0.0, 0.0)),
    SetAttribute("/World/Cube", "size", 9.0),
    BindMaterial("/World/Sphere", "/World/Looks/Red"),
    GroupPrims(("/World/Cube",)),
    MovePrim("/World/Lamp", "/World/Light"),
    DeletePrims(("/World/Looks",)),
)

_FAILING_OPS: dict[str, SceneOp] = {
    "missing prim": DeletePrims(("/World/Missing",)),
    "path taken": CreatePrim("/World/Sphere", "Cube"),
    "unknown type": CreatePrim("/World/Thing", "NotAType"),
    "bad path": CreatePrim("/World/my cube", "Cube"),
    "wrong value type": SetAttribute("/World/Sphere", "radius", "big"),
    "token not allowed": SetAttribute("/World/Sphere", "purpose", "everything"),
    "missing attribute": SetAttribute("/World/Sphere", "noSuchAttr", 1.0),
    "not a material": BindMaterial("/World/Sphere", "/World/Cube"),
    "not xformable": SetTransform("/World/Looks/Red", translate=(1.0, 1.0, 1.0)),
    "move onto existing": MovePrim("/World/Lamp", "/World/Sphere"),
    "move below itself": MovePrim("/World/Looks", "/World/Looks/Inner"),
    "move to missing parent": MovePrim("/World/Lamp", "/Nowhere/Lamp"),
}


@pytest.mark.parametrize("failed_index", [0, 3, len(_GOOD_OPS)])
@pytest.mark.parametrize("failing", list(_FAILING_OPS.values()), ids=list(_FAILING_OPS))
def test_failed_batch_restores_the_root_layer(usd: UsdApi, failed_index: int, failing: SceneOp) -> None:
    stage = usd.new_world()
    before = stage.GetRootLayer().ExportToString()
    ops = [*_GOOD_OPS[:failed_index], failing, *_GOOD_OPS[failed_index:]]

    with pytest.raises(SceneApplyError) as raised:
        usd.gateway.UsdSceneGateway(stage).apply(ops)

    assert raised.value.failed_index == failed_index
    assert raised.value.rolled_back is True
    assert raised.value.reason
    assert stage.GetRootLayer().ExportToString() == before


def test_a_rollback_that_leaves_the_stage_changed_is_not_reported_as_done(usd: UsdApi) -> None:
    """Other code can react to the rollback itself, as an extension that listens to the stage does."""
    stage = usd.new_world()
    layer = stage.GetRootLayer()
    before = layer.ExportToString()

    def on_change(_notice: object, _stage: object) -> None:
        if not stage.GetPrimAtPath("/World/New"):
            layer.comment = "written by a listener"

    listener = usd.Tf.Notice.Register(usd.Usd.Notice.ObjectsChanged, on_change, stage)
    try:
        with pytest.raises(SceneApplyError) as raised:
            usd.gateway.UsdSceneGateway(stage).apply(
                [CreatePrim("/World/New", "Cube"), DeletePrims(("/World/Missing",))]
            )
    finally:
        listener.Revoke()
    assert raised.value.failed_index == 1
    assert raised.value.rolled_back is False
    assert layer.ExportToString() != before


def _under_another_layer(usd: UsdApi) -> Any:  # noqa: ANN401 - a pxr Usd.Stage; pxr has no stubs
    """``new_world`` with opinions that an edit of the root layer cannot change.

    A sublayer also defines ``/World/Cube``, and the session layer, which is stronger, binds
    ``/World/Sphere`` to another material.
    """
    stage = usd.new_world()
    sub = usd.Sdf.Layer.CreateAnonymous("sub.usda")
    sub.ImportFromString('#usda 1.0\ndef "World"\n{\n    def Cube "Cube"\n    {\n    }\n}\n')
    stage.GetRootLayer().subLayerPaths.append(sub.identifier)
    blue = usd.UsdShade.Material.Define(stage, "/World/Looks/Blue")
    with usd.Usd.EditContext(stage, stage.GetSessionLayer()):
        usd.UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath("/World/Sphere")).Bind(blue)
    return stage


@pytest.mark.parametrize(
    ("op", "reason"),
    [
        (DeletePrims(("/World/Cube",)), "prims still exist after deleting them: ['/World/Cube']"),
        (
            BindMaterial("/World/Sphere", "/World/Looks/Red"),
            "/World/Sphere is not bound to /World/Looks/Red",
        ),
        (MovePrim("/World/Cube", "/World/Box"), "/World/Cube "),  # more than one check can find this
    ],
    ids=["delete", "bind", "move"],
)
def test_an_op_without_its_effect_fails_and_is_rolled_back(usd: UsdApi, op: SceneOp, reason: str) -> None:
    """The edit of the root layer works, but the stage does not show it: never report it as applied."""
    stage = _under_another_layer(usd)
    before = stage.GetRootLayer().ExportToString()
    with pytest.raises(SceneApplyError) as raised:
        usd.gateway.UsdSceneGateway(stage).apply([op])
    assert reason in raised.value.reason
    assert raised.value.rolled_back
    assert stage.GetRootLayer().ExportToString() == before


def test_a_move_that_did_not_happen_is_noticed(usd: UsdApi) -> None:
    """Asked directly: with usd-core another check comes first, and Kit has only this one."""
    stage = usd.new_world()
    with pytest.raises(ValueError, match=r"^/World/Cube was not moved to /World/Box$"):
        usd.gateway.verify_op(stage, MovePrim("/World/Cube", "/World/Box"))
    usd.gateway.verify_op(stage, MovePrim("/World/Gone", "/World/Cube"))


@pytest.mark.parametrize("new_path", ["/World/Looks", "/World/Looks/Inner", "/World/Looks/Red/Inner"])
def test_a_move_to_itself_or_below_itself_says_so(usd: UsdApi, new_path: str) -> None:
    """Refused by name before anything is edited, not by whatever the layer says of it."""
    with pytest.raises(SceneApplyError) as raised:
        usd.gateway.UsdSceneGateway(usd.new_world()).apply([MovePrim("/World/Looks", new_path)])
    assert raised.value.reason == "cannot move /World/Looks to itself or below itself"


def test_good_ops_apply_together(usd: UsdApi) -> None:
    stage = usd.new_world()
    result = usd.gateway.UsdSceneGateway(stage).apply(list(_GOOD_OPS))
    assert result.applied == len(_GOOD_OPS)
    assert result.created_paths == ("/World/New", "/World/Group", "/World/Light")


def test_unexpected_exception_is_rolled_back(usd: UsdApi, monkeypatch: pytest.MonkeyPatch) -> None:
    stage = usd.new_world()
    before = stage.GetRootLayer().ExportToString()

    def explode(_stage: object, _op: object, _created: object = None) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(usd.gateway, "verify_op", explode)
    with pytest.raises(SceneApplyError) as raised:
        usd.gateway.UsdSceneGateway(stage).apply([CreatePrim("/World/New", "Cube")])

    assert raised.value.failed_index == 0
    assert raised.value.reason == "RuntimeError: boom"
    assert raised.value.rolled_back is True
    assert stage.GetRootLayer().ExportToString() == before


@pytest.mark.parametrize("order", ["XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"])
def test_a_rotation_is_xyz_whatever_the_order_of_the_rotate_op(usd: UsdApi, order: str) -> None:
    """The op is kept and turns the prim as asked. Cameras that Kit has moved have a ``rotateYXZ`` op."""
    stage = usd.new_world()
    prim = stage.DefinePrim("/World/Camera", "Camera")
    kind = getattr(usd.UsdGeom.XformOp, f"TypeRotate{order}")
    camera = usd.UsdGeom.Xformable(prim)
    camera.AddXformOp(kind, usd.UsdGeom.XformOp.PrecisionDouble).Set((1.0, 2.0, 3.0))
    gateway = usd.gateway.UsdSceneGateway(stage)
    gateway.apply([SetTransform("/World/Camera", rotate_xyz_deg=(90.0, 90.0, 0.0))])
    matrix = camera.GetLocalTransformation()
    rows = [[matrix[row][column] for column in range(3)] for row in range(3)]
    assert rows == [pytest.approx(row, abs=1e-9) for row in ([0, 0, -1], [1, 0, 0], [0, -1, 0])]
    assert list(prim.GetAttribute("xformOpOrder").Get()) == [f"xformOp:rotate{order}"]
    # One turn is the same in every order: the numbers are written as they are.
    gateway.apply([SetTransform("/World/Camera", rotate_xyz_deg=(0.0, 725.1, 0.0))])
    assert tuple(prim.GetAttribute(f"xformOp:rotate{order}").Get()) == (0.0, 725.1, 0.0)


@pytest.mark.parametrize("order", ["XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"])
def test_the_rotation_that_describe_prim_shows_can_be_sent_back(usd: UsdApi, order: str) -> None:
    stage = usd.new_world()
    camera = usd.UsdGeom.Xformable(stage.DefinePrim("/World/Camera", "Camera"))
    kind = getattr(usd.UsdGeom.XformOp, f"TypeRotate{order}")
    camera.AddXformOp(kind, usd.UsdGeom.XformOp.PrecisionDouble).Set((20.0, -50.0, 130.0))
    before = camera.GetLocalTransformation()
    gateway = usd.gateway.UsdSceneGateway(stage)
    attributes = {item.name: item.value_repr for item in gateway.describe_prim("/World/Camera").attributes}
    own, _, as_xyz = attributes[f"xformOp:rotate{order}"].partition(" (rotate_xyz_deg: ")
    assert own == "[20, -50, 130]"
    assert bool(as_xyz) is (order != "XYZ")
    x, y, z = json.loads(as_xyz.removesuffix(")") or own)
    gateway.apply([SetTransform("/World/Camera", rotate_xyz_deg=(x, y, z))])
    after = camera.GetLocalTransformation()
    for row in range(4):
        assert list(after.GetRow(row)) == pytest.approx(list(before.GetRow(row)), abs=1e-5)


def test_describe_prim_names_the_xyz_angles_only_of_the_rotate_op_with_another_order(usd: UsdApi) -> None:
    stage = usd.new_world()
    double3 = usd.Sdf.ValueTypeNames.Double3

    def shown(path: str) -> dict[str, str]:
        attributes = usd.gateway.UsdSceneGateway(stage).describe_prim(path).attributes
        return {item.name: item.value_repr for item in attributes if "rotate" in item.name}

    camera = usd.UsdGeom.Xformable(stage.DefinePrim("/World/Camera", "Camera"))
    op = camera.AddRotateYXZOp(usd.UsdGeom.XformOp.PrecisionDouble)
    op.Set((0.0, 0.0, 0.0))
    camera.GetPrim().CreateAttribute("xformOp:rotateZYX", double3).Set((1.0, 2.0, 3.0))  # not in the op order
    assert shown("/World/Camera") == {
        "xformOp:rotateYXZ": "[0, 0, 0] (rotate_xyz_deg: [0, 0, 0])",
        "xformOp:rotateZYX": "[1, 2, 3]",
    }
    usd.gateway.UsdSceneGateway(stage).apply([SetTransform("/World/Camera", rotate_xyz_deg=(30, 45, 10))])
    text = "[20.7048, 49.1066, -12.2077] (rotate_xyz_deg: [30, 45, 10])"
    assert shown("/World/Camera")["xformOp:rotateYXZ"] == text
    op.Set((float("nan"), 0.0, 0.0))
    assert shown("/World/Camera")["xformOp:rotateYXZ"] == "[nan, 0, 0]"
    op.GetAttr().Clear()
    op.Set((1.0, 2.0, 3.0), 5)  # only a time sample
    assert shown("/World/Camera")["xformOp:rotateYXZ"] == "None"
    looks = stage.GetPrimAtPath("/World/Looks")  # a Scope: it has no transform
    looks.CreateAttribute("xformOp:rotateYXZ", double3).Set((1.0, 2.0, 3.0))
    assert shown("/World/Looks") == {"xformOp:rotateYXZ": "[1, 2, 3]"}


def test_kit_gets_the_rotation_in_the_order_of_the_prim(usd: UsdApi) -> None:
    """What ``TransformPrimSRT`` is called with; the Kit tests check what it does."""
    stage = usd.new_world()
    asked = (90.0, 90.0, 0.0)

    def rotation(name: str, *ops: str) -> tuple[object, object]:
        xformable = usd.UsdGeom.Xformable(stage.DefinePrim(f"/World/{name}", "Camera"))
        for op in ops:
            kind, _, suffix = op.partition(":")
            xformable.AddXformOp(
                getattr(usd.UsdGeom.XformOp, f"Type{kind}"), usd.UsdGeom.XformOp.PrecisionDouble, suffix
            )
        angles, order = usd.values.kit_rotation(stage, f"/World/{name}", asked)
        return tuple(round(angle, 6) for angle in usd.values.from_vec3(angles)), tuple(order)

    assert rotation("NoOps") == (asked, (0, 1, 2))  # not Kit's own default for cameras, YXZ
    assert rotation("Single", "Translate", "RotateZ", "RotateY") == (asked, (0, 1, 2))
    assert rotation("Quaternion", "Orient") == (asked, (0, 1, 2))
    assert rotation("OtherUnits", "RotateX:unitsResolve", "RotateYXZ")[1] == (1, 0, 2)
    assert usd.values.kit_rotation(stage, "/World/NoOps", None) == (None, None)


def test_a_rotation_that_does_not_fit_is_refused_in_every_order(usd: UsdApi) -> None:
    stage = usd.new_world()
    half = usd.UsdGeom.XformOp.PrecisionHalf
    usd.UsdGeom.Xformable(stage.DefinePrim("/World/Half", "Cube")).AddRotateZYXOp(half).Set((1, 1, 1))
    with pytest.raises(ValueError, match=r"^1e\+06 does not fit in half3"):
        usd.read.validate_op(stage, SetTransform("/World/Half", rotate_xyz_deg=(0.0, 0.0, 1e6)))
