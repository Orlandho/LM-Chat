# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``move_prim`` and ``group_prims`` on usd-core keep world transforms and what points to the prims.

The first tests mirror TC-EDT-003 in ``kit/tests/test_editing.py``, with the same scene.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

import pytest

from orlandodorival.lm_chat.domain.errors import SceneApplyError, ToolExecutionError
from orlandodorival.lm_chat.domain.scene import ApplyResult, GroupPrims, MovePrim, SceneOp
from orlandodorival.lm_chat.domain.values import JsonObject
from orlandodorival.lm_chat.tools.scene_tools import make_scene_tools

from .conftest import UsdApi

_CHAIR = "/World/Room/Chair"
_TABLE = "/World/Room/Table"
_NEW_CHAIR = "/World/Furniture/Chair"
_ROOM_XFORM = """
        double3 xformOp:translate = (10, 0, 0)
        float3 xformOp:rotateXYZ = (0, 0, 90)
        float3 xformOp:scale = (2, 2, 2)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"]"""
_CHAIR_XFORM = """
            double3 xformOp:translate = (1, 0, 0)
            float3 xformOp:rotateXYZ = (0, 0, 30)
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"]"""


def _scene(usd: UsdApi, *, room: str = _ROOM_XFORM, chair: str = _CHAIR_XFORM, furniture: str = "") -> Any:  # noqa: ANN401 - a pxr Usd.Stage
    layer = usd.Sdf.Layer.CreateAnonymous(".usda")
    layer.ImportFromString(f"""#usda 1.0
def Xform "World"
{{
    def Xform "Room"
    {{{room}
        def Cube "Chair"
        {{{chair}
            def Sphere "Knob"
            {{
            }}
        }}
        def Cube "Table"
        {{
            double3 xformOp:translate = (0, 3, 0)
            float3 xformOp:scale = (2, 1, 1)
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        }}
    }}
    def {"Xform" if furniture else "Scope"} "Furniture"
    {{{furniture}
    }}
}}
""")
    return usd.Usd.Stage.Open(layer)


def _world(usd: UsdApi, stage: Any, path: str, time: float | None = None) -> list[float]:  # noqa: ANN401
    prim = stage.GetPrimAtPath(path)
    assert prim, path
    when = usd.Usd.TimeCode.Default() if time is None else usd.Usd.TimeCode(time)
    matrix = usd.UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(when)
    return [matrix[row][column] for row in range(4) for column in range(4)]


def _apply(usd: UsdApi, stage: Any, *ops: SceneOp) -> ApplyResult:  # noqa: ANN401
    result = usd.gateway.UsdSceneGateway(stage).apply(ops)
    assert isinstance(result, ApplyResult)
    return result


def _close(values: Sequence[float]) -> Any:  # noqa: ANN401 - pytest.approx has no public type
    return pytest.approx(values, abs=1e-5)


def _xform_names(stage: Any, path: str) -> list[str]:  # noqa: ANN401
    names = [str(a.GetName()) for a in stage.GetPrimAtPath(path).GetAuthoredAttributes()]
    return [name for name in names if name.startswith("xformOp:")]


def _refused(usd: UsdApi, stage: Any, op: SceneOp) -> str:  # noqa: ANN401
    """Apply ``op``, check that it fails and changes nothing, and return the reason."""
    before = stage.GetRootLayer().ExportToString()
    with pytest.raises(SceneApplyError) as raised:
        _apply(usd, stage, op)
    assert raised.value.rolled_back
    assert stage.GetRootLayer().ExportToString() == before
    return raised.value.reason


def test_tc_edt_003_move_under_a_scope_keeps_world_coordinates(usd: UsdApi) -> None:
    stage = _scene(usd)
    chair, table = _world(usd, stage, _CHAIR), _world(usd, stage, _TABLE)
    assert chair[12:15] == _close([10.0, 2.0, 0.0])
    assert table[12:15] == _close([4.0, 0.0, 0.0])
    _apply(usd, stage, MovePrim(_CHAIR, _NEW_CHAIR), MovePrim(_TABLE, "/World/Furniture/Table"))
    assert _world(usd, stage, _NEW_CHAIR) == _close(chair)
    assert _world(usd, stage, "/World/Furniture/Table") == _close(table)
    # Still readable ops, not a matrix.
    chair_prim = stage.GetPrimAtPath(_NEW_CHAIR)
    assert sorted(_xform_names(stage, _NEW_CHAIR)) == [
        "xformOp:rotateXYZ",
        "xformOp:scale",
        "xformOp:translate",
    ]
    assert list(chair_prim.GetAttribute("xformOp:rotateXYZ").Get()) == _close([0.0, 0.0, 120.0])


def test_tc_edt_003_group_prims_keeps_world_coordinates(usd: UsdApi) -> None:
    stage = _scene(usd)
    chair, table = _world(usd, stage, _CHAIR), _world(usd, stage, _TABLE)
    _apply(usd, stage, GroupPrims((_CHAIR, _TABLE)))
    assert _world(usd, stage, "/World/Room/Group/Chair") == _close(chair)
    assert _world(usd, stage, "/World/Room/Group/Table") == _close(table)


def test_a_group_above_the_parents_keeps_world_coordinates(usd: UsdApi) -> None:
    stage = _scene(usd)
    stage.DefinePrim("/World/Furniture/Lamp", "SphereLight")
    chair = _world(usd, stage, _CHAIR)
    _apply(usd, stage, GroupPrims((_CHAIR, "/World/Furniture/Lamp")))
    assert _world(usd, stage, "/World/Group/Chair") == _close(chair)


def test_a_moved_scope_keeps_the_world_coordinates_of_what_it_holds(usd: UsdApi) -> None:
    stage = _scene(usd)
    stage.DefinePrim("/World/Room/Set", "Scope")
    _apply(usd, stage, MovePrim(_CHAIR, "/World/Room/Set/Chair"))
    chair = _world(usd, stage, "/World/Room/Set/Chair")
    knob = _world(usd, stage, "/World/Room/Set/Chair/Knob")
    _apply(usd, stage, MovePrim("/World/Room/Set", "/World/Set"))
    assert _world(usd, stage, "/World/Set/Chair") == _close(chair)
    assert _world(usd, stage, "/World/Set/Chair/Knob") == _close(knob)
    assert _xform_names(stage, "/World/Set/Chair/Knob") == []


@pytest.mark.parametrize("new_path", ["/World/Room/Seat", "/World/Room/Table/Seat"])
def test_nothing_is_authored_when_the_parents_transform_alike(usd: UsdApi, new_path: str) -> None:
    stage = _scene(usd)
    stage.GetPrimAtPath(_TABLE).RemoveProperty("xformOpOrder")
    before = stage.GetRootLayer().GetPrimAtPath(_CHAIR)
    texts = {name: str(before.properties[name]) for name in before.properties.keys()}  # noqa: SIM118 - a pxr proxy
    values = {name: before.properties[name].default for name in texts}
    _apply(usd, stage, MovePrim(_CHAIR, new_path))
    after = stage.GetRootLayer().GetPrimAtPath(new_path)
    assert {name: after.properties[name].default for name in after.properties.keys()} == values  # noqa: SIM118


def test_shear_becomes_one_matrix_op(usd: UsdApi) -> None:
    room = _ROOM_XFORM.replace("(2, 2, 2)", "(3, 1, 1)")
    stage = _scene(usd, room=room)
    chair = _world(usd, stage, _CHAIR)
    _apply(usd, stage, MovePrim(_CHAIR, _NEW_CHAIR))
    assert _world(usd, stage, _NEW_CHAIR) == _close(chair)
    assert _xform_names(stage, _NEW_CHAIR) == ["xformOp:transform"]


@pytest.mark.parametrize(
    "chair",
    [
        """
            matrix4d xformOp:transform = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (1, 2, 3, 1))
            uniform token[] xformOpOrder = ["xformOp:transform"]""",
        """
            double3 xformOp:translate = (1, 2, 3)
            quatf xformOp:orient = (0.7071068, 0.7071068, 0, 0)
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]""",
        """
            double3 xformOp:translate = (1, 2, 3)
            float3 xformOp:translate:pivot = (5, 0, 0)
            float3 xformOp:rotateXYZ = (10, 20, 30)
            float3 xformOp:scale = (-1, 2, 3)
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:translate:pivot",
                "xformOp:rotateXYZ", "xformOp:scale", "!invert!xformOp:translate:pivot"]""",
        "",
    ],
    ids=["matrix", "orient", "pivot and mirror", "no ops"],
)
def test_other_op_stacks_keep_world_coordinates(usd: UsdApi, chair: str) -> None:
    stage = _scene(usd, chair=chair)
    before, knob = _world(usd, stage, _CHAIR), _world(usd, stage, f"{_CHAIR}/Knob")
    _apply(usd, stage, MovePrim(_CHAIR, _NEW_CHAIR))
    assert _world(usd, stage, _NEW_CHAIR) == _close(before)
    assert _world(usd, stage, f"{_NEW_CHAIR}/Knob") == _close(knob)
    pivot = stage.GetPrimAtPath(_NEW_CHAIR).GetAttribute("xformOp:translate:pivot")
    if "pivot" in chair:
        assert tuple(pivot.Get()) == (5.0, 0.0, 0.0)


def test_a_prim_that_resets_the_transform_stack_is_left_as_it_is(usd: UsdApi) -> None:
    chair = _CHAIR_XFORM.replace('["xformOp:translate"', '["!resetXformStack!", "xformOp:translate"')
    stage = _scene(usd, chair=chair)
    before = _world(usd, stage, _CHAIR)
    _apply(usd, stage, MovePrim(_CHAIR, _NEW_CHAIR))
    assert _world(usd, stage, _NEW_CHAIR) == before
    assert _xform_names(stage, _NEW_CHAIR) == ["xformOp:rotateXYZ", "xformOp:translate"]


def test_a_parent_that_resets_the_transform_stack(usd: UsdApi) -> None:
    room = _ROOM_XFORM.replace('["xformOp:translate"', '["!resetXformStack!", "xformOp:translate"')
    stage = _scene(usd, room=room)
    usd.UsdGeom.XformCommonAPI(stage.GetPrimAtPath("/World")).SetTranslate((0, 0, 7))
    chair = _world(usd, stage, _CHAIR)
    _apply(usd, stage, MovePrim(_CHAIR, _NEW_CHAIR))
    assert _world(usd, stage, _NEW_CHAIR) == _close(chair)


_MOVING = """
        double3 xformOp:translate.timeSamples = { 0: (0, 0, 0), 10: (5, 0, 0) }
        uniform token[] xformOpOrder = ["xformOp:translate"]"""


def test_an_animated_transform_is_refused_when_the_parents_differ(usd: UsdApi) -> None:
    move = MovePrim(_CHAIR, _NEW_CHAIR)
    reason = _refused(usd, _scene(usd, chair=_MOVING), move)
    assert reason == f"cannot keep the world position of {_CHAIR}: its transform is animated"
    for stage in (_scene(usd, room=_MOVING), _scene(usd, furniture=_MOVING)):
        assert "is animated" in _refused(usd, stage, move)


def test_an_animated_transform_moves_when_nothing_has_to_change(usd: UsdApi) -> None:
    stage = _scene(usd, chair=_MOVING, room="")
    _apply(usd, stage, MovePrim(_CHAIR, _NEW_CHAIR))
    assert _world(usd, stage, _NEW_CHAIR, 10)[12:15] == [5.0, 0.0, 0.0]
    # An animated ancestor of both parents does not matter either.
    stage = _scene(usd)
    op = usd.UsdGeom.Xformable(stage.GetPrimAtPath("/World")).AddTranslateOp()
    op.Set((0, 0, 0), 0)
    op.Set((0, 0, 9), 10)
    chair = _world(usd, stage, _CHAIR, 10)
    _apply(usd, stage, MovePrim(_CHAIR, _NEW_CHAIR))
    assert _world(usd, stage, _NEW_CHAIR, 10) == _close(chair)


def test_a_singular_new_parent_is_refused(usd: UsdApi) -> None:
    flat = """
        float3 xformOp:scale = (1, 0, 1)
        uniform token[] xformOpOrder = ["xformOp:scale"]"""
    reason = _refused(usd, _scene(usd, furniture=flat), MovePrim(_CHAIR, _NEW_CHAIR))
    assert "singular" in reason


_LINKS = """#usda 1.0
def Scope "Looks"
{
    def Material "Red"
    {
        token outputs:surface.connect = </Looks/Red/Shader.outputs:surface>
        def Shader "Shader"
        {
            token outputs:surface
        }
    }
    def Material "Redder"
    {
    }
}
def Scope "Mats"
{
}
class "Base"
{
}
def Cube "Cube" (
    prepend inherits = </Base>
    prepend apiSchemas = ["MaterialBindingAPI"]
)
{
    rel material:binding = </Looks/Red>
    rel other = [</Looks/Redder>, </Looks/Red/Shader>]
}
def "Copy" (
    prepend references = </Looks/Red>
    variants = {
        string look = "a"
    }
    prepend variantSets = "look"
)
{
    variantSet "look" = {
        "a" {
        }
        "b" {
            rel material:binding = </Looks/Red>
        }
    }
}
"""


def _links(usd: UsdApi) -> Any:  # noqa: ANN401 - a pxr Usd.Stage
    layer = usd.Sdf.Layer.CreateAnonymous(".usda")
    layer.ImportFromString(_LINKS)
    return usd.Usd.Stage.Open(layer)


def test_what_points_to_a_moved_material_follows_it(usd: UsdApi) -> None:
    stage = _links(usd)
    result = _apply(usd, stage, MovePrim("/Looks/Red", "/Mats/Crimson"), MovePrim("/Base", "/Mats/Base"))
    assert result.stale_layers == ()
    cube = stage.GetPrimAtPath("/Cube")
    bound = usd.UsdShade.MaterialBindingAPI(cube).ComputeBoundMaterial()[0]
    assert str(bound.GetPath()) == "/Mats/Crimson"
    assert [str(p) for p in cube.GetRelationship("other").GetTargets()] == [
        "/Looks/Redder",
        "/Mats/Crimson/Shader",
    ]
    surface = stage.GetPrimAtPath("/Mats/Crimson").GetAttribute("outputs:surface")
    assert [str(p) for p in surface.GetConnections()] == ["/Mats/Crimson/Shader.outputs:surface"]
    assert stage.GetPrimAtPath("/Copy/Shader")  # the internal reference still resolves
    text = stage.GetRootLayer().ExportToString()
    assert "</Looks/Red>" not in text  # nor in the variant that is not selected
    assert "inherits = </Mats/Base>" in text


def test_a_failed_batch_restores_what_was_retargeted(usd: UsdApi) -> None:
    stage = _links(usd)
    before = stage.GetRootLayer().ExportToString()
    with pytest.raises(SceneApplyError):
        _apply(usd, stage, MovePrim("/Looks/Red", "/Mats/Red"), MovePrim("/Nope", "/Mats/Nope"))
    assert stage.GetRootLayer().ExportToString() == before


def test_the_result_names_the_layers_that_still_point_to_the_old_path(usd: UsdApi) -> None:
    stage = _links(usd)
    sub = usd.Sdf.Layer.CreateAnonymous("looks.usda")
    sub.ImportFromString('#usda 1.0\nover "Cube"\n{\n    rel shadow = </Looks/Red>\n}\n')
    stage.GetRootLayer().subLayerPaths.append(sub.identifier)
    before = sub.ExportToString()
    tool = {t.spec.name: t for t in make_scene_tools(usd.gateway.UsdSceneGateway(stage))}["apply_scene_ops"]
    move: JsonObject = {"op": "move_prim", "path": "/Looks/Red", "new_path": "/Mats/Red"}
    text = asyncio.run(tool.run({"ops": [move]}))
    assert "WARNING: these layers were not edited and still point to an old path" in text
    assert "looks.usda" in text
    assert sub.ExportToString() == before
    back: JsonObject = {"op": "move_prim", "path": "/Mats/Red", "new_path": "/Looks/Red"}
    assert "WARNING" not in asyncio.run(tool.run({"ops": [back]}))
    with pytest.raises(ToolExecutionError, match="unchanged"):
        asyncio.run(tool.run({"ops": [back]}))
