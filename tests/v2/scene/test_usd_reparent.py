# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``move_prim`` and ``group_prims`` on usd-core keep world transforms and what points to the prims.

The first tests mirror TC-EDT-003 in ``kit/tests/test_editing.py``, with the same scene.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from collections.abc import Sequence
from typing import Any

import pytest

from orlandodorival.lm_chat.domain.errors import SceneApplyError, ToolExecutionError
from orlandodorival.lm_chat.domain.scene import ApplyResult, DeletePrims, GroupPrims, MovePrim, SceneOp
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


# Two scenes where usd-core 25.11 and 26.11 do not come back from a move. In the first one the move
# makes the loop, and in the second one it was there.
_LOOPING = (("/Lamp", "/Mid"), ("/Mid", "/Base"), ("/Other", "/Lamp"))
_LOOPED = (("/A", "/B"), ("/A/Hook", "/A/Knob/Cap"), ("/A/Knob/Cap", "/A"), ("/B", "/A"), ("/B", "/B/Part"))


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


@pytest.mark.parametrize("group", [False, True], ids=["move", "group"])
@pytest.mark.parametrize("types", ["double3 double3 double3", "float3 float3 float3", "half3 half3 half3"])
def test_ops_of_other_types_keep_world_coordinates(usd: UsdApi, types: str, group: bool) -> None:
    """Kit writes double3 rotate and scale ops."""
    translate, rotate, scale = types.split()
    chair = f"""
            {translate} xformOp:translate = (1, 2, 3)
            {rotate} xformOp:rotateXYZ = (10, 20, 30)
            {scale} xformOp:scale = (1, 2, 3)
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"]"""
    stage = _scene(usd, chair=chair)
    stage.DefinePrim("/World/Furniture/Lamp", "SphereLight")
    before = _world(usd, stage, _CHAIR)
    op = GroupPrims((_CHAIR, "/World/Furniture/Lamp")) if group else MovePrim(_CHAIR, _NEW_CHAIR)
    _apply(usd, stage, op)
    path = "/World/Group/Chair" if group else _NEW_CHAIR
    assert _world(usd, stage, path) == _close(before)
    ops = usd.UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps()
    assert [str(op.GetAttr().GetTypeName()) for op in ops] == types.split()


def test_half_ops_too_coarse_for_the_result_become_one_matrix(usd: UsdApi) -> None:
    room = """
        double3 xformOp:translate = (10.1, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]"""
    chair = """
            half3 xformOp:translate = (1, 2, 3)
            uniform token[] xformOpOrder = ["xformOp:translate"]"""
    stage = _scene(usd, room=room, chair=chair)
    before = _world(usd, stage, _CHAIR)
    _apply(usd, stage, MovePrim(_CHAIR, _NEW_CHAIR))
    assert _world(usd, stage, _NEW_CHAIR) == _close(before)
    assert _xform_names(stage, _NEW_CHAIR) == ["xformOp:transform"]


def test_content_inside_an_instance_is_refused_when_it_would_move(usd: UsdApi) -> None:
    stage = _scene(usd)
    stage.DefinePrim("/Kit/Part", "Cube")
    shelf = stage.DefinePrim("/World/Room/Shelf", "Scope")
    shelf.GetReferences().AddInternalReference("/Kit")
    shelf.SetInstanceable(True)
    assert shelf.IsInstance()
    reason = _refused(usd, stage, MovePrim("/World/Room/Shelf", "/World/Shelf"))
    assert reason == "cannot keep the world position of /World/Room/Shelf/Part: it is inside an instance"
    _apply(usd, stage, MovePrim("/World/Room/Shelf", "/World/Room/Rack"))  # the parent is the same


def test_the_result_names_prims_that_take_the_new_ops_of_a_moved_prim(usd: UsdApi) -> None:
    stage = _scene(usd)
    stage.DefinePrim("/World/Copy").GetReferences().AddInternalReference(_CHAIR)
    stage.DefinePrim("/World/KnobCopy").GetReferences().AddInternalReference(f"{_CHAIR}/Knob")
    tool = {t.spec.name: t for t in make_scene_tools(usd.gateway.UsdSceneGateway(stage))}["apply_scene_ops"]
    rename: JsonObject = {"action": "move_prim", "path": _CHAIR, "new_path": "/World/Room/Seat"}
    assert "WARNING" not in asyncio.run(tool.run({"ops": [rename]}))
    move: JsonObject = {"action": "move_prim", "path": "/World/Room/Seat", "new_path": _NEW_CHAIR}
    copy: JsonObject = {"action": "move_prim", "path": "/World/Copy", "new_path": "/World/Twin"}
    text = asyncio.run(tool.run({"ops": [move, copy]}))
    assert text.endswith("reference a moved prim and may have moved with it: /World/Twin")


def test_a_prim_moved_together_with_the_one_it_references(usd: UsdApi) -> None:
    """The copy is pinned first and takes the scale that the chair gets afterwards."""
    stage = _scene(usd)
    stage.DefinePrim("/World/Shed", "Xform")
    usd.UsdGeom.XformCommonAPI(stage.GetPrimAtPath("/World/Shed")).SetTranslate((0, 5, 0))
    stage.DefinePrim("/World/Shed/Copy").GetReferences().AddInternalReference(_CHAIR)
    copy, chair = _world(usd, stage, "/World/Shed/Copy"), _world(usd, stage, _CHAIR)
    for paths in (("/World/Shed/Copy", _CHAIR), (_CHAIR, "/World/Shed/Copy")):
        _apply(usd, stage, GroupPrims(paths))
        assert _world(usd, stage, "/World/Group/Copy") == _close(copy)
        assert _world(usd, stage, "/World/Group/Chair") == _close(chair)
        _apply(
            usd,
            stage,
            MovePrim("/World/Group/Copy", "/World/Shed/Copy"),
            MovePrim("/World/Group/Chair", _CHAIR),
            DeletePrims(("/World/Group",)),
        )


@pytest.mark.parametrize("nested", [False, True], ids=["the copy", "inside the copy"])
def test_a_copy_whose_parents_do_not_change_keeps_its_place(usd: UsdApi, nested: bool) -> None:
    """The copy needs no new ops, but it takes those of the chair it references."""
    stage = _scene(usd)
    copy = "/World/Holder/Copy" if nested else "/World/Copy"
    stage.DefinePrim("/World/Holder", "Xform")
    stage.DefinePrim(copy).GetReferences().AddInternalReference(_CHAIR)
    before, chair = _world(usd, stage, copy), _world(usd, stage, _CHAIR)
    result = _apply(usd, stage, GroupPrims((_CHAIR, "/World/Holder" if nested else copy)))
    assert _world(usd, stage, copy.replace("/World", "/World/Group")) == _close(before)
    assert _world(usd, stage, "/World/Group/Chair") == _close(chair)
    assert result.followers == ()


def test_an_animated_copy_that_would_take_new_ops_is_refused(usd: UsdApi) -> None:
    stage = _scene(usd)
    copy = stage.DefinePrim("/World/Copy")
    copy.GetReferences().AddInternalReference(_CHAIR)
    copy.GetAttribute("xformOp:rotateXYZ").Set((0, 0, 45), 10)
    reason = _refused(usd, stage, GroupPrims((_CHAIR, "/World/Copy")))
    assert "/World/Group/Copy: it references a moved prim, and it is animated" in reason


@pytest.mark.parametrize(
    ("kind", "far", "offset", "result", "limit"),
    [
        ("double3", 1_000_000, 0.9, "xformOp:translate", 1e-9),
        ("double3", 1_000_000, 0.001, "xformOp:translate", 1e-9),
        ("float3", 1_000_000, 0.9, "xformOp:translate", 0.032),  # half the step of a 32-bit float
        ("half3", 60_000, 0.9, "xformOp:transform", 1e-9),
        ("half3", 60_000, 0.0061, "xformOp:transform", 1e-9),
        ("half3", 60_000, 0.0059, "xformOp:translate", 0.006),  # the limit: 1e-7 of the distance
    ],
)
def test_a_small_offset_far_from_the_origin_is_kept(  # noqa: PLR0917 - one table row
    usd: UsdApi, kind: str, far: int, offset: float, result: str, limit: float
) -> None:
    room = f"""
        double3 xformOp:translate = ({offset}, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]"""
    chair = f"""
            {kind} xformOp:translate = ({far}, 0, 0)
            uniform token[] xformOpOrder = ["xformOp:translate"]"""
    stage = _scene(usd, room=room, chair=chair)
    before = _world(usd, stage, _CHAIR)
    _apply(usd, stage, MovePrim(_CHAIR, _NEW_CHAIR))
    assert _world(usd, stage, _NEW_CHAIR) == pytest.approx(before, abs=limit, rel=0)
    assert _xform_names(stage, _NEW_CHAIR) == [result]


def test_a_small_turn_is_kept_far_from_the_pivot(usd: UsdApi) -> None:
    room = """
        double3 xformOp:rotateXYZ = (0, 0, 0.00003)
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]"""
    chair = """
            double3 xformOp:rotateXYZ = (0, 0, 0)
            uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]"""
    stage = _scene(usd, room=room, chair=chair)
    usd.UsdGeom.XformCommonAPI(stage.GetPrimAtPath(f"{_CHAIR}/Knob")).SetTranslate((1e6, 0, 0))
    before = _world(usd, stage, f"{_CHAIR}/Knob")
    assert before[13] > 0.5
    _apply(usd, stage, MovePrim(_CHAIR, _NEW_CHAIR))
    assert _world(usd, stage, f"{_NEW_CHAIR}/Knob") == pytest.approx(before, abs=1e-2, rel=0)


@pytest.mark.parametrize("kind", ["references", "inherits", "specializes", "payload"])
@pytest.mark.parametrize(
    ("holder", "target", "looping"),
    [
        ("/P", "/A", "/P"),  # moved under a prim that references it
        ("/P", "/Via", "/P"),  # the same, through another prim
        ("/A", "/P", "/P/A"),  # moved under the prim it references
        ("/A/Part", "/P", "/P/A/Part"),
    ],
)
def test_a_move_that_makes_a_cycle_is_refused(
    usd: UsdApi, kind: str, holder: str, target: str, looping: str
) -> None:
    layer = usd.Sdf.Layer.CreateAnonymous(".usda")
    stage = usd.Usd.Stage.Open(layer)
    for path in ("/A", "/A/Part", "/P", "/Via"):
        stage.DefinePrim(path, "Xform")
    arcs = [(holder, target), *([("/Via", "/A")] if target == "/Via" else [])]
    for path, to in arcs:
        spec = layer.GetPrimAtPath(path)
        if kind in {"inherits", "specializes"}:
            name = "inheritPathList" if kind == "inherits" else "specializesList"
            getattr(spec, name).prependedItems = [usd.Sdf.Path(to)]
        elif kind == "references":
            spec.referenceList.prependedItems = [usd.Sdf.Reference("", to)]
        else:
            spec.payloadList.prependedItems = [usd.Sdf.Payload("", to)]
    reason = _refused(usd, stage, MovePrim("/A", "/P/A"))
    assert reason == f"cannot move /A: {looping} would reference itself"


_LOOP = """
import sys
from pxr import Sdf, Usd
from orlandodorival.lm_chat.domain.errors import SceneApplyError
from orlandodorival.lm_chat.domain.scene import GroupPrims, MovePrim
from orlandodorival.lm_chat.scene.usd_gateway import UsdSceneGateway

arcs, op, elsewhere = eval(sys.argv[1])
layers = {name: Sdf.Layer.CreateAnonymous(f"{name}.usda") for name in ("root", "sublayer", "file")}
root = layers["root"]
root.subLayerPaths.append(layers["sublayer"].identifier)
for path in sorted({path for arc in arcs for path in arc}):
    Sdf.CreatePrimInLayer(root, path).specifier = Sdf.SpecifierDef
for number, (owner, target) in enumerate(arcs):
    if number or elsewhere == "root":
        root.GetPrimAtPath(owner).specializesList.Append(target)
    elif elsewhere == "sublayer":
        Sdf.CreatePrimInLayer(layers["sublayer"], owner).specializesList.Append(target)
    else:
        asset = Sdf.CreatePrimInLayer(layers["file"], "/Asset")
        asset.specifier = Sdf.SpecifierDef
        asset.specializesList.Append(target)
        root.GetPrimAtPath(owner).referenceList.Append(Sdf.Reference(layers["file"].identifier, "/Asset"))
stage = Usd.Stage.Open(root)
before = root.ExportToString()
try:
    UsdSceneGateway(stage).apply([op])
except SceneApplyError as error:
    print(error.reason)
assert root.ExportToString() == before
"""


@pytest.mark.parametrize(
    ("arcs", "op", "elsewhere", "reason"),
    [
        (_LOOPING, 'MovePrim("/Base", "/Lamp/Base")', "root", "cannot move /Base: /Lamp would"),
        (_LOOPING, 'MovePrim("/Base", "/Lamp/Base")', "sublayer", "cannot move /Base: /Lamp would"),
        (_LOOPING, 'MovePrim("/Base", "/Lamp/Base")', "file", "cannot move /Base: /Lamp would"),
        (_LOOPED, 'GroupPrims(("/B/Part", "/A/Knob/Cap"))', "root", "cannot move /A/Knob/Cap, /B/Part: "),
    ],
)
def test_a_loop_that_usd_never_leaves_is_refused(
    arcs: tuple[tuple[str, str], ...], op: str, elsewhere: str, reason: str
) -> None:
    """Without the check USD takes more and more memory and never answers, so another process does it."""
    limits = ""
    if sys.platform == "linux":  # so that a failure cannot take the memory of the whole machine
        limits = "import resource; resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))"
    code = f"{limits}\n{_LOOP}"
    scene = f"{arcs!r}, {op}, {elsewhere!r}"
    done = subprocess.run(
        [sys.executable, "-c", code, scene],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert done.stdout.startswith(reason)
    assert done.stdout.endswith(" would reference itself\n")


def test_long_lists_of_names_are_cut(usd: UsdApi) -> None:
    stage = _scene(usd)
    for number in range(23):
        stage.DefinePrim(f"/World/Copy{number}").GetReferences().AddInternalReference(_CHAIR)
        sub = usd.Sdf.Layer.CreateAnonymous(f"sub{number}.usda")
        sub.ImportFromString(f'#usda 1.0\nover "World"\n{{\n    rel link{number} = <{_CHAIR}>\n}}\n')
        stage.GetRootLayer().subLayerPaths.append(sub.identifier)
    result = _apply(usd, stage, MovePrim(_CHAIR, _NEW_CHAIR))
    assert (len(result.followers), result.follower_count) == (20, 23)
    assert (len(result.stale_layers), result.stale_layer_count) == (20, 23)
    tool = {t.spec.name: t for t in make_scene_tools(usd.gateway.UsdSceneGateway(stage))}["apply_scene_ops"]
    move: JsonObject = {"action": "move_prim", "path": _NEW_CHAIR, "new_path": "/World/Room/Chair"}
    text = asyncio.run(tool.run({"ops": [move]}))
    assert text.endswith("/World/Copy19 and 3 more")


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


@pytest.mark.parametrize("value", ["nan", "inf"])
@pytest.mark.parametrize("new_path", ["/World/Room/Seat", _NEW_CHAIR], ids=["rename", "new_parent"])
def test_a_prim_without_a_finite_position_does_not_stop_the_move(
    usd: UsdApi, value: str, new_path: str
) -> None:
    broken = f"""{_CHAIR_XFORM}
            def Cube "Broken"
            {{
                double3 xformOp:translate = ({value}, 0, 0)
                uniform token[] xformOpOrder = ["xformOp:translate"]
            }}"""
    stage = _scene(usd, chair=broken)
    knob = _world(usd, stage, f"{_CHAIR}/Knob")
    _apply(usd, stage, MovePrim(_CHAIR, new_path))
    assert _world(usd, stage, f"{new_path}/Knob") == _close(knob)
    translate = stage.GetPrimAtPath(f"{new_path}/Broken").GetAttribute("xformOp:translate").Get()
    assert str(translate) == f"({value}, 0, 0)"
    # The broken prim itself can be moved too: its ops stay as they are.
    _apply(usd, stage, MovePrim(f"{new_path}/Broken", "/World/Broken"))
    assert _xform_names(stage, "/World/Broken") == ["xformOp:translate"]


def test_a_copy_that_would_lose_a_child_is_refused_with_the_reason(usd: UsdApi) -> None:
    stage = _scene(usd)
    stage.DefinePrim("/World/Copy", "Xform").GetReferences().AddInternalReference(_CHAIR)
    reason = _refused(usd, stage, GroupPrims((f"{_CHAIR}/Knob", "/World/Copy")))
    assert "/World/Copy/Knob would disappear" in reason


def test_a_copy_that_would_lose_its_materials_is_refused(usd: UsdApi) -> None:
    """They have no transform, so nothing else notices that they are gone."""
    stage = _scene(usd)
    stage.DefinePrim(f"{_CHAIR}/Looks", "Scope")
    stage.DefinePrim(f"{_CHAIR}/Looks/Red", "Material")
    stage.DefinePrim("/World/Copy", "Xform").GetReferences().AddInternalReference(_CHAIR)
    reason = _refused(usd, stage, GroupPrims((f"{_CHAIR}/Looks", "/World/Copy")))
    assert "/World/Copy/Looks would disappear" in reason


def _leg(kind: str, body: str = "", metadata: str = "") -> str:
    return f'{kind} "Leg" (\n{metadata}\n)\n{{\n{body}\n}}\n'


def _copy(usd: UsdApi, chair: str, own: str = "", *, base: str = "", arc: str = "references") -> Any:  # noqa: ANN401
    """``/Copy`` holds ``own`` and takes ``/Chair``, which holds ``chair``, and then ``/Base``."""
    layer = usd.Sdf.Layer.CreateAnonymous(".usda")
    layer.ImportFromString(f"""#usda 1.0
def Xform "Chair"
{{
{chair}
}}
def Xform "Base"
{{
{base}
}}
def Xform "Copy" (
    prepend {arc} = [</Chair>, </Base>]
)
{{
{own}
}}
""")
    return usd.Usd.Stage.Open(layer)


_LEG_AND_COPY = GroupPrims(("/Chair/Leg", "/Copy"))


def _not_kept(moved: str, path: str, what: str) -> str:
    return (
        f"cannot move {moved}: {path} would not keep its {what}, which it takes through a reference, "
        "a variant or a similar arc"
    )


@pytest.mark.parametrize("arc", ["references", "payload", "inherits", "specializes"])
def test_a_copy_that_would_lose_the_type_of_a_part_is_refused(usd: UsdApi, arc: str) -> None:
    """The copy changes the leg, so a prim stays at the path and nothing disappears."""
    stage = _copy(usd, _leg("def Cube", "double size = 3"), _leg("over"), arc=arc)
    assert _refused(usd, stage, _LEG_AND_COPY) == _not_kept("/Chair/Leg, /Copy", "/Copy/Leg", "type")
    both_legs = GroupPrims(("/Chair/Leg", "/Copy/Leg"))
    assert _refused(usd, stage, both_legs) == _not_kept("/Chair/Leg, /Copy/Leg", "/Copy/Leg", "type")
    alone = _refused(usd, stage, MovePrim("/Copy/Leg", "/Leg"))
    assert "/Copy/Leg would still be there, because it also comes from /Chair/Leg in " in alone
    _apply(usd, stage, GroupPrims(("/Chair", "/Copy")))  # here the copy still finds the leg
    leg = stage.GetPrimAtPath("/Group/Copy/Leg")
    assert (leg.GetTypeName(), leg.GetAttribute("size").Get()) == ("Cube", 3.0)


_TRANSLATE = """double3 xformOp:translate = (1, 2, 3)
uniform token[] xformOpOrder = ["xformOp:translate"]"""


@pytest.mark.parametrize(
    ("chair", "own", "what"),
    [
        (_leg("def"), _leg("over"), "specifier"),
        (_leg("def Cube", metadata='kind = "component"'), _leg("def Cube"), "kind"),
        (_leg("def Cube", metadata='apiSchemas = ["CollectionAPI:a"]'), _leg("def Cube"), "apiSchemas"),
        (_leg("def Cube", "double size = 3"), _leg("def Cube"), "property size"),
        (_leg("def Cube", "double size = 3"), _leg("def Cube", "double size"), "property size"),
        (_leg("def Cube", "rel other = </Base>"), _leg("def Cube", "rel other"), "property other"),
        (_leg("def Cube", "token a.connect = </Base.b>"), _leg("def Cube", "token a"), "property a"),
        (
            _leg("def Cube", 'float[] primvars:a = [1] (\ninterpolation = "vertex"\n)'),
            _leg("def Cube", "float[] primvars:a = [1]"),
            "property primvars:a",
        ),
        (
            _leg("def Cube", _TRANSLATE.replace("= (1, 2, 3)", ".timeSamples = { 0: (1, 2, 3) }")),
            _leg("def Cube"),
            "property xformOp:translate",
        ),
        (
            _leg("def Cube", _TRANSLATE.replace("1, 2", "nan, 2")),
            _leg("def Cube"),
            "property xformOp:translate",
        ),
        (
            _leg("def Cube", _TRANSLATE.replace('["', '["!resetXformStack!", "')),
            _leg("def Cube"),
            "property xformOp:translate",
        ),
    ],
    ids=[
        "definition",
        "kind",
        "schema",
        "property",
        "value",
        "target",
        "connection",
        "interpolation",
        "animated position",
        "nan position",
        "position in the world",
    ],
)
def test_a_copy_that_would_lose_part_of_a_prim_is_refused(
    usd: UsdApi, chair: str, own: str, what: str
) -> None:
    stage = _copy(usd, chair, own)
    assert _refused(usd, stage, _LEG_AND_COPY) == _not_kept("/Chair/Leg, /Copy", "/Copy/Leg", what)


_SAMPLES = "double size.timeSamples = {{ 0: {}, 5: 2, 10: {} }}"


@pytest.mark.parametrize(
    ("chair", "base"),
    [
        ("double size = 3", "double size = 7"),
        (f"double size = 3\n{_SAMPLES.format(1, 3)}", f"double size = 7\n{_SAMPLES.format(1, 3)}"),
        (_SAMPLES.format(1, 3), _SAMPLES.format(7, 3)),
        (_SAMPLES.format(1, 3), _SAMPLES.format(1, 7)),
        (_SAMPLES.format(1, 3), _SAMPLES.format(1, 3).replace("5: 2, ", "")),
    ],
    ids=["value", "value of an animated attribute", "first sample", "last sample", "sample times"],
)
def test_a_copy_that_would_fall_back_to_another_prim_is_refused(usd: UsdApi, chair: str, base: str) -> None:
    stage = _copy(usd, _leg("def Cube", chair), base=_leg("def Cube", base))
    reason = _refused(usd, stage, _LEG_AND_COPY)
    assert reason == _not_kept("/Chair/Leg, /Copy", "/Copy/Leg", "property size")


def test_a_copy_that_would_point_to_the_moved_part_and_not_to_its_own_is_refused(usd: UsdApi) -> None:
    chair = _leg("def Cube") + "rel best = </Chair/Leg>"
    stage = _copy(usd, chair, _leg("def Cube"))
    assert stage.GetPrimAtPath("/Copy").GetRelationship("best").GetTargets() == ["/Copy/Leg"]
    assert _refused(usd, stage, _LEG_AND_COPY) == _not_kept("/Chair/Leg, /Copy", "/Copy", "property best")


@pytest.mark.parametrize(
    ("chair", "own", "base"),
    [
        ("double size = 3", "double size = 5", ""),
        (_SAMPLES.format(1, 3), "double size = 5", ""),
        ("double size = 3", "", "double size = 3"),
        ("float[] a = [1, nan]\ndouble size = nan", "", "float[] a = [1, nan]\ndouble size = nan"),
        ("", "double size = 5", ""),
        (_TRANSLATE, "", ""),  # the copy gets ops of its own, as when a parent changes
    ],
    ids=["hidden", "hidden samples", "the same value", "nan", "nothing to take", "position"],
)
def test_a_copy_that_keeps_all_it_has_is_moved(usd: UsdApi, chair: str, own: str, base: str) -> None:
    stage = _copy(usd, _leg("def Cube", chair), _leg("def Cube", own), base=_leg("def Cube", base))
    size = str(stage.GetPrimAtPath("/Copy/Leg").GetAttribute("size").Get())
    place = _world(usd, stage, "/Copy/Leg")
    _apply(usd, stage, _LEG_AND_COPY)
    leg = stage.GetPrimAtPath("/Group/Copy/Leg")
    assert (leg.GetTypeName(), str(leg.GetAttribute("size").Get())) == ("Cube", size)
    assert _world(usd, stage, "/Group/Copy/Leg") == _close(place)


def test_a_copy_that_moves_with_its_source_keeps_what_points_inside_it(usd: UsdApi) -> None:
    inside = """
rel best = [</Chair/Leg>, </Base>]
token state.connect = </Chair/Leg.state>
pathExpression parts = "/Chair//"
pathExpression[] all = ["/Chair/Leg", "/Base"]
"""
    stage = _copy(usd, _leg("def Cube") + inside)
    _apply(usd, stage, GroupPrims(("/Chair", "/Copy")))
    copy = stage.GetPrimAtPath("/Group/Copy")
    assert copy.GetRelationship("best").GetTargets() == ["/Group/Copy/Leg", "/Base"]
    assert copy.GetAttribute("state").GetConnections() == ["/Group/Copy/Leg.state"]
    assert copy.GetAttribute("parts").Get().GetText() == "/Group/Copy//"
    assert [e.GetText() for e in copy.GetAttribute("all").Get()] == ["/Group/Copy/Leg", "/Base"]


def test_a_copy_of_which_a_part_leaves_keeps_what_points_to_other_moved_prims(usd: UsdApi) -> None:
    own = """
rel best = </Base>
token state.connect = </Base.state>
pathExpression parts = "/Base//"
pathExpression[] all = ["/Base", "/Base/Leg"]
"""
    stage = _copy(usd, _leg("def Cube"), _leg("def Cube") + own)
    _apply(usd, stage, GroupPrims(("/Chair/Leg", "/Copy", "/Base")))
    copy = stage.GetPrimAtPath("/Group/Copy")
    assert copy.GetRelationship("best").GetTargets() == ["/Group/Base"]
    assert copy.GetAttribute("state").GetConnections() == ["/Group/Base.state"]
    assert copy.GetAttribute("parts").Get().GetText() == "/Group/Base//"
    assert [e.GetText() for e in copy.GetAttribute("all").Get()] == ["/Group/Base", "/Group/Base/Leg"]


def test_a_part_can_leave_a_prim_whose_copy_does_not_move(usd: UsdApi) -> None:
    """CLI.md says so: the copy loses the part, and its own changes stay on a prim without type."""
    stage = _copy(usd, _leg("def Cube", "double size = 3"), _leg("over"))
    _apply(usd, stage, MovePrim("/Chair/Leg", "/Leg"))
    assert stage.GetPrimAtPath("/Leg").GetAttribute("size").Get() == 3.0
    assert not stage.GetPrimAtPath("/Copy/Leg").HasDefiningSpecifier()


@pytest.mark.parametrize("translate", ["1", "nan", "inf"])
def test_a_child_from_another_layer_is_not_lost(usd: UsdApi, translate: str) -> None:
    stage = _scene(usd)
    sub = usd.Sdf.Layer.CreateAnonymous("legs.usda")
    sub.ImportFromString(f"""#usda 1.0
over "World"
{{
    over "Room"
    {{
        over "Chair"
        {{
            def Cube "Leg"
            {{
                double3 xformOp:translate = ({translate}, 0, 0)
                uniform token[] xformOpOrder = ["xformOp:translate"]
            }}
        }}
    }}
}}
""")
    stage.GetRootLayer().subLayerPaths.append(sub.identifier)
    reason = _refused(usd, stage, MovePrim(_CHAIR, _NEW_CHAIR))
    assert f"{_CHAIR}/Leg would disappear, because it comes from another layer, or, " in reason


@pytest.mark.parametrize("value", ["nan", "inf"])
def test_an_old_parent_without_a_finite_transform_is_named(usd: UsdApi, value: str) -> None:
    room = f"""
        double3 xformOp:translate = ({value}, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]"""
    reason = _refused(usd, _scene(usd, room=room), MovePrim(_CHAIR, _NEW_CHAIR))
    assert reason == f"{_CHAIR} has no world position to keep: a parent of it has a nan or infinite transform"


@pytest.mark.parametrize("source", [_CHAIR, "/World/Looks"], ids=["xformable", "scope"])
def test_an_inactive_or_instance_parent_is_refused_with_the_reason(usd: UsdApi, source: str) -> None:
    stage = _scene(usd)
    stage.DefinePrim("/World/Looks", "Scope")
    furniture = stage.GetPrimAtPath("/World/Furniture")
    furniture.SetActive(False)
    move = MovePrim(source, "/World/Furniture/New")
    assert _refused(usd, stage, move).endswith("the new parent /World/Furniture is inactive")
    furniture.SetActive(True)
    furniture.GetReferences().AddInternalReference("/World/Room/Table")
    furniture.SetInstanceable(True)
    assert "the new parent /World/Furniture is an instance" in _refused(usd, stage, move)


def test_hidden_characters_of_followers_are_shown(usd: UsdApi) -> None:
    stage = _scene(usd)
    stage.DefinePrim("/World/Copy\u3164\U000e0100", "Xform").GetReferences().AddInternalReference(_CHAIR)
    tool = {t.spec.name: t for t in make_scene_tools(usd.gateway.UsdSceneGateway(stage))}["apply_scene_ops"]
    move: JsonObject = {"action": "move_prim", "path": _CHAIR, "new_path": _NEW_CHAIR}
    text = asyncio.run(tool.run({"ops": [move]}))
    assert text.endswith(r"may have moved with it: /World/Copy\u3164\udb40\udd00")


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


_ARC_KINDS = ["references", "payload", "inherits", "specializes"]


def _variants(kind: str, prim: str = "def") -> str:
    """A prim with ``kind`` on the selected, the unselected and a nested variant."""
    return f"""#usda 1.0
{prim} "User" (
    variants = {{
        string look = "a"
    }}
    prepend variantSets = "look"
)
{{
    variantSet "look" = {{
        "a" (
            prepend {kind} = </Old>
        ) {{
        }}
        "b" (
            prepend {kind} = </Old>
            variants = {{
                string size = "big"
            }}
            prepend variantSets = "size"
        ) {{
            variantSet "size" = {{
                "big" (
                    prepend {kind} = </Old/Part>
                ) {{
                }}
            }}
        }}
    }}
}}
"""


@pytest.mark.parametrize("kind", _ARC_KINDS)
def test_arcs_authored_on_a_variant_follow_the_moved_prim(usd: UsdApi, kind: str) -> None:
    layer = usd.Sdf.Layer.CreateAnonymous(".usda")
    old = 'def "Old"\n{\n    def "Part"\n    {\n        def "Bolt"\n        {\n        }\n    }\n}\n'
    layer.ImportFromString(_variants(kind) + old)
    stage = usd.Usd.Stage.Open(layer)
    assert stage.GetPrimAtPath("/User/Part")
    result = _apply(usd, stage, MovePrim("/Old", "/New"))
    assert result == ApplyResult(applied=1, created_paths=("/New",))
    assert stage.GetPrimAtPath("/User/Part")
    text = layer.ExportToString()
    assert "</Old" not in text
    assert (text.count("</New>"), text.count("</New/Part>")) == (2, 1)
    stage.GetPrimAtPath("/User").GetVariantSet("look").SetVariantSelection("b")
    assert stage.GetPrimAtPath("/User/Bolt")


@pytest.mark.parametrize("kind", _ARC_KINDS)
def test_arcs_on_a_variant_of_a_sublayer_are_reported(usd: UsdApi, kind: str) -> None:
    sub = usd.Sdf.Layer.CreateAnonymous("sub.usda")
    sub.ImportFromString(_variants(kind, "over"))
    layer = usd.Sdf.Layer.CreateAnonymous(".usda")
    layer.ImportFromString('#usda 1.0\ndef "Old"\n{\n}\n')
    layer.subLayerPaths.append(sub.identifier)
    before = sub.ExportToString()
    result = _apply(usd, usd.Usd.Stage.Open(layer), MovePrim("/Old", "/New"))
    assert result.stale_layers == (sub.identifier,)
    assert sub.ExportToString() == before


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
    move: JsonObject = {"action": "move_prim", "path": "/Looks/Red", "new_path": "/Mats/Red"}
    text = asyncio.run(tool.run({"ops": [move]}))
    assert "WARNING: these layers were not edited and still point to an old path" in text
    assert "looks.usda" in text
    assert sub.ExportToString() == before
    back: JsonObject = {"action": "move_prim", "path": "/Mats/Red", "new_path": "/Looks/Red"}
    assert "WARNING" not in asyncio.run(tool.run({"ops": [back]}))
    assert "WARNING" not in asyncio.run(tool.run({"ops": [move, back]}))  # nothing is stale in the end
    with pytest.raises(ToolExecutionError, match="unchanged"):
        asyncio.run(tool.run({"ops": [back]}))


@pytest.mark.parametrize(
    ("default", "op", "expected"),
    [
        ("World", MovePrim("/World", "/Scene"), "Scene"),
        ("World", GroupPrims(("/World",)), "/Group/World"),
        ("/World/Room", MovePrim("/World", "/Scene"), "/Scene/Room"),
        ("/World/Room", MovePrim("/World/Room", "/Hall"), "Hall"),
        ("World", MovePrim("/World/Room", "/World/Hall"), "World"),
    ],
    ids=["renamed", "no longer a root prim", "below the moved prim", "now a root prim", "not moved"],
)
def test_the_default_prim_follows_its_prim(usd: UsdApi, default: str, op: SceneOp, expected: str) -> None:
    layer = _scene(usd).GetRootLayer()
    layer.defaultPrim = default
    shot = usd.Usd.Stage.CreateInMemory()  # it references the file by its default prim
    shot.DefinePrim("/Set").GetReferences().AddReference(layer.identifier)
    prims = len(list(shot.Traverse()))
    assert prims > 3
    _apply(usd, usd.Usd.Stage.Open(layer), op)
    assert layer.defaultPrim == expected
    assert len(list(shot.Traverse())) == prims


def test_the_result_warns_when_the_default_prim_ends_below_another_prim(usd: UsdApi) -> None:
    stage = _scene(usd)
    stage.GetRootLayer().defaultPrim = "World"
    tool = {t.spec.name: t for t in make_scene_tools(usd.gateway.UsdSceneGateway(stage))}["apply_scene_ops"]

    def apply(*ops: JsonObject) -> str:
        return asyncio.run(tool.run({"ops": list(ops)}))

    def move(path: str, new_path: str) -> JsonObject:
        return {"action": "move_prim", "path": path, "new_path": new_path}

    group: JsonObject = {"action": "group_prims", "paths": ["/World"]}
    done = "applied {} op(s) as one undo step; created: {}"
    assert apply(move("/World", "/Scene")) == done.format(1, "/Scene")
    assert apply(move("/Scene", "/World")) == done.format(1, "/World")
    assert apply(group, move("/Group/World", "/World")) == done.format(2, "/Group, /World")
    assert apply({"action": "delete_prims", "paths": ["/Group"]}) == "applied 1 op(s) as one undo step"
    assert apply(group) == done.format(1, "/Group") + (
        "; WARNING: the default prim is now /Group/World, below another prim, where USD before 24.08 "
        "(such as in Kit 107.3.7) does not find it: there, a reference to this file must name the prim"
    )
    room = move("/Group/World/Room", "/Group/World/Hall")  # the default prim does not move
    assert apply(room) == done.format(1, "/Group/World/Hall")


_EXPRESSIONS = """#usda 1.0
def Xform "World" (
    variants = {
        string mode = "day"
    }
    prepend variantSets = "mode"
)
{
    custom pathExpression pattern = "/World/Ol*"
    custom pathExpression onPrim = "/World/Old{isa:Xform}"
    custom pathExpression above = "/World{isa:Xform}/Old"
    custom pathExpression below = "/World/Old//{isa:Cube}"
    custom pathExpression animated.timeSamples = {
        0: "/World/Old//",
        1: "/World/Older",
        2: None,
    }
    custom pathExpression[] many = ["/World/Old", "/World/Older"]
    def Xform "Old" (
        prepend apiSchemas = ["CollectionAPI:own"]
    )
    {
        uniform pathExpression collection:own:membershipExpression = "Lamp"
        def Cube "Lamp"
        {
        }
    }
    def Xform "Older"
    {
    }
    def Scope "Sets" (
        prepend apiSchemas = ["CollectionAPI:lit", "CollectionAPI:both"]
    )
    {
        uniform pathExpression collection:lit:membershipExpression = "../Old//"
        uniform pathExpression collection:both:membershipExpression = "%/World/Old:own + /World/Older"
    }
    variantSet "mode" = {
        "day" {
        }
        "night" {
            custom pathExpression night = "/World/Old//"
        }
    }
}
"""


def _expressions(usd: UsdApi) -> Any:  # noqa: ANN401 - a pxr Usd.Stage
    layer = usd.Sdf.Layer.CreateAnonymous(".usda")
    layer.ImportFromString(_EXPRESSIONS)
    return usd.Usd.Stage.Open(layer)


def _members(usd: UsdApi, stage: Any, prim: str, name: str) -> list[str]:  # noqa: ANN401
    collection = usd.Usd.CollectionAPI(stage.GetPrimAtPath(prim), name)
    query = collection.ComputeMembershipQuery()
    return sorted(str(path) for path in collection.ComputeIncludedPaths(query, stage))


def test_path_expressions_follow_a_moved_prim(usd: UsdApi) -> None:
    stage = _expressions(usd)
    assert _members(usd, stage, "/World/Sets", "lit") == ["/World/Old", "/World/Old/Lamp"]
    result = _apply(usd, stage, MovePrim("/World/Old", "/World/Sets/New"))
    assert result == ApplyResult(applied=1, created_paths=("/World/Sets/New",))
    assert _members(usd, stage, "/World/Sets", "lit") == ["/World/Sets/New", "/World/Sets/New/Lamp"]
    assert _members(usd, stage, "/World/Sets", "both") == ["/World/Older", "/World/Sets/New/Lamp"]
    assert _members(usd, stage, "/World/Sets/New", "own") == ["/World/Sets/New/Lamp"]
    world = stage.GetPrimAtPath("/World")
    assert [e.GetText() for e in world.GetAttribute("many").Get()] == ["/World/Sets/New", "/World/Older"]
    animated = world.GetAttribute("animated")
    assert [animated.Get(time).GetText() for time in (0, 1)] == ["/World/Sets/New//", "/World/Older"]
    assert animated.Get(2) is None  # the block is still there
    names = ("pattern", "onPrim", "above", "below")
    assert [world.GetAttribute(name).Get().GetText() for name in names] == [
        "/World/Ol*",  # this one and the next two do not follow: CLI.md says so
        '/World/Old{isa:"Xform"}',
        '/World{isa:"Xform"}/Old',
        '/World/Sets/New//{isa:"Cube"}',
    ]
    world.GetVariantSet("mode").SetVariantSelection("night")
    assert world.GetAttribute("night").Get().GetText() == "/World/Sets/New//"


def test_path_expressions_follow_prims_grouped_together(usd: UsdApi) -> None:
    stage = _expressions(usd)
    _apply(usd, stage, GroupPrims(("/World/Old", "/World/Older")))
    assert _members(usd, stage, "/World/Sets", "both") == ["/World/Group/Old/Lamp", "/World/Group/Older"]


@pytest.mark.parametrize(
    "written",
    [
        'e = "/World/Old//"',
        'e.timeSamples = { 0: "/World/Else", 1: "/World/Old" }',
        '[] e = ["/World", "/World/Old"]',
    ],
    ids=["default", "time sample", "array"],
)
@pytest.mark.parametrize("target", ["/World/Montaña", "/World/Árbol/Old"], ids=["new name", "new parent"])
def test_a_move_that_no_path_expression_can_follow_is_refused(usd: UsdApi, written: str, target: str) -> None:
    """USD writes a letter such as ñ in a path expression, and then cannot open the file."""
    layer = usd.Sdf.Layer.CreateAnonymous(".usda")
    layer.ImportFromString(
        f"""#usda 1.0
def Xform "World"
{{
    custom pathExpression{"" if written.startswith("[") else " "}{written}
    def Xform "Old"
    {{
    }}
    def Xform "Other"
    {{
    }}
    def Scope "Árbol"
    {{
    }}
}}
"""
    )
    stage = usd.Usd.Stage.Open(layer)
    before = layer.ExportToString()
    with pytest.raises(SceneApplyError, match="so the file would not open again") as raised:
        _apply(usd, stage, MovePrim("/World/Old", target))
    assert target in raised.value.reason
    assert raised.value.rolled_back
    assert layer.ExportToString() == before

    _apply(usd, stage, MovePrim("/World/Other", "/World/Otra_ñ"))  # no expression names it
    assert usd.Sdf.Layer.CreateAnonymous(".usda").ImportFromString(layer.ExportToString())


def test_relocates_follow_a_moved_prim(usd: UsdApi) -> None:
    rig = usd.Sdf.Layer.CreateAnonymous("rig.usda")
    rig.ImportFromString(
        '#usda 1.0\n(\n    defaultPrim = "Rig"\n)\ndef "Rig"\n{\n    def "Arm"\n    {\n    }\n'
        '    def "Junk"\n    {\n    }\n}\n'
    )
    layer = usd.Sdf.Layer.CreateAnonymous(".usda")
    layer.ImportFromString(f"""#usda 1.0
(
    relocates = {{
        </World/Rig/Arm>: </World/Arm>,
        </World/Rig/Junk>: <>
    }}
)
def "World"
{{
    def "Rig" (
        prepend references = @{rig.identifier}@
    )
    {{
    }}
}}
""")
    stage = usd.Usd.Stage.Open(layer)
    assert [str(p.GetPath()) for p in stage.Traverse()] == ["/World", "/World/Arm", "/World/Rig"]
    _apply(usd, stage, MovePrim("/World/Rig", "/World/Robot"))
    assert [str(p.GetPath()) for p in stage.Traverse()] == ["/World", "/World/Arm", "/World/Robot"]


def test_the_render_settings_prim_follows_its_prim(usd: UsdApi) -> None:
    stage = _scene(usd)
    stage.DefinePrim("/Render/Main", "RenderSettings")
    stage.SetMetadata("renderSettingsPrimPath", "/Render/Main")
    _apply(usd, stage, MovePrim("/World/Room", "/World/Hall"))
    assert stage.GetMetadata("renderSettingsPrimPath") == "/Render/Main"
    _apply(usd, stage, MovePrim("/Render", "/Output"))
    assert stage.GetMetadata("renderSettingsPrimPath") == "/Output/Main"


@pytest.mark.parametrize(
    "text",
    [
        'over "World"\n{\n    custom pathExpression lit = "/World/Old//"\n}\n',
        "(\n    relocates = {\n        </World/Old/Lamp>: </World/Lamp>\n    }\n)\n",
    ],
    ids=["path expression", "relocates"],
)
def test_other_layers_with_an_old_path_are_reported(usd: UsdApi, text: str) -> None:
    stage = _expressions(usd)
    sub = usd.Sdf.Layer.CreateAnonymous("sub.usda")
    sub.ImportFromString(f"#usda 1.0\n{text}")
    stage.GetRootLayer().subLayerPaths.append(sub.identifier)
    before = sub.ExportToString()
    assert _apply(usd, stage, MovePrim("/World/Sets", "/World/All")).stale_layers == ()
    assert _apply(usd, stage, MovePrim("/World/Old", "/World/New")).stale_layers == (sub.identifier,)
    assert sub.ExportToString() == before


def test_a_failed_batch_restores_the_default_prim_and_the_expressions(usd: UsdApi) -> None:
    stage = _expressions(usd)
    layer = stage.GetRootLayer()
    layer.defaultPrim = "World"
    before = layer.ExportToString()
    with pytest.raises(SceneApplyError) as raised:
        _apply(usd, stage, MovePrim("/World", "/Scene"), MovePrim("/Nope", "/Scene/Nope"))
    assert raised.value.rolled_back
    assert (layer.defaultPrim, layer.ExportToString()) == ("World", before)
    assert _members(usd, stage, "/World/Sets", "lit") == ["/World/Old", "/World/Old/Lamp"]
