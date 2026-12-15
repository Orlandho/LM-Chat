# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Scene tools: specs, argument validation, op mapping and error mapping."""

from __future__ import annotations

import pytest

from orlandodorival.lm_chat.domain import (
    BindMaterial,
    CreatePrim,
    DeletePrims,
    GroupPrims,
    JsonObject,
    JsonValue,
    MovePrim,
    PrimQuery,
    SceneApplyError,
    SceneUnavailableError,
    SetAttribute,
    SetTransform,
    SnapshotLimits,
    ToolArgumentError,
    ToolEffect,
    ToolExecutionError,
)
from orlandodorival.lm_chat.tools.base import Tool
from orlandodorival.lm_chat.tools.scene_tools import MAX_OPS_PER_BATCH, make_scene_tools, parse_scene_ops

from .fake_scene import FakeScene


@pytest.fixture
def scene() -> FakeScene:
    return FakeScene()


def _tools(scene: FakeScene) -> dict[str, Tool]:
    return {tool.spec.name: tool for tool in make_scene_tools(scene)}


def test_tool_set_and_effects(scene: FakeScene) -> None:
    tools = _tools(scene)
    assert {name: tool.spec.effect for name, tool in tools.items()} == {
        "scene_snapshot": ToolEffect.READ,
        "describe_prim": ToolEffect.READ,
        "find_prims": ToolEffect.READ,
        "apply_scene_ops": ToolEffect.WRITE,
    }
    for tool in tools.values():
        assert tool.spec.parameters()["type"] == "object"


def test_every_op_maps_to_its_scene_op() -> None:
    ops = parse_scene_ops(
        {
            "ops": [
                {"op": "create_prim", "path": "/World/Cube", "prim_type": "Cube"},
                {"op": "delete_prims", "paths": ["/World/A", "/World/B"]},
                {"op": "set_transform", "path": "/World/Cube", "translate": [1, 2, 3], "scale": [2, 2, 2]},
                {"op": "set_attribute", "path": "/World/Cube", "name": "size", "value": 2.5},
                {
                    "op": "set_attribute",
                    "path": "/World/Cube",
                    "name": "primvars:displayColor",
                    "value": [1, 0, 0],
                },
                {"op": "set_attribute", "path": "/World/Cube", "name": "visible", "value": True},
                {"op": "bind_material", "path": "/World/Cube", "material_path": "/World/Looks/Red"},
                {"op": "group_prims", "paths": ["/World/Cube"]},
                {"op": "move_prim", "path": "/World/Cube", "new_path": "/World/Box"},
            ]
        }
    )
    assert ops == (
        CreatePrim("/World/Cube", "Cube"),
        DeletePrims(("/World/A", "/World/B")),
        SetTransform("/World/Cube", translate=(1.0, 2.0, 3.0), scale=(2.0, 2.0, 2.0)),
        SetAttribute("/World/Cube", "size", 2.5),
        SetAttribute("/World/Cube", "primvars:displayColor", (1.0, 0.0, 0.0)),
        SetAttribute("/World/Cube", "visible", True),
        BindMaterial("/World/Cube", "/World/Looks/Red"),
        GroupPrims(("/World/Cube",)),
        MovePrim("/World/Cube", "/World/Box"),
    )
    assert isinstance(ops[5], SetAttribute) and ops[5].value is True


_INVALID_OPS: list[tuple[JsonObject, str]] = [
    ({}, "'ops' must be a non-empty array"),
    ({"ops": []}, "'ops' must be a non-empty array"),
    ({"ops": [], "extra": 1}, "unknown field(s) extra"),
    ({"ops": ["x"]}, "ops[0]: must be an object"),
    ({"ops": [{"op": "explode"}]}, "ops[0]: 'op' must be one of"),
    ({"ops": [{"op": "create_prim", "path": "/A"}]}, "ops[0]: 'prim_type'"),
    ({"ops": [{"op": "create_prim", "path": "A", "prim_type": "Cube"}]}, "ops[0] (create_prim)"),
    (
        {"ops": [{"op": "create_prim", "path": "/A", "prim_type": "Cube", "color": 1}]},
        "unknown field(s) color",
    ),
    ({"ops": [{"op": "set_transform", "path": "/A"}]}, "ops[0] (set_transform)"),
    ({"ops": [{"op": "set_transform", "path": "/A", "translate": [1, 2]}]}, "array of 3 numbers"),
    ({"ops": [{"op": "set_transform", "path": "/A", "translate": [1, True, 3]}]}, "finite number"),
    ({"ops": [{"op": "set_attribute", "path": "/A", "name": "x"}]}, "'value' is required"),
    ({"ops": [{"op": "set_attribute", "path": "/A", "name": "x", "value": None}]}, "'value' must be"),
    ({"ops": [{"op": "set_attribute", "path": "/A", "name": "x", "value": {"a": 1}}]}, "'value' must be"),
    ({"ops": [{"op": "delete_prims", "paths": []}]}, "'paths' must be"),
    ({"ops": [{"op": "delete_prims", "paths": ["/A", 3]}]}, "'paths' must be"),
    (
        {
            "ops": [
                {"op": "create_prim", "path": "/A", "prim_type": "Cube"},
                {"op": "move_prim", "path": "/A"},
            ]
        },
        "ops[1]: 'new_path'",
    ),
]


@pytest.mark.parametrize(("arguments", "fragment"), _INVALID_OPS)
def test_invalid_ops_raise_tool_argument_error(arguments: JsonObject, fragment: str) -> None:
    with pytest.raises(ToolArgumentError) as info:
        parse_scene_ops(arguments)
    assert fragment in str(info.value)


def test_batch_size_is_limited() -> None:
    op: JsonValue = {"op": "create_prim", "path": "/A", "prim_type": "Cube"}
    ops: list[JsonValue] = [op] * (MAX_OPS_PER_BATCH + 1)
    with pytest.raises(ToolArgumentError, match="at most"):
        parse_scene_ops({"ops": ops})


def test_apply_preview_lists_ops_without_touching_the_scene(scene: FakeScene) -> None:
    tool = _tools(scene)["apply_scene_ops"]
    text = tool.preview(
        {
            "ops": [
                {"op": "create_prim", "path": "/World/Cube", "prim_type": "Cube"},
                {"op": "set_transform", "path": "/World/Cube", "translate": [0, 1, 0]},
            ]
        }
    )
    assert "1. create_prim /World/Cube (Cube)" in text
    assert "2. set_transform /World/Cube translate=(0, 1, 0)" in text
    assert scene.applied == []
    with pytest.raises(ToolArgumentError):
        tool.preview({"ops": [{"op": "nope"}]})


async def test_apply_runs_one_batch(scene: FakeScene) -> None:
    tool = _tools(scene)["apply_scene_ops"]
    text = await tool.run(
        {
            "ops": [
                {"op": "create_prim", "path": "/World/Cube", "prim_type": "Cube"},
                {"op": "group_prims", "paths": ["/World/Cube"]},
            ]
        }
    )
    assert scene.applied == [(CreatePrim("/World/Cube", "Cube"), GroupPrims(("/World/Cube",)))]
    assert text == "applied 2 op(s) as one undo step; created: /World/Cube, /World/Group"


@pytest.mark.parametrize(
    ("rolled_back", "fragment"),
    [(True, "the stage is unchanged"), (False, "rollback FAILED")],
)
async def test_scene_apply_error_names_index_and_rollback(
    scene: FakeScene, rolled_back: bool, fragment: str
) -> None:
    scene.fail_with = SceneApplyError(1, "prim exists", rolled_back=rolled_back)
    tool = _tools(scene)["apply_scene_ops"]
    with pytest.raises(ToolExecutionError) as info:
        await tool.run(
            {
                "ops": [
                    {"op": "create_prim", "path": "/World/A", "prim_type": "Cube"},
                    {"op": "create_prim", "path": "/World/B", "prim_type": "Cube"},
                ]
            }
        )
    message = str(info.value)
    assert "op #1 (create_prim /World/B (Cube)) failed: prim exists" in message
    assert fragment in message


async def test_no_stage_becomes_tool_execution_error(scene: FakeScene) -> None:
    scene.fail_with = SceneUnavailableError("no stage")
    with pytest.raises(ToolExecutionError, match="no USD stage"):
        await _tools(scene)["scene_snapshot"].run({})


async def test_snapshot_arguments_and_format(scene: FakeScene) -> None:
    tool = _tools(scene)["scene_snapshot"]
    text = await tool.run({"root": "/World", "max_prims": 10, "max_depth": 2})
    assert scene.snapshot_limits == [SnapshotLimits("/World", 10, 2)]
    assert "/World/Cube | Cube | 0 | (1, 2, 3)" in text
    assert "selection: /World/Cube" in text
    assert "[truncated" in text
    with pytest.raises(ToolArgumentError):
        await tool.run({"max_prims": 0})
    with pytest.raises(ToolArgumentError):
        await tool.run({"root": "World"})


async def test_describe_prim(scene: FakeScene) -> None:
    tool = _tools(scene)["describe_prim"]
    text = await tool.run({"path": "/World/Cube"})
    assert "size (double) = 2.0" in text
    assert "material_binding: /World/Looks/Red" in text
    assert "world_bbox: min=(0, 1, 2) max=(2, 3, 4.5)" in text
    with pytest.raises(ToolExecutionError, match="prim not found: /Missing"):
        await tool.run({"path": "/Missing"})
    with pytest.raises(ToolArgumentError):
        await tool.run({"path": "relative"})


async def test_find_prims_maps_the_query(scene: FakeScene) -> None:
    tool = _tools(scene)["find_prims"]
    text = await tool.run({"type_name": "Cube", "name_contains": "cu", "limit": 5})
    assert scene.queries == [PrimQuery("/", "Cube", "cu", 5)]
    assert text == "1 prim(s):\n/World/Cube"
    with pytest.raises(ToolArgumentError):
        await tool.run({"limit": "5"})
