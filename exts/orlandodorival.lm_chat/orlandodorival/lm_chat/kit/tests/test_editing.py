# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Kit tests of the editing cases TC-EDT-001, TC-EDT-003 and TC-EDT-004 (PLAN-02).

They call the ``apply_scene_ops`` tool with JSON arguments, as the agent loop does after
an approval, over the real ``KitSceneGateway``. Values are read back from the stage. They
do not import ``pxr``: only ``scene/`` may.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, cast

import omni.kit.test
import omni.kit.undo
import omni.usd

from orlandodorival.lm_chat.domain.scene import PrimDetail, PrimQuery
from orlandodorival.lm_chat.domain.values import JsonObject
from orlandodorival.lm_chat.kit.scene_gateway import KitSceneGateway
from orlandodorival.lm_chat.tools.scene_tools import make_scene_tools

_WORLD = "/World"
_ROOM = f"{_WORLD}/Room"
_CHAIR = f"{_ROOM}/Chair"
_TABLE = f"{_ROOM}/Table"
_FURNITURE = f"{_WORLD}/Furniture"

# No single type name matches every light: UsdLux splits them into these two base types.
_LIGHT_BASES = ("BoundableLightBase", "NonboundableLightBase")
_LIGHTS = {
    f"{_WORLD}/Key": "SphereLight",
    f"{_WORLD}/Fill": "RectLight",
    f"{_WORLD}/Sun": "DistantLight",
    f"{_WORLD}/Sky": "DomeLight",
    f"{_ROOM}/Lamp": "DiskLight",
}

# World = local * 2, turned 90 degrees around Z, plus (10, 0, 0).
_ROOM_OPS: tuple[JsonObject, ...] = (
    {"action": "create_prim", "path": _WORLD, "prim_type": "Xform"},
    {"action": "create_prim", "path": _ROOM, "prim_type": "Xform"},
    {
        "action": "set_transform",
        "path": _ROOM,
        "translate": [10, 0, 0],
        "rotate_xyz_deg": [0, 0, 90],
        "scale": [2, 2, 2],
    },
)
_FURNITURE_OPS: tuple[JsonObject, ...] = (
    {"action": "create_prim", "path": _CHAIR, "prim_type": "Cube"},
    {"action": "set_transform", "path": _CHAIR, "translate": [1, 0, 0], "rotate_xyz_deg": [0, 0, 30]},
    {"action": "create_prim", "path": _TABLE, "prim_type": "Cube"},
    {"action": "set_transform", "path": _TABLE, "translate": [0, 3, 0], "scale": [2, 1, 1]},
)
_CHAIR_WORLD = (10.0, 2.0, 0.0)
_TABLE_WORLD = (4.0, 0.0, 0.0)


def _undo_steps() -> int:
    stack = cast("Sequence[object]", omni.kit.undo.get_undo_stack())
    return sum(1 for entry in stack if getattr(entry, "level", None) == 0)


def _rounded(scene: Sequence[PrimDetail]) -> list[tuple[object, ...]]:
    """``scene`` with every number rounded; prims, attribute names and types stay exact."""

    def number(text: str) -> str:
        return repr(round(float(text), 4) + 0.0)  # + 0.0 turns -0.0 into 0.0

    def values(text: str) -> str:
        return re.sub(r"-?\d+(\.\d+)?(e[-+]?\d+)?", lambda match: number(match.group()), text)

    return [
        (
            prim.path,
            prim.type_name,
            [(item.name, item.type_name, values(item.value_repr)) for item in prim.attributes],
            prim.children,
            prim.material_binding,
            values(repr(prim.world_bbox)),
        )
        for prim in scene
    ]


def _world_matrix(path: str) -> tuple[float, ...]:
    """The 16 numbers of the local-to-world matrix of ``path``; the last row is the position."""
    prim = cast("Any", omni.usd.get_context().get_stage()).GetPrimAtPath(path)
    matrix = cast("Any", omni.usd.get_world_transform_matrix(prim))
    return tuple(float(matrix[row][column]) for row in range(4) for column in range(4))


class TestSceneEditing(omni.kit.test.AsyncTestCase):
    """``apply_scene_ops`` over ``KitSceneGateway``, on a new stage with a transformed ``/World/Room``."""

    async def setUp(self) -> None:
        """Open a new stage and build the room."""
        await omni.usd.get_context().new_stage_async()
        self._gateway = KitSceneGateway()
        tools = {tool.spec.name: tool for tool in make_scene_tools(self._gateway)}
        self._tool = tools["apply_scene_ops"]
        await self._apply(_ROOM_OPS)

    async def tearDown(self) -> None:
        """Clear the undo stack and close the stage."""
        omni.kit.undo.clear_stack()
        await omni.usd.get_context().close_stage_async()

    async def _apply(self, ops: Sequence[JsonObject]) -> str:
        """Run one batch on an empty undo stack and check that it is one undo step."""
        omni.kit.undo.clear_stack()
        result = await self._tool.run({"ops": list(ops)})
        self.assertEqual(_undo_steps(), 1)
        return result

    def _undo_once(self) -> None:
        """One Ctrl+Z, which must leave nothing else to undo."""
        self.assertTrue(omni.kit.undo.undo())
        self.assertEqual(_undo_steps(), 0)

    def _scene(self) -> tuple[PrimDetail, ...]:
        """Everything the gateway reads on the stage, sorted: an undo may change sibling order."""
        details = (
            self._gateway.describe_prim(path) for path in sorted(self._gateway.find_prims(PrimQuery()))
        )
        return tuple(replace(detail, children=tuple(sorted(detail.children))) for detail in details)

    def _values(self, path: str) -> dict[str, str]:
        return {item.name: item.value_repr for item in self._gateway.describe_prim(path).attributes}

    def _lights(self) -> list[str]:
        found = (self._gateway.find_prims(PrimQuery(type_name=base)) for base in _LIGHT_BASES)
        return sorted(path for paths in found for path in paths)

    def _assert_close(self, actual: Sequence[float], expected: Sequence[float], what: str) -> None:
        self.assertEqual(len(actual), len(expected), what)
        for got, wanted in zip(actual, expected, strict=True):
            self.assertAlmostEqual(got, wanted, delta=1e-4, msg=f"{what}: {actual} != {expected}")

    async def test_tc_edt_001_edit_the_intensity_of_every_light(self) -> None:
        """Every light changes intensity; none moves, none is added, and one undo restores them all."""
        empty = self._scene()
        ops: list[JsonObject] = []
        for index, (path, prim_type) in enumerate(_LIGHTS.items()):
            ops.append({"action": "create_prim", "path": path, "prim_type": prim_type})
            ops.append({"action": "set_transform", "path": path, "translate": [index, 5, -index]})
            ops.append(
                {"action": "set_attribute", "path": path, "name": "inputs:intensity", "value": 100 + index}
            )
        await self._apply(ops)
        self.assertEqual(self._lights(), sorted(_LIGHTS))
        for index, (path, prim_type) in enumerate(_LIGHTS.items()):
            self.assertEqual(self._gateway.describe_prim(path).type_name, prim_type)
            self.assertEqual(self._values(path)["inputs:intensity"], str(100 + index))
        self._undo_once()
        self.assertEqual(self._scene(), empty)

        await self._apply(ops)
        before = self._scene()
        values = {path: self._values(path) for path in _LIGHTS}
        places = {path: _world_matrix(path) for path in _LIGHTS}
        await self._apply(
            [
                {"action": "set_attribute", "path": path, "name": "inputs:intensity", "value": 2500}
                for path in self._lights()
            ]
        )
        self.assertEqual(self._lights(), sorted(_LIGHTS))
        for path in _LIGHTS:
            # Only the intensity differs, so the xformOps are the same too.
            self.assertEqual(self._values(path), {**values[path], "inputs:intensity": "2500"})
            self.assertEqual(_world_matrix(path), places[path])
        self._undo_once()
        self.assertEqual(self._scene(), before)

    async def test_tc_edt_003_move_under_a_scope_keeps_world_coordinates(self) -> None:
        """Prims moved from a transformed parent to ``/World/Furniture`` stay in place in the world."""
        await self._apply(_FURNITURE_OPS)
        before = self._scene()
        chair, table = _world_matrix(_CHAIR), _world_matrix(_TABLE)
        self._assert_close(chair[12:15], _CHAIR_WORLD, "chair before")
        self._assert_close(table[12:15], _TABLE_WORLD, "table before")

        await self._apply(
            [
                {"action": "create_prim", "path": _FURNITURE, "prim_type": "Scope"},
                {"action": "move_prim", "path": _CHAIR, "new_path": f"{_FURNITURE}/Chair"},
                {"action": "move_prim", "path": _TABLE, "new_path": f"{_FURNITURE}/Table"},
            ]
        )
        scope = self._gateway.describe_prim(_FURNITURE)
        self.assertEqual(scope.type_name, "Scope")
        self.assertEqual(sorted(scope.children), [f"{_FURNITURE}/Chair", f"{_FURNITURE}/Table"])
        self.assertEqual(self._gateway.describe_prim(_ROOM).children, ())
        self._assert_close(_world_matrix(f"{_FURNITURE}/Chair"), chair, "chair after")
        self._assert_close(_world_matrix(f"{_FURNITURE}/Table"), table, "table after")

        # Kit's undo of a move to another parent computes the local transform again, so the
        # numbers come back within rounding error, not bit for bit.
        self._undo_once()
        self.maxDiff = None
        self.assertEqual(_rounded(self._scene()), _rounded(before))
        self._assert_close(_world_matrix(_CHAIR), chair, "chair after undo")
        self._assert_close(_world_matrix(_TABLE), table, "table after undo")

    async def test_tc_edt_003_group_prims_keeps_world_coordinates(self) -> None:
        """``group_prims`` makes the group under the transformed parent and moves nothing in the world."""
        await self._apply(_FURNITURE_OPS)
        before = self._scene()
        chair, table = _world_matrix(_CHAIR), _world_matrix(_TABLE)

        result = await self._apply([{"action": "group_prims", "paths": [_CHAIR, _TABLE]}])

        group = f"{_ROOM}/Group"
        self.assertIn(f"created: {group}", result)
        self.assertEqual(self._gateway.describe_prim(group).type_name, "Xform")
        self._assert_close(_world_matrix(f"{group}/Chair"), chair, "chair after")
        self._assert_close(_world_matrix(f"{group}/Table"), table, "table after")
        self._undo_once()
        self.assertEqual(self._scene(), before)

    async def test_tc_edt_004_one_undo_reverts_an_edit_of_ten_objects(self) -> None:
        """One batch edits a property of 10 objects; one undo brings the 10 original values back."""
        sizes = {f"{_WORLD}/Box{number}": number for number in range(1, 11)}
        ops: list[JsonObject] = []
        for path, size in sizes.items():
            ops.append({"action": "create_prim", "path": path, "prim_type": "Cube"})
            ops.append({"action": "set_attribute", "path": path, "name": "size", "value": size})
        await self._apply(ops)
        before = self._scene()

        await self._apply(
            [{"action": "set_attribute", "path": path, "name": "size", "value": 50} for path in sizes]
        )
        self.assertEqual([self._values(path)["size"] for path in sizes], ["50"] * 10)
        self._undo_once()
        self.assertEqual(
            {path: self._values(path)["size"] for path in sizes},
            {path: str(size) for path, size in sizes.items()},
        )
        self.assertEqual(self._scene(), before)

    async def test_set_transform_is_local_to_a_transformed_parent(self) -> None:
        """``set_transform`` takes local values: the parent's transform applies on top of them."""
        await self._apply(_FURNITURE_OPS)
        before = self._scene()

        await self._apply([{"action": "set_transform", "path": _CHAIR, "translate": [0, 0, 4]}])

        self.assertEqual(self._values(_CHAIR)["xformOp:translate"], "[0, 0, 4]")
        self._assert_close(_world_matrix(_CHAIR)[12:15], (10.0, 0.0, 8.0), "chair")
        self._undo_once()
        self.assertEqual(self._scene(), before)
        self._assert_close(_world_matrix(_CHAIR)[12:15], _CHAIR_WORLD, "chair after undo")
