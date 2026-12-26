# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Kit tests for ``KitSceneGateway`` and ``atomic_undo_group``.

They run inside Kit through ``omni.kit.test`` (work piece (d)'s harness). They do not
import ``pxr``: only ``scene/`` may, so the stage is driven through the gateway, Kit
commands and methods of the stage object that ``omni.usd`` returns.
"""

from __future__ import annotations

import json
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, cast
from unittest import mock

import carb.settings
import omni.kit.app
import omni.kit.commands
import omni.kit.test
import omni.kit.undo
import omni.usd

from orlandodorival.lm_chat.domain.errors import SceneApplyError, SceneUnsupportedError
from orlandodorival.lm_chat.domain.scene import (
    AddJoint,
    Animate,
    ApplyResult,
    AssetAuditLimits,
    AssetRefKind,
    AuditStop,
    BindMaterial,
    CreatePrim,
    DeletePrims,
    GroupPrims,
    JointKind,
    MissingAsset,
    MovePrim,
    OldValue,
    PhysicsBody,
    PrimDetail,
    PrimQuery,
    ProgramTrial,
    React,
    SceneOp,
    SetAttribute,
    SetLength,
    SetPhysics,
    SetScript,
    SetTransform,
    SnapshotLimits,
)
from orlandodorival.lm_chat.kit import scene_gateway, undo
from orlandodorival.lm_chat.kit.scene_gateway import KitSceneGateway
from orlandodorival.lm_chat.kit.undo import atomic_undo_group
from orlandodorival.lm_chat.scene import usd_read

_ROOT = "/Test"
_CUBE = f"{_ROOT}/Cube"
_SPHERE = f"{_ROOT}/Sphere"
_LOOKS = f"{_ROOT}/Looks"
_RED = f"{_LOOKS}/Red"

_SETUP: tuple[SceneOp, ...] = (
    CreatePrim(_ROOT, "Xform"),
    CreatePrim(_CUBE, "Cube"),
    CreatePrim(_SPHERE, "Sphere"),
    CreatePrim(_LOOKS, "Scope"),
    CreatePrim(_RED, "Material"),
)

# One op per Kit command, each valid on the setup scene.
_OPS_AND_COMMANDS: tuple[tuple[SceneOp, str], ...] = (
    (CreatePrim(f"{_ROOT}/Cone", "Cone"), "CreatePrimWithDefaultXform"),
    (DeletePrims((_SPHERE,)), "DeletePrims"),
    (SetTransform(_CUBE, translate=(1.0, 2.0, 3.0)), "TransformPrimSRT"),
    (SetAttribute(_CUBE, "size", 4.0), "ChangeProperty"),
    (BindMaterial(_CUBE, _RED), "BindMaterial"),
    (GroupPrims((_CUBE, _SPHERE)), "GroupPrims"),
    (MovePrim(_SPHERE, f"{_ROOT}/Ball"), "MovePrim"),
)

_LOGIC = f"{_ROOT}/Logic"

# What makes a scene move (LMCHAT-140). Each one can come after those before it.
_MOTION: tuple[SceneOp, ...] = (
    Animate(_SPHERE, "translate", (0.0, 20.0), ((0.0, 0.0, 0.0), (0.0, 50.0, 0.0))),
    SetPhysics(_CUBE, PhysicsBody.DYNAMIC, mass=2.0, friction=0.4, bounce=0.6),
    AddJoint(f"{_ROOT}/Hinge", JointKind.HINGE, _CUBE, axis="y", lower=0.0, upper=90.0, motor_speed=30.0),
    React(_CUBE, _SPHERE, 2.0, "visibility", "invisible"),
    SetScript(_LOGIC, "def update(time, dt):\n    pass\n"),
    SetLength(42.0),
)

_UNDO_LIMIT_SETTING = "/exts/omni.kit.commands/maxUndoStackSize"


class LMChatTestNothingCommand(omni.kit.commands.Command):
    """Changes nothing. Each run adds one entry to the undo stack."""

    def do(self) -> None:
        """Do nothing."""

    def undo(self) -> None:
        """Undo nothing."""


def _undo_stack() -> Sequence[object]:
    return cast("Sequence[object]", omni.kit.undo.get_undo_stack())


def _redo_stack() -> Sequence[object]:
    return cast("Sequence[object]", omni.kit.undo.get_redo_stack())


def _entries_at_level(level: int) -> list[str]:
    """Names of the undo stack entries at ``level`` (0 = undo steps, 1 = commands inside a group)."""
    return [
        str(getattr(entry, "name", "")) for entry in _undo_stack() if getattr(entry, "level", None) == level
    ]


def _layers() -> tuple[str, str]:
    """All that the user has: the file as it would be saved, and what is only of this session."""
    stage = cast("Any", omni.usd.get_context().get_stage())
    return str(stage.GetRootLayer().ExportToString()), str(stage.GetSessionLayer().ExportToString())


def _add_yxz_camera(path: str, angles: tuple[float, float, float]) -> Any:  # noqa: ANN401 - a pxr Usd.Prim
    """Add a camera with a ``rotateYXZ`` op, whatever Kit's ``primCreation`` settings are."""
    stage = cast("Any", omni.usd.get_context().get_stage())
    camera = stage.DefinePrim(path, "Camera")
    float3 = stage.GetPrimAtPath(_CUBE).GetAttribute("extent").GetTypeName().scalarType
    camera.CreateAttribute("xformOp:rotateYXZ", float3, False).Set(angles)
    camera.GetAttribute("xformOpOrder").Set(["xformOp:rotateYXZ"])
    return camera


def _rotate_ops(path: str) -> list[str]:
    prim = cast("Any", omni.usd.get_context().get_stage()).GetPrimAtPath(path)
    return [str(name) for name in prim.GetAttribute("xformOpOrder").Get() or () if "rotate" in str(name)]


def _write_stage(folder: str) -> str:
    path = Path(folder, "scene.usda")
    path.write_text('#usda 1.0\ndef Xform "World" {}\n', encoding="utf-8")
    return path.as_posix()


class TestKitSceneGateway(omni.kit.test.AsyncTestCase):
    """``KitSceneGateway`` on a new stage in the default ``UsdContext``."""

    async def setUp(self) -> None:
        """Open a new stage, build a small scene under ``/Test`` and clear the undo stack."""
        await omni.usd.get_context().new_stage_async()
        self._gateway = KitSceneGateway()
        self._gateway.apply(_SETUP)
        omni.kit.undo.clear_stack()

    async def tearDown(self) -> None:
        """Clear the undo stack and close the stage."""
        omni.kit.undo.clear_stack()
        await omni.usd.get_context().close_stage_async()

    def _scene(self) -> tuple[PrimDetail, ...]:
        """Everything the gateway can read under ``/Test``, to compare scene states.

        Sorted by path, because undoing a namespace edit may change sibling order.
        """
        paths = sorted(self._gateway.find_prims(PrimQuery(root=_ROOT)))
        details = (self._gateway.describe_prim(path) for path in paths)
        return tuple(replace(detail, children=tuple(sorted(detail.children))) for detail in details)

    async def test_the_stage_key_changes_only_with_the_stage(self) -> None:
        """The same while the stage is edited, another one after opening a stage, None without one."""
        context = omni.usd.get_context()
        first = self._gateway.stage_key()
        self.assertIsNotNone(first)
        self._gateway.apply([CreatePrim(f"{_ROOT}/Cone", "Cone")])
        self.assertEqual(self._gateway.stage_key(), first)
        await context.new_stage_async()
        self.assertNotIn(self._gateway.stage_key(), (None, first))
        await context.close_stage_async()
        self.assertIsNone(self._gateway.stage_key())
        await context.new_stage_async()  # tearDown closes one

    async def test_the_same_file_opened_again_has_another_stage_key(self) -> None:
        """The edits of the first one are gone, so an approval for it must not reach the second."""
        with tempfile.TemporaryDirectory(prefix="lm_chat_stage_") as folder:
            path = _write_stage(folder)
            context = omni.usd.get_context()
            await context.open_stage_async(path)
            first = self._gateway.stage_key()
            await context.open_stage_async(path)
            self.assertNotIn(self._gateway.stage_key(), (None, first))
            await context.new_stage_async()  # lets go of the file

    async def test_each_op_runs_through_its_command(self) -> None:
        """Every op is recorded as its Kit command, inside one undo group."""
        before = self._scene()
        for op, command in _OPS_AND_COMMANDS:
            self._gateway.apply([op])
            self.assertEqual(_entries_at_level(0), ["Group"], msg=repr(op))
            self.assertIn(command, _entries_at_level(1), msg=repr(op))
            self.assertTrue(omni.kit.undo.undo())
            self.assertEqual(self._scene(), before, msg=f"undo of {op!r}")
            omni.kit.undo.clear_stack()

    async def test_a_new_shape_is_as_large_as_the_description_of_the_tool_says(self) -> None:
        """2 units, around its center. A model places what it builds with that number."""
        for prim_type in ("Cube", "Sphere", "Cylinder", "Cone"):
            path = f"{_ROOT}/New{prim_type}"
            self._gateway.apply([CreatePrim(path, prim_type)])
            box = self._gateway.describe_prim(path).world_bbox
            self.assertIsNotNone(box, path)
            for corner, expected in zip(box or (), (-1.0, 1.0), strict=True):
                for number in corner:
                    self.assertAlmostEqual(number, expected, places=4, msg=f"{prim_type}: {box}")

    async def test_ops_change_the_stage(self) -> None:
        """The created paths and the values read back match the ops."""
        result = self._gateway.apply(
            [
                SetTransform(_CUBE, translate=(1.0, 2.0, 3.0)),
                SetAttribute(_CUBE, "size", 4.0),
                BindMaterial(_CUBE, _RED),
                CreatePrim(f"{_ROOT}/Cone", "Cone"),
                MovePrim(_SPHERE, f"{_ROOT}/Ball"),
                GroupPrims((_CUBE,)),
            ]
        )
        group = f"{_ROOT}/Group"
        created = (f"{_ROOT}/Cone", f"{_ROOT}/Ball", group)
        self.assertEqual(result, ApplyResult(applied=6, created_paths=created))
        cube = self._gateway.describe_prim(f"{group}/Cube")
        values = {attribute.name: attribute.value_repr for attribute in cube.attributes}
        self.assertEqual(values["xformOp:translate"], "[1, 2, 3]")
        self.assertEqual(values["size"], "4")
        self.assertEqual(cube.material_binding, _RED)
        self.assertEqual(self._gateway.describe_prim(f"{_ROOT}/Ball").type_name, "Sphere")

    async def test_the_values_before_are_the_ones_that_each_op_replaces(self) -> None:
        """What is said about a batch before it runs is there when each op has its turn, or it is not said.

        Kit's commands do more than the op says. For example, they add all parts of a transform together.
        """
        turned, blue, ball, group = (f"{_ROOT}/{name}" for name in ("Camera", "Looks/Blue", "Ball", "Group"))
        _add_yxz_camera(turned, (20.0, -50.0, 130.0))
        self._gateway.apply(
            [
                SetTransform(_CUBE, translate=(1.0, 2.0, 3.0)),
                SetAttribute(_CUBE, "size", 4.0),
                BindMaterial(_CUBE, _RED),
            ]
        )
        ops: tuple[SceneOp, ...] = (
            SetTransform(_CUBE, translate=(0.0, 85.0, 0.0)),
            SetTransform(_CUBE, translate=(0.0, 95.0, 0.0), scale=(2.0, 2.0, 2.0)),
            SetAttribute(_CUBE, "size", 5.0),
            SetAttribute(_CUBE, "size", 6.0),
            SetTransform(turned, rotate_xyz_deg=(0.0, 90.0, 0.0)),
            SetTransform(_SPHERE, translate=(0.0, 1.0, 0.0)),
            SetTransform(_SPHERE, rotate_xyz_deg=(0.0, 90.0, 0.0), scale=(2.0, 2.0, 2.0)),
            CreatePrim(blue, "Material"),
            BindMaterial(_CUBE, blue),
            BindMaterial(_CUBE, _RED),
            MovePrim(_SPHERE, ball),
            SetTransform(ball, translate=(0.0, 2.0, 0.0)),
            GroupPrims((_CUBE,)),
            SetTransform(group, translate=(0.0, 1.0, 0.0)),
            SetAttribute(f"{group}/Cube", "size", 7.0),
        )
        scene, steps = self._scene(), len(_undo_stack())
        said = self._gateway.values_before(ops)
        self.assertEqual((self._scene(), len(_undo_stack())), (scene, steps))
        self.assertEqual(said[0], {"translate": OldValue((1.0, 2.0, 3.0))})
        self.assertEqual(said[1]["translate"], OldValue((0.0, 85.0, 0.0)))
        self.assertEqual(said[2:4], ({"value": OldValue(4.0)}, {"value": OldValue(5.0)}))
        self.assertEqual(said[8], {"material_path": OldValue(_RED)})
        for op, values in zip(ops, said, strict=True):
            [there] = self._gateway.values_before([op])
            for field, value in values.items():
                self.assertEqual(value, there.get(field), msg=f"{field} of {op!r}")
            self._gateway.apply([op])

    async def test_one_undo_reverts_a_whole_batch(self) -> None:
        """A successful batch is a single undo step."""
        before = self._scene()
        self._gateway.apply([op for op, _ in _OPS_AND_COMMANDS if not isinstance(op, MovePrim | GroupPrims)])
        self.assertNotEqual(self._scene(), before)
        self.assertTrue(omni.kit.undo.undo())
        self.assertEqual(self._scene(), before)
        self.assertEqual(len(_undo_stack()), 0)

    async def test_each_motion_op_is_one_undo_step_and_undo_and_redo_are_exact(self) -> None:
        """Keys, physics, a joint, a reaction and a program, each on what the ones before it wrote.

        The keys also make the scene longer. Undo puts back the length and the frames per second.
        """
        first = _layers()
        for op in _MOTION:
            entries, before = len(_undo_stack()), _layers()
            self._gateway.apply([op])
            after = _layers()
            self.assertNotEqual(after, before, msg=repr(op))
            names = [str(getattr(entry, "name", "")) for entry in _undo_stack()[entries:]]
            self.assertEqual(names, ["Group", scene_gateway.AUTHOR], msg=repr(op))
            for _ in range(2):
                self.assertTrue(omni.kit.undo.undo())
                self.assertEqual(_layers(), before, msg=f"undo of {op!r}")
                self.assertTrue(omni.kit.undo.redo())
                self.assertEqual(_layers(), after, msg=f"redo of {op!r}")
        for _ in _MOTION:
            self.assertTrue(omni.kit.undo.undo())
        self.assertEqual(_layers(), first)
        self.assertEqual(len(_undo_stack()), 0)

    async def test_a_batch_that_moves_and_fails_leaves_the_layers_as_they_were(self) -> None:
        """The last one is refused: the simulation decides where a dynamic body is, and not keys."""
        before = _layers()
        keys = Animate(_CUBE, "translate", (0.0, 1.0), ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)))
        with self.assertRaises(SceneApplyError) as raised:
            self._gateway.apply([*_MOTION, keys])
        self.assertEqual(raised.exception.failed_index, len(_MOTION))
        self.assertIn("dynamic body", raised.exception.reason)
        self.assertTrue(raised.exception.rolled_back)
        self.assertEqual(_layers(), before)
        self.assertEqual((len(_undo_stack()), len(_redo_stack())), (0, 0))

    async def test_a_program_is_tried_and_everything_is_put_back(self) -> None:
        """What it changed is said and not kept, and Undo has nothing of it."""
        code = f"import sys\ndef update(time, dt):\n    scene.set('{_CUBE}', 'size', 5.0)\n"
        self._gateway.apply([SetScript(_LOGIC, code)])
        entries, before = len(_undo_stack()), _layers()
        self.assertEqual(self._gateway.try_program(_LOGIC), ProgramTrial("", (f"{_CUBE}.size",)))
        self.assertEqual((_layers(), len(_undo_stack())), (before, entries))

    async def test_a_program_that_exits_in_its_trial_does_not_close_omniverse(self) -> None:
        """Kit replaces ``sys.exit`` with one that closes the app, and then no other test would run."""
        kits = sys.exit
        for way in ("sys.exit()", "exit()", "quit()"):
            self._gateway.apply([SetScript(_LOGIC, f"import sys\ndef update(time, dt):\n    {way}\n")])
            before = _layers()
            trial = self._gateway.try_program(_LOGIC)
            self.assertIn("SystemExit", trial.fault if trial else "", msg=way)
            self.assertEqual(_layers(), before, msg=way)
        self.assertIs(sys.exit, kits)
        for _ in range(3):
            await omni.kit.app.get_app().next_update_async()  # Kit closes in a later frame

    async def test_set_transform_undo_is_exact_and_redo_reapplies_it(self) -> None:
        """Undo removes the xformOps a transform added; redo applies the transform again.

        The prim is created without xformOps, whatever ``PrimCreationWithDefaultXformOps``
        says, so ``TransformPrimSRT`` creates them and its own undo would leave them
        authored.
        """
        bare = f"{_ROOT}/Bare"
        omni.kit.commands.execute(
            "CreatePrimWithDefaultXform",
            prim_type="Cube",
            prim_path=bare,
            select_new_prim=False,
            create_default_xform=False,
        )
        omni.kit.undo.clear_stack()
        before = self._scene()
        names = {attribute.name for attribute in self._gateway.describe_prim(bare).attributes}
        self.assertFalse({name for name in names if name.startswith("xformOp")}, names)

        self._gateway.apply([SetTransform(bare, translate=(1.0, 2.0, 3.0), scale=(2.0, 2.0, 2.0))])
        for _ in range(2):
            self.assertTrue(omni.kit.undo.undo())
            self.assertEqual(self._scene(), before)
            self.assertTrue(omni.kit.undo.redo())
            values = {item.name: item.value_repr for item in self._gateway.describe_prim(bare).attributes}
            self.assertEqual(values["xformOp:translate"], "[1, 2, 3]")
            self.assertEqual(values["xformOp:scale"], "[2, 2, 2]")
        self.assertTrue(omni.kit.undo.undo())
        self.assertEqual(self._scene(), before)

    async def test_a_rotation_is_xyz_whatever_the_order_of_the_rotate_op(self) -> None:
        """A camera with a ``rotateYXZ`` op, one Kit has moved before, and prims without a rotate op.

        For a camera without a rotate op, Kit's own default order is YXZ. Turned 90 degrees
        around X and then around Y, a prim has its x axis at -z, its y axis at x and its z
        axis at -y. The other order gives another rotation.
        """
        camera, moved, bare = f"{_ROOT}/Camera", f"{_ROOT}/MovedCamera", f"{_ROOT}/BareCamera"
        stage = cast("Any", omni.usd.get_context().get_stage())
        _add_yxz_camera(camera, (1.0, 2.0, 3.0))
        for path in (moved, bare):
            stage.DefinePrim(path, "Camera")
        self._gateway.apply([SetTransform(moved, translate=(1.0, 2.0, 3.0))])
        omni.kit.undo.clear_stack()
        before = self._scene()
        self.assertEqual(_rotate_ops(camera), ["xformOp:rotateYXZ"])
        self.assertEqual(_rotate_ops(moved), ["xformOp:rotateYXZ"])  # added by Kit's command
        self.assertEqual(_rotate_ops(bare), [])
        for path in (camera, moved, bare, _CUBE):
            ops_before = _rotate_ops(path)
            self._gateway.apply([SetTransform(path, rotate_xyz_deg=(90.0, 90.0, 0.0))])
            matrix = cast("Any", omni.usd.get_local_transform_matrix(stage.GetPrimAtPath(path)))
            for row, expected in enumerate(((0, 0, -1), (1, 0, 0), (0, -1, 0))):
                for column, value in enumerate(expected):
                    self.assertAlmostEqual(matrix[row][column], value, places=5, msg=f"{path} {matrix}")
            if ops_before:  # the prim keeps its rotate op
                self.assertEqual(_rotate_ops(path), ops_before, path)
            self.assertTrue(omni.kit.undo.undo())
            self.assertEqual(self._scene(), before, path)

    async def test_the_rotation_that_describe_prim_shows_can_be_sent_back(self) -> None:
        """A camera shows the angles of its ``rotateYXZ`` op and the XYZ ones ``SetTransform`` takes."""
        camera = f"{_ROOT}/Camera"
        prim = _add_yxz_camera(camera, (20.0, -50.0, 130.0))
        before = cast("Any", omni.usd.get_local_transform_matrix(prim))
        values = {item.name: item.value_repr for item in self._gateway.describe_prim(camera).attributes}
        own, _, as_xyz = values["xformOp:rotateYXZ"].partition(" (rotate_xyz_deg: ")
        self.assertEqual(own, "[20, -50, 130]")
        self.assertTrue(as_xyz, "no XYZ angles")
        x, y, z = cast("list[float]", json.loads(as_xyz.removesuffix(")")))

        self._gateway.apply([SetTransform(camera, rotate_xyz_deg=(x, y, z))])
        after = cast("Any", omni.usd.get_local_transform_matrix(prim))
        for row in range(4):
            for column in range(4):
                self.assertAlmostEqual(after[row][column], before[row][column], places=5, msg=f"{after}")

    async def test_failing_batch_leaves_stage_and_undo_stack_unchanged(self) -> None:
        """A batch that fails at op k is rolled back and leaves no undo or redo entry."""
        before = self._scene()
        ops: list[SceneOp] = [
            CreatePrim(f"{_ROOT}/Cone", "Cone"),
            SetAttribute(_CUBE, "size", 9.0),
            BindMaterial(_CUBE, _RED),
            SetTransform(_SPHERE, scale=(2.0, 2.0, 2.0)),
            DeletePrims((f"{_ROOT}/Missing",)),
        ]
        with self.assertRaises(SceneApplyError) as raised:
            self._gateway.apply(ops)
        self.assertEqual(raised.exception.failed_index, len(ops) - 1)
        self.assertTrue(raised.exception.rolled_back)
        self.assertEqual(self._scene(), before)
        self.assertEqual(len(_undo_stack()), 0)
        self.assertEqual(len(_redo_stack()), 0)

    async def test_a_move_that_makes_a_loop_is_refused(self) -> None:
        """With the USD of Kit 110.4, Kit would never answer again (``scene/usd_loops.py``)."""
        stage = cast("Any", omni.usd.get_context().get_stage())
        names = ("Lamp", "Mid", "Base", "Other")
        self._gateway.apply([CreatePrim(f"{_ROOT}/{name}", "Xform") for name in names])
        for name, base in (("Lamp", "Mid"), ("Mid", "Base"), ("Other", "Lamp")):
            stage.GetPrimAtPath(f"{_ROOT}/{name}").GetSpecializes().AddSpecialize(f"{_ROOT}/{base}")
        before, entries = self._scene(), len(_undo_stack())
        with self.assertRaises(SceneApplyError) as raised:
            self._gateway.apply([MovePrim(f"{_ROOT}/Base", f"{_ROOT}/Lamp/Base")])
        reason = f"cannot move {_ROOT}/Base: {_ROOT}/Lamp would reference itself"
        self.assertEqual(raised.exception.reason, reason)
        self.assertEqual(self._scene(), before)
        self.assertEqual(len(_undo_stack()), entries)

    async def test_command_returning_false_raises(self) -> None:
        """``(False, None)`` from ``omni.kit.commands.execute`` fails the batch and rolls back."""
        before = self._scene()
        real_execute = omni.kit.commands.execute

        def execute(name: str, **kwargs: object) -> object:
            if name == "BindMaterial":
                return (False, None)
            return real_execute(name, **kwargs)

        with (
            mock.patch.object(omni.kit.commands, "execute", side_effect=execute),
            self.assertRaises(SceneApplyError) as raised,
        ):
            self._gateway.apply([CreatePrim(f"{_ROOT}/Cone", "Cone"), BindMaterial(_CUBE, _RED)])
        self.assertEqual(raised.exception.failed_index, 1)
        self.assertTrue(raised.exception.rolled_back)
        self.assertEqual(self._scene(), before)
        self.assertEqual(len(_undo_stack()), 0)

    async def test_a_full_undo_stack_changes_neither_edits_nor_rollbacks(self) -> None:
        """Kit 110.4 keeps a number of undo entries and drops the oldest. Edits do not depend on it."""
        limit = cast("int | None", carb.settings.get_settings().get(_UNDO_LIMIT_SETTING)) or 0
        if limit <= 0:
            self.skipTest("this Kit version does not limit the undo stack")
        omni.kit.commands.register(LMChatTestNothingCommand)
        try:
            for _ in range(limit + 1):
                omni.kit.commands.execute("LMChatTestNothing")
        finally:
            omni.kit.commands.unregister(LMChatTestNothingCommand)
        self.assertLessEqual(len(_undo_stack()), limit)
        before = self._scene()
        cone = CreatePrim(f"{_ROOT}/Cone", "Cone")

        with self.assertRaises(SceneApplyError) as raised:
            self._gateway.apply([cone, DeletePrims((f"{_ROOT}/Missing",))])
        self.assertTrue(raised.exception.rolled_back)
        self.assertEqual(self._scene(), before)

        with omni.kit.undo.group(), self.assertRaises(RuntimeError):
            self._gateway.apply([cone])
        self.assertEqual(self._scene(), before)

        self.assertEqual(self._gateway.apply([cone]).created_paths, (cone.path,))
        omni.kit.undo.undo()
        self.assertEqual(self._scene(), before)

    async def test_a_kit_without_undo_groups_can_read_but_not_edit(self) -> None:
        """An edit that could not be undone is refused, and nothing changes."""
        before = self._scene()
        with mock.patch.object(undo, "kit_undo", None), self.assertRaises(SceneUnsupportedError) as raised:
            self._gateway.apply([CreatePrim(f"{_ROOT}/Cone", "Cone")])
        self.assertIn("omni.kit.undo", str(cast("object", raised.exception)))
        self.assertEqual(self._scene(), before)

    async def test_a_command_that_kit_lacks_is_named(self) -> None:
        """Only the op that needs it fails, and the reason names the command."""
        real_execute, real_class = omni.kit.commands.execute, omni.kit.commands.get_command_class

        def execute(name: str, **kwargs: object) -> object:
            return (False, None) if name == "GroupPrims" else real_execute(name, **kwargs)

        def command_class(name: str) -> object:
            return None if name == "GroupPrims" else real_class(name)

        with (
            mock.patch.object(omni.kit.commands, "execute", side_effect=execute),
            mock.patch.object(omni.kit.commands, "get_command_class", side_effect=command_class),
            self.assertRaises(SceneApplyError) as raised,
        ):
            self._gateway.apply([CreatePrim(f"{_ROOT}/Cone", "Cone"), GroupPrims((_CUBE, _SPHERE))])
        self.assertEqual(raised.exception.failed_index, 1)
        self.assertTrue(raised.exception.rolled_back)
        self.assertIn("no command GroupPrims", raised.exception.reason)

    async def test_empty_batch_does_not_touch_the_undo_stack(self) -> None:
        """``apply([])`` is a no-op."""
        self.assertEqual(self._gateway.apply([]), ApplyResult(applied=0))
        self.assertEqual(len(_undo_stack()), 0)

    async def test_snapshot_includes_the_selection(self) -> None:
        """The snapshot reports the ``omni.usd`` selection."""
        omni.usd.get_context().get_selection().set_selected_prim_paths([_CUBE], False)
        snapshot = self._gateway.snapshot(SnapshotLimits(root=_ROOT))
        self.assertEqual(snapshot.selection, (_CUBE,))
        self.assertEqual(snapshot.prims[0].path, _ROOT)

    async def test_apply_refuses_to_nest_in_an_open_undo_group(self) -> None:
        """Inside someone else's undo group a failure could not be rolled back alone."""
        with omni.kit.undo.group(), self.assertRaises(RuntimeError):
            self._gateway.apply([CreatePrim(f"{_ROOT}/Cone", "Cone")])

    async def test_atomic_undo_group_undoes_its_body_on_error(self) -> None:
        """Commands run inside a failing ``atomic_undo_group`` are undone and the error propagates."""
        before = self._scene()
        with self.assertRaises(KeyError), atomic_undo_group():
            omni.kit.commands.execute(
                "CreatePrimWithDefaultXform",
                prim_type="Cone",
                prim_path=f"{_ROOT}/Cone",
                select_new_prim=False,
            )
            raise KeyError("boom")
        self.assertEqual(self._scene(), before)
        self.assertEqual(len(_undo_stack()), 0)


_LAYER_TEXT = """#usda 1.0
(
    defaultPrim = "Asset"
)

def Xform "Asset"
{
    def Shader "Shader"
    {
        uniform asset info:mdl:sourceAsset = @OmniPBR.mdl@
    }
}
"""
# No variant is selected, so Kit never opens these references itself.
_NETWORK_LAYER_TEXT = """#usda 1.0
(
    defaultPrim = "Asset"
)

def Xform "Asset" (
    prepend variantSets = "lod"
)
{
    variantSet "lod" = {
        "off" (
            prepend references = [
                @omniverse://host.invalid/a.usd@,
                @https://host.invalid/a.usd@,
                @//host.invalid/share/a.usd@
            ]
        ) {
        }
    }
}
"""
# The real clock must not stop these audits on a loaded machine.
_LIMITS = AssetAuditLimits(time_budget_s=3600.0)


class TestKitSceneGatewayLayers(omni.kit.test.AsyncTestCase):
    """``audit_missing_assets`` and ``layer_stack`` on a Kit stage, with Kit's asset resolver."""

    async def setUp(self) -> None:
        """Open a new stage with two prims and make a folder with one layer file."""
        await omni.usd.get_context().new_stage_async()
        self._gateway = KitSceneGateway()
        self._gateway.apply(
            (CreatePrim(_ROOT, "Xform"), CreatePrim(_CUBE, "Cube"), CreatePrim(_SPHERE, "Sphere"))
        )
        omni.kit.undo.clear_stack()
        self._folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        folder = Path(self._folder.name)
        (folder / "exists.usda").write_text(_LAYER_TEXT, encoding="utf-8")
        self._exists = (folder / "exists.usda").as_posix()
        self._missing = (folder / "missing.usda").as_posix()
        self._stage = cast("Any", omni.usd.get_context().get_stage())  # a pxr Usd.Stage
        self._root = str(self._stage.GetRootLayer().identifier)

    async def tearDown(self) -> None:
        """Close the stage, then delete the folder."""
        omni.kit.undo.clear_stack()
        await omni.usd.get_context().close_stage_async()
        self._folder.cleanup()

    async def test_audit_reports_what_kit_cannot_resolve(self) -> None:
        """A missing sublayer and reference are reported with their spec; an existing file is not."""
        self._stage.GetPrimAtPath(_CUBE).GetReferences().AddReference(self._exists)
        self._stage.GetPrimAtPath(_SPHERE).GetReferences().AddReference(self._missing)
        self._stage.GetRootLayer().subLayerPaths.append(self._missing)

        report = self._gateway.audit_missing_assets(_LIMITS)

        self.assertIn(
            MissingAsset(AssetRefKind.REFERENCE, self._missing, self._root, _SPHERE), report.missing
        )
        self.assertIn(MissingAsset(AssetRefKind.SUBLAYER, self._missing, self._root), report.missing)
        self.assertNotIn(self._exists, [entry.asset_path for entry in report.missing])
        self.assertFalse(report.truncated)
        # Kit's own material module is counted, not reported as a missing file.
        self.assertNotIn("OmniPBR.mdl", [entry.asset_path for entry in report.missing])
        self.assertEqual(report.modules_skipped, 1)

    async def test_audit_never_looks_up_a_network_path(self) -> None:
        """Network paths in an unselected variant are counted, and never reach Kit's resolver."""
        layer = Path(self._folder.name) / "network.usda"
        layer.write_text(_NETWORK_LAYER_TEXT, encoding="utf-8")
        self._stage.GetPrimAtPath(_CUBE).GetReferences().AddReference(layer.as_posix())

        with mock.patch.object(usd_read, "_resolves", return_value=True) as look_up:
            report = self._gateway.audit_missing_assets(_LIMITS)

        # Only the reference to network.usda itself is looked up.
        self.assertEqual([call.args[1] for call in look_up.call_args_list], [layer.as_posix()])
        self.assertEqual(report.network_unchecked, 3)
        self.assertEqual(report.missing, ())
        self.assertFalse(report.complete)

    async def test_without_the_search_folders_nothing_is_looked_up(self) -> None:
        """A bare path could lead to a server, so the tools that look files up say why they cannot."""
        with mock.patch.object(scene_gateway, "omni_client", None):
            for look_up in (lambda: self._gateway.audit_missing_assets(_LIMITS), self._gateway.layer_stack):
                with self.assertRaises(SceneUnsupportedError) as raised:
                    look_up()
                self.assertIn("omni.client", str(cast("object", raised.exception)))
            self.assertEqual(self._gateway.describe_prim(_CUBE).path, _CUBE)

    async def test_audit_stops_at_a_work_bound(self) -> None:
        """The audit stops inside a layer once it has read ``max_specs`` specs."""
        report = self._gateway.audit_missing_assets(replace(_LIMITS, max_specs=1))
        self.assertIs(report.stopped, AuditStop.MAX_SPECS)
        self.assertEqual(report.specs_checked, 1)

    async def test_layer_stack_flags_and_edit_target(self) -> None:
        """Session first, then the root (the edit target) with a muted and a missing sublayer."""
        root_layer = self._stage.GetRootLayer()
        root_layer.subLayerPaths.append(self._exists)
        root_layer.subLayerPaths.append(self._missing)
        self._stage.MuteLayer(self._exists)

        report = self._gateway.layer_stack()

        self.assertEqual(report.edit_target, self._root)
        self.assertTrue(report.layers[0].session)
        main = [layer for layer in report.layers if not layer.session]
        root = main[0]
        self.assertEqual(root.identifier, self._root)
        self.assertEqual((root.depth, root.anonymous, root.edit_target), (0, True, True))
        # Kit's resolver may spell file identifiers its own way, so match the sublayers by flags.
        self.assertEqual(
            [(layer.depth, layer.muted, layer.missing) for layer in main[1:]],
            [(1, True, False), (1, False, True)],
        )
