# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``SceneGateway`` for the stage of a Kit ``UsdContext``.

Reads delegate to ``scene.usd_read``. Writes run Kit commands inside
``kit.undo.atomic_undo_group``; a command returning ``(False, _)`` is a failure.
Owner: work piece (b), scene.

Op to command (signatures from Kit SDK ``exts/omni.usd/omni/usd/commands/usd_commands.py``):

====================  ==================================================================
``CreatePrim``        ``CreatePrimWithDefaultXform(prim_type, prim_path, select_new_prim=False)``
``DeletePrims``       ``DeletePrims(paths)``
``SetTransform``      ``TransformPrimSRT(path, new_translation, new_rotation_euler, new_scale,
                      new_rotation_order)``, after ``LMChatReserveTransformSpecs(path)`` (see below)
``SetAttribute``      ``ChangeProperty(prop_path, value, prev=None)``
``BindMaterial``      ``BindMaterial(prim_path, material_path)``
``GroupPrims``        ``GroupPrims(prim_paths)``
``MovePrim``          ``MovePrim(path_from, path_to)``
``Animate``,          ``LMChatAuthor(op)`` (see below)
``SetPhysics``,
``AddJoint``,
``React``,
``SetScript``
====================  ==================================================================

Every command also gets this gateway's context (``context_name``, ``usd_context_name``
or ``stage_or_context``, as each command names it). Around each command:

- ``scene.usd_read.validate_op`` runs first. Several commands do not fail on a bad
  argument: ``GroupPrims`` skips missing prims, ``MovePrim`` picks a free path when
  ``path_to`` is taken, ``BindMaterial`` with a missing material unbinds.
- Then the command runs. ``(False, _)``, an exception, a ``do()`` that returned False
  (``ChangeProperty`` does when the layer is not local) and a command that left no undo
  entry all fail the batch. So does a command that this Kit version does not have, and the
  reason says so.
- Then ``scene.usd_read.verify_op`` checks the effect on the stage.

``SetAttribute`` passes ``prev=None`` on purpose. ``ChangeProperty`` records the
property spec with ``UsdEditTargetUndo`` and its undo restores that spec exactly; a
non-None ``prev`` is then written on top, which would author an opinion where there
was none.

``SetTransform`` rotation is Euler XYZ in degrees. ``TransformPrimSRT`` writes the angles
it gets into the prim's rotate op as they are, whatever its order, so it gets the same
rotation in that order (``scene.usd_values.kit_rotation``). Cameras often have another
order: Kit adds a ``rotateYXZ`` op to a camera without one when it first moves or turns
it, or at creation when ``PrimCreationWithDefaultXformOps`` (see below) is on.

``SetTransform`` also runs ``LMChatReserveTransformSpecs`` right before
``TransformPrimSRT``. When the prim has no xformOps yet (Kit creates prims without them
when ``/persistent/app/primCreation/PrimCreationWithDefaultXformOps`` is off, and many
loaded assets have none), ``TransformPrimSRT`` adds them, and its ``undo()`` only
restores the resolved transform: the new xformOps and ``xformOpOrder`` stay authored
(see the comment in its ``undo()``). The reserve command snapshots the specs the
transform may author (``scene.usd_read.transform_spec_paths``) with
``omni.kit.usd_undo.UsdLayerUndo``; undo runs in reverse order, so it restores them
exactly after ``TransformPrimSRT.undo()``. Undo and rollback then leave the layers as
they were.

``LMChatAuthor`` writes the operations that make a scene move. Kit has commands for some of them, in
extensions that not every version or app has, and with an undo that leaves values behind. So this one
writes with the USD API (``scene.usd_motion.plan_motion``), after it kept what is in every place that it may
change, and its undo puts exactly that back (``scene.usd_author.Authored``). What it writes is standard USD
that Kit, PhysX and the timeline follow, as when a scene file has it.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from typing import Protocol, cast

import omni.kit.commands
import omni.usd
from omni.kit.usd_undo import UsdLayerUndo

from ..domain.errors import SceneApplyError, SceneError, SceneUnavailableError, SceneUnsupportedError
from ..domain.scene import (
    AddJoint,
    Animate,
    ApplyResult,
    AssetAuditLimits,
    BindMaterial,
    CreatePrim,
    DeletePrims,
    GroupPrims,
    LayerStackReport,
    MissingAssetsReport,
    MotionOp,
    MovePrim,
    PrimDetail,
    PrimQuery,
    ProgramTrial,
    React,
    SceneOp,
    SceneSnapshot,
    SetAttribute,
    SetLength,
    SetPhysics,
    SetScript,
    SetTransform,
    SnapshotLimits,
    ValuesBefore,
)
from ..domain.values import Vec3
from ..scene import usd_read
from ..scene.gateway import SceneGateway
from ..scene.scene_player import try_program
from ..scene.usd_author import Authored
from ..scene.usd_before import values_before
from ..scene.usd_motion import motion_report, plan_motion
from ..scene.usd_values import coerce_attribute_value, kit_rotation, to_vec3d
from ._playback import EXIT_NAMES, contained_exit
from .undo import AtomicUndoGroup, last_undo_entry

try:
    import omni.client as omni_client
except ImportError:
    omni_client = None

_LOGGER = logging.getLogger(__name__)
_GROUP_NAME = "Group"
RESERVE_TRANSFORM_SPECS = "LMChatReserveTransformSpecs"
AUTHOR = "LMChatAuthor"


class _LayerUndo(Protocol):
    """The part of ``omni.kit.usd_undo.UsdLayerUndo`` used here (omni has no stubs)."""

    def reserve(self, path: str) -> None:
        """Snapshot the spec at ``path`` (or record that there is none)."""
        ...

    def undo(self) -> None:
        """Put every reserved spec back as it was."""
        ...


class LMChatReserveTransformSpecsCommand(omni.kit.commands.Command):
    """Snapshot of the specs a transform of one prim may author; ``undo`` restores it.

    ``do`` changes nothing on the stage. Registered as ``LMChatReserveTransformSpecs``.
    """

    def __init__(self, path: str, usd_context_name: str = "") -> None:
        self._path = path
        self._usd_context_name = usd_context_name
        self._reserved: list[_LayerUndo] = []

    def do(self) -> None:
        """Snapshot the specs (again, on redo)."""
        stage = cast("object", omni.usd.get_context(self._usd_context_name).get_stage())
        reserved: list[_LayerUndo] = []
        for layer, spec_paths in usd_read.transform_spec_paths(stage, self._path):
            layer_undo = cast("_LayerUndo", UsdLayerUndo(layer))
            for spec_path in spec_paths:
                layer_undo.reserve(spec_path)
            reserved.append(layer_undo)
        self._reserved = reserved

    def undo(self) -> None:
        """Restore every snapshotted spec; remove specs that did not exist."""
        for layer_undo in reversed(self._reserved):
            layer_undo.undo()


class LMChatAuthorCommand(omni.kit.commands.Command):
    """Writes one operation that makes the scene move; ``undo`` puts back exactly what was there.

    ``do`` returns what it wrote. Its ``fault`` says why it could not, because Kit only logs what a command
    raises. Registered as ``LMChatAuthor``.
    """

    def __init__(self, op: MotionOp | SetScript, usd_context_name: str = "") -> None:
        self._op = op
        self._usd_context_name = usd_context_name
        self._authored: Authored | None = None

    def do(self) -> Authored:
        """Write it (again, on redo)."""
        stage = cast("object", omni.usd.get_context(self._usd_context_name).get_stage())
        self._authored = Authored(stage, plan_motion(stage, self._op))
        return self._authored

    def undo(self) -> None:
        """Put back what was there before."""
        if self._authored is not None and not self._authored.fault:
            self._authored.undo()


_COMMANDS: dict[str, type[omni.kit.commands.Command]] = {
    RESERVE_TRANSFORM_SPECS: LMChatReserveTransformSpecsCommand,
    AUTHOR: LMChatAuthorCommand,
}


def register_commands() -> None:
    """Register this module's Kit commands. Idempotent; the gateway calls it on use."""
    for name, command in _COMMANDS.items():
        if omni.kit.commands.get_command_class(name) is not command:
            omni.kit.commands.register(command)


def unregister_commands() -> None:
    """Unregister this module's Kit commands (extension shutdown)."""
    for command in _COMMANDS.values():
        omni.kit.commands.unregister(command)


class _OpFailedError(Exception):
    """Internal: carries the failing op's index and reason out of the undo group."""

    def __init__(self, index: int, reason: str) -> None:
        super().__init__(reason)
        self.index = index
        self.reason = reason


def _search_paths() -> list[str]:
    """The folders Kit's asset resolver searches for bare paths; some may be on a server.

    Raises:
        SceneUnsupportedError: this Kit version does not say. A bare path could then lead to
            another machine, so nothing may be looked up.
    """
    find = getattr(omni_client, "get_default_search_paths", None)
    if find is None:
        raise SceneUnsupportedError(
            "this version of Omniverse Kit does not tell LM Chat which folders it searches for files "
            "(omni.client), so this check could contact another machine. The other tools work"
        )
    return [str(path) for path in cast("list[object]", find())]


class KitSceneGateway(SceneGateway):
    """Kit adapter. Main thread only."""

    def __init__(self, usd_context_name: str = "") -> None:
        self._context_name = usd_context_name
        self._context = omni.usd.get_context(usd_context_name)
        self._unrecorded = False

    def stage_key(self) -> object:
        """See ``SceneGateway.stage_key``. It is the id in ``Usd.StageCache``, which is never reused."""
        if cast("object", self._context.get_stage()) is None:
            return None
        return cast("object", self._context.get_stage_id())

    def snapshot(self, limits: SnapshotLimits) -> SceneSnapshot:
        """See ``SceneGateway.snapshot``. Includes the Kit selection."""
        stage = self._stage()
        selected = cast("list[str]", self._context.get_selection().get_selected_prim_paths())
        return usd_read.build_snapshot(stage, limits, tuple(str(path) for path in selected))

    def describe_prim(self, path: str) -> PrimDetail:
        """See ``SceneGateway.describe_prim``."""
        return usd_read.describe_prim(self._stage(), path)

    def find_prims(self, query: PrimQuery) -> tuple[str, ...]:
        """See ``SceneGateway.find_prims``."""
        return usd_read.find_prims(self._stage(), query)

    def audit_missing_assets(self, limits: AssetAuditLimits) -> MissingAssetsReport:
        """See ``SceneGateway.audit_missing_assets``. Paths resolve with Kit's resolver."""
        return usd_read.audit_missing_assets(self._stage(), limits, search_paths=_search_paths())

    def layer_stack(self) -> LayerStackReport:
        """See ``SceneGateway.layer_stack``."""
        return usd_read.layer_stack(self._stage(), search_paths=_search_paths())

    def values_before(self, ops: Sequence[SceneOp]) -> tuple[ValuesBefore, ...]:
        """See ``SceneGateway.values_before``. The values are those of the USD stage."""
        return values_before(self._stage(), ops)

    def apply(self, ops: Sequence[SceneOp]) -> ApplyResult:
        """See ``SceneGateway.apply``.

        Raises:
            RuntimeError: called off the main thread, or inside an open undo group.
            SceneUnsupportedError: this Kit version has no undo groups; nothing was changed.
        """
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("KitSceneGateway.apply must run on the main thread")
        stage = self._stage()
        if not ops:
            return ApplyResult(applied=0)
        register_commands()
        group = AtomicUndoGroup()
        created: list[str] = []
        self._unrecorded = False
        try:
            with group:
                for index, op in enumerate(ops):
                    created_path = self._apply_checked(stage, index, op)
                    if created_path is not None:
                        created.append(created_path)
        except _OpFailedError as failure:
            rolled_back = bool(group.rolled_back) and not self._unrecorded
            error = SceneApplyError(failure.index, failure.reason, rolled_back=rolled_back)
            raise error from failure.__cause__
        motion, warnings = motion_report(stage, ops)
        return ApplyResult(
            applied=len(ops),
            created_paths=usd_read.existing_prims(stage, created),
            motion=motion,
            motion_warnings=warnings,
        )

    def try_program(self, path: str) -> ProgramTrial | None:
        """See ``SceneGateway.try_program``. It runs in the Kit process, before the next frame is drawn."""
        try:
            with contained_exit():
                return try_program(self._stage(), path, names={"omni": omni, **EXIT_NAMES})
        except SystemExit:
            return ProgramTrial("SystemExit: a program must not end itself. Let update return instead")

    def _stage(self) -> object:
        """Return the context's ``Usd.Stage``; typed ``object`` because kit/ does not import pxr."""
        stage = cast("object", self._context.get_stage())
        if stage is None:
            raise SceneUnavailableError(f"no stage is open in UsdContext {self._context_name!r}")
        return stage

    def _apply_checked(self, stage: object, index: int, op: SceneOp) -> str | None:
        try:
            usd_read.validate_op(stage, op)
            created_path = self._run_command(stage, op)
            usd_read.verify_op(stage, op, created_path)
        except (SceneError, ValueError) as error:
            raise _OpFailedError(index, str(error)) from error
        except Exception as error:
            _LOGGER.warning("scene op #%d raised unexpectedly", index, exc_info=True)
            raise _OpFailedError(index, f"{type(error).__name__}: {error}") from error
        return created_path

    def _run_command(self, stage: object, op: SceneOp) -> str | None:
        context = self._context_name
        new_path: str | None = None
        match op:
            case CreatePrim(path=path, prim_type=prim_type):
                self._execute(
                    "CreatePrimWithDefaultXform",
                    prim_type=prim_type,
                    prim_path=path,
                    select_new_prim=False,
                    context_name=context,
                )
                new_path = path
            case DeletePrims(paths=paths):
                self._execute("DeletePrims", paths=list(paths), context_name=context)
            case SetTransform(path=path, translate=translate, rotate_xyz_deg=rotate, scale=scale):
                angles, order = cast("tuple[object, object]", kit_rotation(stage, path, rotate))
                self._execute(RESERVE_TRANSFORM_SPECS, path=path, usd_context_name=context)
                self._execute(
                    "TransformPrimSRT",
                    path=path,
                    new_translation=_vec3d_or_none(translate),
                    new_rotation_euler=angles,
                    new_rotation_order=order,
                    new_scale=_vec3d_or_none(scale),
                    usd_context_name=context,
                )
            case SetAttribute(path=path, name=name, value=value):
                self._execute(
                    "ChangeProperty",
                    prop_path=f"{path}.{name}",
                    value=coerce_attribute_value(stage, path, name, value),
                    prev=None,
                    usd_context_name=context,
                )
            case BindMaterial(path=path, material_path=material_path):
                self._execute(
                    "BindMaterial", prim_path=path, material_path=material_path, context_name=context
                )
            case GroupPrims(paths=paths):
                # GroupPrimsCommand.do() returns nothing; it names the group with this call.
                parent = usd_read.group_parent_path(paths).rstrip("/")
                free_path = omni.usd.get_stage_next_free_path(stage, f"{parent}/{_GROUP_NAME}", False)
                self._execute("GroupPrims", prim_paths=list(paths), context_name=context)
                new_path = str(cast("object", free_path))
            case MovePrim(path=path, new_path=target):
                self._execute("MovePrim", path_from=path, path_to=target, stage_or_context=context)
                new_path = target
            case Animate() | SetPhysics() | AddJoint() | React() | SetLength() | SetScript():
                plan_motion(stage, op)  # first here: Kit only logs what a command raises
                authored = cast("Authored", self._execute(AUTHOR, op=op, usd_context_name=context))
                if authored.fault:
                    raise ValueError(authored.fault)
                new_path = authored.created
        return new_path

    def _execute(self, name: str, **kwargs: object) -> object:
        last_before = last_undo_entry()
        success, result = cast("tuple[bool, object]", omni.kit.commands.execute(name, **kwargs))
        if not success:
            if omni.kit.commands.get_command_class(name) is None:
                raise ValueError(f"this version of Omniverse Kit has no command {name}")
            raise ValueError(f"Kit command {name} failed")
        if result is False:
            raise ValueError(f"Kit command {name} reported failure")
        if last_undo_entry() is last_before:
            self._unrecorded = True
            raise ValueError(f"Kit command {name} left no undo entry; is undo disabled?")
        return result


def _vec3d_or_none(value: Vec3 | None) -> object:
    """Return ``value`` as a ``Gf.Vec3d``, or None to keep the prim's current value."""
    if value is None:
        return None
    return cast("object", to_vec3d(value))
