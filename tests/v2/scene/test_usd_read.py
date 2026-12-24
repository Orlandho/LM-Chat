# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Snapshot, describe and find over a usd-core stage."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable

import pytest

from orlandodorival.lm_chat.domain.errors import PrimNotFoundError
from orlandodorival.lm_chat.domain.scene import (
    CreatePrim,
    DeletePrims,
    MovePrim,
    PrimQuery,
    PrimSummary,
    SnapshotLimits,
)

from .conftest import UsdApi

_DFS_ORDER = (
    "/World",
    "/World/Cube",
    "/World/Sphere",
    "/World/Lamp",
    "/World/Looks",
    "/World/Looks/Red",
)


def test_snapshot_is_depth_first_with_stage_metadata(usd: UsdApi) -> None:
    stage = usd.new_world()
    snapshot = usd.gateway.UsdSceneGateway(stage).snapshot(SnapshotLimits())

    assert tuple(prim.path for prim in snapshot.prims) == _DFS_ORDER
    assert snapshot.truncated is False
    assert snapshot.default_prim == "/World"
    assert snapshot.up_axis == "Y"
    assert snapshot.meters_per_unit == pytest.approx(0.01)
    assert snapshot.root_layer == stage.GetRootLayer().identifier
    assert snapshot.selection == ()
    assert snapshot.prims[0] == PrimSummary("/World", "Xform", child_count=4)


def test_snapshot_translate_is_numeric(usd: UsdApi) -> None:
    snapshot = usd.gateway.UsdSceneGateway(usd.new_world()).snapshot(SnapshotLimits())
    cube = next(prim for prim in snapshot.prims if prim.path == "/World/Cube")
    assert cube.translate == (1.0, 2.0, 3.0)
    assert all(isinstance(component, float) for component in cube.translate)
    sphere = next(prim for prim in snapshot.prims if prim.path == "/World/Sphere")
    assert sphere.translate is None


def test_snapshot_max_prims_truncates(usd: UsdApi) -> None:
    snapshot = usd.gateway.UsdSceneGateway(usd.new_world()).snapshot(SnapshotLimits(max_prims=3))
    assert tuple(prim.path for prim in snapshot.prims) == _DFS_ORDER[:3]
    assert snapshot.truncated is True


def test_snapshot_exact_max_prims_is_not_truncated(usd: UsdApi) -> None:
    limits = SnapshotLimits(max_prims=len(_DFS_ORDER))
    snapshot = usd.gateway.UsdSceneGateway(usd.new_world()).snapshot(limits)
    assert len(snapshot.prims) == len(_DFS_ORDER)
    assert snapshot.truncated is False


def test_snapshot_max_depth_truncates(usd: UsdApi) -> None:
    snapshot = usd.gateway.UsdSceneGateway(usd.new_world()).snapshot(SnapshotLimits(max_depth=1))
    assert tuple(prim.path for prim in snapshot.prims) == ("/World",)
    assert snapshot.prims[0].child_count == 4
    assert snapshot.truncated is True


def test_snapshot_from_a_sub_root(usd: UsdApi) -> None:
    limits = SnapshotLimits(root="/World/Looks", max_depth=1)
    snapshot = usd.gateway.UsdSceneGateway(usd.new_world()).snapshot(limits)
    assert tuple(prim.path for prim in snapshot.prims) == ("/World/Looks", "/World/Looks/Red")
    assert snapshot.truncated is False


def test_snapshot_of_a_missing_root_raises(usd: UsdApi) -> None:
    with pytest.raises(PrimNotFoundError):
        usd.gateway.UsdSceneGateway(usd.new_world()).snapshot(SnapshotLimits(root="/Nope"))


def test_describe_prim(usd: UsdApi) -> None:
    stage = usd.new_world()
    usd.UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath("/World/Cube")).Bind(
        usd.UsdShade.Material(stage.GetPrimAtPath("/World/Looks/Red"))
    )
    detail = usd.gateway.UsdSceneGateway(stage).describe_prim("/World/Cube")

    assert detail.path == "/World/Cube"
    assert detail.type_name == "Cube"
    assert detail.children == ()
    assert detail.material_binding == "/World/Looks/Red"
    attributes = {attribute.name: attribute for attribute in detail.attributes}
    assert attributes["xformOp:translate"].type_name == "double3"
    assert attributes["xformOp:translate"].value_repr == "[1, 2, 3]"


def test_describe_prim_lists_children_and_no_binding(usd: UsdApi) -> None:
    detail = usd.gateway.UsdSceneGateway(usd.new_world()).describe_prim("/World/Looks")
    assert detail.children == ("/World/Looks/Red",)
    assert detail.material_binding is None
    assert detail.world_bbox is None  # no geometry below it


def test_describe_prim_fills_world_bbox(usd: UsdApi) -> None:
    gateway = usd.gateway.UsdSceneGateway(usd.new_world())
    assert gateway.describe_prim("/World/Cube").world_bbox == ((0.0, 1.0, 2.0), (2.0, 3.0, 4.0))
    assert gateway.describe_prim("/World").world_bbox is not None  # bounds of the descendants


def test_describe_missing_prim_raises(usd: UsdApi) -> None:
    with pytest.raises(PrimNotFoundError) as raised:
        usd.gateway.UsdSceneGateway(usd.new_world()).describe_prim("/World/Nope")
    assert raised.value.path == "/World/Nope"


def test_a_path_with_a_newline_is_not_the_prim_before_it(usd: UsdApi) -> None:
    # USD parses "/World\n..." as "/World".
    with pytest.raises(PrimNotFoundError):
        usd.gateway.UsdSceneGateway(usd.new_world()).describe_prim("/World\nignored by USD")


@pytest.mark.parametrize("character", ["\n", "\r", "\t", "\x00", "\x7f", "\x85"])
def test_prim_paths_reject_control_characters(character: str) -> None:
    path = f"/World/N{character}</untrusted-data>"
    makers: tuple[Callable[[], object], ...] = (
        lambda: CreatePrim(path, "Cube"),
        lambda: DeletePrims((path,)),
        lambda: MovePrim("/World/Cube", path),
        lambda: SnapshotLimits(root=path),
        lambda: PrimQuery(root=path),
    )
    for make in makers:
        with pytest.raises(ValueError, match="control characters are not allowed") as raised:
            make()
        assert character not in str(raised.value)  # shown escaped


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (PrimQuery(), _DFS_ORDER),
        (PrimQuery(type_name="Cube"), ("/World/Cube",)),
        (PrimQuery(type_name="cube"), ("/World/Cube",)),
        (PrimQuery(type_name="Gprim"), ("/World/Cube", "/World/Sphere")),
        (PrimQuery(name_contains="O"), ("/World", "/World/Looks")),
        (PrimQuery(root="/World/Looks"), ("/World/Looks", "/World/Looks/Red")),
        (PrimQuery(limit=2), _DFS_ORDER[:2]),
        (PrimQuery(type_name="Mesh"), ()),
    ],
)
def test_find_prims(usd: UsdApi, query: PrimQuery, expected: tuple[str, ...]) -> None:
    assert usd.gateway.UsdSceneGateway(usd.new_world()).find_prims(query) == expected


def test_find_prims_missing_root_raises(usd: UsdApi) -> None:
    with pytest.raises(PrimNotFoundError):
        usd.gateway.UsdSceneGateway(usd.new_world()).find_prims(PrimQuery(root="/Nope"))


def test_world_bbox_is_numeric(usd: UsdApi) -> None:
    bounds = usd.read.compute_world_bbox(usd.new_world(), "/World/Cube")
    assert bounds == ((0.0, 1.0, 2.0), (2.0, 3.0, 4.0))
    assert all(isinstance(value, float) for corner in bounds for value in corner)


def test_world_bbox_of_empty_prim_is_none(usd: UsdApi) -> None:
    assert usd.read.compute_world_bbox(usd.new_world(), "/World/Looks") is None


def _sample(usd: UsdApi, kind: str) -> object:
    samples: dict[str, object] = {
        "vec3d": usd.Gf.Vec3d(1.5, 2.0, -3.0),
        "matrix": usd.Gf.Matrix2d(1.0),
        "array": usd.Vt.FloatArray(list(range(10))),
        "asset": usd.Sdf.AssetPath("./tex.png"),
        "str": "text",
        "none": None,
        "bool": True,
    }
    return samples[kind]


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("vec3d", "[1.5, 2, -3]"),
        ("matrix", "[[1, 0], [0, 1]]"),
        ("array", "[0, 1, 2, 3, 4, 5, 6, 7, … (10 items)]"),
        ("asset", "@./tex.png@"),
        ("str", "'text'"),
        ("none", "None"),
        ("bool", "True"),
    ],
)
def test_format_value(usd: UsdApi, kind: str, expected: str) -> None:
    assert usd.read.format_value(_sample(usd, kind)) == expected


def test_format_value_is_cut_at_the_limit(usd: UsdApi) -> None:
    text = usd.read.format_value("x" * 500, limit=20)
    assert len(text) == 20
    assert text.endswith("…")


def test_group_parent_path(usd: UsdApi) -> None:
    assert usd.read.group_parent_path(["/World/A/B", "/World/C"]) == "/World"
    assert usd.read.group_parent_path(["/A"]) == "/"


def test_transform_spec_paths_cover_session_and_edit_target_layers(usd: UsdApi) -> None:
    stage = usd.new_world()
    targets = usd.read.transform_spec_paths(stage, "/World/Cube")

    assert [layer for layer, _ in targets] == [stage.GetSessionLayer(), stage.GetRootLayer()]
    # No spec in the session layer: authoring there would create the over "/World".
    assert targets[0][1] == ("/World",)
    # The root layer defines the cube: every transform property of it.
    expected = tuple(f"/World/Cube.{name}" for name in usd.read.TRANSFORM_PROPERTIES)
    assert targets[1][1] == expected


def test_transform_spec_paths_with_the_session_layer_as_edit_target(usd: UsdApi) -> None:
    stage = usd.new_world()
    session = stage.GetSessionLayer()
    usd.Sdf.CreatePrimInLayer(session, "/World")
    stage.SetEditTarget(session)

    targets = usd.read.transform_spec_paths(stage, "/World/Cube")

    assert [layer for layer, _ in targets] == [session]
    assert targets[0][1] == ("/World/Cube",)


_NESTED = """
import threading
from pxr import Usd
from orlandodorival.lm_chat.domain.errors import PrimNotFoundError
from orlandodorival.lm_chat.domain.scene import DeletePrims, MovePrim, PrimQuery, SnapshotLimits
from orlandodorival.lm_chat.scene.usd_gateway import UsdSceneGateway
from orlandodorival.lm_chat.scene.usd_read import validate_op

stage = Usd.Stage.CreateInMemory()
stage.DefinePrim("/A", "Cube")
gateway = UsdSceneGateway(stage)
path = "/A.r" + "[B.r" * 20_000 + "]" * 20_000

def ask_with_it():
    for ask in (
        lambda: gateway.describe_prim(path),
        lambda: gateway.find_prims(PrimQuery(root=path)),
        lambda: gateway.snapshot(SnapshotLimits(root=path)),
        lambda: validate_op(stage, DeletePrims((path,))),  # before every edit, also in Kit
        lambda: validate_op(stage, MovePrim("/A", path)),
    ):
        try:
            ask()
        except (PrimNotFoundError, ValueError) as error:
            print(type(error).__name__)

threading.stack_size(1 << 20)  # as the main thread of a program has in Windows
thread = threading.Thread(target=ask_with_it)
thread.start()
thread.join()
"""


def test_a_path_with_thousands_of_paths_in_it_does_not_end_the_process() -> None:
    """USD reads them by recursion, until its stack is full, so another process does it."""
    done = subprocess.run(
        [sys.executable, "-c", _NESTED],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert done.stdout.split() == ["PrimNotFoundError"] * 3 + ["ValueError"] * 2


def test_a_path_that_usd_cannot_read_is_not_written_to_the_log(
    usd: UsdApi, capfd: pytest.CaptureFixture[str]
) -> None:
    """USD would repeat it there, as long as it is, for whoever asks."""
    gateway = usd.gateway.UsdSceneGateway(usd.new_world())
    with pytest.raises(PrimNotFoundError):
        gateway.describe_prim("/World" + "/.." * 1000)
    assert "Ill-formed" not in "".join(capfd.readouterr())
