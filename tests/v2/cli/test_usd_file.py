# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``scene.usd_file.UsdFileStage`` (through ``cli.session.open_stage``) on real usd-core.

The file on disk changes only through ``save``; two opens of one file do not share edits.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from orlandodorival.lm_chat.cli.session import open_stage
from orlandodorival.lm_chat.domain import (
    CreatePrim,
    DeletePrims,
    SceneApplyError,
    SceneError,
    SceneUnavailableError,
    SnapshotLimits,
)

from .helpers import CRATE, EXAMPLE_STAGE, LID, copy_example, has_prim, layered_stage, pxr, usd_stage


def test_missing_file_is_unavailable(tmp_path: Path) -> None:
    with pytest.raises(SceneUnavailableError, match="no such file"):
        open_stage(tmp_path / "missing.usda")


def test_unreadable_file_is_unavailable(tmp_path: Path) -> None:
    broken = tmp_path / "broken.usda"
    broken.write_text('#usda 1.0\ndef Xform "World" {\n', encoding="utf-8")
    with pytest.raises(SceneUnavailableError, match="usd-core cannot open"):
        open_stage(broken)


def test_edits_stay_in_memory_until_saved(tmp_path: Path) -> None:
    file = copy_example(tmp_path)
    original = file.read_text(encoding="utf-8")
    stage = open_stage(file)
    assert stage.path == file.resolve()

    stage.gateway.apply((CreatePrim(CRATE, "Cube"),))

    assert has_prim(stage, CRATE)
    assert file.read_text(encoding="utf-8") == original
    assert stage.save() == file.resolve()
    assert has_prim(open_stage(file), CRATE)


def test_two_opens_of_one_file_do_not_share_edits(tmp_path: Path) -> None:
    file = copy_example(tmp_path)
    first = open_stage(file)
    second = open_stage(file)

    first.gateway.apply((CreatePrim(CRATE, "Cube"),))

    assert has_prim(first, CRATE)
    assert not has_prim(second, CRATE)


def test_checkpoint_and_restore(tmp_path: Path) -> None:
    stage = open_stage(copy_example(tmp_path))
    before = stage.checkpoint()
    stage.gateway.apply((CreatePrim(CRATE, "Cube"),))
    stage.gateway.apply((CreatePrim(LID, "Cube"),))

    stage.restore(before)

    assert not has_prim(stage, CRATE)
    assert not has_prim(stage, LID)
    assert stage.checkpoint() == before


def test_restore_of_garbage_raises_scene_error(tmp_path: Path) -> None:
    stage = open_stage(copy_example(tmp_path))
    with pytest.raises(SceneError, match="could not restore"):
        stage.restore("this is not usda")


def test_export_writes_another_file_and_keeps_the_original(tmp_path: Path) -> None:
    file = copy_example(tmp_path)
    original = file.read_text(encoding="utf-8")
    stage = open_stage(file)
    stage.gateway.apply((CreatePrim(CRATE, "Cube"),))

    out = stage.export(tmp_path / "out.usda")

    assert out == (tmp_path / "out.usda").resolve()
    assert file.read_text(encoding="utf-8") == original
    assert has_prim(open_stage(out), CRATE)
    assert "lmchat_session" not in out.read_text(encoding="utf-8")


def test_export_to_a_missing_folder_raises_scene_error(tmp_path: Path) -> None:
    stage = open_stage(copy_example(tmp_path))
    with pytest.raises(SceneError, match="does not exist"):
        stage.export(tmp_path / "no" / "such" / "folder" / "out.usda")
    assert not (tmp_path / "no").exists()


def test_export_onto_a_folder_raises_scene_error(tmp_path: Path) -> None:
    stage = open_stage(copy_example(tmp_path))
    (tmp_path / "taken.usda").mkdir()
    with pytest.raises(SceneError, match="could not write"):
        stage.export(tmp_path / "taken.usda")


def test_the_snapshot_names_the_file_without_the_private_argument(tmp_path: Path) -> None:
    file = copy_example(tmp_path)
    stage = open_stage(file)
    assert "lmchat_session=" in usd_stage(stage).GetRootLayer().identifier
    assert stage.gateway.snapshot(SnapshotLimits()).root_layer == file.resolve().as_posix()


def test_a_failed_restore_names_the_file_without_the_private_argument(tmp_path: Path) -> None:
    stage = open_stage(copy_example(tmp_path))
    identifier = usd_stage(stage).GetRootLayer().identifier
    broken = json.dumps({"edit_target": None, "layers": {identifier: "#usda 1.0\ndef {"}})
    with pytest.raises(SceneError, match="could not restore the stage") as caught:
        stage.restore(broken)
    assert "SDF_FORMAT_ARGS" not in str(caught.value)


def test_save_refuses_a_file_that_changed_on_disk(tmp_path: Path) -> None:
    file = copy_example(tmp_path)
    stage = open_stage(file)
    stage.gateway.apply((CreatePrim(CRATE, "Cube"),))
    file.write_text("#usda 1.0\n# someone else's version\n", encoding="utf-8")

    with pytest.raises(SceneError, match="changed on disk"):
        stage.save()
    with pytest.raises(SceneError, match="changed on disk"):
        stage.export(file)

    assert "someone else's version" in file.read_text(encoding="utf-8")
    assert has_prim(open_stage(stage.export(tmp_path / "mine.usda")), CRATE)


@pytest.mark.parametrize("name", ["base.usda", "part.usda"])
def test_export_refuses_a_file_the_stage_is_made_of(tmp_path: Path, name: str) -> None:
    stage = open_stage(layered_stage(tmp_path))
    text = (tmp_path / name).read_text(encoding="utf-8")

    with pytest.raises(SceneError, match="uses that file"):
        stage.export(tmp_path / name)

    assert (tmp_path / name).read_text(encoding="utf-8") == text


def test_a_read_only_file_is_not_replaced(tmp_path: Path) -> None:
    file = copy_example(tmp_path)
    text = file.read_text(encoding="utf-8")
    stage = open_stage(file)
    stage.gateway.apply((CreatePrim(CRATE, "Cube"),))
    file.chmod(0o444)
    try:
        with pytest.raises(SceneError, match="read-only"):
            stage.save()
    finally:
        file.chmod(0o644)
    assert file.read_text(encoding="utf-8") == text


def _crate(folder: Path, name: str) -> Path:
    """The sample stage as a crate file."""
    file = folder / name
    layer = pxr("Sdf").Layer.FindOrOpen(str(EXAMPLE_STAGE))
    assert layer.Export(str(file), args={"format": "usdc"} if file.suffix == ".usd" else {})
    assert file.read_bytes().startswith(b"PXR-USDC")
    return file


@pytest.mark.parametrize("name", ["stage.usdc", "stage.usd"])
def test_a_crate_stage_can_be_saved_after_a_restore_and_stays_crate(tmp_path: Path, name: str) -> None:
    file = _crate(tmp_path, name)
    stage = open_stage(file)
    stage.gateway.apply((CreatePrim(CRATE, "Cube"),))
    before = stage.checkpoint()
    stage.gateway.apply((CreatePrim(LID, "Cube"),))
    stage.restore(before)

    assert stage.save() == file.resolve()

    assert file.read_bytes().startswith(b"PXR-USDC")
    saved = open_stage(file)
    assert has_prim(saved, CRATE)
    assert not has_prim(saved, LID)
    # The stage goes on working on the new file: read, change, save again.
    stage.gateway.apply((CreatePrim(LID, "Cube"),))
    stage.save()
    assert has_prim(open_stage(file), LID)
    assert [p.name for p in tmp_path.iterdir() if p.is_file()] == [name]  # no temporary file left


@pytest.mark.parametrize("name", ["stage.usdc", "stage.usd"])
def test_a_crate_stage_can_be_saved_after_a_failed_batch(tmp_path: Path, name: str) -> None:
    file = _crate(tmp_path, name)
    stage = open_stage(file)
    with pytest.raises(SceneApplyError):
        stage.gateway.apply((CreatePrim(LID, "Cube"), DeletePrims(("/World/Nope",))))
    stage.gateway.apply((CreatePrim(CRATE, "Cube"),))

    stage.save()

    assert file.read_bytes().startswith(b"PXR-USDC")
    assert has_prim(open_stage(file), CRATE)


def test_a_text_usd_file_stays_text(tmp_path: Path) -> None:
    file = copy_example(tmp_path, "stage.usd")
    stage = open_stage(file)
    stage.gateway.apply((CreatePrim(CRATE, "Cube"),))
    stage.save()
    assert file.read_bytes().startswith(b"#usda")
    assert has_prim(open_stage(file), CRATE)


def test_crate_values_read_after_a_save_come_from_the_new_file(tmp_path: Path) -> None:
    file = tmp_path / "samples.usdc"
    made = pxr("Usd").Stage.CreateNew(str(file))
    points = pxr("UsdGeom").Mesh.Define(made, "/Mesh").GetPointsAttr()
    for time in range(3):
        points.Set([(float(i + time), 0.0, 0.0) for i in range(20_000)], time)
    made.Save()
    del points, made
    stage = open_stage(file)
    stage.gateway.apply((CreatePrim("/Crate", "Cube"),))

    stage.save()
    stage.gateway.apply((CreatePrim("/Lid", "Cube"),))
    stage.save()

    attribute = usd_stage(stage).GetPrimAtPath("/Mesh").GetAttribute("points")
    assert [attribute.Get(time)[19_999][0] for time in range(3)] == [19_999.0, 20_000.0, 20_001.0]


def test_a_save_that_changes_nothing_keeps_the_file_as_it_is(tmp_path: Path) -> None:
    file = layered_stage(tmp_path)
    text = file.read_text(encoding="utf-8")
    stage = open_stage(file)
    before = stage.checkpoint()
    stage.gateway.apply((CreatePrim(CRATE, "Cube"),))
    stage.restore(before)
    stage.save()
    assert file.read_text(encoding="utf-8") == text


def test_relative_references_resolve_against_the_real_file(tmp_path: Path) -> None:
    (tmp_path / "part.usda").write_text(
        '#usda 1.0\n(defaultPrim = "Part")\ndef Cube "Part" {}\n', encoding="utf-8"
    )
    main = tmp_path / "main.usda"
    main.write_text(
        '#usda 1.0\ndef Xform "World" {\n  def "Part" (references = @./part.usda@) {}\n}\n', encoding="utf-8"
    )

    stage = open_stage(main)

    assert stage.gateway.describe_prim("/World/Part").type_name == "Cube"
