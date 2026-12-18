# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``scene.usd_file.UsdFileStage`` (through ``cli.session.open_stage``) on real usd-core.

The file on disk changes only through ``save``; two opens of one file do not share edits.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from orlandodorival.lm_chat.cli.session import open_stage
from orlandodorival.lm_chat.domain import CreatePrim, SceneError, SceneUnavailableError

from .helpers import CRATE, LID, copy_example, has_prim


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
