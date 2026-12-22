# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The list of files a stage names, and comparing a save target with it.

No test contacts a network host: USD's own lookup is replaced where a scene names one, and
the ``disk`` fixture fails the test if our code then looks at a network path.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from orlandodorival.lm_chat.domain.errors import SceneError
from orlandodorival.lm_chat.scene import list_stage_files, usd_file, usd_layers
from orlandodorival.lm_chat.scene.list_stage_files import list_files, path_key
from orlandodorival.lm_chat.scene.usd_file import UsdFileStage
from orlandodorival.lm_chat.scene.usd_layers import StageFiles

SHARE = "//files.example.invalid/share"
EMPTY = b'{"keys": [], "ids": []}'


@pytest.fixture
def file(tmp_path: Path) -> Path:
    file = tmp_path / "scene.usda"
    file.write_text('#usda 1.0\ndef "A" {}\n', encoding="utf-8")
    return file


@pytest.fixture
def disk(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Counts our own look-ups on disk, and refuses any on a network share."""
    seen: list[str] = []

    def guarded(real: Callable[..., object]) -> Callable[..., object]:
        def look(path: str | os.PathLike[str], *args: object, **options: object) -> object:
            name = os.fspath(path).replace("\\", "/")
            assert not name.startswith("//files."), f"looked at {name}"
            seen.append(name)
            return real(path, *args, **options)

        return look

    def remote(path: str) -> bool:  # also where the system has no network paths
        return path.replace("\\", "/").startswith("//files.")

    monkeypatch.setattr(os, "stat", guarded(os.stat))
    monkeypatch.setattr(os.path, "realpath", guarded(os.path.realpath))
    for module in (list_stage_files, usd_layers, usd_file):
        monkeypatch.setattr(module, "is_remote", remote)
    return seen


def finished(file: Path, monkeypatch: pytest.MonkeyPatch, output: bytes = EMPTY) -> StageFiles:
    def run(command: list[str], **_options: object) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(command, 0, stdout=output)

    monkeypatch.setattr(usd_layers.subprocess, "run", run)
    files = StageFiles(UsdFileStage.open(file).usd_stage)
    files.start()
    files.listing.result(timeout=30)
    return files


def test_missing_files_on_a_share_are_listed_without_contacting_it(
    file: Path, monkeypatch: pytest.MonkeyPatch, disk: list[str]
) -> None:
    def dependencies(_root: str) -> tuple[list[object], list[str], list[str]]:
        return [SimpleNamespace(realPath=str(file))], [], [f"{SHARE}/a.png", f"{SHARE}/b.usda"]

    monkeypatch.setattr(list_stage_files.UsdUtils, "ComputeAllDependencies", dependencies)
    keys, ids = list_files(str(file))
    assert {path_key(f"{SHARE}/a.png"), path_key(f"{SHARE}/b.usda"), path_key(str(file))} <= keys
    assert len(ids) == 1
    assert disk


def test_a_link_is_listed_as_itself_and_as_its_target(tmp_path: Path) -> None:
    (tmp_path / "real.usda").write_text('#usda 1.0\n(defaultPrim = "P")\ndef "P" {}\n', encoding="utf-8")
    try:
        (tmp_path / "link.usda").symlink_to(tmp_path / "real.usda")
    except OSError:
        pytest.skip("this user may not create symbolic links")
    file = tmp_path / "scene.usda"
    file.write_text('#usda 1.0\ndef "A" (references = @./link.usda@) {}\n', encoding="utf-8")
    keys, _ids = list_files(str(file))
    assert {path_key(str(tmp_path / name)) for name in ("link.usda", "real.usda")} <= keys


def test_comparing_does_not_look_at_each_file(
    file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disk: list[str]
) -> None:
    keys = [path_key(str(tmp_path / f"{number}.png")) for number in range(3000)]
    keys.append(path_key(f"{SHARE}/a.png"))
    output = usd_layers.json.dumps({"keys": keys, "ids": []}).encode()
    files = finished(file, monkeypatch, output)
    disk.clear()
    assert files.contains(tmp_path / "2999.png")
    assert not files.contains(tmp_path / "out.usda")
    assert len(disk) < 10


def test_an_open_layer_on_a_share_is_compared_by_name_only(
    file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disk: list[str]
) -> None:
    stage = UsdFileStage.open(file)
    out = tmp_path / "out.usda"
    out.write_text("old", encoding="utf-8")

    def used(**_options: bool) -> list[object]:
        return [SimpleNamespace(realPath=f"{SHARE}/layer.usda")]

    fake = SimpleNamespace(GetUsedLayers=used)
    monkeypatch.setattr(stage, "_stage", fake)
    disk.clear()
    assert stage.export(out) == out.resolve()
    assert out.read_text(encoding="utf-8") != "old"

    files = finished(file, monkeypatch)
    monkeypatch.setattr(files, "_stage", fake)
    assert not files.contains(out)


def test_a_layer_opened_after_the_listing_counts(
    file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = finished(file, monkeypatch)
    assert files.contains(file)
    os.link(file, tmp_path / "link.usda")
    assert files.contains(tmp_path / "link.usda")
    assert not files.contains(tmp_path / "out.usda")


def test_no_answer_before_the_listing_ends(file: Path, tmp_path: Path) -> None:
    files = StageFiles(UsdFileStage.open(file).usd_stage)
    with pytest.raises(SceneError, match="still listing"):
        files.contains(tmp_path / "out.usda")


def test_a_listing_that_cannot_run_is_an_error(
    file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = finished(file, monkeypatch, b"not json")
    with pytest.raises(SceneError, match="cannot run the check"):
        files.contains(tmp_path / "out.usda")


def test_only_a_usd_stage_is_accepted() -> None:
    with pytest.raises(TypeError, match=r"expected a Usd\.Stage"):
        StageFiles(object())
