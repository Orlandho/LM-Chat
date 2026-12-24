# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The list of files a stage names, and comparing a save target with it.

No test contacts a network host: USD's own lookup is replaced where a scene names one, and
the ``disk`` fixture fails the test if our code then looks at a network path.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from orlandodorival.lm_chat.domain.errors import SceneError
from orlandodorival.lm_chat.scene import host_names, list_stage_files, usd_file, usd_layers
from orlandodorival.lm_chat.scene.list_stage_files import is_remote, list_files, path_key
from orlandodorival.lm_chat.scene.usd_file import UsdFileStage
from orlandodorival.lm_chat.scene.usd_layers import StageFiles

from ..cli.helpers import next_tick, pxr, unreadable, usd_stage

SHARE = "//files.example.invalid/share"
EMPTY = b'{"keys": [], "ids": {}, "missing": []}'
LAYER = '#usda 1.0\n(defaultPrim = "P")\ndef "P" {}\n'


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


def open_stage(file: Path) -> UsdFileStage:
    next_tick()
    return UsdFileStage.open(file)


def stage_files(stage: UsdFileStage) -> StageFiles:
    return StageFiles(stage.usd_stage, stage.opened_at)


def finished(file: Path, monkeypatch: pytest.MonkeyPatch, output: bytes = EMPTY) -> StageFiles:
    def ended(_root: str) -> object:
        return SimpleNamespace(communicate=lambda: (output, None), returncode=0)

    monkeypatch.setattr(usd_layers, "_start_process", ended)
    files = stage_files(open_stage(file))
    files.start()
    files.listing.result(timeout=30)
    return files


def test_missing_files_on_a_share_are_listed_without_contacting_it(
    file: Path, monkeypatch: pytest.MonkeyPatch, disk: list[str]
) -> None:
    layer = SimpleNamespace(realPath=str(file), ComputeAbsolutePath=str)
    names = [f"{SHARE}/a.png", f"{SHARE}/b.usda"]

    def dependencies(
        _root: str, note: Callable[[object, object], object]
    ) -> tuple[list[object], list[str], list[str]]:
        for name in names:
            note(layer, SimpleNamespace(assetPath=name, dependencies=[]))
        return [layer], [], names

    monkeypatch.setattr(list_stage_files.UsdUtils, "ComputeAllDependencies", dependencies)
    keys, ids, missing = list_files(str(file))
    assert missing == {path_key(name) for name in names}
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
    keys = list_files(str(file)).keys
    assert {path_key(str(tmp_path / name)) for name in ("link.usda", "real.usda")} <= keys


NESTED = """#usda 1.0
def "A" (
    references = [@./part.usda@, @./gone.usda@, @./part.usda:SDF_FORMAT_ARGS:x=1@, @bare.usda@]
    clips = {
        dictionary default = {
            string primPath = "/P"
            string templateAssetPath = "./clip.#.usda"
            double templateStartTime = 1
            double templateEndTime = 2
            double templateStride = 1
        }
    }
)
{
    asset found = @./image.png@
    asset lost = @./lost.png@
    asset tiles = @./tile.<UDIM>.png@
    asset lost_tiles = @./lost.<UDIM>.png@
    asset material = @OmniPBR.mdl@
    asset web = @https://example.invalid/a.png@
    asset folder = @./textures@
}
"""


@pytest.fixture
def nested(tmp_path: Path) -> Path:
    """A scene with ordinary missing files. ``part.usda`` references ``deep.usda``."""
    (tmp_path / "textures").mkdir()
    for name in ("deep.usda", "bare.usda", "clip.1.usda", "clip.2.usda"):
        (tmp_path / name).write_text(LAYER, encoding="utf-8")
    for name in ("image.png", "tile.1001.png"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    part = LAYER.replace('"P" {}', '"P" (references = @./deep.usda@) {}')
    (tmp_path / "part.usda").write_text(part, encoding="utf-8")
    file = tmp_path / "scene.usda"
    file.write_text(NESTED, encoding="utf-8")
    return file


def test_missing_files_do_not_make_a_list_incomplete(nested: Path, tmp_path: Path) -> None:
    listed = list_files(str(nested))
    names = ("part.usda", "deep.usda", "bare.usda", "clip.2.usda", "gone.usda", "tile.1001.png", "lost.png")
    assert {path_key(str(tmp_path / name)) for name in names} <= listed.keys
    assert path_key(str(tmp_path / "gone.usda")) in listed.missing
    assert path_key(str(tmp_path / "part.usda")) not in listed.missing
    with unreadable(tmp_path / "image.png"):  # it names no other file
        assert list_files(str(nested)).keys == listed.keys


def test_a_package_is_listed_or_refused(tmp_path: Path) -> None:
    (tmp_path / "image.png").write_text("x", encoding="utf-8")
    inner = tmp_path / "inner.usda"
    inner.write_text(LAYER.replace("{}", "{ asset a = @./image.png@\n}"), encoding="utf-8")
    package = tmp_path / "pack.usdz"
    assert pxr("UsdUtils").CreateNewUsdzPackage(str(inner), str(package))
    file = tmp_path / "scene.usda"
    file.write_text(
        '#usda 1.0\ndef "A" (references = @./pack.usdz@) { asset a = @./pack.usdz[0/image.png]@\n}\n',
        encoding="utf-8",
    )
    assert path_key(str(package)) in list_files(str(file)).keys
    with unreadable(package), pytest.raises(ValueError, match=r"pack\.usdz .*could not be opened"):
        list_files(str(file))


@pytest.mark.parametrize("name", ["scene.usda", "part.usda", "deep.usda", "bare.usda", "clip.2.usda"])
def test_a_layer_that_cannot_be_opened_makes_the_list_fail(nested: Path, tmp_path: Path, name: str) -> None:
    with (
        unreadable(tmp_path / name),
        pytest.raises(ValueError, match=rf"{re.escape(name)} .*could not be opened"),
    ):
        list_files(str(nested))


def test_the_reason_why_the_list_failed_can_have_any_letter(tmp_path: Path) -> None:
    """USD 26.11 can cut its message in the middle of a letter, and then ``str(error)`` raises."""
    file = tmp_path / "scene.usda"
    file.write_text('#usda 1.0\ndef "A"\n{\n    custom pathExpression e = "/A/Señal"\n}\n', encoding="utf-8")
    listing = subprocess.run(
        [sys.executable, list_stage_files.__file__, str(file)], capture_output=True, timeout=60, check=True
    )
    assert "pathExpression" in json.loads(listing.stdout)["error"]


def test_a_missing_root_makes_the_list_fail(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="could not be opened"):
        list_files(str(tmp_path / "scene.usda"))


def test_saving_is_refused_if_an_open_layer_was_missing_from_the_list(nested: Path, tmp_path: Path) -> None:
    files = stage_files(open_stage(nested))  # opens part.usda
    part = tmp_path / "part.usda"
    part.rename(tmp_path / "away.usda")
    files.start()
    files.listing.result(timeout=240)
    (tmp_path / "away.usda").rename(part)
    # The list does not know that part.usda names deep.usda.
    with pytest.raises(SceneError, match=r"part\.usda was missing when they were listed"):
        files.contains(tmp_path / "out.usda")

    assert files.outdated
    list_again(files)
    assert not files.outdated
    assert not files.contains(tmp_path / "out.usda")
    assert files.contains(tmp_path / "deep.usda")


def list_again(files: StageFiles) -> None:
    files.start()
    files.listing.result(timeout=240)


VARIANT_NAMES_DEEP = """#usda 1.0
(defaultPrim = "P")
def "P" (
    variants = {{ string v = "a" }}
    prepend variantSets = "v"
)
{{
    variantSet "v" = {{
        "a" {{
        }}
        "b" (references = @{name}@) {{
        }}
    }}
}}
"""


def write_layers(folder: Path, name: str = "./deep.usda") -> tuple[Path, Path, Path]:
    """The scene references ``part.usda``, which names ``deep.usda`` without using it."""
    scene, part, deep = (folder / f"{stem}.usda" for stem in ("scene", "part", "deep"))
    deep.write_text(LAYER, encoding="utf-8")
    part.write_text(VARIANT_NAMES_DEEP.format(name=name), encoding="utf-8")
    refer = (
        '#usda 1.0\n(expressionVariables = { string N = "deep" })\ndef "A" (references = @./part.usda@) {}\n'
    )
    scene.write_text(refer, encoding="utf-8")
    return scene, part, deep


@pytest.mark.parametrize("name", ["./deep.usda", '`"./${N}.usda"`'])
@pytest.mark.parametrize("rewritten", ["scene.usda", "part.usda"])
def test_a_new_list_is_refused_if_an_open_layer_changed_on_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rewritten: str, name: str
) -> None:
    """The stage has read that ``deep.usda`` is one of its files. Those on disk no longer say so."""
    scene, _, deep = write_layers(tmp_path, name)
    files = stage_files(open_stage(scene))
    with monkeypatch.context() as patch:
        patch.setattr(usd_layers, "_read_listing", failing)
        list_again(files)
    changed = tmp_path / rewritten
    text, status = changed.read_text(encoding="utf-8"), changed.stat()
    changed.write_text(text.replace("deep", "other"), encoding="utf-8")
    if text == changed.read_text(encoding="utf-8"):  # the value of N is in the other layer
        changed.write_text(LAYER, encoding="utf-8")

    for _ in range(2):
        assert files.outdated
        list_again(files)
        for target in (deep, tmp_path / "out.usda"):
            with pytest.raises(SceneError, match=rf"{re.escape(rewritten)} may have changed on disk"):
                files.contains(target)

    changed.write_text(text, encoding="utf-8")
    os.utime(changed, ns=(status.st_atime_ns, status.st_mtime_ns))
    list_again(files)
    assert files.contains(deep)
    assert not files.contains(tmp_path / "out.usda")


def failing(*_arguments: object) -> list_stage_files.StageListing:
    raise SceneError("cannot list the files: a layer is locked")


def test_the_opening_time_is_from_before_the_layers_are_read(
    file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    read_at: list[int] = []
    really_open = pxr("Usd").Stage.Open

    def read_layers(root: object) -> object:
        read_at.append(next_tick())
        return really_open(root)

    monkeypatch.setattr(usd_file, "Usd", SimpleNamespace(Stage=SimpleNamespace(Open=read_layers)))
    assert UsdFileStage.open(file).opened_at < read_at[0]


def test_a_layer_saved_while_the_stage_was_opening_is_not_trusted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scene, part, _ = write_layers(tmp_path)
    stage = open_stage(scene)
    files = StageFiles(stage.usd_stage, part.stat().st_mtime_ns)
    with monkeypatch.context() as patch:
        patch.setattr(usd_layers, "_read_listing", failing)
        list_again(files)
    list_again(files)
    with pytest.raises(SceneError, match="may have changed on disk"):
        files.contains(tmp_path / "out.usda")


def test_a_layer_saved_while_it_is_listed_again_is_not_trusted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scene, part, _ = write_layers(tmp_path)
    files = stage_files(open_stage(scene))
    with monkeypatch.context() as patch:
        patch.setattr(usd_layers, "_read_listing", failing)
        list_again(files)
    start = usd_layers._start_process  # pyright: ignore[reportPrivateUsage]

    def start_after_a_save(root: str) -> object:
        part.write_text(LAYER, encoding="utf-8")
        return start(root)

    monkeypatch.setattr(usd_layers, "_start_process", start_after_a_save)
    list_again(files)
    with pytest.raises(SceneError, match=r"part\.usda may have changed on disk"):
        files.contains(tmp_path / "deep.usda")


def test_a_layer_that_cannot_be_reached_for_a_while_is_not_called_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scene, part, deep = write_layers(tmp_path)
    files = stage_files(open_stage(scene))
    with monkeypatch.context() as patch:
        patch.setattr(usd_layers, "_read_listing", failing)
        list_again(files)
    away = part.rename(tmp_path / "away.usda")
    list_again(files)
    with pytest.raises(SceneError, match=r"cannot check whether .*part\.usda.* Each save checks again"):
        files.contains(tmp_path / "out.usda")
    away.rename(part)
    list_again(files)
    assert files.contains(deep)
    assert not files.contains(tmp_path / "out.usda")


def test_a_failed_new_list_does_not_spoil_an_earlier_one(tmp_path: Path) -> None:
    scene, part, deep = write_layers(tmp_path)
    away = part.rename(tmp_path / "away.usda")
    stage = open_stage(scene)
    files = stage_files(stage)
    list_again(files)
    assert not files.contains(tmp_path / "out.usda")

    away.rename(part)
    usd_stage(stage).DefinePrim("/New").GetReferences().AddReference("./part.usda")
    files.note_open_layers(next_tick())
    part.write_text(LAYER, encoding="utf-8")
    list_again(files)
    for target in (deep, tmp_path / "out.usda"):
        with pytest.raises(SceneError, match=r"part\.usda may have changed on disk"):
            files.contains(target)

    usd_stage(stage).RemovePrim("/New")
    usd_stage(stage).RemovePrim("/A")
    files.note_open_layers(next_tick())
    assert not files.outdated
    assert files.contains(part)
    assert not files.contains(tmp_path / "out.usda")


def test_a_layer_opened_again_is_compared_with_its_new_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scene, part, _ = write_layers(tmp_path)
    stage = open_stage(scene)
    files = stage_files(stage)
    with monkeypatch.context() as patch:
        patch.setattr(usd_layers, "_read_listing", failing)
        list_again(files)
    before = stage.checkpoint()
    usd_stage(stage).RemovePrim("/A")  # closes part.usda
    files.note_open_layers(next_tick())
    old = part.rename(tmp_path / "old.usda")
    part.write_text(VARIANT_NAMES_DEEP.format(name="./other.usda"), encoding="utf-8")
    stage.restore(before)
    files.note_open_layers(next_tick())
    old.replace(part)
    list_again(files)
    with pytest.raises(SceneError, match=r"part\.usda may have changed on disk"):
        files.contains(tmp_path / "other.usda")


def test_what_only_the_earlier_list_found_stays_listed(tmp_path: Path) -> None:
    scene, part, deep = write_layers(tmp_path)
    middle, late = tmp_path / "middle.usda", tmp_path / "late.usda"
    middle.write_text(VARIANT_NAMES_DEEP.format(name="./deep.usda"), encoding="utf-8")
    part.write_text(VARIANT_NAMES_DEEP.format(name="./middle.usda"), encoding="utf-8")
    with scene.open("a", encoding="utf-8") as stream:
        stream.write('def "B" (references = @./late.usda@) {}\n')
    stage = open_stage(scene)
    files = stage_files(stage)
    list_again(files)
    middle.write_text(LAYER, encoding="utf-8")  # not open: a new list reads it as it is now
    late.write_text(LAYER, encoding="utf-8")
    usd_stage(stage).DefinePrim("/New").GetReferences().AddReference("./late.usda")
    files.note_open_layers(next_tick())
    assert files.outdated
    list_again(files)
    assert not files.outdated
    assert files.contains(deep)
    assert not files.contains(tmp_path / "out.usda")


@pytest.mark.parametrize("missing", ["the package", "a file in it"])
def test_a_package_that_appears_is_no_longer_missing(tmp_path: Path, missing: str) -> None:
    inner, package, scene = tmp_path / "inner.usda", tmp_path / "pack.usdz", tmp_path / "scene.usda"
    inner.write_text(LAYER, encoding="utf-8")
    assert pxr("UsdUtils").CreateNewUsdzPackage(str(inner), str(package))
    away = package.rename(tmp_path / "away.usdz")
    texture = "" if missing == "the package" else "asset a = @./pack.usdz[0/gone.png]@"
    scene.write_text(
        f'#usda 1.0\ndef "A" (references = @./pack.usdz[inner.usda]@)\n{{\n    {texture}\n}}\n',
        encoding="utf-8",
    )
    stage = open_stage(scene)
    files = stage_files(stage)
    if missing == "a file in it":
        away.rename(package)
        away = package
    list_again(files)
    away.rename(package)
    usd_stage(stage).DefinePrim("/New").GetReferences().AddReference("./pack.usdz[inner.usda]")
    files.note_open_layers(next_tick())
    assert files.outdated is (missing == "the package")
    if files.outdated:
        list_again(files)
    assert not files.outdated
    assert not files.contains(tmp_path / "out.usda")


def test_a_bare_name_is_also_looked_for_beside_the_scene(tmp_path: Path) -> None:
    folder = tmp_path / "sub"
    folder.mkdir()
    scene, common = tmp_path / "scene.usda", tmp_path / "common.usda"
    scene.write_text('#usda 1.0\ndef "A" (references = @./sub/middle.usda@) {}\n', encoding="utf-8")
    middle = LAYER.replace('"P" {}', '"P" (references = @common.usda@) {}')
    (folder / "middle.usda").write_text(middle, encoding="utf-8")
    common.write_text(VARIANT_NAMES_DEEP.format(name="./deep.usda"), encoding="utf-8")
    files = stage_files(open_stage(scene))
    list_again(files)
    assert not files.outdated
    assert files.contains(common)
    assert files.contains(tmp_path / "deep.usda")
    assert not files.contains(tmp_path / "out.usda")


def test_a_device_prefix_does_not_make_a_local_path_remote() -> None:
    for path in ("//?/C:/a/b.usda", r"\\?\C:\a\b.usda", r"\\.\C:\a\b.usda", r"\\?\Volume{1b-2}\b.usda"):
        assert not is_remote(path), path
    for path in (r"\\?\C:\a\b.usda", "//?/C:/a/b.usda", r"\\.\C:\a\b.usda"):
        assert path_key(path) == path_key(path[4:]), path
    if os.name == "nt":
        for path in (f"{SHARE}/a", r"\\?\UNC\host\share\a", "//?/C:/../UNC/host/share"):
            assert is_remote(path), path


def test_names_host_has_the_same_pattern_for_local_disks() -> None:
    # ``list_stage_files`` runs on its own, so ``host_names`` keeps a copy.
    assert vars(host_names)["_LOCAL_DEVICE"] == vars(list_stage_files)["_LOCAL_DEVICE"]


@pytest.mark.skipif(os.name != "nt", reason="only Windows has this prefix")
def test_a_layer_open_with_a_device_prefix_is_not_overwritten(tmp_path: Path) -> None:
    part = tmp_path / "part.usda"
    part.write_text(LAYER, encoding="utf-8")
    file = tmp_path / "scene.usda"
    prefix = f"//?/{tmp_path.as_posix()}"
    file.write_text(
        f'#usda 1.0\ndef "A" (references = [@{prefix}/part.usda@, @{prefix}/gone.usda@]) {{}}\n',
        encoding="utf-8",
    )
    stage = open_stage(file)
    with pytest.raises(SceneError, match="uses that file"):
        stage.export(part)
    assert part.read_text(encoding="utf-8") == LAYER
    files = stage_files(stage)
    assert files.opened(part)
    files.start()
    files.listing.result(timeout=240)
    assert files.contains(part)
    assert files.contains(tmp_path / "gone.usda")
    assert not files.contains(tmp_path / "out.usda")


def test_a_target_on_a_share_is_compared_with_layers_on_shares(
    file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Two hard links stand for one file under two network names.
    layer, target = tmp_path / "layer.usda", tmp_path / "target.usda"
    layer.write_text(LAYER, encoding="utf-8")
    os.link(layer, target)

    def remote(_path: str) -> bool:
        return True

    for module in (usd_layers, usd_file):
        monkeypatch.setattr(module, "is_remote", remote)

    def used(**_options: bool) -> list[object]:
        return [SimpleNamespace(realPath=str(layer))]

    fake = SimpleNamespace(GetUsedLayers=used)
    stage = open_stage(file)
    monkeypatch.setattr(stage, "_stage", fake)
    with pytest.raises(SceneError, match="uses that file"):
        stage.export(target)
    files = finished(file, monkeypatch)
    monkeypatch.setattr(files, "_stage", fake)
    assert files.contains(target)
    assert target.read_text(encoding="utf-8") == LAYER


def test_a_file_number_counts_only_while_the_listed_file_has_it(
    file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another program replaced ``layer.usda``, and the saved file got the number it had."""
    layer, out = tmp_path / "layer.usda", tmp_path / "out.usda"
    for path in (layer, out):
        path.write_text(LAYER, encoding="utf-8")
    number = [out.stat().st_dev, out.stat().st_ino]
    listed = json.dumps({"keys": [path_key(str(layer))], "ids": {str(layer): number}, "missing": []})
    files = finished(file, monkeypatch, listed.encode())
    assert not files.contains(out)

    layer.unlink()  # out.usda may be all that is left of it
    assert files.contains(out)
    try:
        os.link(out, layer)
    except OSError:
        pytest.skip("this file system has no hard links")
    assert files.contains(out)


def test_stop_ends_the_process_and_prevents_a_new_one(
    file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    started, killed, runs = threading.Event(), threading.Event(), list[str]()

    def communicate() -> tuple[bytes, None]:
        started.set()
        assert killed.wait(30)
        return b"", None

    def start(root: str) -> object:
        runs.append(root)
        return SimpleNamespace(communicate=communicate, returncode=1, kill=killed.set)

    monkeypatch.setattr(usd_layers, "_start_process", start)
    running, late = (stage_files(open_stage(file)) for _ in range(2))
    running.start()
    assert started.wait(30)
    running.stop()
    late.stop()  # before its thread could start the process
    late.start()
    for files in (running, late):
        files.listing.result(timeout=30)
        with pytest.raises(SceneError):
            files.contains(tmp_path / "out.usda")
    assert len(runs) == 1
    assert caplog.records == []


def test_comparing_does_not_look_at_each_file(
    file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disk: list[str]
) -> None:
    keys = [path_key(str(tmp_path / f"{number}.png")) for number in range(3000)]
    keys.append(path_key(f"{SHARE}/a.png"))
    output = json.dumps({"keys": keys, "ids": {}, "missing": []}).encode()
    files = finished(file, monkeypatch, output)
    disk.clear()
    assert files.contains(tmp_path / "2999.png")
    assert not files.contains(tmp_path / "out.usda")
    assert len(disk) < 10


def test_an_open_layer_on_a_share_is_compared_by_name_only(
    file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disk: list[str]
) -> None:
    stage = open_stage(file)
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
    files = stage_files(open_stage(file))
    with pytest.raises(SceneError, match="still running"):
        files.contains(tmp_path / "out.usda")


def test_a_listing_that_cannot_run_is_an_error(
    file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = finished(file, monkeypatch, b"not json")
    with pytest.raises(SceneError, match="cannot run the check"):
        files.contains(tmp_path / "out.usda")


def test_only_a_usd_stage_is_accepted() -> None:
    with pytest.raises(TypeError, match=r"expected a Usd\.Stage"):
        StageFiles(object(), 0)
