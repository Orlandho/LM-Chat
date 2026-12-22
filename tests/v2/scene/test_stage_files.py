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
import threading
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from orlandodorival.lm_chat.domain.errors import SceneError
from orlandodorival.lm_chat.scene import list_stage_files, usd_file, usd_layers
from orlandodorival.lm_chat.scene.list_stage_files import is_remote, list_files, path_key
from orlandodorival.lm_chat.scene.usd_file import UsdFileStage
from orlandodorival.lm_chat.scene.usd_layers import StageFiles

from ..cli.helpers import pxr, unreadable, usd_stage

SHARE = "//files.example.invalid/share"
EMPTY = b'{"keys": [], "ids": [], "missing": [], "expressions": []}'
LAYER = '#usda 1.0\n(defaultPrim = "P")\ndef "P" {}\n'


def fake_layer(path: str) -> SimpleNamespace:
    """A layer that names no file."""

    def traverse(*_arguments: object) -> None:
        return None

    return SimpleNamespace(
        realPath=path, ComputeAbsolutePath=str, subLayerPaths=[], expressionVariables={}, Traverse=traverse
    )


def fake_stage(path: str) -> SimpleNamespace:
    """A stage that uses only ``fake_layer(path)``."""
    layer = fake_layer(path)

    def used(**_options: bool) -> list[object]:
        return [layer]

    return SimpleNamespace(
        GetUsedLayers=used, GetLayerStack=used, GetRootLayer=lambda: layer, GetSessionLayer=lambda: None
    )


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
    def communicate(_in_memory: bytes) -> tuple[bytes, None]:
        return output, None

    def ended(_root: str) -> object:
        return SimpleNamespace(communicate=communicate, returncode=0)

    monkeypatch.setattr(usd_layers, "_start_process", ended)
    files = StageFiles(UsdFileStage.open(file).usd_stage)
    files.start()
    files.listing.result(timeout=30)
    return files


def test_missing_files_on_a_share_are_listed_without_contacting_it(
    file: Path, monkeypatch: pytest.MonkeyPatch, disk: list[str]
) -> None:
    layer = fake_layer(str(file))
    names = [f"{SHARE}/a.png", f"{SHARE}/b.usda"]

    def dependencies(
        _root: str, note: Callable[[object, object], object]
    ) -> tuple[list[object], list[str], list[str]]:
        for name in names:
            note(layer, SimpleNamespace(assetPath=name, dependencies=[]))
        return [layer], [], names

    monkeypatch.setattr(list_stage_files.UsdUtils, "ComputeAllDependencies", dependencies)
    keys, ids, missing, _ = list_files(str(file))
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


def test_a_missing_root_makes_the_list_fail(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="could not be opened"):
        list_files(str(tmp_path / "scene.usda"))


def test_saving_is_refused_if_an_open_layer_was_missing_from_the_list(nested: Path, tmp_path: Path) -> None:
    files = StageFiles(UsdFileStage.open(nested).usd_stage)  # opens part.usda
    part = tmp_path / "part.usda"
    part.rename(tmp_path / "away.usda")
    files.start()
    files.listing.result(timeout=240)
    (tmp_path / "away.usda").rename(part)
    # The list does not know that part.usda names deep.usda.
    with pytest.raises(SceneError, match=r"part\.usda, which was missing when they were listed"):
        files.contains(tmp_path / "out.usda")

    assert files.outdated
    files.start()
    files.listing.result(timeout=240)
    assert not files.outdated
    assert not files.contains(tmp_path / "out.usda")
    assert files.contains(tmp_path / "deep.usda")


def test_a_new_list_never_protects_less_than_the_earlier_one(nested: Path, tmp_path: Path) -> None:
    files = StageFiles(UsdFileStage.open(nested).usd_stage)
    part, away = tmp_path / "part.usda", tmp_path / "away.usda"
    part.rename(away)
    files.start()
    files.listing.result(timeout=240)
    # The root file on disk no longer names what the stage in memory does.
    nested.write_text('#usda 1.0\ndef "A" {}\n', encoding="utf-8")
    away.rename(part)
    files.start()
    files.listing.result(timeout=240)
    assert files.contains(tmp_path / "gone.usda")
    assert files.contains(tmp_path / "image.png")
    assert files.contains(tmp_path / "deep.usda")  # only part.usda names it
    assert not files.contains(tmp_path / "out.usda")


VARIANT = """#usda 1.0
(defaultPrim = "P")
def "P" (
    variants = {{ string v = "a" }}
    prepend variantSets = "v"
)
{{
    variantSet "v" = {{
        "a" {{
        }}
        "b" {{
            def "C" (references = @{name}@)
            {{
            }}
        }}
    }}
}}
"""


@pytest.mark.parametrize("order", ["root rewritten", "layer rewritten", "late layer rewritten"])
def test_a_file_named_only_in_memory_is_never_the_target(tmp_path: Path, order: str) -> None:
    """The stage has read a layer that names ``deep.usda``; the file on disk no longer does."""
    scene, part, deep, deeper = (tmp_path / f"{name}.usda" for name in ("scene", "part", "deep", "deeper"))
    locked = tmp_path / "locked.usda"
    for path, text in (
        (locked, LAYER),
        (deeper, LAYER),
        (deep, VARIANT.format(name="./deeper.usda")),
        (part, VARIANT.format(name="./deep.usda")),
        (scene, VARIANT.format(name="./deep.usda")),
    ):
        path.write_text(text, encoding="utf-8")
    rewritten = scene if order == "root rewritten" else part
    if order != "root rewritten":
        scene.write_text(
            '#usda 1.0\ndef "A" (references = @./part.usda@) {}\n'
            'def "B" (active = false\n references = @./locked.usda@) {}\n',
            encoding="utf-8",
        )
    if order == "late layer rewritten":
        part.unlink()

    stage = usd_stage(UsdFileStage.open(scene))
    files = StageFiles(stage)
    if order == "late layer rewritten":
        files.start()
        files.listing.result(timeout=240)
        part.write_text(VARIANT.format(name="./deep.usda"), encoding="utf-8")
        stage.DefinePrim("/New").GetReferences().AddReference("./part.usda")  # opens it
    else:
        with unreadable(deep if order == "root rewritten" else locked):
            files.start()
            files.listing.result(timeout=240)
    assert files.outdated
    rewritten.write_text(LAYER, encoding="utf-8")

    files.start()
    files.listing.result(timeout=240)
    assert files.contains(deep)
    assert files.contains(deeper)  # deep.usda on disk names it
    assert not files.contains(tmp_path / "out.usda")


def test_what_an_edit_removed_from_memory_stays_listed(tmp_path: Path) -> None:
    scene, deep = tmp_path / "scene.usda", tmp_path / "deep.usda"
    deep.write_text(LAYER, encoding="utf-8")
    scene.write_text(VARIANT.format(name="./deep.usda"), encoding="utf-8")
    stage = usd_stage(UsdFileStage.open(scene))
    files = StageFiles(stage)
    with unreadable(deep):
        files.start()
        files.listing.result(timeout=240)
    stage.RemovePrim("/P")  # which can be undone
    scene.write_text(LAYER, encoding="utf-8")
    files.start()
    files.listing.result(timeout=240)
    assert files.contains(deep)


def test_a_missing_bare_name_is_looked_for_beside_its_layer(tmp_path: Path) -> None:
    folder = tmp_path / "sub"
    folder.mkdir()
    scene, part = tmp_path / "scene.usda", folder / "part.usda"
    scene.write_text('#usda 1.0\ndef "A" (references = @./sub/mid.usda@) {}\n', encoding="utf-8")
    mid = LAYER.replace('"P" {}', '"P" (references = @part.usda@) {}')
    (folder / "mid.usda").write_text(mid, encoding="utf-8")
    stage = usd_stage(UsdFileStage.open(scene))
    files = StageFiles(stage)
    files.start()
    files.listing.result(timeout=240)
    assert files.contains(part)

    part.write_text(VARIANT.format(name="deep.usda"), encoding="utf-8")  # deep.usda is missing too
    stage.DefinePrim("/New").GetReferences().AddReference("./sub/part.usda")
    assert files.outdated
    part.write_text(LAYER, encoding="utf-8")
    files.start()
    files.listing.result(timeout=240)
    assert files.contains(folder / "deep.usda")
    assert not files.contains(tmp_path / "out.usda")


def test_every_kind_of_name_in_memory_is_listed(nested: Path, tmp_path: Path) -> None:
    files = StageFiles(UsdFileStage.open(nested).usd_stage)
    nested.write_text('#usda 1.0\ndef "A" {}\n', encoding="utf-8")
    files.start()
    listed = files.listing.result(timeout=240)
    assert not isinstance(listed, SceneError)
    names = ("part.usda", "deep.usda", "bare.usda", "clip.2.usda", "gone.usda", "image.png", "lost.png")
    assert {path_key(str(tmp_path / name)) for name in names} <= listed.keys
    assert path_key(str(tmp_path / "gone.usda")) in listed.missing
    package = str(tmp_path / "pack.usdz")
    inside = list_files(str(nested), {package: ["./inner.usda"], f"{package}[b.usda]": ["inner.usda"]})
    assert path_key(package) in inside.missing
    assert path_key(str(tmp_path / "inner.usda")) not in inside.keys


EVERY_KIND = """#usda 1.0
(
    customLayerData = {
        asset data = @./layer_data.png@
        asset[] more = [@./layer_array.png@]
    }
    subLayers = [@./sub.usda@]
)
def "A" (
    active = false
    assetInfo = { asset identifier = @./info.usda@ }
    customData = { dictionary inner = { asset deep = @./nested_data.png@ } }
    delete references = @./deleted.usda@
    append payload = @./payload.usda@</P>
    clips = {
        dictionary default = {
            asset[] assetPaths = [@./clip.1.usda@]
            asset manifestAssetPath = @./manifest.usda@
            string templateAssetPath = "./clip.#.usda"
        }
    }
    prepend variantSets = "v"
)
{
    asset plain = @./plain.png@ ( customData = { asset a = @./attribute_data.png@ } )
    asset tiles = @./tiles.<UDIM>.png@
    asset share = @//files.example.invalid/share/tiles.<UDIM>.png@
    asset[] many = [@./one.png@, @./two.png@]
    asset animated.timeSamples = { 1: @./time1.png@, 2: @./time2.png@ }
    rel target = </A> ( customData = { asset a = @./relationship_data.png@ } )
    string text = "./not_a_file.png"
    variantSet "v" = {
        "x" (references = [@./variant.usda@, </B>]) {
            asset inside = @./inside_variant.png@
        }
    }
}
def "B" {}
"""


def test_the_names_in_memory_are_those_that_usd_finds() -> None:
    sdf, names = pxr("Sdf"), set[str]()
    # USD looks for the tiles, and must not contact the share here.
    text = EVERY_KIND.replace("//files.example.invalid/share/", "./on_share/")
    layer, copy = (sdf.Layer.CreateAnonymous(".usda") for _ in range(2))
    assert layer.ImportFromString(text)
    copy.TransferContent(layer)

    def note(name: str) -> str:
        names.add(name)
        return name

    pxr("UsdUtils").ModifyAssetPaths(copy, note)
    assert len(names) == 21
    assert list_stage_files.names_in(layer) == names  # pyright: ignore[reportUnknownMemberType]


def test_collecting_the_names_looks_nothing_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disk: list[str]
) -> None:
    file = tmp_path / "scene.usda"
    file.write_text(EVERY_KIND.replace("    subLayers = [@./sub.usda@]\n", ""), encoding="utf-8")
    files = StageFiles(UsdFileStage.open(file).usd_stage)

    def fail(*_arguments: object) -> object:
        raise AssertionError("looked a file up")

    # Everything in these that can reach a file, except in the process that lists.
    monkeypatch.setattr(list_stage_files, "UsdUtils", None)
    monkeypatch.setattr(list_stage_files.Ar, "GetResolver", fail)
    monkeypatch.setattr(os.path, "exists", fail)
    disk.clear()
    assert files.contains(tmp_path / "tiles.<UDIM>.png")
    assert files.contains(Path(f"{SHARE}/tiles.<UDIM>.png"))
    assert disk == []


def test_a_name_that_an_edit_adds_counts_at_once_and_is_then_listed(tmp_path: Path) -> None:
    scene, late, deep, out = (tmp_path / f"{name}.usda" for name in ("scene", "late", "deep", "out"))
    scene.write_text(LAYER, encoding="utf-8")
    late.write_text(VARIANT.format(name="./deep.usda"), encoding="utf-8")
    stage = usd_stage(UsdFileStage.open(scene))
    files = StageFiles(stage)
    files.start()
    files.listing.result(timeout=240)
    assert not files.outdated
    assert not files.contains(out)

    asset = pxr("Sdf").ValueTypeNames.Asset
    stage.GetPrimAtPath("/P").CreateAttribute("file", asset).Set("./late.usda")
    assert files.contains(late)
    with pytest.raises(SceneError, match=r"it names .*late\.usda since they were listed"):
        files.contains(out)
    assert files.outdated
    files.start()
    files.listing.result(timeout=240)
    assert not files.outdated
    assert files.contains(deep)
    assert not files.contains(out)


def test_a_layer_opened_and_rewritten_while_the_first_list_is_made(tmp_path: Path) -> None:
    scene, late, deep, out = (tmp_path / f"{name}.usda" for name in ("scene", "late", "deep", "out"))
    for path, text in ((scene, LAYER), (late, VARIANT.format(name="./deep.usda")), (deep, LAYER)):
        path.write_text(text, encoding="utf-8")
    stage = usd_stage(UsdFileStage.open(scene))
    files = StageFiles(stage)
    files.start()
    stage.DefinePrim("/New").GetReferences().AddReference("./late.usda")
    late.write_text(LAYER, encoding="utf-8")
    files.listing.result(timeout=240)
    assert files.contains(deep)
    assert files.outdated
    files.start()
    files.listing.result(timeout=240)
    assert not files.outdated
    assert not files.contains(out)


@pytest.mark.parametrize("defined_in", ["the stage", "a layer between", "no layer"])
def test_a_name_with_variables_is_evaluated_or_refused(tmp_path: Path, defined_in: str) -> None:
    scene, between, part, deep, out = (
        tmp_path / f"{name}.usda" for name in ("scene", "between", "part", "deep", "out")
    )
    refer = '#usda 1.0\n(defaultPrim = "P"{variables})\ndef "P" (references = @{name}@) {{}}\n'
    variables = '\nexpressionVariables = { string N = "deep" }\n'
    at_stage = variables if defined_in == "the stage" else ""
    at_between = variables if defined_in == "a layer between" else ""
    deep.write_text(LAYER, encoding="utf-8")
    part.write_text(VARIANT.format(name='`"./${N}.usda"`'), encoding="utf-8")
    between.write_text(refer.format(variables=at_between, name="./part.usda"), encoding="utf-8")
    scene.write_text(refer.format(variables=at_stage, name="./between.usda"), encoding="utf-8")

    # The files on disk are those that the stage opened: the list is complete.
    complete = StageFiles(UsdFileStage.open(scene).usd_stage)
    complete.start()
    complete.listing.result(timeout=240)
    assert not complete.contains(out)
    assert complete.contains(deep) is (defined_in != "no layer")

    files = StageFiles(UsdFileStage.open(scene).usd_stage)
    part.write_text(LAYER, encoding="utf-8")
    files.start()
    files.listing.result(timeout=240)
    if defined_in == "the stage":
        assert files.contains(deep)
        assert not files.contains(out)
        return
    for target in (deep, out):
        with pytest.raises(SceneError, match=r"part\.usda was saved by another program .*\$\{N\}"):
            files.contains(target)
    part.write_text(VARIANT.format(name='`"./${N}.usda"`'), encoding="utf-8")
    assert files.outdated
    files.start()
    files.listing.result(timeout=240)
    assert not files.contains(out)


def test_a_device_prefix_does_not_make_a_local_path_remote() -> None:
    for path in ("//?/C:/a/b.usda", r"\\?\C:\a\b.usda", r"\\.\C:\a\b.usda", r"\\?\Volume{1b-2}\b.usda"):
        assert not is_remote(path), path
    for path in (r"\\?\C:\a\b.usda", "//?/C:/a/b.usda", r"\\.\C:\a\b.usda"):
        assert path_key(path) == path_key(path[4:]), path
    if os.name == "nt":
        for path in (f"{SHARE}/a", r"\\?\UNC\host\share\a", "//?/C:/../UNC/host/share"):
            assert is_remote(path), path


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
    stage = UsdFileStage.open(file)
    with pytest.raises(SceneError, match="uses that file"):
        stage.export(part)
    assert part.read_text(encoding="utf-8") == LAYER
    files = StageFiles(stage.usd_stage)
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

    fake = fake_stage(str(layer))
    stage = UsdFileStage.open(file)
    monkeypatch.setattr(stage, "_stage", fake)
    with pytest.raises(SceneError, match="uses that file"):
        stage.export(target)
    files = finished(file, monkeypatch)
    monkeypatch.setattr(files, "_stage", fake)
    assert files.contains(target)
    assert target.read_text(encoding="utf-8") == LAYER


def test_stop_ends_the_process_and_prevents_a_new_one(
    file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    started, killed, runs = threading.Event(), threading.Event(), list[str]()

    def communicate(_in_memory: bytes) -> tuple[bytes, None]:
        started.set()
        assert killed.wait(30)
        return b"", None

    def start(root: str) -> object:
        runs.append(root)
        return SimpleNamespace(communicate=communicate, returncode=1, kill=killed.set)

    monkeypatch.setattr(usd_layers, "_start_process", start)
    running, late = (StageFiles(UsdFileStage.open(file).usd_stage) for _ in range(2))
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
    output = json.dumps({"keys": keys, "ids": [], "missing": [], "expressions": []}).encode()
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

    fake = fake_stage(f"{SHARE}/layer.usda")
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
        StageFiles(object())
