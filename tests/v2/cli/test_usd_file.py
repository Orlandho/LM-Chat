# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``scene.usd_file.UsdFileStage`` (through ``cli.session.open_stage``) on real usd-core.

The file on disk changes only through ``save``; two opens of one file do not share edits.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import pytest

from orlandodorival.lm_chat.cli.python_executor import StagePythonExecutor
from orlandodorival.lm_chat.cli.session import LayerAwareStage, open_stage
from orlandodorival.lm_chat.domain import (
    CreatePrim,
    DeletePrims,
    MovePrim,
    SceneApplyError,
    SceneError,
    SceneUnavailableError,
    SnapshotLimits,
)

from .helpers import (
    CRATE,
    EDIT_SUBLAYER,
    FORMATS,
    LID,
    copy_example,
    crate_stage,
    has_prim,
    layered_stage,
    on_disk,
    pxr,
    sample_stage,
    usd_stage,
)


def test_missing_file_is_unavailable(tmp_path: Path) -> None:
    with pytest.raises(SceneUnavailableError, match="no such file"):
        open_stage(tmp_path / "missing.usda")


def test_unreadable_file_is_unavailable(tmp_path: Path) -> None:
    broken = tmp_path / "broken.usda"
    broken.write_text('#usda 1.0\ndef Xform "World" {\n', encoding="utf-8")
    with pytest.raises(SceneUnavailableError, match="usd-core cannot open"):
        open_stage(broken)


# USD writes a letter such as ñ in a path expression, and then cannot read it.
_LEAVES_WHAT_USD_CANNOT_READ = """
from pxr import Sdf
expression = Sdf.PathExpression("/World/Old").ReplacePrefix("/World/Old", "/World/Señal")
stage.GetPrimAtPath("/World").CreateAttribute("e", Sdf.ValueTypeNames.PathExpression).Set(expression)
"""


@pytest.mark.parametrize("name", FORMATS)
def test_a_stage_that_usd_could_not_open_again_is_not_saved(tmp_path: Path, name: str) -> None:
    file = sample_stage(tmp_path, name)
    original, files = file.read_bytes(), sorted(tmp_path.iterdir())
    stage = open_stage(file)
    before = stage.checkpoint()
    assert StagePythonExecutor(stage).execute(_LEAVES_WHAT_USD_CANNOT_READ).error is None

    for save in (stage.save, lambda: stage.export(tmp_path / f"other_{name}")):
        with pytest.raises(SceneError, match="USD cannot read what it would hold, so no file changed"):
            save()
    assert file.read_bytes() == original
    assert sorted(tmp_path.iterdir()) == files

    stage.restore(before)
    stage.gateway.apply((CreatePrim("/World/New", "Cube"),))
    stage.save()
    assert has_prim(open_stage(file), "/World/New")


# As text: a crate file can hold it.
_LEAVES_A_LIST = 'stage.GetRootLayer().customLayerData = {"tags": ["a", "b"]}'


@pytest.mark.parametrize(
    "code",
    [_LEAVES_A_LIST, 'stage.DefinePrim("/World/New", "Not a type")'],
    ids=["list in a dictionary", "type name with spaces"],
)
def test_a_text_file_that_usd_could_not_open_again_does_not_replace_another(
    tmp_path: Path, code: str
) -> None:
    file, other = sample_stage(tmp_path, "stage.usda"), sample_stage(tmp_path, "other.usda")
    original, files = file.read_bytes(), sorted(tmp_path.iterdir())
    stage = open_stage(file)
    assert StagePythonExecutor(stage).execute(code).error is None
    for save in (stage.save, lambda: stage.export(other)):
        with pytest.raises(SceneError, match="USD cannot read what it would hold, so no file changed"):
            save()
    assert file.read_bytes() == other.read_bytes() == original
    assert sorted(tmp_path.iterdir()) == files


@pytest.mark.parametrize("code", [_LEAVES_WHAT_USD_CANNOT_READ, _LEAVES_A_LIST], ids=["expression", "list"])
def test_a_failed_undo_keeps_what_usd_cannot_read(tmp_path: Path, code: str) -> None:
    stage = open_stage(copy_example(tmp_path))
    assert StagePythonExecutor(stage).execute(code).error is None
    root = usd_stage(stage).GetRootLayer()
    before, text = stage.checkpoint(), root.ExportToString()
    stage.gateway.apply((CreatePrim("/World/New", "Cube"),))
    with pytest.raises(SceneError, match="could not restore the stage: USD cannot read what"):
        stage.restore(before)
    assert has_prim(stage, "/World/New")
    with pytest.raises(SceneApplyError) as raised:
        stage.gateway.apply((DeletePrims(("/World/New",)), DeletePrims(("/World/Nope",))))
    assert raised.value.rolled_back
    stage.gateway.apply((DeletePrims(("/World/New",)),))
    assert root.ExportToString() == text


@pytest.mark.parametrize(
    "prim",
    [
        'def Xform "Señal"\n{\n    custom pathExpression e = "Lamp"\n}\n',
        'def Xform "World" (\n    variants = { string v = "one" }\n    prepend variantSets = "v"\n)\n{\n'
        '    variantSet "v" = {\n        "one" {\n            def Xform "Room"\n            {\n'
        '                custom pathExpression e = "Lamp"\n            }\n        }\n    }\n}\n',
    ],
    ids=["accent", "variant"],
)
def test_a_good_file_that_usd_would_write_unreadable_is_kept(tmp_path: Path, prim: str) -> None:
    """USD keeps a relative expression with the whole path, and in these two that is not readable text."""
    file = tmp_path / "stage.usda"
    file.write_text(f"#usda 1.0\n{prim}", encoding="utf-8")
    original = file.read_bytes()
    stage = open_stage(file)
    root = usd_stage(stage).GetRootLayer()
    before = root.ExportToString()
    with pytest.raises(SceneApplyError) as raised:
        stage.gateway.apply((CreatePrim("/New", "Cube"), DeletePrims(("/Nope",))))
    assert raised.value.rolled_back
    assert root.ExportToString() == before

    stage.gateway.apply((CreatePrim("/New", "Cube"),))
    with pytest.raises(SceneError, match="USD cannot read what it would hold, so no file changed"):
        stage.save()
    assert file.read_bytes() == original


def test_an_undo_that_cannot_restore_one_layer_changes_none(tmp_path: Path) -> None:
    (tmp_path / "a.usda").write_text('#usda 1.0\ndef "Sub"\n{\n}\n', encoding="utf-8")
    file = tmp_path / "root.usda"
    file.write_text(
        "#usda 1.0\n(\n    subLayers = [@./a.usda@]\n)\n"
        'def Xform "Señal"\n{\n    custom pathExpression e = "Lamp"\n}\n',
        encoding="utf-8",
    )
    stage = open_stage(file)
    layers = usd_stage(stage).GetLayerStack(includeSessionLayers=False)
    before = stage.checkpoint()
    for layer in layers:
        pxr("Sdf").CreatePrimInLayer(layer, "/New")
    edited = [layer.ExportToString() for layer in layers]
    with pytest.raises(SceneError, match="could not restore the stage: USD cannot read what"):
        stage.restore(before)
    assert [layer.ExportToString() for layer in layers] == edited


_PART = '#usda 1.0\n(\n    defaultPrim = "Part"\n)\ndef "Part"\n{\n}\n'


@pytest.mark.parametrize("broken", ["a.usda", "b.usda"])
def test_an_undo_that_cannot_read_a_reference_again_changes_no_layer(tmp_path: Path, broken: str) -> None:
    references = [tmp_path / "a.usda", tmp_path / "b.usda"]
    for reference in references:
        reference.write_text(_PART, encoding="utf-8")
    file = tmp_path / "root.usda"
    file.write_text(
        '#usda 1.0\ndef Xform "World" (\n    references = [@./a.usda@, @./b.usda@]\n)\n{\n}\n',
        encoding="utf-8",
    )
    stage = open_stage(file)
    before = stage.checkpoint()
    find = pxr("Sdf").Layer.FindOrOpen
    layers = [usd_stage(stage).GetRootLayer(), *(find(str(reference)) for reference in references)]
    for layer in layers:
        pxr("Sdf").CreatePrimInLayer(layer, "/New")
    edited = [layer.ExportToString() for layer in layers]
    (tmp_path / broken).write_text("#usda 1.0\nnot USD", encoding="utf-8")
    with pytest.raises(SceneError, match=f"could not restore the stage: USD cannot read .*{broken}"):
        stage.restore(before)
    assert [layer.ExportToString() for layer in layers] == edited


def test_an_undo_ignores_a_layer_without_a_file_that_only_the_edits_use(tmp_path: Path) -> None:
    stage = open_stage(copy_example(tmp_path))
    before = stage.checkpoint()
    result = StagePythonExecutor(stage).execute(f"""
from pxr import Sdf
layer = Sdf.Layer.New(Sdf.FileFormat.FindById("usda"), {str(tmp_path / "new.usda")!r})
Sdf.CreatePrimInLayer(layer, "/Part")
stage.DefinePrim("/World/New").GetReferences().AddReference(layer.identifier, "/Part")
raise ValueError("stop")
""")
    assert result.error is not None
    assert "rolled back to how it was before the run" in result.error
    assert stage.checkpoint() == before


def test_an_undo_puts_back_a_reference_that_the_stage_uses_again(tmp_path: Path) -> None:
    """While the edited stage does not use it, only the restored root layer shows that it must."""
    reference = tmp_path / "part.usda"
    reference.write_text(_PART, encoding="utf-8")
    file = tmp_path / "root.usda"
    file.write_text(
        '#usda 1.0\ndef Xform "World" (\n    references = @./part.usda@\n)\n{\n}\n', encoding="utf-8"
    )
    stage = open_stage(file)
    before = stage.checkpoint()
    part = pxr("Sdf").Layer.FindOrOpen(str(reference))
    pxr("Sdf").CreatePrimInLayer(part, "/Part/New")
    usd_stage(stage).GetPrimAtPath("/World").GetReferences().ClearReferences()
    assert part.identifier not in {layer.identifier for layer in usd_stage(stage).GetUsedLayers()}
    stage.restore(before)
    assert not has_prim(stage, "/World/New")


@pytest.mark.parametrize("name", ["broken.usda", "broken.usdc"])
def test_a_file_that_usd_cannot_read_is_unavailable(tmp_path: Path, name: str) -> None:
    """As text USD cannot open it. As a crate file it can, and then cannot read the value."""
    broken = tmp_path / name
    stage = open_stage(copy_example(tmp_path))
    StagePythonExecutor(stage).execute(
        f"{_LEAVES_WHAT_USD_CANNOT_READ}\nstage.GetRootLayer().Export({str(broken)!r})"
    )
    assert broken.is_file()
    with pytest.raises(SceneUnavailableError, match=r"usd-core cannot open .*pathExpression"):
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


def test_save_refuses_a_file_that_changedon_disk(tmp_path: Path) -> None:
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


_SAVES = {
    "without a change": "stage.GetRootLayer().Save(force=True)",
    "the same content again": 'stage.DefinePrim("/World/T"); stage.RemovePrim("/World/T"); stage.Save()',
    "a change": 'stage.DefinePrim("/World/T"); stage.Save()',
    "and then changes more": 'stage.GetRootLayer().Save(force=True); stage.DefinePrim("/World/T")',
}


@pytest.mark.parametrize("name", FORMATS)
@pytest.mark.parametrize("code", _SAVES.values(), ids=_SAVES)
def test_save_works_after_code_saved_the_root_layer(tmp_path: Path, name: str, code: str) -> None:
    file = sample_stage(tmp_path, name)
    os.utime(file, ns=(10**18, 10**18))  # so that every write gives it another time
    stage = open_stage(file)
    assert StagePythonExecutor(stage).execute(code).error is None
    assert file.stat().st_mtime_ns != 10**18
    stage.gateway.apply((CreatePrim(CRATE, "Cube"),))
    assert stage.save() == file

    saved = open_stage(file)
    assert has_prim(saved, CRATE)
    assert has_prim(saved, "/World/T") is has_prim(stage, "/World/T")


_IN_A_BLOCK = """
from pxr import Sdf
layer = stage.GetRootLayer()
with Sdf.ChangeBlock():  # USD holds back what tells of a change
    Sdf.CreatePrimInLayer(layer, "/World/T")
    layer.Save()
    del layer.GetPrimAtPath("/World").nameChildren["T"]
"""


@pytest.mark.parametrize("name", FORMATS)
@pytest.mark.parametrize(
    "code",
    ['stage.DefinePrim("/World/T"); stage.Save(); stage.RemovePrim("/World/T")', _IN_A_BLOCK],
    ids=["one by one", "in a block"],
)
def test_what_code_saved_is_replaced_when_the_stage_is_as_it_was_opened(
    tmp_path: Path, name: str, code: str
) -> None:
    """The stage has nothing new, but its file does."""
    file = sample_stage(tmp_path, name)
    stage = open_stage(file)
    assert StagePythonExecutor(stage).execute(code).error is None
    assert has_prim(open_stage(file), "/World/T")
    assert isinstance(stage, LayerAwareStage)
    assert stage.changed
    stage.save()
    assert not has_prim(open_stage(file), "/World/T")


@pytest.mark.parametrize("code", _SAVES.values(), ids=_SAVES)
def test_save_refuses_a_file_that_changed_after_code_saved_it(tmp_path: Path, code: str) -> None:
    file = copy_example(tmp_path)
    stage = open_stage(file)
    assert StagePythonExecutor(stage).execute(code).error is None
    theirs = file.read_text(encoding="utf-8") + "# someone else's comment\n"
    file.write_text(theirs, encoding="utf-8")
    stage.gateway.apply((CreatePrim(CRATE, "Cube"),))
    with pytest.raises(SceneError, match="changed on disk"):
        stage.save()
    assert file.read_text(encoding="utf-8") == theirs


def test_save_refuses_when_code_saved_the_root_layer_as_another_file(tmp_path: Path) -> None:
    """That save says nothing about the file of the stage."""
    file, other = copy_example(tmp_path), tmp_path / "other.usda"
    stage = open_stage(file)
    code = f"""
from pxr import Sdf
layer = stage.GetRootLayer()
name = layer.identifier
layer.identifier = Sdf.Layer.CreateIdentifier({str(other)!r}, layer.GetFileFormatArguments())
layer.Save(force=True)
layer.identifier = name
"""
    file.write_text("#usda 1.0\n# someone else's version\n", encoding="utf-8")
    assert StagePythonExecutor(stage).execute(code).error is None
    assert other.is_file()
    stage.gateway.apply((CreatePrim(CRATE, "Cube"),))
    with pytest.raises(SceneError, match="changed on disk"):
        stage.save()


@pytest.mark.parametrize("name", ["base.usda", "part.usda"])
def test_export_refuses_a_file_the_stage_is_made_of(tmp_path: Path, name: str) -> None:
    stage = open_stage(layered_stage(tmp_path))
    text = (tmp_path / name).read_text(encoding="utf-8")

    with pytest.raises(SceneError, match="uses that file"):
        stage.export(tmp_path / name)

    assert (tmp_path / name).read_text(encoding="utf-8") == text


@pytest.mark.parametrize(("failures", "saved"), [(2, True), (99, False)])
def test_a_save_waits_a_moment_for_a_file_in_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failures: int, saved: bool
) -> None:
    file = copy_example(tmp_path)
    original = file.read_bytes()
    stage = open_stage(file)
    stage.gateway.apply((CreatePrim(CRATE, "Cube"),))
    replace, calls = Path.replace, list[Path]()

    def in_use(self: Path, target: Path) -> Path:
        calls.append(self)
        if len(calls) <= failures:
            raise PermissionError(13, "The file is in use")
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", in_use)
    if saved:
        stage.save()
        assert has_prim(open_stage(file), CRATE)
    else:
        with pytest.raises(SceneError, match=r"could not write .*The file is in use"):
            stage.save()
        assert file.read_bytes() == original
    assert len(calls) == (3 if saved else 4)
    assert list(tmp_path.glob("*.usda")) == [file]  # no temporary file stays


def test_a_temporary_file_in_use_does_not_hide_why_a_save_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = open_stage(copy_example(tmp_path))
    stage.gateway.apply((CreatePrim(CRATE, "Cube"),))

    def fails(reason: str) -> Callable[..., None]:
        def fail(*_args: object, **_options: object) -> None:
            raise PermissionError(13, reason)

        return fail

    monkeypatch.setattr(Path, "replace", fails("target in use"))
    monkeypatch.setattr(Path, "unlink", fails("temporary file in use"))
    with pytest.raises(SceneError, match="target in use"):
        stage.save()


def test_a_read_only_file_is_not_replaced(tmp_path: Path) -> None:
    file = copy_example(tmp_path)
    text = file.read_text(encoding="utf-8")
    stage = open_stage(file)
    stage.gateway.apply((CreatePrim(CRATE, "Cube"),))
    file.chmod(0o444)
    try:
        if os.access(file, os.W_OK):
            pytest.skip("this user can write every file")
        with pytest.raises(SceneError, match="read-only"):
            stage.save()
    finally:
        file.chmod(0o644)
    assert file.read_text(encoding="utf-8") == text


@pytest.mark.parametrize("name", ["stage.usdc", "stage.usd"])
def test_a_crate_stage_can_be_saved_after_a_restore_and_stays_crate(tmp_path: Path, name: str) -> None:
    file = crate_stage(tmp_path, name)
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
    file = crate_stage(tmp_path, name)
    stage = open_stage(file)
    with pytest.raises(SceneApplyError):
        stage.gateway.apply((CreatePrim(LID, "Cube"), DeletePrims(("/World/Nope",))))
    stage.gateway.apply((CreatePrim(CRATE, "Cube"),))

    stage.save()

    assert file.read_bytes().startswith(b"PXR-USDC")
    assert has_prim(open_stage(file), CRATE)


@pytest.mark.parametrize("comment", [None, "a comment"])
@pytest.mark.parametrize("name", FORMATS)
def test_undoing_a_saved_change_can_be_saved(tmp_path: Path, name: str, comment: str | None) -> None:
    file = sample_stage(tmp_path, name)
    if comment is not None:
        layer = pxr("Sdf").Layer.OpenAsAnonymous(str(file))
        layer.comment = comment
        assert layer.Export(str(file), args={"format": "usdc"} if name.endswith(".usd") else {})
    original = on_disk(file)
    stage = open_stage(file)
    assert isinstance(stage, LayerAwareStage)
    before = stage.checkpoint()
    stage.gateway.apply((DeletePrims(("/World",)), CreatePrim("/Crate", "Cube")))
    stage.save()
    deleted = stage.checkpoint()
    assert "Crate" in on_disk(file)

    for checkpoint, crate in ((before, False), (deleted, True), (before, False)):  # undo, back, undo
        stage.restore(checkpoint)
        assert stage.checkpoint() == checkpoint
        assert stage.changed
        stage.save()
        assert not stage.changed
        assert ('"Crate"' in on_disk(file)) is crate
    assert on_disk(file) == original


@pytest.mark.parametrize("name", FORMATS)
def test_undoing_a_save_made_by_code_can_be_saved(tmp_path: Path, name: str) -> None:
    file = sample_stage(tmp_path, name)
    original = on_disk(file)
    stage = open_stage(file)
    assert isinstance(stage, LayerAwareStage)
    before = stage.checkpoint()
    code = "stage.DefinePrim('/World/Crate', 'Cube')\nstage.Save()"
    assert StagePythonExecutor(stage).execute(code).error is None
    assert not stage.changed
    assert on_disk(file) != original

    stage.restore(before)

    assert stage.changed
    stage.save()
    assert on_disk(file) == original


@pytest.mark.parametrize("saved_by_code", [False, True])
@pytest.mark.parametrize("name", ["base.usda", "base.usdc", "base.usd"])
def test_undo_of_a_sublayer_edit_in_each_format(tmp_path: Path, name: str, saved_by_code: bool) -> None:
    root = layered_stage(tmp_path)
    if name != "base.usda":
        text = pxr("Sdf").Layer.OpenAsAnonymous(str(tmp_path / "base.usda"))
        assert text.Export(str(tmp_path / name), args={"format": "usdc"} if name.endswith(".usd") else {})
        root.write_text(root.read_text(encoding="utf-8").replace("base.usda", name), encoding="utf-8")
    stage = open_stage(root)
    assert isinstance(stage, LayerAwareStage)
    before = stage.checkpoint()
    code = EDIT_SUBLAYER + ("stage.GetLayerStack()[-1].Save()\n" if saved_by_code else "")
    assert StagePythonExecutor(stage).execute(code).error is None
    stage.gateway.apply((CreatePrim(CRATE, "Cube"),))
    stage.save()
    assert has_prim(open_stage(root), CRATE)

    stage.restore(before)
    assert stage.checkpoint() == before
    # A file the code saved still holds the edit: undo is in memory, and that must be said.
    assert stage.changed_sublayers == ((str((tmp_path / name).resolve()),) if saved_by_code else ())
    assert ("42" in on_disk(tmp_path / name)) is saved_by_code

    stage.save()
    assert "Crate" not in on_disk(root)


@pytest.mark.parametrize("name", FORMATS)
def test_a_failed_batch_keeps_earlier_unsaved_edits_savable(tmp_path: Path, name: str) -> None:
    file = sample_stage(tmp_path, name)
    stage = open_stage(file)
    before = stage.checkpoint()
    stage.gateway.apply((CreatePrim(CRATE, "Cube"),))
    stage.save()
    stage.restore(before)
    with pytest.raises(SceneApplyError):
        stage.gateway.apply((CreatePrim(LID, "Cube"), DeletePrims(("/World/Nope",))))

    stage.save()

    saved = open_stage(file)
    assert not has_prim(saved, CRATE)
    assert not has_prim(saved, LID)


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


@pytest.mark.parametrize("name", FORMATS)
def test_a_moved_default_prim_is_saved_and_undone(tmp_path: Path, name: str) -> None:
    file = sample_stage(tmp_path, name)
    stage = open_stage(file)
    layer = usd_stage(stage).GetRootLayer()
    layer.defaultPrim = "World"
    before = stage.checkpoint()
    stage.gateway.apply((MovePrim("/World", "/Scene"),))
    stage.save()
    assert usd_stage(open_stage(file)).GetDefaultPrim().GetName() == "Scene"
    stage.restore(before)
    stage.save()
    assert usd_stage(open_stage(file)).GetDefaultPrim().GetName() == "World"
