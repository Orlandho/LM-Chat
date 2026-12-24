# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What undo keeps of a stage file, and that it stays exact when code does unexpected things.

``test_undo_random`` checks the texts after random edits. Here are the size of a step, the work
that a small change costs, and each way to change a layer that the scene operations do not name.
"""

from __future__ import annotations

import builtins
from collections import deque
from collections.abc import Callable, Iterator
from pathlib import Path
from textwrap import indent
from typing import Any
from weakref import WeakKeyDictionary

import pytest

from orlandodorival.lm_chat.cli.python_executor import StagePythonExecutor
from orlandodorival.lm_chat.domain import (
    BindMaterial,
    CreatePrim,
    DeletePrims,
    GroupPrims,
    MovePrim,
    SceneApplyError,
    SceneError,
    SceneOp,
    SetAttribute,
    SetTransform,
)
from orlandodorival.lm_chat.scene import layer_history, usd_reparent
from orlandodorival.lm_chat.scene.undo_limit import drop_oldest
from orlandodorival.lm_chat.scene.usd_file import UsdFileStage

from .helpers import on_disk, pxr, usd_stage

PRIMS = 1_500
CHAIR = """
def Xform "Chair" (
    variants = {
        string look = "plain"
    }
    variantSets = "look"
)
{
    rel near = </World/Cube_3>
    variantSet "look" = {
        "plain" {
            def Sphere "Knob"
            {
            }
        }
        "rich" {
            def Sphere "Knob"
            {
                rel near = </World/Cube_3>
            }
        }
    }
}
"""

SMALL: tuple[SceneOp, ...] = (
    SetTransform("/World/Cube_7", (1.0, 2.0, 3.0), (10.0, 20.0, 30.0), (2.0, 2.0, 2.0)),
    SetAttribute("/World/Cube_7", "size", 5.0),
    CreatePrim("/World/New", "Cube"),
    DeletePrims(("/World/Cube_7",)),
    BindMaterial("/World/Cube_7", "/World/Red"),
    GroupPrims(("/World/Cube_3", "/World/Cube_4")),
    MovePrim("/World/Cube_3", "/World/Cube_9/Inside"),
)


@pytest.fixture
def stage(tmp_path: Path) -> UsdFileStage:
    """A stage that is large next to one prim: many cubes, and a prim with variants."""
    cubes = "".join(
        f'    def Cube "Cube_{number}"\n    {{\n'
        f"        double3 xformOp:translate = ({number / 7}, {number / 11}, {number / 13})\n"
        '        uniform token[] xformOpOrder = ["xformOp:translate"]\n    }\n'
        for number in range(PRIMS)
    )
    file = tmp_path / "cubes.usda"
    file.write_text(
        f'#usda 1.0\ndef Xform "World"\n{{\n{cubes}    def Material "Red"\n    {{\n    }}\n}}\n{CHAIR}',
        encoding="utf-8",
    )
    opened = UsdFileStage.open(file)
    _root_layers[opened] = usd_stage(opened).GetRootLayer()
    return opened


@pytest.fixture
def kept() -> Iterator[list[Any]]:
    """What the code of a test leaves behind in ``builtins.kept``, taken away at the end."""
    left: list[Any] = []
    builtins.__dict__["kept"] = left
    yield left
    del builtins.__dict__["kept"]
    for item in left:
        item.Revoke()


_root_layers: WeakKeyDictionary[UsdFileStage, Any] = WeakKeyDictionary()


def root_layer(stage: UsdFileStage) -> Any:  # noqa: ANN401 - a pxr layer
    """Not from ``stage.usd_stage``: once code can have the stage, undo keeps and compares whole texts."""
    return _root_layers[stage]


def root_text(stage: UsdFileStage) -> str:
    return root_layer(stage).ExportToString()


def run(stage: UsdFileStage, code: str) -> None:
    assert StagePythonExecutor(stage).execute(code).error is None


# --------------------------------------------------------------------------- what a step costs


@pytest.mark.parametrize("op", SMALL, ids=lambda op: type(op).__name__)
def test_a_step_keeps_only_what_the_operation_replaced(stage: UsdFileStage, op: SceneOp) -> None:
    text = root_text(stage)
    before = stage.checkpoint()
    assert stage.undo_bytes == 0

    stage.gateway.apply((op,))

    after, changed = stage.checkpoint(), root_text(stage)
    assert 0 < stage.undo_bytes < 1_500
    assert changed != text
    for checkpoint, expected in ((before, text), (after, changed), (before, text)):  # undo, back, undo
        stage.restore(checkpoint)
        assert root_text(stage) == expected
        assert stage.checkpoint() == checkpoint


def test_a_change_that_many_prims_take_through_a_reference_is_kept_once(tmp_path: Path) -> None:
    copies = "".join(f'def "Copy_{n}" (\n    references = </Part>\n)\n{{\n}}\n' for n in range(1_100))
    file = tmp_path / "copies.usda"
    file.write_text(f'#usda 1.0\ndef Xform "Part"\n{{\n    def Cube "Body"\n    {{\n    }}\n}}\n{copies}')
    stage = UsdFileStage.open(file)
    layer = usd_stage(stage).GetRootLayer()
    before, text = stage.checkpoint(), layer.ExportToString()
    stage.gateway.apply((SetTransform("/Part/Body", (1.0, 2.0, 3.0)), CreatePrim("/Part/New", "Cube")))
    after = stage.checkpoint()
    assert after != before
    assert 0 < stage.undo_bytes < 1_500
    stage.restore(before)
    assert layer.ExportToString() == text


def test_a_small_change_does_not_read_the_whole_layer(
    stage: UsdFileStage, monkeypatch: pytest.MonkeyPatch
) -> None:
    size = len(root_text(stage))
    held = [stage.checkpoint()]
    layer_type = pxr("Sdf").Layer
    export: Callable[[Any], str] = layer_type.ExportToString
    exported: list[int] = []

    def counted(layer: Any) -> str:  # noqa: ANN401 - a pxr layer
        text = export(layer)
        exported.append(len(text))
        return text

    monkeypatch.setattr(layer_type, "ExportToString", counted)
    for number in range(20):
        stage.gateway.apply((SetTransform(f"/World/Cube_{number}", (float(number), 0.0, 0.0)),))
        held.append(stage.checkpoint())
    assert sum(exported) < size / 5


def test_a_change_of_most_of_the_layer_keeps_one_copy_of_it(stage: UsdFileStage) -> None:
    text, before = root_text(stage), stage.checkpoint()
    stage.gateway.apply(tuple(SetAttribute(f"/World/Cube_{n}", "size", 3.0) for n in range(PRIMS)))
    after, changed = stage.checkpoint(), root_text(stage)
    assert 1_500 < stage.undo_bytes < len(text) / 2  # compressed
    stage.restore(before)
    assert root_text(stage) == text
    stage.restore(after)
    assert root_text(stage) == changed


def test_the_memory_of_a_step_is_free_when_nobody_holds_it(stage: UsdFileStage) -> None:
    steps: deque[str] = deque()
    for number in range(10):
        steps.append(stage.checkpoint())
        stage.gateway.apply((SetAttribute("/World/Cube_7", "size", float(number)),))
    all_steps = stage.undo_bytes

    assert drop_oldest(steps, lambda: stage.undo_bytes, all_steps) == 0
    assert drop_oldest(steps, lambda: stage.undo_bytes, all_steps // 2) + len(steps) == 10
    assert 4 <= len(steps) <= 5
    assert 0 < stage.undo_bytes <= all_steps // 2
    drop_oldest(steps, lambda: stage.undo_bytes, 0)
    assert len(steps) == 1  # never the newest one
    stage.restore(steps[0])
    assert usd_stage(stage).GetAttributeAtPath("/World/Cube_7.size").Get() == 8.0
    steps.clear()
    assert stage.undo_bytes == 0


def test_a_checkpoint_that_nobody_holds_cannot_be_restored(stage: UsdFileStage) -> None:
    text = "".join(stage.checkpoint())  # a plain string, which holds nothing
    assert text == stage.checkpoint()  # nothing changed
    stage.gateway.apply((CreatePrim("/New", "Cube"),))
    changed = root_text(stage)
    with pytest.raises(SceneError, match=r"cubes\.usda is no longer kept") as caught:
        stage.restore(text)
    assert "SDF_FORMAT_ARGS" not in str(caught.value)
    assert root_text(stage) == changed


def test_a_change_that_is_changed_back_by_hand_is_no_change(stage: UsdFileStage) -> None:
    before, content = stage.checkpoint(), stage.content_id()
    stage.gateway.apply((SetAttribute("/World/Cube_7", "size", 5.0),))
    run(stage, "stage.GetPrimAtPath('/World').SetMetadata('comment', 'by code')")
    assert stage.checkpoint() != before
    assert stage.content_id() != content
    run(stage, "stage.GetPrimAtPath('/World').ClearMetadata('comment')")
    stage.gateway.apply((CreatePrim("/World/New", "Cube"), DeletePrims(("/World/New",))))
    assert stage.checkpoint() != before
    run(stage, "stage.GetPrimAtPath('/World/Cube_7').RemoveProperty('size')")
    assert stage.checkpoint() == before
    assert stage.content_id() == content
    assert not stage.changed


def test_a_checkpoint_is_not_equal_to_what_is_no_checkpoint(stage: UsdFileStage) -> None:
    checkpoint: object = stage.checkpoint()
    assert checkpoint != None  # noqa: E711 - it is the comparison that is tested
    assert checkpoint != 5
    assert checkpoint != "another text"


def _move_that_usd_cannot_read_again(stage: UsdFileStage, monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:
    """USD writes the new path to the expression, and then refuses to read it: the name is not ASCII.

    The operation itself refuses that, so it is made blind to it here. Undo must not depend on it: there
    may be other things that USD writes and cannot read.

    Returns:
        The checkpoint and the text from before the move.
    """
    layer, sdf = root_layer(stage), pxr("Sdf")
    parts = sdf.AttributeSpec(layer.GetPrimAtPath("/Chair"), "parts", sdf.ValueTypeNames.PathExpression)
    parts.default = sdf.PathExpression("/World/Cube_3")
    before, text = stage.checkpoint(), root_text(stage)

    def accept(*_: object) -> None: ...

    with monkeypatch.context() as patched:
        patched.setattr(usd_reparent, "_check_readable", accept)
        stage.gateway.apply((MovePrim("/World/Cube_3", "/World/Señal"),))
    assert root_text(stage).count("/World/Señal") == 3  # in the relationships too
    return before, text


def test_a_comparison_does_not_change_what_undo_does(
    stage: UsdFileStage, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CLI compares after Ctrl-C, and the user may answer with ``/undo``."""
    before, text = _move_that_usd_cannot_read_again(stage, monkeypatch)
    for _ in range(2):
        assert stage.checkpoint() != before
    stage.restore(before)
    assert root_text(stage) == text


def test_an_undo_that_the_layer_refuses_can_be_tried_again(
    stage: UsdFileStage, monkeypatch: pytest.MonkeyPatch
) -> None:
    before, text = _move_that_usd_cannot_read_again(stage, monkeypatch)

    def refuse(_: object) -> None:
        raise SceneError("could not restore the stage: no")

    with monkeypatch.context() as patched:
        patched.setattr(layer_history.LayerHistory, "_fill_layer", refuse)
        with pytest.raises(
            SceneError, match="could not restore the stage: no"
        ):  # not that USD cannot read it
            stage.restore(before)
    assert root_text(stage) != text
    stage.restore(before)
    assert root_text(stage) == text


@pytest.mark.parametrize("name", ["a.usda", "a.usdc"])
@pytest.mark.parametrize("refuse", ["SetPermissionToEdit(False)", "SetMuted(True)"])
def test_code_that_leaves_layers_that_refuse_edits_can_be_undone(
    tmp_path: Path, name: str, refuse: str
) -> None:
    sdf = pxr("Sdf")
    part = sdf.Layer.CreateAnonymous(".usda")
    sdf.CreatePrimInLayer(part, "/Part")
    part.Export(str(tmp_path / name))
    file = tmp_path / "root.usda"
    file.write_text(f'#usda 1.0\n(\n    subLayers = [@./{name}@]\n)\ndef "World"\n{{\n}}\n', encoding="utf-8")
    stage = UsdFileStage.open(file)
    layers = usd_stage(stage).GetLayerStack(includeSessionLayers=False)
    before, texts = stage.checkpoint(), [layer.ExportToString() for layer in layers]
    code = (
        "from pxr import Sdf\nlayers = stage.GetLayerStack(includeSessionLayers=False)\n"
        f"for layer in layers:\n    Sdf.CreatePrimInLayer(layer, '/New')\n    layer.{refuse}\n"
    )
    failed = StagePythonExecutor(stage).execute(f"{code}raise ValueError('stop')")
    assert "rolled back to how it was before the run" in str(failed.error)
    assert [layer.ExportToString() for layer in layers] == texts

    for layer in layers:
        layer.SetPermissionToEdit(True)
    run(stage, code)
    stage.restore(before)
    assert [layer.ExportToString() for layer in layers] == texts
    for layer in layers:  # nothing that USD kept aside comes back
        layer.SetMuted(False)
    assert [layer.ExportToString() for layer in layers] == texts


def test_an_undo_reads_what_it_puts_back_once(stage: UsdFileStage, monkeypatch: pytest.MonkeyPatch) -> None:
    before = stage.checkpoint()
    run(stage, "stage.GetRootLayer().comment = 'x'")
    layer_type: Any = pxr("Sdf").Layer
    read: Callable[[object, str], bool] = layer_type.ImportFromString
    texts: list[str] = []

    def count(layer: object, text: str) -> bool:
        texts.append(text)
        return read(layer, text)

    monkeypatch.setattr(layer_type, "ImportFromString", count)
    stage.restore(before)
    assert len(texts) == 1


def test_a_crate_file_with_a_large_array_is_saved_twice_and_undone(tmp_path: Path) -> None:
    """USD maps the file for such an array, and undo keeps the array: that must not stop a save on Windows."""
    file, sdf = tmp_path / "mesh.usdc", pxr("Sdf")
    layer = sdf.Layer.CreateAnonymous(".usda")
    mesh = sdf.PrimSpec(layer, "Mesh", sdf.SpecifierDef, "Mesh")
    sizes = sdf.AttributeSpec(mesh, "sizes", sdf.ValueTypeNames.FloatArray)
    sizes.default = pxr("Vt").FloatArray([number / 7 for number in range(20_000)])
    layer.Export(str(file))
    stage = UsdFileStage.open(file)
    texts, held = [usd_stage(stage).GetRootLayer().ExportToString()], [stage.checkpoint()]
    for number in range(3):
        stage.gateway.apply((SetTransform("/Mesh", (float(number), 0.0, 0.0)),))
        assert stage.save() == file
        texts.append(on_disk(file))
        held.append(stage.checkpoint())
    for text, checkpoint in zip(texts[::-1], held[::-1], strict=True):
        stage.restore(checkpoint)
        assert usd_stage(stage).GetRootLayer().ExportToString() == text


# --------------------------------------------------------------------------- changes that no operation names


def test_code_is_reverted_although_its_change_sends_no_notice(stage: UsdFileStage) -> None:
    text, before = root_text(stage), stage.checkpoint()
    run(
        stage,
        "import builtins\nfrom pxr import Sdf\nblock = Sdf.ChangeBlock()\nblock.__enter__()\n"
        "builtins.block = block\nstage.GetRootLayer().comment = 'late'",
    )
    try:
        assert stage.checkpoint() != before
        assert stage.changed
        stage.restore(before)
        assert root_text(stage) == text
    finally:
        builtins.__dict__.pop("block").__exit__(None, None, None)
    assert root_text(stage) == text
    assert stage.checkpoint() == before


def test_operations_can_be_undone_while_code_holds_back_the_notices(stage: UsdFileStage) -> None:
    run(
        stage,
        "import builtins\nfrom pxr import Sdf\nblock = Sdf.ChangeBlock()\nblock.__enter__()\n"
        "builtins.block = block",
    )
    try:
        text, before, content = root_text(stage), stage.checkpoint(), stage.content_id()
        stage.gateway.apply((SetAttribute("/World/Cube_7", "size", 5.0),))
        changed = root_text(stage)
        assert changed != text
        assert stage.checkpoint() != before
        assert stage.content_id() != content
        assert stage.changed
        with pytest.raises(SceneApplyError) as caught:
            stage.gateway.apply((SetAttribute("/World/Cube_7", "size", 6.0), DeletePrims(("/No",))))
        assert caught.value.rolled_back
        assert root_text(stage) == changed
        stage.restore(before)
        assert root_text(stage) == text
    finally:
        builtins.__dict__.pop("block").__exit__(None, None, None)
    assert root_text(stage) == text


# Each one is an edit, and the last ones hide it: all in one notice, which names only another path.
ANSWERS = {
    "of another prim": "layer.GetPrimAtPath('/World/Cube_9').documentation = 'answer'",
    "in a variant": "layer.GetPrimAtPath('/Chair{look=rich}Knob').documentation = 'answer'",
    "below a changed prim": "layer.GetPrimAtPath('/World').typeName = 'Scope'\n"
    "layer.GetPrimAtPath('/World/Cube_9').documentation = 'answer'",
    "in a variant with the attribute": "layer.GetAttributeAtPath('/World/Cube_7.size').default = 4.0\n"
    "layer.GetPrimAtPath('/Chair{look=rich}Knob').documentation = 'answer'",
}


@pytest.mark.parametrize("answer", ANSWERS.values(), ids=ANSWERS.keys())
def test_an_edit_that_answers_an_operation_is_part_of_its_step(
    stage: UsdFileStage, kept: list[Any], answer: str
) -> None:
    """Code can listen to the stage and edit it too. In a variant not selected, the stage does not show it."""
    run(
        stage,
        "from pxr import Sdf, Tf, Usd\nlayer = stage.GetRootLayer()\ncount = [0]\n"
        "def answer(notice, sender):\n"
        "    count[0] += 1\n"
        "    if count[0] == 1:\n        with Sdf.ChangeBlock():\n"
        f"{indent(answer, ' ' * 12)}\n"
        "kept.append(Tf.Notice.Register(Usd.Notice.ObjectsChanged, answer, stage))\n"
        "kept[0].calls = answer",  # USD holds it weakly: the garbage collector could take it
    )
    assert len(kept) == 1
    text, before = root_text(stage), stage.checkpoint()
    stage.gateway.apply((SetAttribute("/World/Cube_7", "size", 5.0),))
    middle, answered = stage.checkpoint(), root_text(stage)
    assert "answer" in answered
    stage.gateway.apply((SetAttribute("/World/Cube_8", "size", 5.0),))
    for checkpoint, expected in ((middle, answered), (before, text), (middle, answered)):
        stage.restore(checkpoint)
        assert root_text(stage) == expected


def test_code_that_renames_a_layer_can_be_undone(tmp_path: Path) -> None:
    (tmp_path / "part.usda").write_text('#usda 1.0\nover "World"\n{\n}\n', encoding="utf-8")
    file = tmp_path / "root.usda"
    file.write_text("#usda 1.0\n(\n    subLayers = [\n        @./part.usda@\n    ]\n)\n", encoding="utf-8")
    stage = UsdFileStage.open(file)
    before = stage.checkpoint()
    run(stage, "layer = stage.GetLayerStack()[-1]\nlayer.identifier += '.usda'\nlayer.comment = 'by code'")
    assert stage.checkpoint() != before
    stage.restore(before)
    layers = usd_stage(stage).GetLayerStack(includeSessionLayers=False)
    assert "by code" not in "".join(layer.ExportToString() for layer in layers)


@pytest.mark.parametrize("permission", ["", "layer.SetPermissionToEdit(True)\n        "])
def test_code_that_edits_every_open_layer_can_be_undone(stage: UsdFileStage, permission: str) -> None:
    """The copy that undo keeps is one of them."""
    text, before = root_text(stage), stage.checkpoint()
    # ``filter``: USD lists None for a layer of an earlier test that Python frees while USD makes the list.
    run(
        stage,
        "from pxr import Sdf, Tf\nfor layer in filter(None, Sdf.Layer.GetLoadedLayers()):\n    try:\n"
        f"        {permission}layer.comment = 'everywhere'\n    except Tf.ErrorException:\n        pass",
    )
    assert "everywhere" in root_text(stage)
    stage.restore(before)
    assert root_text(stage) == text


def test_a_variant_that_its_prim_does_not_list_comes_back(stage: UsdFileStage) -> None:
    run(stage, "stage.GetRootLayer().GetPrimAtPath('/Chair').ClearInfo('variantSetNames')")
    text, before = root_text(stage), stage.checkpoint()
    stage.gateway.apply((MovePrim("/World/Cube_3", "/Moved"),))
    assert text.count("</World/Cube_3>") == 2
    assert root_text(stage).count("</Moved>") == 2  # in the variant too
    stage.restore(before)
    assert root_text(stage) == text


def test_a_prim_with_the_name_that_undo_uses_stays(stage: UsdFileStage) -> None:
    stage.gateway.apply((CreatePrim("/lmchat_aside", "Cube"), CreatePrim("/lmchat_aside_/Below", "Cube")))
    text, before = root_text(stage), stage.checkpoint()
    stage.gateway.apply((DeletePrims(("/World/Cube_7",)), SetTransform("/World/Cube_8", (0.0, 0.0, 1.0))))
    middle, changed = stage.checkpoint(), root_text(stage)
    run(stage, "stage.GetPrimAtPath('/World/Cube_8').RemoveProperty('xformOp:translate')")
    stage.restore(middle)
    assert root_text(stage) == changed
    stage.restore(before)
    assert root_text(stage) == text


# --------------------------------------------------------------------------- failures


def test_undo_is_exact_after_a_failure_to_follow_a_change(
    stage: UsdFileStage, monkeypatch: pytest.MonkeyPatch
) -> None:
    text, before = root_text(stage), stage.checkpoint()

    def fail(*_: object) -> None:
        raise RuntimeError("no")

    with monkeypatch.context() as patched:
        patched.setattr(layer_history, "_put", fail)
        stage.gateway.apply((SetAttribute("/World/Cube_7", "size", 5.0),))
        changed = root_text(stage)
        middle = stage.checkpoint()
    stage.gateway.apply((SetAttribute("/World/Cube_7", "size", 6.0),))
    for checkpoint, expected in ((middle, changed), (before, text), (middle, changed)):
        stage.restore(checkpoint)
        assert root_text(stage) == expected


def test_a_failed_undo_leaves_the_stage_as_it_is(
    stage: UsdFileStage, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = stage.checkpoint()
    stage.gateway.apply((SetAttribute("/World/Cube_7", "size", 5.0),))
    changed, now = root_text(stage), stage.checkpoint()

    def fail(*_: object) -> None:
        raise RuntimeError("no")

    with monkeypatch.context() as patched:
        patched.setattr(layer_history, "_put", fail)
        with pytest.raises(SceneError, match="earlier versions are lost"):
            stage.restore(before)
    assert root_text(stage) == changed
    with pytest.raises(SceneError, match="could not restore the stage"):  # never another content
        stage.restore(before)
    assert root_text(stage) == changed
    assert before != now
    later = stage.checkpoint()  # and undo works for what comes next
    stage.gateway.apply((SetAttribute("/World/Cube_7", "size", 6.0),))
    stage.restore(later)
    assert root_text(stage) == changed


def test_a_version_that_usd_cannot_read_again_loses_no_other(stage: UsdFileStage) -> None:
    first, text = stage.checkpoint(), root_text(stage)
    # USD writes this type name to a text, and then refuses to read it.
    run(stage, "stage.GetRootLayer().GetPrimAtPath('/World/Cube_7').typeName = 'Not a name'")
    odd = stage.checkpoint()
    stage.gateway.apply((DeletePrims(("/World/Cube_7",)),))
    deleted = root_text(stage)
    with pytest.raises(SceneError, match=r"USD cannot read what .*cubes\.usda held: "):
        stage.restore(odd)
    assert root_text(stage) == deleted
    stage.restore(first)
    assert root_text(stage) == text


def test_an_operation_is_undone_although_usd_cannot_read_another_part_of_the_layer(tmp_path: Path) -> None:
    """USD keeps a relative expression with the whole path, and cannot read a letter such as ñ in it."""
    file = tmp_path / "stage.usda"
    file.write_text(
        '#usda 1.0\ndef Xform "Señal"\n{\n    custom pathExpression e = "Lamp"\n}\n', encoding="utf-8"
    )
    stage = UsdFileStage.open(file)
    root = usd_stage(stage).GetRootLayer()
    before, text = stage.checkpoint(), root.ExportToString()
    stage.gateway.apply((CreatePrim("/New", "Cube"),))
    after, changed = stage.checkpoint(), root.ExportToString()
    for checkpoint, expected in ((before, text), (after, changed), (before, text)):
        stage.restore(checkpoint)
        assert root.ExportToString() == expected


def test_a_batch_on_a_layer_that_refuses_edits_changes_nothing_and_says_so(stage: UsdFileStage) -> None:
    before, text = stage.checkpoint(), root_text(stage)
    run(stage, "stage.GetRootLayer().SetPermissionToEdit(False)")
    with pytest.raises(SceneApplyError) as caught:
        stage.gateway.apply((CreatePrim("/World/New", "Cube"),))
    assert caught.value.rolled_back
    assert root_text(stage) == text
    assert stage.checkpoint() == before


def test_a_failed_batch_is_no_step(stage: UsdFileStage) -> None:
    before = stage.checkpoint()
    with pytest.raises(SceneApplyError) as caught:
        stage.gateway.apply((DeletePrims(("/World/Cube_7",)), DeletePrims(("/No",))))
    assert caught.value.rolled_back
    assert stage.checkpoint() == before
    assert stage.undo_bytes == 0
