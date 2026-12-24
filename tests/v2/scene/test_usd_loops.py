# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``usd_loops``: a move that USD may never finish is refused before it is made.

These tests only run the check, as both gateways do through ``validate_op``, so they run with the USD
of each Kit too. ``test_usd_reparent.py`` makes the moves themselves, in a process with a time limit.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pytest

from orlandodorival.lm_chat.domain.scene import GroupPrims, MovePrim, SceneOp

from .conftest import UsdApi

_FIELDS = {"i": "inheritPathList", "s": "specializesList", "r": "referenceList", "p": "payloadList"}
# /Top takes from /Left and /Right; /Left from /Right; /Right from /Base. Then /Base goes below /Top.
_CLOSES = ("/Top s /Right", "/Top s /Left", "/Left s /Right", "/Right s /Base")


def _stage(usd: UsdApi, arcs: Iterable[str], *more: str) -> Any:  # noqa: ANN401 - a pxr Usd.Stage
    """A stage with ``arcs``, each "owner kind target", and the prims in them and in ``more``."""
    layer = usd.Sdf.Layer.CreateAnonymous("root.usda")
    _write(usd, layer, arcs, *more)
    return usd.Usd.Stage.Open(layer)


def _write(usd: UsdApi, layer: Any, arcs: Iterable[str], *more: str) -> None:  # noqa: ANN401 - a pxr Sdf.Layer
    parts = [arc.split() for arc in arcs]
    for path in (*more, *(path for owner, _, target in parts for path in (owner, target))):
        spec = layer.GetPrimAtPath(path) or usd.Sdf.CreatePrimInLayer(layer, path)
        spec.specifier = usd.Sdf.SpecifierDef
        spec.typeName = "Xform"
    for owner, kind, target in parts:
        item: Any = target
        if kind in "rp":
            item = (usd.Sdf.Reference if kind == "r" else usd.Sdf.Payload)("", target)
        getattr(layer.GetPrimAtPath(owner), _FIELDS[kind]).Append(item)


def _reason(usd: UsdApi, stage: Any, op: SceneOp) -> str:  # noqa: ANN401 - a pxr Usd.Stage
    """Why ``op`` is refused; "" when it is not. The check changes nothing."""
    before = stage.GetRootLayer().ExportToString()
    try:
        usd.read.validate_op(stage, op)
    except ValueError as error:
        return str(error)
    finally:
        assert stage.GetRootLayer().ExportToString() == before
    return ""


@pytest.mark.parametrize(
    ("arcs", "move", "looping"),
    [
        (_CLOSES, MovePrim("/Base", "/Top/Base"), "/Left"),
        (("/A s /B",), MovePrim("/A", "/B/A"), "/B/A"),
        (("/A s /B",), MovePrim("/B", "/A/B"), "/A"),
        (("/A s /B", "/B i /C", "/C r /D", "/D p /E"), MovePrim("/E", "/A/E"), "/A"),
        (("/A i /B", "/B r /C", "/C p /D", "/D s /E"), MovePrim("/E", "/A/E"), "/D"),
        # The way back starts at a child of a target, or at a parent of one.
        (("/A s /B", "/B/Part r /C"), MovePrim("/C", "/A/C"), "/A"),
        (("/A s /B/Part", "/B r /C"), MovePrim("/C", "/A/C"), "/A"),
        # The loop was there before: USD opened it, but it may not survive that a part of it moves.
        (("/A s /B", "/B s /A"), MovePrim("/A", "/C"), "/B"),
        (("/A s /B", "/B s /A"), MovePrim("/A", "/Room/A"), "/B"),
        (("/A s /B", "/B s /A", "/D r /A"), MovePrim("/D", "/Room/D"), "/A"),
        (("/A s /B", "/B s /A", "/A r /D"), MovePrim("/D", "/Room/D"), "/A"),
    ],
)
def test_a_move_that_leaves_a_loop_is_refused(
    usd: UsdApi, arcs: tuple[str, ...], move: MovePrim, looping: str
) -> None:
    reason = _reason(usd, _stage(usd, arcs, "/Room", move.path), move)
    assert reason == f"cannot move {move.path}: {looping} would reference itself"


def test_a_rename_to_a_name_that_an_arc_already_has(usd: UsdApi) -> None:
    stage = _stage(usd, ["/A s /B"])
    stage.GetPrimAtPath("/B").GetSpecializes().AddSpecialize("/New")
    assert _reason(usd, stage, MovePrim("/A", "/New")) == "cannot move /A: /B would reference itself"


def test_a_group_with_a_loop_is_refused(usd: UsdApi) -> None:
    stage = _stage(usd, ["/A s /B", "/B s /A"], *(f"/P{number}" for number in range(6)), "/Group")
    group = GroupPrims(("/P0", "/P1", "/P2", "/P3", "/P4", "/P5", "/A"))
    reason = "cannot move /A, /P0, /P1, /P2, /P3 and 2 more: /B would reference itself"
    assert _reason(usd, stage, group) == reason


def test_a_group_of_prims_with_the_same_name(usd: UsdApi) -> None:
    """One of them gets another name, so an arc between them makes no loop. The check has those names."""
    pair = GroupPrims(("/P/Lamp", "/Q/Lamp"))
    assert not _reason(usd, _stage(usd, ["/P/Lamp s /Q/Lamp"]), pair)
    stage = _stage(usd, ["/P/Lamp s /Q/Lamp", "/Q/Lamp s /P/Lamp"], "/Group")
    reason = "cannot move /P/Lamp, /Q/Lamp: /Group_01/Lamp would reference itself"
    assert _reason(usd, stage, pair) == reason


@pytest.mark.parametrize("name", ["/A", "/B"])
def test_an_arc_that_another_layer_has(usd: UsdApi, name: str) -> None:
    """Kit makes it follow the moved prim, usd-core does not: the check allows for both."""
    arcs = [arc for arc in ("/A s /B", "/B s /C") if not arc.startswith(name)]
    stage = _stage(usd, arcs, "/A", "/B", "/C")
    other = usd.Sdf.Layer.CreateAnonymous("other.usda")
    usd.Sdf.CreatePrimInLayer(other, name).specializesList.Append("/B" if name == "/A" else "/C")
    stage.GetRootLayer().subLayerPaths.append(other.identifier)
    assert _reason(usd, stage, MovePrim("/C", "/A/C")) == "cannot move /C: /A would reference itself"


def test_an_arc_that_comes_from_a_file(usd: UsdApi) -> None:
    """USD applies a specializes of a referenced file to the prims of the stage too."""
    file = usd.Sdf.Layer.CreateAnonymous("file.usda")
    _write(usd, file, ["/Asset s /B"])
    stage = _stage(usd, ["/B s /C"], "/A", "/D")
    stage.GetPrimAtPath("/A").GetReferences().AddReference(file.identifier, "/Asset")
    assert _reason(usd, stage, MovePrim("/C", "/A/C")) == "cannot move /C: /A would reference itself"
    # Its target stays as it is, so moving that prim leaves the arc without one: no loop.
    assert not _reason(usd, stage, MovePrim("/B", "/A/B"))
    assert not _reason(usd, stage, MovePrim("/C", "/D/C"))


def test_a_reference_without_a_prim_takes_the_default_prim(usd: UsdApi) -> None:
    stage = _stage(usd, ["/A s /B"], "/C")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/C"))
    stage.GetPrimAtPath("/B").GetReferences().AddInternalReference("")
    assert _reason(usd, stage, MovePrim("/C", "/A/C")) == "cannot move /C: /A would reference itself"


def test_an_arc_in_a_variant_counts_when_it_is_selected(usd: UsdApi) -> None:
    stage = _stage(usd, ["/A s /B"], "/C")
    variants = stage.GetPrimAtPath("/B").GetVariantSets().AddVariantSet("look")
    for name in ("plain", "taken"):
        variants.AddVariant(name)
    variants.SetVariantSelection("taken")
    with variants.GetVariantEditContext():
        stage.GetPrimAtPath("/B").GetReferences().AddInternalReference("/C")
    move = MovePrim("/C", "/A/C")
    assert _reason(usd, stage, move) == "cannot move /C: /A would reference itself"
    variants.SetVariantSelection("plain")
    assert not _reason(usd, stage, move)


@pytest.mark.parametrize(
    ("arcs", "op"),
    [
        (("/A s /B", "/B s /C"), MovePrim("/C", "/D/C")),
        (("/A s /B", "/B s /C"), MovePrim("/A", "/D/A")),
        (("/A s /B", "/B s /C"), GroupPrims(("/A", "/B", "/C"))),
        (("/A/One s /A/Two",), MovePrim("/A/One", "/A/Three")),
        # A loop, but the moved prim has no part in it.
        (("/A s /B", "/B s /A", "/C r /D"), MovePrim("/C", "/D/C")),
        # Without a specializes USD always finds the loop itself.
        (("/A i /B", "/B r /C"), MovePrim("/C", "/A/C")),
    ],
)
def test_other_moves_are_not_refused(usd: UsdApi, arcs: tuple[str, ...], op: SceneOp) -> None:
    assert not _reason(usd, _stage(usd, arcs, "/D"), op)
