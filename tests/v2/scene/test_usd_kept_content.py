# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""A moved prim keeps what it takes from other prims, layers and files, or the move is refused.

``test_usd_reparent.py`` has the cases where all is in one layer and a leg leaves its chair.
"""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Any

import pytest

from orlandodorival.lm_chat.domain.errors import SceneApplyError
from orlandodorival.lm_chat.domain.scene import ApplyResult, GroupPrims, MovePrim, SceneOp

from .conftest import UsdApi


def _prim(kind: str, name: str, *body: str, meta: str = "") -> str:
    inside = "\n".join(body)
    return f'{kind} "{name}" (\n{meta}\n)\n{{\n{inside}\n}}\n'


def _refers(target: str, arc: str = "references") -> str:
    return f"prepend {arc} = {target}"


def _open(usd: UsdApi, folder: Path, root: str, **others: str) -> Any:  # noqa: ANN401 - a pxr Usd.Stage
    for name, text in {"root": root, **others}.items():
        (folder / f"{name}.usda").write_text(f"#usda 1.0\n{text}", encoding="utf-8")
    return usd.Usd.Stage.Open(str(folder / "root.usda"))


def _apply(usd: UsdApi, stage: Any, op: SceneOp) -> ApplyResult:  # noqa: ANN401
    result = usd.gateway.UsdSceneGateway(stage).apply([op])
    assert isinstance(result, ApplyResult)
    return result


def _refused(usd: UsdApi, stage: Any, op: SceneOp) -> str:  # noqa: ANN401
    """Apply ``op``, check that it fails and changes nothing, and return the reason."""
    before = stage.GetRootLayer().ExportToString()
    with pytest.raises(SceneApplyError) as raised:
        _apply(usd, stage, op)
    assert raised.value.rolled_back
    assert stage.GetRootLayer().ExportToString() == before
    return raised.value.reason


# A part in a file of its own. Its color is selected in the scene.
_PART = """def Xform "Part" (
    prepend variantSets = "color"
)
{
    def Mesh "Body"
    {
        point3f[] points = [(0, 0, 0)]
    }
    variantSet "color" = {
        "none" {
        }
        "red" {
            over "Body"
            {
                color3f[] primvars:displayColor = [(1, 0, 0)]
            }
        }
        "green" {
            int extra = 1
        }
        "blue" {
            def Cube "Label"
            {
            }
        }
    }
}
"""
_FROM_FILE = "@./part.usda@</Part>"
_OWN_BODY = _prim("over", "Body", "int own = 1")
_LEG_AND_COPY = GroupPrims(("/Chair/Leg", "/Copy"))


def _color(name: str) -> str:
    return f'variants = {{\n    string color = "{name}"\n}}'


def _copy(chair: str, copy: str) -> str:
    """``/Copy`` takes ``/Chair``, and each has its own opinions, such as one on the leg."""
    return _prim("def Xform", "Chair", chair) + _prim("def Xform", "Copy", copy, meta=_refers("</Chair>"))


_VARIANT_COPY = """def Xform "Copy" (
    variants = {
        string look = "a"
    }
    prepend variantSets = "look"
)
{
    variantSet "look" = {
        "a" (
            variants = {
                string size = "big"
            }
            prepend variantSets = "size"
        ) {
            variantSet "size" = {
                "big" (
                    prepend references = </Chair>
                ) {
                    over "Leg"
                    {
                    }
                }
            }
        }
    }
}
"""


def _two_colors(second: str) -> str:
    """The leg of the chair selects no color, over the ``second`` that the copy takes after it."""
    others = _prim("def Xform", "Other", _prim("def Xform", "Leg", meta=_color(second)))
    scene = _copy(
        _prim("def Xform", "Leg", meta=_color("none")),
        _prim("def Xform", "Leg", meta=_refers(_FROM_FILE)),
    )
    return scene.replace("</Chair>", "[</Chair>, </Other>]") + others


@pytest.mark.parametrize(
    ("scene", "op", "lost"),
    [
        (
            _copy(
                _prim("def Xform", "Leg", meta=_refers(_FROM_FILE)),
                _prim("def Xform", "Leg", _OWN_BODY),
            ),
            _LEG_AND_COPY,
            "/Copy/Leg/Body would not keep its type",
        ),
        (
            _copy(
                _prim("def Xform", "Leg", meta=_refers(_FROM_FILE, "payload")),
                _prim("def Xform", "Leg", _OWN_BODY),
            ),
            _LEG_AND_COPY,
            "/Copy/Leg/Body would not keep its type",
        ),
        (
            _copy(
                _prim("def Xform", "Leg", meta=_color("red")),
                _prim("def Xform", "Leg", meta=_refers(_FROM_FILE)),
            ),
            _LEG_AND_COPY,
            "/Copy/Leg/Body would not keep its property primvars:displayColor",
        ),
        (
            _two_colors("green"),
            _LEG_AND_COPY,
            "/Copy/Leg would not keep its property extra",
        ),
        (
            _two_colors("blue"),
            _LEG_AND_COPY,
            "/Copy/Leg would not keep its children",
        ),
        (
            _prim("def Xform", "Kit", _prim("def Xform", "Asset", meta=_refers(_FROM_FILE)))
            + _prim("def Xform", "A", _prim("def Xform", "Asset", _OWN_BODY), meta=_refers("</Kit>")),
            GroupPrims(("/Kit/Asset", "/A/Asset")),
            "/A/Asset/Body would not keep its type",
        ),
        (
            _prim("def Xform", "Chair", _prim("def Cube", "Leg"))
            + _prim(
                "def Xform", "Room", _prim("def", "Copy", _prim("over", "Leg"), meta=_refers("</Chair>"))
            ),
            GroupPrims(("/Chair/Leg", "/Room")),
            "/Room/Copy/Leg would not keep its type",
        ),
        (
            _prim("def Xform", "Chair", _prim("def Cube", "Leg")) + _VARIANT_COPY,
            _LEG_AND_COPY,
            "/Copy/Leg would not keep its type",
        ),
        (
            _copy(_prim("def Cube", "Leg", meta="active = false"), _prim("over", "Leg")),
            _LEG_AND_COPY,
            "/Copy/Leg would not keep its active",
        ),
    ],
    ids=[
        "from a file",
        "from the payload of a file",
        "a variant that the leg selects",
        "a property that another variant adds",
        "a child that another variant adds",
        "an arc on a parent",
        "an arc below the moved prim",
        "an arc in a nested variant",
        "that it is inactive",
    ],
)
def test_a_copy_that_would_lose_what_a_leaving_part_brings_is_refused(
    usd: UsdApi, tmp_path: Path, scene: str, op: SceneOp, lost: str
) -> None:
    """The copy has opinions of its own there, so no prim disappears."""
    assert lost in _refused(usd, _open(usd, tmp_path, scene, part=_PART), op)


# ``Asset`` has a path to the leg of its class. ``Set`` is one of that class, so there the path
# leads to the leg of the set, and also in ``/P``, which takes the asset of the set.
_SET = """def "Set" (
    variants = {
        string look = "a"
    }
    prepend variantSets = "look"
)
{
    def "Leg"
    {
    }
    variantSet "look" = {
        "a" (
            prepend references = </Class>
        ) {
        }
    }
}
"""
_PATH_IN_CLASS = _prim("def", "Class", _prim("def", "Asset", "rel leg = </Class/Leg>"), _prim("def", "Leg"))
_P = _prim("def", "P", meta=_refers("</Set/Asset>"))


@pytest.mark.parametrize(
    ("scene", "op", "lost"),
    [
        (
            _PATH_IN_CLASS + _prim("def", "Set", meta=_refers("</Class>")) + _P,
            GroupPrims(("/Class/Leg", "/P")),
            "/P",
        ),
        (_PATH_IN_CLASS.replace('def "Leg"', 'def "Foot"') + _SET + _P, GroupPrims(("/Set/Leg", "/P")), "/P"),
        (
            _PATH_IN_CLASS.replace('def "Leg"', 'def "Foot"')
            + _prim("def", "Kind", meta=_refers("</Class>"))
            + _SET.replace("</Class>", "</Kind>")
            + _P,
            GroupPrims(("/Set/Leg", "/P")),
            "/P",
        ),
        (
            _prim("def", "Class", _prim("def", "Asset", "rel leg = </Kit/Thing/Leg>"))
            + _prim("def", "Set", meta=_refers("</Class>"))
            + _prim("def", "Kit", _prim("def", "Thing", _P, _prim("def", "Leg"))),
            MovePrim("/Kit/Thing", "/Set/Thing"),
            "/Kit/Thing/P",
        ),
    ],
    ids=["out of the class", "out of the set", "out of the set, two arcs up", "into the set"],
)
def test_a_path_that_would_lead_elsewhere_is_not_kept(
    usd: UsdApi, tmp_path: Path, scene: str, op: SceneOp, lost: str
) -> None:
    """No opinion is lost: a path in one changes, because of a prim that ``/P`` does not name."""
    assert f"{lost} would not keep its property leg" in _refused(usd, _open(usd, tmp_path, scene), op)


_CLASS = _prim("class", "Class", "int a = 2")
_ONE_OF_CLASS = _prim("def Cube", "One", "{own}", meta=_refers("</World/Class>", "inherits"))


def _world(*prims: str) -> str:
    return _prim("def Xform", "World", *prims)


@pytest.mark.parametrize("hidden", [False, True], ids=["lost", "hidden"])
@pytest.mark.parametrize(
    ("scene", "others"),
    [
        (
            _world(_CLASS, _prim("def Cube", "Copy", "{own}", meta=_refers("@./asset.usda@</World/One>"))),
            {"asset": _world(_prim("class", "Class"), _ONE_OF_CLASS.replace("{own}", ""))},
        ),
        (
            _world(
                _prim("def Cube", "One", "int a = 2"),
                _prim("def Cube", "Copy", "{own}", meta=_refers("@./root.usda@</World/One>")),
            ),
            {},
        ),
        (
            _world(
                _prim("def Cube", "One", "int a = 2"),
                _prim("def Cube", "Copy", "{own}", meta=_refers("@./root.usda@</Two>")),
            )
            + _prim("def Cube", "Two", meta=_refers("@./root.usda@</World/One>")),
            {},
        ),
        (
            "(\n    subLayers = [@./sub.usda@]\n)\n"
            + _world(_CLASS, _prim("def Cube", "Copy", "{own}", meta=_refers("</Base>", "inherits"))),
            {"sub": _prim("class", "Base", meta=_refers("</World/Class>", "inherits"))},
        ),
    ],
    ids=["a class of a file", "the file itself", "the file itself, twice", "an arc of a sublayer"],
)
def test_an_arc_that_the_move_does_not_edit_is_not_lost(
    usd: UsdApi, tmp_path: Path, scene: str, others: dict[str, str], *, hidden: bool
) -> None:
    """One prim moves, with all it takes, but the arc is elsewhere and leads to the old path."""
    own = "int a = 5" if hidden else ""
    stage = _open(usd, tmp_path, scene.replace("{own}", own), **others)
    rename = MovePrim("/World", "/Scene")
    if hidden:  # what is lost does not show
        _apply(usd, stage, rename)
        assert stage.GetPrimAtPath("/Scene/Copy").GetAttribute("a").Get() == 5
    else:
        assert stage.GetPrimAtPath("/World/Copy").GetAttribute("a").Get() == 2
        assert "/World/Copy would not keep its property a" in _refused(usd, stage, rename)


def test_a_move_that_changes_which_specializes_wins_is_refused(usd: UsdApi, tmp_path: Path) -> None:
    """USD orders them by the depth of their paths: in a deeper copy, the class of the file wins."""
    asset = _prim("class", "Class", "int a = 1") + _prim(
        "def Xform", "One", _prim("def Cube", "Leg", meta=_refers("</Class>", "specializes"))
    )
    scene = (
        _CLASS
        + _prim("def Xform", "Proto", meta=_refers("@./asset.usda@</One>"))
        + _prim("def Xform", "Copy", meta=_refers("</Proto>"))
        + _prim("def Xform", "Bag")
    )
    stage = _open(usd, tmp_path, scene, asset=asset)
    assert stage.GetPrimAtPath("/Copy/Leg").GetAttribute("a").Get() == 2
    assert "/Copy/Leg would not keep its property a" in _refused(usd, stage, MovePrim("/Copy", "/Bag/Copy"))
    _apply(usd, stage, MovePrim("/Copy", "/Twin"))  # as deep as before
    assert stage.GetPrimAtPath("/Twin/Leg").GetAttribute("a").Get() == 2


_INHERITS_CLASS = _refers("</Class>", "inherits")


@pytest.mark.parametrize(
    ("proto", "own", "copy", "changes"),
    [
        (_INHERITS_CLASS, "int a = 5", f"{_INHERITS_CLASS}\n{_refers('</Proto>')}", True),
        (_INHERITS_CLASS, "int b = 5", f"{_INHERITS_CLASS}\n{_refers('</Proto>')}", False),
        (_refers("</Class>"), "int b = 5", _refers("[</Proto>, </Class>]", "inherits"), False),
    ],
    ids=["another one wins", "no other value", "the second is dropped"],
)
def test_a_class_that_a_copy_reaches_twice(  # noqa: PLR0917 - one table row
    usd: UsdApi, tmp_path: Path, proto: str, own: str, copy: str, changes: bool
) -> None:
    """USD puts its opinions in another order, or only once, when the paths are deeper."""
    scene = _prim("class", "Class", "int a = 1") + _prim("def", "Proto", own, meta=proto)
    stage = _open(usd, tmp_path, scene + _prim("def", "Copy", meta=copy))
    assert stage.GetPrimAtPath("/Copy").GetAttribute("a").Get() == 1
    group = GroupPrims(("/Proto", "/Copy"))
    if changes:
        assert "/Copy would not keep its property a" in _refused(usd, stage, group)
    else:
        _apply(usd, stage, group)
        assert stage.GetPrimAtPath("/Group/Copy").GetAttribute("a").Get() == 1


def test_a_payload_that_is_loaded_only_at_the_old_path_is_not_kept(usd: UsdApi, tmp_path: Path) -> None:
    scene = _prim("def Mesh", "Leaf", "int a = 1") + _prim("def", "Copy", meta=_refers("</Leaf>", "payload"))
    _open(usd, tmp_path, scene)
    stage = usd.Usd.Stage.Open(str(tmp_path / "root.usda"), usd.Usd.Stage.LoadNone)
    _apply(usd, stage, MovePrim("/Copy", "/Twin"))
    stage.Load("/Twin")
    reason = _refused(usd, stage, MovePrim("/Twin", "/Copy"))
    assert reason == "cannot move /Twin: /Twin would not keep all its opinions"


def test_a_file_that_appears_while_the_prim_moves_takes_nothing_away(usd: UsdApi, tmp_path: Path) -> None:
    """USD looks for it again at the new path."""
    stage = _open(usd, tmp_path, _prim("def Xform", "Leg", meta=_refers(_FROM_FILE)))
    assert not stage.GetPrimAtPath("/Leg/Body")
    (tmp_path / "part.usda").write_text(f"#usda 1.0\n{_PART}", encoding="utf-8")
    _apply(usd, stage, MovePrim("/Leg", "/Foot"))
    assert stage.GetPrimAtPath("/Foot/Body")


def test_an_opinion_that_a_part_had_twice_may_come_only_once(usd: UsdApi, tmp_path: Path) -> None:
    """USD drops the weaker of the two when both prims move, and nothing that shows changes."""
    kit = _prim("def", "Kit", _prim("def", "Seat", "int a = 1"))
    copy = _prim(
        "def", "Copy", _prim("def", "Seat", meta=_refers("@./root.usda@</Kit/Seat>")), meta=_refers("</Kit>")
    )
    stage = _open(usd, tmp_path, kit + copy)
    seat = [spec.path.pathString for spec in stage.GetPrimAtPath("/Copy/Seat").GetPrimStack()]
    assert seat == ["/Copy/Seat", "/Kit/Seat", "/Kit/Seat"]

    _apply(usd, stage, GroupPrims(paths=("/Copy", "/Kit")))

    moved = stage.GetPrimAtPath("/Group/Copy/Seat")
    assert [spec.path.pathString for spec in moved.GetPrimStack()] == ["/Group/Copy/Seat", "/Group/Kit/Seat"]
    assert moved.GetAttribute("a").Get() == 1


def test_an_edit_in_the_session_layer_is_named_as_the_reason(usd: UsdApi, tmp_path: Path) -> None:
    """The copy also loses what it takes, but no arc is to blame for a prim that stays."""
    stage = _open(usd, tmp_path, _copy(_prim("def Cube", "Leg"), _prim("over", "Leg")))
    with usd.Usd.EditContext(stage, stage.GetSessionLayer()):
        usd.UsdGeom.Imageable(stage.GetPrimAtPath("/Copy")).MakeInvisible()
    for op in (_LEG_AND_COPY, MovePrim("/Copy", "/Twin")):
        assert _refused(usd, stage, op).endswith(
            "/Copy would still be there, because it also comes from /Copy in root-session.usda"
        )


_TRANSLATE = 'double3 xformOp:translate = (1, 2, 3)\nuniform token[] xformOpOrder = ["xformOp:translate"]'


@pytest.mark.parametrize("chair", ["", "double size = 3", _TRANSLATE], ids=["type", "value", "position"])
def test_a_part_that_the_copy_deactivated_is_not_lost(usd: UsdApi, tmp_path: Path, chair: str) -> None:
    own = _prim("over", "Leg", meta="active = false")
    stage = _open(usd, tmp_path, _copy(_prim("def Cube", "Leg", chair), own))
    _apply(usd, stage, _LEG_AND_COPY)
    assert stage.GetPrimAtPath("/Group/Leg").IsActive()
    assert not stage.GetPrimAtPath("/Group/Copy/Leg").IsActive()


@pytest.mark.parametrize("leaves", [False, True], ids=["the material", "the material and a leg"])
def test_a_binding_of_another_layer_is_stale_and_not_lost(
    usd: UsdApi, tmp_path: Path, *, leaves: bool
) -> None:
    """The mover edits one layer. The result names the others that still have the old path."""
    root = (
        "(\n    subLayers = [@./sub.usda@]\n)\n"
        + _prim("over", "Class", "int a = 1", _prim("def Cube", "Leg"))
        + _prim("def Cube", "Copy", _prim("def Cube", "Leg"), meta=_refers("</Class>", "inherits"))
        + _prim("def Material", "Red")
    )
    stage = _open(usd, tmp_path, root, sub=_prim("class", "Class", "rel material:binding = </Red>"))
    paths = ("/Copy", "/Red", "/Class/Leg") if leaves else ("/Copy", "/Red")
    result = _apply(usd, stage, GroupPrims(paths))
    assert [Path(name).name for name in result.stale_layers] == ["sub.usda"]
    binding = stage.GetPrimAtPath("/Group/Copy").GetRelationship("material:binding")
    assert binding.GetTargets() == ["/Red"]


def _reads(usd: UsdApi, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The paths of the prims whose metadata is read from now on."""
    read: list[str] = []
    metadata = usd.Usd.Object.GetAllAuthoredMetadata

    def counted(prim: Any) -> Any:  # noqa: ANN401 - a pxr prim and its metadata
        read.append(str(prim.GetPath()))
        return metadata(prim)

    monkeypatch.setattr(usd.Usd.Prim, "GetAllAuthoredMetadata", counted, raising=False)
    return read


def test_the_content_is_read_only_where_it_may_change(
    usd: UsdApi, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It is slow: 30 s instead of 3 s for 500 copies of 100 meshes."""
    asset = _prim("class", "Class") + _world(
        _prim("def Mesh", "Leaf", meta=_refers("</Class>", "inherits")),
        _prim("def", "Twin", meta=_refers("</World/Leaf>")),
    )
    refers_to_asset = _refers("@./asset.usda@</World>")
    scene = _prim(
        "def Xform",
        "World",
        _prim("def Xform", "Tree", _prim("def Mesh", "Leaf")),
        *(_prim("def", f"Copy{number}", meta=_refers("</World/Tree>")) for number in range(3)),
        _prim("def", "FromFile", meta=refers_to_asset),
        meta=refers_to_asset,
    ) + _prim("class", "Class", "int a = 1")
    stage = _open(usd, tmp_path, scene, asset=asset)
    read = _reads(usd, monkeypatch)
    _apply(usd, stage, GroupPrims(("/World/Copy0", "/World/Copy1", "/World/FromFile")))
    _apply(usd, stage, GroupPrims(("/World/Tree", "/World/Copy2")))
    _apply(usd, stage, MovePrim("/World", "/Scene"))
    assert read == []
    _refused(usd, stage, GroupPrims(("/Scene/Group_01/Tree/Leaf", "/Scene/Group/Copy0")))
    assert read == ["/Scene/Group/Copy0", "/Scene/Group/Copy0/Leaf"]


def test_the_paths_above_the_moves_are_collected_once(
    usd: UsdApi, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """And not for each prim: grouping 5,000 cubes took 100 s instead of 3 s."""
    stage = _open(usd, tmp_path, "".join(_prim("def Cube", f"Cube{number}") for number in range(20)))
    module = import_module("orlandodorival.lm_chat.scene.usd_reparent")
    edges = module._edges
    calls: list[object] = []

    def counted(moves: Any) -> Any:  # noqa: ANN401 - paths of pxr
        calls.append(moves)
        return edges(moves)

    monkeypatch.setattr(module, "_edges", counted)
    _apply(usd, stage, GroupPrims(tuple(f"/Cube{number}" for number in range(20))))
    assert len(calls) == 1


def test_a_target_outside_the_instance_of_a_part_does_not_count(usd: UsdApi, tmp_path: Path) -> None:
    """USD answers with the target of any room, because the chairs of all share one prototype."""
    chair = '(\ndefaultPrim = "Chair"\n)\n' + _prim("class", "Class")
    chair += _prim("def Xform", "Chair", _prim("def Mesh", "Seat"), meta=_refers("</Class>", "inherits"))
    room = '(\ndefaultPrim = "Room"\n)\n'
    room += _prim("class", "Class", _prim("over", "Seat", "rel material:binding = </Room/Looks/Red>"))
    room += _prim(
        "def Xform",
        "Room",
        _prim("def Scope", "Looks", _prim("def Material", "Red")),
        _prim("def", "Chair1", meta="instanceable = true\n" + _refers("@./chair.usda@")),
        _prim("def", "Chair2", meta="instanceable = true\n" + _refers("@./chair.usda@")),
    )
    meta = _refers("@./room.usda@") + "\n" + _refers("</Base>", "specializes")
    rooms = (_prim("def Xform", f"Room{number}", meta=meta) for number in range(3))
    scene = _prim("class", "Base", "double cost = 1") + _prim("def Xform", "World", *rooms)
    for run in range(8):  # which room it is differs from run to run
        folder = tmp_path / str(run)
        folder.mkdir()
        stage = _open(usd, folder, scene, chair=chair, room=room)
        _apply(usd, stage, MovePrim("/World/Room2", "/World/Other"))


def test_a_refusal_of_a_large_group_names_a_few_prims_and_then_the_reason(
    usd: UsdApi, tmp_path: Path
) -> None:
    legs = tuple(f"Leg{number}" for number in range(9))
    chair = _prim("def Xform", "Chair", *(_prim("def Cube", leg) for leg in legs))
    copy = _prim("def Xform", "Copy", *(_prim("over", leg, "int a = 1") for leg in legs))
    copy = copy.replace("(\n\n)", f"(\n{_refers('</Chair>')}\n)", 1)
    stage = _open(usd, tmp_path, chair + copy)
    reason = _refused(usd, stage, GroupPrims((*(f"/Chair/{leg}" for leg in legs), "/Copy")))
    named = ", ".join(f"/Chair/Leg{number}" for number in range(5))
    assert reason.startswith(f"cannot move {named} and 5 more: /Copy/Leg0 would not keep its ")


@pytest.mark.parametrize("is_instance", ["true", "false"])
@pytest.mark.parametrize("arc", ["references", "inherits"])
def test_a_copy_that_would_change_its_material_is_refused_also_as_an_instance(
    usd: UsdApi, tmp_path: Path, arc: str, is_instance: str
) -> None:
    """The materials are outside the copy, where USD's answer about an instance cannot be trusted."""
    kits = [
        _prim(
            "def Xform",
            f"Kit{color}",
            _prim("def Mesh", "Part", f"rel material:binding = </World/Looks/{color}>"),
        )
        for color in ("Red", "Blue")
    ]
    meta = f"instanceable = {is_instance}\n" + _refers("[</World/KitRed>, </World/KitBlue>]", arc)
    looks = _prim("def Scope", "Looks", _prim("def Material", "Red"), _prim("def Material", "Blue"))
    stage = _open(usd, tmp_path, _prim("def Xform", "World", looks, *kits, _prim("def", "Copy", meta=meta)))
    reason = _refused(usd, stage, GroupPrims(("/World/KitRed/Part", "/World/Copy")))
    assert "/World/Copy/Part would not keep its property material:binding" in reason


def test_a_nested_instance_that_would_change_its_material_is_refused(usd: UsdApi, tmp_path: Path) -> None:
    def kit(name: str, color: str) -> str:
        looks = _prim("def Scope", "Looks", _prim("def Material", "Red"), _prim("def Material", "Blue"))
        chair = _prim(
            "def",
            "Chair",
            f"rel material:binding = </World/{name}/Looks/{color}>",
            meta="instanceable = true\n" + _refers("@./chair.usda@</Chair>"),
        )
        return _prim("def Xform", name, looks, chair)

    meta = "instanceable = true\n" + _refers("[</World/KitRed>, </World/KitBlue>]")
    scene = _prim(
        "def Xform", "World", kit("KitRed", "Red"), kit("KitBlue", "Blue"), _prim("def", "Copy", meta=meta)
    )
    chair = _prim("def Xform", "Chair", _prim("def Mesh", "Seat"))
    stage = _open(usd, tmp_path, scene, chair=chair)
    reason = _refused(usd, stage, GroupPrims(("/World/KitRed/Chair", "/World/Copy")))
    assert "/World/Copy/Chair would not keep its property material:binding" in reason


def test_an_animation_by_a_spline_is_not_lost(usd: UsdApi, tmp_path: Path) -> None:
    """It has no time samples, and its default value can be the same."""
    spline = "double h.spline = {\n0: 1; post linear,\n10: 5; post linear,\n}"
    scene = _prim("def Xform", "Chair", _prim("def Mesh", "Leg", "double h = 1", spline))
    scene += _prim("def", "Copy", meta=_refers("[</Chair>, @./part.usda@</Part>]"))
    part = _prim("def Xform", "Part", _prim("def Mesh", "Leg", "double h = 1"))
    stage = _open(usd, tmp_path, scene, part=part)
    assert stage.GetPrimAtPath("/Copy/Leg").GetAttribute("h").Get(10) == 5
    assert "keep its property h" in _refused(usd, stage, GroupPrims(("/Chair/Leg", "/Copy")))
