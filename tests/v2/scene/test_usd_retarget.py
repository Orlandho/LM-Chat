# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""A move updates every kind of opinion that names the moved prim, and opens only those.

A move visits every spec of the layer, so ``usd_reparent`` skips the lists that a spec does
not have. ``_reference_move`` does the same move by opening every list: both must agree.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping
from typing import Any

import pytest

from orlandodorival.lm_chat.domain.scene import ApplyResult, GroupPrims, MovePrim, SceneOp

from .conftest import UsdApi

_ARCS = ("inheritPathList", "specializesList", "referenceList", "payloadList")
_TARGETS = ("targetPathList", "connectionPathList")
_GROUPS = ("explicit", "added", "prepended", "appended", "deleted", "ordered")
_HOSTS = ("/User", "/User{look=a}", "/User{look=b}", "/User{look=b}{size=big}", "/User{look=b}Part")


def _user(specifier: str) -> str:
    """A prim with a selected, an unselected and a nested variant."""
    return f"""{specifier} "User" (
    variants = {{
        string look = "a"
    }}
    prepend variantSets = "look"
)
{{
    variantSet "look" = {{
        "a" {{
        }}
        "b" (
            prepend variantSets = "size"
        ) {{
            over "Part"
            {{
            }}
            variantSet "size" = {{
                "big" {{
                }}
            }}
        }}
    }}
}}
"""


_PRIMS = """
def "Old"
{
    def "Part"
    {
        custom token out
    }
}
def "Older"
{
    custom token out
}
def "Keep"
{
    def "Box"
    {
        custom token out
    }
}
def "New"
{
}
"""


def _layer(usd: UsdApi, text: str, name: str = ".usda") -> Any:  # noqa: ANN401 - a pxr Sdf.Layer
    layer = usd.Sdf.Layer.CreateAnonymous(name)
    layer.ImportFromString(f"#usda 1.0\n{text}")
    return layer


def _item(usd: UsdApi, name: str, path: str) -> Any:  # noqa: ANN401 - what the list ``name`` holds
    if name == "connectionPathList":
        return usd.Sdf.Path(f"{path}.out")
    if name in {"referenceList", "payloadList"}:
        kind = usd.Sdf.Reference if name == "referenceList" else usd.Sdf.Payload
        return kind("", path, usd.Sdf.LayerOffset(10, 2))
    return usd.Sdf.Path(path)


def _edits(usd: UsdApi, layer: Any, host: str, name: str) -> Any:  # noqa: ANN401 - a pxr list editor
    """The list ``name`` of the prim at ``host``, or of a new property of it."""
    prim = layer.GetPrimAtPath(host)
    if name == "targetPathList":
        prim = layer.GetRelationshipAtPath(f"{host}.link") or usd.Sdf.RelationshipSpec(prim, "link")
    if name == "connectionPathList":
        token = usd.Sdf.ValueTypeNames.Token
        prim = layer.GetAttributeAtPath(f"{host}.in") or usd.Sdf.AttributeSpec(prim, "in", token)
    return getattr(prim, name)


def _apply(usd: UsdApi, layer: Any, *ops: SceneOp) -> ApplyResult:  # noqa: ANN401
    result = usd.gateway.UsdSceneGateway(usd.Usd.Stage.Open(layer)).apply(ops)
    assert isinstance(result, ApplyResult)
    return result


@pytest.mark.parametrize("group", _GROUPS)
@pytest.mark.parametrize("name", _ARCS + _TARGETS)
def test_each_kind_of_opinion_follows_the_moved_prim(usd: UsdApi, name: str, group: str) -> None:
    """Also a deleted or reordered item, on a prim, on its variants and on what they hold."""
    layer = _layer(usd, _user("def") + _PRIMS)
    paths, moved = ["/Old", "/Older", "/Old/Part"], ["/New/Old", "/Older", "/New/Old/Part"]
    for host in _HOSTS:
        setattr(_edits(usd, layer, host, name), f"{group}Items", [_item(usd, name, path) for path in paths])
    _apply(usd, layer, MovePrim("/Old", "/New/Old"))
    for host in _HOSTS:
        items = list(getattr(_edits(usd, layer, host, name), f"{group}Items"))
        assert items == [_item(usd, name, path) for path in moved], host


@pytest.mark.parametrize("group", _GROUPS)
@pytest.mark.parametrize("name", _ARCS + _TARGETS)
@pytest.mark.parametrize("host", _HOSTS)
def test_each_kind_of_opinion_of_a_sublayer_is_reported(
    usd: UsdApi, name: str, group: str, host: str
) -> None:
    sub = _layer(usd, _user("over"), "sub.usda")
    setattr(_edits(usd, sub, host, name), f"{group}Items", [_item(usd, name, "/Old/Part")])
    before = sub.ExportToString()
    layer = _layer(usd, _PRIMS)
    layer.subLayerPaths.append(sub.identifier)
    assert _apply(usd, layer, MovePrim("/Keep/Box", "/New/Box")).stale_layers == ()
    assert _apply(usd, layer, MovePrim("/Old", "/New/Old")).stale_layers == (sub.identifier,)
    assert sub.ExportToString() == before


def test_a_follower_that_a_variant_holds_is_named_without_the_variant(usd: UsdApi) -> None:
    """The stage has no prim at ``/Copy{look=a}Inner``, so that path would name none."""
    layer = _layer(
        usd,
        """
def Xform "Room"
{
    double3 xformOp:translate = (5, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}
def Xform "Chair"
{
}
def Xform "Copy" (
    variants = {
        string look = "a"
    }
    prepend variantSets = "look"
)
{
    variantSet "look" = {
        "a" {
            def Xform "Inner" (
                prepend references = </Chair>
            )
            {
            }
        }
    }
}
""",
    )
    result = _apply(usd, layer, MovePrim("/Chair", "/Room/Chair"))
    assert result.followers == ("/Copy/Inner",)  # the chair got new ops to stay where it was


@pytest.mark.parametrize("name", _ARCS + _TARGETS)
def test_an_explicit_empty_list_and_another_file_stay_as_they_are(usd: UsdApi, name: str) -> None:
    layer = _layer(usd, _user("def") + _PRIMS)
    _edits(usd, layer, "/User", name).ClearEditsAndMakeExplicit()
    other = usd.Sdf.Reference("other.usda", "/Old")
    layer.GetPrimAtPath("/User{look=b}").referenceList.deletedItems = [other]
    _apply(usd, layer, MovePrim("/Old", "/New/Old"))
    edits = _edits(usd, layer, "/User", name)
    assert edits.isExplicit
    assert [item for group in _GROUPS for item in getattr(edits, f"{group}Items")] == []
    assert list(layer.GetPrimAtPath("/User{look=b}").referenceList.deletedItems) == [other]


def _generated(usd: UsdApi, seed: int) -> Any:  # noqa: ANN401 - a pxr Sdf.Layer
    """Random opinions of every kind on some prims, on their variants and on their properties."""
    chance = random.Random(seed)  # noqa: S311 - test data
    users = "".join(_user("def").replace('"User"', f'"User{number}"') for number in range(4))
    layer = _layer(usd, users + _PRIMS)
    paths = ["/Old", "/Old/Part", "/Older", "/Keep", "/Keep/Box"]
    for host in (host.replace("/User", f"/User{number}") for number in range(4) for host in _HOSTS):
        for name in _ARCS + _TARGETS:
            groups = chance.choice([(), (), ("explicit",), chance.sample(_GROUPS[1:], 2)])
            for group in groups:
                items = [_item(usd, name, path) for path in chance.sample(paths, chance.randint(0, 3))]
                setattr(_edits(usd, layer, host, name), f"{group}Items", items)
    return layer


def _reference_move(usd: UsdApi, layer: Any, moves: Mapping[str, str]) -> None:  # noqa: ANN401
    """Move prims and retarget what names them, by opening each list of each spec."""
    paths = {usd.Sdf.Path(source): usd.Sdf.Path(target) for source, target in moves.items()}
    edit = usd.Sdf.BatchNamespaceEdit()
    for source, target in paths.items():
        edit.Add(source, target)
    assert layer.Apply(edit)

    def new_path(path: Any) -> Any:  # noqa: ANN401 - pxr Sdf.Path
        source = next((source for source in paths if path.HasPrefix(source)), None)
        return path if source is None else path.ReplacePrefix(source, paths[source])

    def new_item(item: Any) -> Any:  # noqa: ANN401 - what a list holds
        if isinstance(item, usd.Sdf.Path):
            return new_path(item)
        return type(item)(item.assetPath, new_path(item.primPath), item.layerOffset)

    specs: list[Any] = []
    layer.Traverse(usd.Sdf.Path.absoluteRootPath, specs.append)
    for spec in map(layer.GetObjectAtPath, specs):
        owner = spec.primSpec if isinstance(spec, usd.Sdf.VariantSpec) else spec
        for name in _ARCS + _TARGETS:
            edits = getattr(owner, name, None)
            if edits is not None:
                edits.ModifyItemEdits(new_item)


@pytest.mark.parametrize("seed", range(6))
def test_a_move_matches_the_one_that_opens_every_list(usd: UsdApi, seed: int) -> None:
    layer = _generated(usd, seed)
    before = layer.ExportToString()
    expected = _layer(usd, "")
    expected.ImportFromString(before)
    _reference_move(usd, expected, {"/Old": "/New/Old"})
    _apply(usd, layer, MovePrim("/Old", "/New/Old"))
    assert layer.ExportToString() == expected.ExportToString() != before
    # Several prims at once, one of them inside a prim that stays.
    group = usd.Sdf.PrimSpec(expected, "Group", usd.Sdf.SpecifierDef, "Xform")
    group.kind = "group"
    _reference_move(usd, expected, {"/Keep/Box": "/Group/Box", "/Older": "/Group/Older"})
    _apply(usd, layer, GroupPrims(("/Older", "/Keep/Box")))
    assert layer.ExportToString() == expected.ExportToString()


def test_a_move_opens_only_the_lists_that_it_changes(usd: UsdApi, monkeypatch: pytest.MonkeyPatch) -> None:
    """Opening every list editor of every spec made a move among 100,000 prims take over 25 s."""
    layer = _layer(usd, _user("def") + _PRIMS)
    for host in ("/User", "/User{look=b}"):
        for name in _ARCS + _TARGETS:
            _edits(usd, layer, host, name).prependedItems = [_item(usd, name, "/Keep/Box")]
    changed = ("referenceList", "targetPathList")
    for name in changed:
        _edits(usd, layer, "/User{look=b}", name).appendedItems = [_item(usd, name, "/Old")]
    opened: list[str] = []
    read: list[str] = []

    def counted(name: str, editor: Any) -> property:  # noqa: ANN401 - a pxr property
        def get(spec: Any) -> Any:  # noqa: ANN401 - a pxr spec
            opened.append(name)
            return editor.__get__(spec)

        return property(get)

    get_info: Callable[[Any, str], Any] = usd.Sdf.Spec.GetInfo

    def counted_info(spec: Any, field: str) -> Any:  # noqa: ANN401 - a pxr spec and its value
        read.append(field)
        return get_info(spec, field)

    for owner, names in (
        (usd.Sdf.PrimSpec, _ARCS),
        (usd.Sdf.RelationshipSpec, _TARGETS[:1]),
        (usd.Sdf.AttributeSpec, _TARGETS[1:]),
    ):
        for name in names:
            monkeypatch.setattr(owner, name, counted(name, getattr(owner, name)))
    monkeypatch.setattr(usd.Sdf.Spec, "GetInfo", counted_info)
    _apply(usd, layer, MovePrim("/Old", "/New/Old"))
    assert sorted(opened) == sorted(changed)
    # The lists there are, not those there could be. The check for a loop reads the arcs of /User first.
    assert len(read) == len(_ARCS) + 2 * len(_ARCS + _TARGETS)
