# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Random edits and undo of a stage file: the text of every layer must come back exactly.

Each seed opens a small stage that has a bit of everything (variants, references, instances,
time samples, list edits, connections, path expressions, sublayers), then applies batches of
random scene operations, edits by code and failing batches, and goes back to random points. The
texts are compared after each step.

CI runs a few seeds. To run more, or one that failed (its number is in the name of the test)::

    LM_CHAT_UNDO_SEEDS=1000 python -m pytest tests/v2/cli/test_undo_random.py
    LM_CHAT_UNDO_SEEDS=417:418 python -m pytest tests/v2/cli/test_undo_random.py
"""

from __future__ import annotations

import os
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import pytest

from orlandodorival.lm_chat.domain import (
    BindMaterial,
    CreatePrim,
    DeletePrims,
    GroupPrims,
    MovePrim,
    SceneApplyError,
    SceneOp,
    SetAttribute,
    SetTransform,
)
from orlandodorival.lm_chat.scene.usd_file import UsdFileStage

from .helpers import on_disk, pxr

STEPS = 30
_FIRST, _, _LAST = os.environ.get("LM_CHAT_UNDO_SEEDS", "0:24").rpartition(":")
SEEDS = range(int(_FIRST or 0), int(_LAST))

PART = """#usda 1.0
(
    defaultPrim = "Part"
)
def Xform "Part"
{
    def Cube "Body"
    {
        double size = 2
        double3 xformOp:translate = (0, 1, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
}
"""
BASE = """#usda 1.0
def Xform "World"
{
    def Sphere "FromBase"
    {
        double radius = 3
    }
    def Scope "BaseScope"
    {
        def Cube "Deep"
        {
        }
    }
}
"""
# Only the variant that is not selected points to the prims in /World/Hidden: USD does not report it
# when a move changes that, so nothing but ``Edits`` tells the undo history. No prim references one of
# them: once a move puts such a prim below the one that references it, USD may never end composing.
ROOT = """#usda 1.0
(
    "The comment of the layer"
    customLayerData = {
        dictionary view = {
            float3 at = (1, 2, 3)
            string bound = "/World/Chair"
        }
    }
    defaultPrim = "World"
    doc = "A bit of everything"
    metersPerUnit = 0.01
    renderSettingsPrimPath = "/World/Chair"
    subLayers = [
        @./base.usda@ (offset = 2; scale = 0.5)
    ]
)
def Xform "World" (
    kind = "assembly"
)
{
    reorder nameChildren = ["Looks", "Chair", "Lamp"]
    double3 xformOp:translate = (1, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def Xform "Chair" (
        prepend apiSchemas = ["CollectionAPI:parts"]
        customData = {
            half h = 0.5
            int[] n = [1, 2]
            uchar u = 7
        }
        variants = {
            string look = "plain"
        }
        prepend variantSets = ["look", "size"]
    )
    {
        reorder properties = ["note", "size2"]
        uniform pathExpression collection:parts:membershipExpression = "/World/Chair/Seat /World/Lamp//"
        custom string note = "a \\"quoted\\" text\\nof two lines"
        custom rel near = [
            </World/Lamp>,
            </World/Chair/Seat>,
        ]
        prepend rel far = </World/Box>
        append rel far = </World/Chair>
        delete rel far = </World/Lamp>
        custom float size2 = nan
        float3 xformOp:rotateXYZ = (0, 30, 0)
        float3 xformOp:scale = (1, 2, 1)
        double3 xformOp:translate = (5, 0, 0.1)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"]

        def Cube "Seat" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {
            rel material:binding = </World/Looks/Red>
            double size = 1.5
            double size.timeSamples = {
                1: 1,
                2.5: None,
                4: 0.3333333333333333,
            }
        }

        def Mesh "Back"
        {
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0, 1, 2]
            point3f[] points = [(0, 0, 0), (1, 0.1, 0), (0, 1, 0)]
            texCoord2f[] primvars:st = [(0, 0)] (
                interpolation = "varying"
            )
        }
        variantSet "look" = {
            "plain" {
                def Sphere "Knob"
                {
                    rel near = </World/Lamp>
                }
            }
            "rich" (
                references = </World/Box>
            ) {
                double size3 = 4
                rel near = </World/Hidden/B>
                def Sphere "Knob" (
                    inherits = </World/Hidden/C>
                )
                {
                    pathExpression around = "/World/Hidden/D//"
                    pathExpression around.timeSamples = {
                        1: "/World/Hidden/E",
                    }
                    double radius.connect = </World/Hidden/F.size>
                }
            }
        }
        variantSet "size" = {
            "big" {
                over "Seat"
                {
                    double size = 9
                }
            }
        }
    }

    def SphereLight "Lamp" (
        inherits = </Class>
    )
    {
        color3f inputs:color = (1, 0.5, 0.25)
        float inputs:intensity.timeSamples = {
            0: 10,
            10: 1000,
        }
    }

    def Scope "Hidden"
    {
        def Cube "B"
        {
        }
        def Cube "C"
        {
        }
        def Cube "D"
        {
        }
        def Cube "E"
        {
        }
        def Cube "F"
        {
        }
    }

    def Cube "Box" (
        specializes = </Class>
    )
    {
        double size = 1
    }

    def "Copy" (
        prepend references = [
            </World/Box>,
            @./part.usda@,
        ]
    )
    {
        over "Body"
        {
            double size = 5
        }
    }

    def "Twin" (
        instanceable = true
        references = @./part.usda@
    )
    {
    }

    def "Loaded" (
        payload = @./part.usda@
    )
    {
    }

    over "FromBase"
    {
        double radius = 4
    }

    def Scope "Looks"
    {
        def Material "Red"
        {
            token outputs:surface.connect = </World/Looks/Red/Shader.outputs:surface>

            def Shader "Shader"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (1, 0, 0)
                asset inputs:file = @./no such file.png@
                token outputs:surface
            }
        }

        def Material "Blue"
        {
        }
    }
}

class "Class"
{
    custom string made = "by hand"
}

def Xform "Other" (
    active = true
)
{
}
"""

ATTRIBUTES: tuple[tuple[str, Any], ...] = (
    ("size", 2.25),
    ("radius", 0.1),
    ("visibility", "invisible"),
    ("inputs:color", (0.1, 0.2, 0.3)),
    ("inputs:intensity", 12.5),
    ("inputs:diffuseColor", (0.0, 0.0, 1.0)),
    ("inputs:file", "other.png"),
    ("note", "new"),
    ("xformOp:translate", (0.0, 0.0, 9.0)),
    ("purpose", "render"),
)


class Point(NamedTuple):
    checkpoint: str
    texts: dict[str, str]


class Walk:
    """One stage, the points that can be restored, and random ways to change it."""

    def __init__(self, folder: Path, seed: int) -> None:
        self.random = random.Random(seed)  # noqa: S311 - a test that can be repeated
        self.stage = UsdFileStage.open(write_stage(folder, self.random.choice(["usda", "usdc", "usd"])))
        self.usd: Any = self.stage.usd_stage
        self.points = [self.point()]

    def texts(self) -> dict[str, str]:
        layers = self.usd.GetLayerStack(includeSessionLayers=True)
        texts = {layer.identifier: layer.ExportToString() for layer in layers}
        texts["edit target"] = self.usd.GetEditTarget().GetLayer().identifier
        return texts

    def point(self) -> Point:
        texts = self.texts()
        return Point(self.stage.checkpoint(), texts)

    def step(self) -> None:
        """Change the stage in some way and check that a failed batch left nothing."""
        kind = self.random.random()
        if kind < 0.15:
            self.random.choice(EDITS_BY_CODE)(self)
            return
        ops = [self.random.choice(OPS)(self) for _ in range(self.random.choice([1, 1, 1, 2, 4]))]
        if kind < 0.25:
            ops.append(DeletePrims(("/No/Such/Prim",)))
        before = self.texts()
        try:
            self.stage.gateway.apply(ops)
        except SceneApplyError as error:
            assert error.rolled_back
            assert self.texts() == before

    def restore(self, index: int) -> None:
        point = self.points[index]
        self.stage.restore(point.checkpoint)
        assert self.texts() == point.texts
        assert self.stage.checkpoint() == point.checkpoint

    def check_equality(self) -> None:
        """A checkpoint is equal to an earlier one exactly when the stage holds the same."""
        now = self.point()
        other = self.random.choice(self.points)
        assert (now.checkpoint == other.checkpoint) is (now.texts == other.texts)
        assert (now.checkpoint != other.checkpoint) is (now.texts != other.texts)
        root = self.usd.GetRootLayer()
        assert self.stage.changed is (now.texts[root.identifier] != on_disk(self.stage.path))

    def prim(self) -> str:
        prims = [str(prim.GetPath()) for prim in self.usd.TraverseAll()]
        return self.random.choice(prims) if prims else "/World"

    def new_path(self) -> str:
        parent = self.random.choice([self.prim(), self.prim(), ""])
        name = self.random.choice(["New", "Seat", "Lamp", f"N{self.random.randrange(100)}"])
        return f"{parent}/{name}"

    def vector(self) -> tuple[float, float, float] | None:
        if self.random.random() < 0.3:
            return None
        return (self.random.uniform(-9, 9), float(self.random.randrange(3)), 0.5)


def _create(walk: Walk) -> SceneOp:
    path = walk.new_path() + walk.random.choice(["", "", "/Missing/Below"])
    return CreatePrim(path, walk.random.choice(["Xform", "Cube", "Scope", "Material", "SphereLight"]))


def _delete(walk: Walk) -> SceneOp:
    return DeletePrims(tuple(walk.prim() for _ in range(walk.random.choice([1, 1, 3]))))


def _transform(walk: Walk) -> SceneOp:
    return SetTransform(walk.prim(), walk.vector(), walk.vector(), scale=(1.0, walk.random.random(), 2.0))


def _attribute(walk: Walk) -> SceneOp:
    name, value = walk.random.choice(ATTRIBUTES)
    prims = [str(prim.GetPath()) for prim in walk.usd.TraverseAll() if prim.HasAttribute(name)]
    return SetAttribute(walk.random.choice(prims or ["/World"]), name, value)


def _bind(walk: Walk) -> SceneOp:
    return BindMaterial(walk.prim(), walk.random.choice(["/World/Looks/Red", "/World/Looks/Blue"]))


def _group(walk: Walk) -> SceneOp:
    parent = walk.usd.GetPrimAtPath(walk.prim()).GetParent()
    names = parent.GetAllChildrenNames() if parent else ["World"]
    chosen = walk.random.sample(names, min(len(names), walk.random.choice([1, 2, 3])))
    return GroupPrims(tuple(str(parent.GetPath().AppendChild(name)) for name in chosen))


def _move(walk: Walk) -> SceneOp:
    return MovePrim(walk.prim(), walk.new_path())


OPS: tuple[Callable[[Walk], SceneOp], ...] = (
    *(_create, _delete, _transform, _transform, _attribute, _attribute, _bind, _group, _move, _move),
)


def _code_sets_values(walk: Walk) -> None:
    sdf = pxr("Sdf")
    prim = walk.usd.GetPrimAtPath(walk.prim())
    with pxr("Usd").EditContext(walk.usd, walk.random.choice(walk.usd.GetLayerStack())):
        if not prim.IsInstanceProxy() and not prim.IsInPrototype():
            made = prim.CreateAttribute("byCode", sdf.ValueTypeNames.Double)
            made.Set(walk.random.random(), walk.random.choice([1.0, pxr("Usd").TimeCode.Default()]))


def _code_edits_the_layer(walk: Walk) -> None:
    layer = walk.usd.GetRootLayer()
    choice = walk.random.randrange(4)
    if choice == 0:
        layer.comment = f"comment {walk.random.random()}"
    elif choice == 1 and layer.GetPrimAtPath("/World/Chair{look=rich}Knob"):
        layer.GetPrimAtPath("/World/Chair{look=rich}Knob").kind = "component"
    elif choice == 2:
        pxr("Sdf").CreatePrimInLayer(layer, "/World{made=here}Inside")
    else:
        other = pxr("Sdf").Layer.CreateAnonymous(".usdc")
        other.TransferContent(layer)
        layer.Clear()
        layer.TransferContent(other)  # changed twice, and the content is the same


def _code_moves_the_edit_target(walk: Walk) -> None:
    walk.usd.SetEditTarget(walk.random.choice(walk.usd.GetLayerStack(includeSessionLayers=True)))


def _code_selects_a_variant(walk: Walk) -> None:
    chair = walk.usd.GetPrimAtPath("/World/Chair")
    if chair:
        chair.GetVariantSet("look").SetVariantSelection(walk.random.choice(["plain", "rich"]))


def _code_saves(walk: Walk) -> None:
    layer = walk.random.choice(walk.usd.GetLayerStack(includeSessionLayers=False))
    if layer != walk.usd.GetRootLayer() or walk.stage.changed:
        layer.Save()


def _host_saves(walk: Walk) -> None:
    before = walk.texts()
    walk.stage.save()
    assert walk.texts() == before
    assert not walk.stage.changed


EDITS_BY_CODE = (
    _code_sets_values,
    _code_edits_the_layer,
    _code_moves_the_edit_target,
    _code_selects_a_variant,
    _code_saves,
    _host_saves,
)


def write_stage(folder: Path, format_name: str) -> Path:
    (folder / "part.usda").write_text(PART, encoding="utf-8")
    (folder / "base.usda").write_text(BASE, encoding="utf-8")
    text = folder / "root.usda"
    text.write_text(ROOT, encoding="utf-8")
    if format_name == "usda":
        return text
    file = folder / f"stage.{format_name}"
    layer = pxr("Sdf").Layer.OpenAsAnonymous(str(text))
    assert layer.Export(str(file), args={"format": "usdc"} if format_name == "usd" else {})
    return file


@pytest.mark.parametrize("seed", SEEDS)
def test_every_layer_comes_back_from_any_edit(tmp_path: Path, seed: int) -> None:
    walk = Walk(tmp_path, seed)
    for _ in range(STEPS):
        action = walk.random.random()
        if action < 0.6 or len(walk.points) == 1:
            walk.step()
            walk.check_equality()
            walk.points.append(walk.point())
        elif action < 0.85:  # undo the last step
            walk.points.pop()
            walk.restore(-1)
        else:  # go to any point, and leave the others for later
            index = walk.random.randrange(len(walk.points))
            walk.restore(index)
            walk.points.append(walk.points[index])
    while walk.points:
        walk.restore(-1)
        walk.points.pop()
