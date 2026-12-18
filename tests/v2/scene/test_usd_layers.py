# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Missing assets and the layer stack, on real usd-core stages built from files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from orlandodorival.lm_chat.domain.scene import (
    AssetAuditLimits,
    AssetRefKind,
    LayerInfo,
    MissingAsset,
)

from .conftest import UsdApi


@dataclass(frozen=True)
class Project:
    """A stage opened from ``root.usda`` in a temporary folder, plus its layers.

    ``root.usda`` sublayers ``sub_ok.usda`` (which sublayers ``nested.usda``),
    ``sub_missing.usda`` (no such file) and ``sub_muted.usda`` (muted). Its prims, authored
    through the stage and left unsaved, reference and texture files that exist and files
    that do not; ``ref_ok.usda`` is referenced and has a missing texture of its own.
    """

    stage: Any
    root: Any
    sub_ok: Any
    nested: Any
    ref_ok: Any
    folder: Path

    def identifier(self, name: str) -> str:
        """The identifier USD gives the file ``name`` of this project."""
        return str(self.root.ComputeAbsolutePath(f"./{name}"))


def _new_layer(usd: UsdApi, path: Path) -> Any:  # noqa: ANN401 - a pxr Sdf.Layer; pxr has no stubs
    return usd.Sdf.Layer.CreateNew(str(path))


def _define(usd: UsdApi, layer: Any, path: str) -> Any:  # noqa: ANN401 - pxr specs
    spec = usd.Sdf.CreatePrimInLayer(layer, path)
    spec.specifier = usd.Sdf.SpecifierDef
    return spec


def _asset_attribute(usd: UsdApi, prim_spec: Any, name: str, path: str) -> None:  # noqa: ANN401
    attribute = usd.Sdf.AttributeSpec(prim_spec, name, usd.Sdf.ValueTypeNames.Asset)
    attribute.default = usd.Sdf.AssetPath(path)


@pytest.fixture
def project(usd: UsdApi, tmp_path: Path) -> Project:
    (tmp_path / "tex").mkdir()
    for name in ("ok.png", "udim.1001.png"):
        (tmp_path / "tex" / name).write_bytes(b"")

    nested = _new_layer(usd, tmp_path / "nested.usda")
    nested.Save()
    sub_ok = _new_layer(usd, tmp_path / "sub_ok.usda")
    sub_ok.subLayerPaths.append("./nested.usda")
    _asset_attribute(usd, _define(usd, sub_ok, "/World/SubTex"), "inputs:file", "./tex/missing_sub.png")
    sub_ok.Save()
    sub_muted = _new_layer(usd, tmp_path / "sub_muted.usda")
    _define(usd, sub_muted, "/World/Hidden").referenceList.Prepend(usd.Sdf.Reference("./muted_ref.usda"))
    sub_muted.Save()
    ref_ok = _new_layer(usd, tmp_path / "ref_ok.usda")
    _asset_attribute(usd, _define(usd, ref_ok, "/Asset"), "inputs:file", "./tex/missing_in_ref.png")
    ref_ok.defaultPrim = "Asset"
    ref_ok.Save()
    root = _new_layer(usd, tmp_path / "root.usda")
    for sublayer in ("./sub_ok.usda", "./sub_missing.usda", "./sub_muted.usda"):
        root.subLayerPaths.append(sublayer)
    root.Save()
    del sub_muted  # the muted layer must not stay open

    stage = usd.Usd.Stage.Open(root.identifier)
    stage.MuteLayer(root.ComputeAbsolutePath("./sub_muted.usda"))
    stage.DefinePrim("/World/RefOk", "Xform").GetReferences().AddReference("./ref_ok.usda")
    stage.DefinePrim("/World/RefMissing", "Xform").GetReferences().AddReference("./nope.usda")
    stage.DefinePrim("/World/PayMissing", "Xform").GetPayloads().AddPayload("./payload_nope.usda")
    stage.DefinePrim("/World/Internal", "Xform").GetReferences().AddInternalReference("/World/RefOk")
    shader = stage.DefinePrim("/World/Tex", "Shader")
    asset, asset_array = usd.Sdf.ValueTypeNames.Asset, usd.Sdf.ValueTypeNames.AssetArray
    shader.CreateAttribute("inputs:ok", asset).Set(usd.Sdf.AssetPath("./tex/ok.png"))
    shader.CreateAttribute("inputs:missing", asset).Set(usd.Sdf.AssetPath("./tex/missing.png"))
    shader.CreateAttribute("inputs:arr", asset_array).Set(
        usd.Sdf.AssetPathArray([usd.Sdf.AssetPath("./tex/ok.png"), usd.Sdf.AssetPath("./tex/missing2.png")])
    )
    shader.CreateAttribute("inputs:udim", asset).Set(usd.Sdf.AssetPath("./tex/udim.<UDIM>.png"))
    shader.CreateAttribute("inputs:udim_missing", asset).Set(usd.Sdf.AssetPath("./tex/none.<UDIM>.png"))
    timed = shader.CreateAttribute("inputs:timed", asset)
    timed.Set(usd.Sdf.AssetPath("./tex/t1_missing.png"))  # the default repeats a time sample
    timed.Set(usd.Sdf.AssetPath("./tex/t1_missing.png"), 1.0)
    timed.Set(usd.Sdf.AssetPath("./tex/ok.png"), 2.0)
    shader.CreateAttribute("inputs:expr", asset).Set(usd.Sdf.AssetPath('`"./tex/${COLOR}.png"`'))
    shader.CreateAttribute("inputs:roughness", usd.Sdf.ValueTypeNames.Float).Set(0.5)
    shader.CreateRelationship("material").AddTarget("/World/RefOk")
    variants = stage.DefinePrim("/World/V", "Xform").GetVariantSets().AddVariantSet("lod")
    for name, reference in (("lo", "./lo_missing.usda"), ("hi", "./var_missing.usda")):
        variants.AddVariant(name)
        variants.SetVariantSelection(name)
        with variants.GetVariantEditContext():
            stage.DefinePrim("/World/V/In", "Xform").GetReferences().AddReference(reference)
    return Project(stage, root, sub_ok, nested, ref_ok, tmp_path)


def _expected_missing(project: Project) -> set[MissingAsset]:
    root, sub_ok, ref_ok = project.root.identifier, project.sub_ok.identifier, project.ref_ok.identifier
    ref, pay, attr = AssetRefKind.REFERENCE, AssetRefKind.PAYLOAD, AssetRefKind.ATTRIBUTE
    return {
        MissingAsset(AssetRefKind.SUBLAYER, "./sub_missing.usda", root),
        MissingAsset(ref, "./nope.usda", root, "/World/RefMissing"),
        MissingAsset(pay, "./payload_nope.usda", root, "/World/PayMissing"),
        MissingAsset(ref, "./var_missing.usda", root, "/World/V{lod=hi}In"),
        MissingAsset(ref, "./lo_missing.usda", root, "/World/V{lod=lo}In"),
        MissingAsset(attr, "./tex/missing.png", root, "/World/Tex.inputs:missing"),
        MissingAsset(attr, "./tex/missing2.png", root, "/World/Tex.inputs:arr"),
        MissingAsset(attr, "./tex/none.<UDIM>.png", root, "/World/Tex.inputs:udim_missing"),
        MissingAsset(attr, "./tex/t1_missing.png", root, "/World/Tex.inputs:timed"),
        MissingAsset(attr, "./tex/missing_sub.png", sub_ok, "/World/SubTex.inputs:file"),
        MissingAsset(attr, "./tex/missing_in_ref.png", ref_ok, "/Asset.inputs:file"),
    }


def test_audit_finds_every_kind_of_missing_asset(usd: UsdApi, project: Project) -> None:
    report = usd.gateway.UsdSceneGateway(project.stage).audit_missing_assets(AssetAuditLimits())

    assert set(report.missing) == _expected_missing(project)
    assert len(report.missing) == len(_expected_missing(project))  # no duplicates
    assert report.truncated is False
    # session, root, sub_ok and nested (the layer stack), then ref_ok
    assert report.layers_scanned == 5
    # root 13 (sublayers 2, references 4, payload 1, textures 6), sub_ok 2, ref_ok 1
    assert report.paths_checked == 16


def test_audit_lists_the_layer_stack_before_other_layers(usd: UsdApi, project: Project) -> None:
    layers = [
        entry.layer for entry in usd.read.audit_missing_assets(project.stage, AssetAuditLimits()).missing
    ]
    order = [project.root.identifier, project.sub_ok.identifier, project.ref_ok.identifier]
    assert sorted(dict.fromkeys(layers), key=order.index) == list(dict.fromkeys(layers))


def test_audit_skips_what_the_stage_does_not_use(usd: UsdApi, project: Project) -> None:
    paths = {
        entry.asset_path for entry in usd.read.audit_missing_assets(project.stage, AssetAuditLimits()).missing
    }
    assert "./muted_ref.usda" not in paths  # authored only in the muted layer
    assert "./sub_muted.usda" not in paths
    assert not any(path.startswith("`") for path in paths)  # variable expressions are skipped
    assert not {"./tex/ok.png", "./tex/udim.<UDIM>.png", "./ref_ok.usda", "./sub_ok.usda"} & paths


def test_audit_stops_at_the_limit(usd: UsdApi, project: Project) -> None:
    report = usd.read.audit_missing_assets(project.stage, AssetAuditLimits(max_missing=2))
    assert len(report.missing) == 2
    assert set(report.missing) <= _expected_missing(project)
    assert report.truncated is True
    assert report.layers_scanned == 2  # stopped inside the root layer


def test_audit_exactly_at_the_limit_is_not_truncated(usd: UsdApi, project: Project) -> None:
    limits = AssetAuditLimits(max_missing=len(_expected_missing(project)))
    report = usd.read.audit_missing_assets(project.stage, limits)
    assert report.truncated is False
    assert set(report.missing) == _expected_missing(project)


def test_audit_changes_nothing(usd: UsdApi, project: Project) -> None:
    before = {layer.identifier: layer.ExportToString() for layer in project.stage.GetUsedLayers()}
    used_before = {layer.identifier for layer in project.stage.GetUsedLayers()}
    usd.read.audit_missing_assets(project.stage, AssetAuditLimits())
    assert {layer.identifier: layer.ExportToString() for layer in project.stage.GetUsedLayers()} == before
    assert {layer.identifier for layer in project.stage.GetUsedLayers()} == used_before
    assert usd.Sdf.Layer.Find(project.identifier("sub_muted.usda")) is None  # not opened


def test_audit_of_an_in_memory_stage_with_anonymous_layers(usd: UsdApi) -> None:
    stage = usd.Usd.Stage.CreateInMemory()
    extra = usd.Sdf.Layer.CreateAnonymous("extra")
    stage.GetRootLayer().subLayerPaths.append(extra.identifier)
    stage.DefinePrim("/Gone").GetReferences().AddReference("anon:0000000000000000:released.usda")

    report = usd.read.audit_missing_assets(stage, AssetAuditLimits())

    root = stage.GetRootLayer().identifier
    assert report.missing == (
        MissingAsset(AssetRefKind.REFERENCE, "anon:0000000000000000:released.usda", root, "/Gone"),
    )
    assert report.layers_scanned == 3  # session, root, extra


def test_a_resolver_error_reports_the_path_as_missing(usd: UsdApi, monkeypatch: pytest.MonkeyPatch) -> None:
    stage = usd.Usd.Stage.CreateInMemory()
    stage.DefinePrim("/A").GetReferences().AddReference("./a.usda")

    def broken_resolver() -> Any:  # noqa: ANN401 - stands in for Ar.GetResolver
        raise RuntimeError("resolver down")

    monkeypatch.setattr(usd.read.Ar, "GetResolver", broken_resolver)
    report = usd.read.audit_missing_assets(stage, AssetAuditLimits())
    assert [entry.asset_path for entry in report.missing] == ["./a.usda"]


def test_layer_stack_in_strength_order_with_flags(usd: UsdApi, project: Project) -> None:
    report = usd.gateway.UsdSceneGateway(project.stage).layer_stack()
    session = project.stage.GetSessionLayer().identifier

    assert report.layers == (
        LayerInfo(session, 0, session=True, anonymous=True),
        LayerInfo(project.root.identifier, 0, dirty=True, edit_target=True),
        LayerInfo(project.sub_ok.identifier, 1),
        LayerInfo(project.nested.identifier, 2),
        LayerInfo(project.identifier("sub_missing.usda"), 1, missing=True),
        LayerInfo(project.identifier("sub_muted.usda"), 1, muted=True),
    )
    assert report.edit_target == project.root.identifier
    assert report.truncated is False


def test_layer_stack_follows_the_edit_target(usd: UsdApi, project: Project) -> None:
    stage = project.stage
    stage.SetEditTarget(stage.GetEditTargetForLocalLayer(project.sub_ok))
    report = usd.read.layer_stack(stage)
    assert report.edit_target == project.sub_ok.identifier
    assert [layer.identifier for layer in report.layers if layer.edit_target] == [project.sub_ok.identifier]


def test_layer_stack_lists_an_anonymous_sublayer(usd: UsdApi) -> None:
    stage = usd.Usd.Stage.CreateInMemory()
    extra = usd.Sdf.Layer.CreateAnonymous("extra")
    stage.GetRootLayer().subLayerPaths.append(extra.identifier)
    layers = usd.read.layer_stack(stage).layers
    assert [(layer.identifier, layer.depth, layer.anonymous) for layer in layers[1:]] == [
        (stage.GetRootLayer().identifier, 0, True),
        (extra.identifier, 1, True),
    ]
    assert layers[1].edit_target is True


def test_layer_stack_stops_at_a_cycle(usd: UsdApi, tmp_path: Path) -> None:
    first, second = _new_layer(usd, tmp_path / "a.usda"), _new_layer(usd, tmp_path / "b.usda")
    first.subLayerPaths.append("./b.usda")
    second.subLayerPaths.append("./a.usda")
    first.Save()
    second.Save()
    stage = usd.Usd.Stage.Open(first.identifier)

    layers = usd.read.layer_stack(stage).layers

    assert [(layer.identifier, layer.depth) for layer in layers if not layer.session] == [
        (first.identifier, 0),
        (second.identifier, 1),
        (first.identifier, 2),
    ]


def test_layer_stack_is_bounded(usd: UsdApi, project: Project) -> None:
    report = usd.read.layer_stack(project.stage, max_layers=2)
    assert len(report.layers) == 2
    assert report.truncated is True
