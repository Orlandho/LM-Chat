# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Fixtures for the scene tests: real usd-core and a small sample stage.

Every test here runs with the real ``pxr`` swapped in (see ``usd_runtime``) and is
skipped when usd-core is not installed. pxr has no type stubs, so the modules are
handed out as ``ModuleType`` and their members are ``Any`` to the type checker.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import pytest

from . import usd_runtime


@dataclass(frozen=True)
class UsdApi:
    """The real pxr modules and the scene modules under test."""

    Usd: ModuleType
    UsdGeom: ModuleType
    UsdShade: ModuleType
    UsdLux: ModuleType
    UsdPhysics: ModuleType
    Sdf: ModuleType
    Gf: ModuleType
    Tf: ModuleType
    Vt: ModuleType
    Ar: ModuleType
    network: ModuleType
    read: ModuleType
    values: ModuleType
    before: ModuleType
    gateway: ModuleType
    author: ModuleType
    physics: ModuleType
    logic: ModuleType
    motion: ModuleType
    player: ModuleType
    play: ModuleType

    def new_world(self) -> Any:  # noqa: ANN401 - a pxr Usd.Stage; pxr has no stubs
        """Return an in-memory stage with a small scene under ``/World``.

        ``/World`` (Xform, default prim) holds ``Cube`` (Cube, translate (1, 2, 3)),
        ``Sphere`` (Sphere), ``Lamp`` (SphereLight) and ``Looks`` (Scope) with the
        material ``Looks/Red``.
        """
        stage = self.Usd.Stage.CreateInMemory()
        world = self.UsdGeom.Xform.Define(stage, "/World").GetPrim()
        stage.SetDefaultPrim(world)
        cube = self.UsdGeom.Cube.Define(stage, "/World/Cube")
        cube.AddTranslateOp().Set(self.Gf.Vec3d(1.0, 2.0, 3.0))
        self.UsdGeom.Sphere.Define(stage, "/World/Sphere")
        stage.DefinePrim("/World/Lamp", "SphereLight")
        self.UsdGeom.Scope.Define(stage, "/World/Looks")
        self.UsdShade.Material.Define(stage, "/World/Looks/Red")
        return stage


@pytest.fixture(autouse=True)
def _real_usd() -> Iterator[usd_runtime.UsdRuntime]:
    runtime = usd_runtime.load()
    if runtime is None:
        pytest.skip("usd-core is not installed")
    with usd_runtime.activated(runtime):
        yield runtime


@pytest.fixture
def usd(_real_usd: usd_runtime.UsdRuntime) -> UsdApi:
    """The real pxr modules and the scene modules, for one test."""
    module = _real_usd.module
    return UsdApi(
        Usd=module("pxr.Usd"),
        UsdGeom=module("pxr.UsdGeom"),
        UsdShade=module("pxr.UsdShade"),
        UsdLux=module("pxr.UsdLux"),
        UsdPhysics=module("pxr.UsdPhysics"),
        Sdf=module("pxr.Sdf"),
        Gf=module("pxr.Gf"),
        Tf=module("pxr.Tf"),
        Vt=module("pxr.Vt"),
        Ar=module("pxr.Ar"),
        network=module("orlandodorival.lm_chat.scene.usd_network"),
        read=module("orlandodorival.lm_chat.scene.usd_read"),
        values=module("orlandodorival.lm_chat.scene.usd_values"),
        before=module("orlandodorival.lm_chat.scene.usd_before"),
        gateway=module("orlandodorival.lm_chat.scene.usd_gateway"),
        author=module("orlandodorival.lm_chat.scene.usd_author"),
        physics=module("orlandodorival.lm_chat.scene.usd_physics"),
        logic=module("orlandodorival.lm_chat.scene.usd_logic"),
        motion=module("orlandodorival.lm_chat.scene.usd_motion"),
        player=module("orlandodorival.lm_chat.scene.scene_player"),
        play=module("orlandodorival.lm_chat.scene.stage_play"),
    )
