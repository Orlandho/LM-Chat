# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the LMCHAT-20 adversarial tests.

``usd``: a real usd-core stage behind the gateway. pxr has no type stubs, so its
modules are handed out as ``ModuleType`` and stages as ``Any`` (as in
``tests/v2/scene``). ``hostile``: the hostile MCP server as a real child process.
``server``: the local HTTP server of the provider tests.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import subprocess
import sys
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest

from orlandodorival.lm_chat.scene.gateway import SceneGateway
from orlandodorival.lm_chat.tools.base import Tool
from orlandodorival.lm_chat.tools.mcp import McpHub, McpServerConfig

from ..providers.fake_server import FakeServer
from ..scene import usd_runtime
from .harness import FAKE_KEY, HOSTILE_SERVER


@dataclass(frozen=True)
class Usd:
    """Real pxr modules plus the usd-core ``SceneGateway``."""

    Usd: ModuleType
    UsdGeom: ModuleType
    UsdShade: ModuleType
    Sdf: ModuleType
    Gf: ModuleType
    gateway_module: ModuleType

    def world(self, tag: str = "") -> Any:  # noqa: ANN401 - a pxr Usd.Stage
        """``/World`` (default prim) with ``Cube``, ``Sphere`` and ``Looks/Red``.

        ``tag`` becomes part of the in-memory root layer's identifier.
        """
        stage = self.Usd.Stage.CreateInMemory(tag) if tag else self.Usd.Stage.CreateInMemory()
        world = self.UsdGeom.Xform.Define(stage, "/World").GetPrim()
        stage.SetDefaultPrim(world)
        self.UsdGeom.Cube.Define(stage, "/World/Cube").AddTranslateOp().Set(self.Gf.Vec3d(1.0, 2.0, 3.0))
        self.UsdGeom.Sphere.Define(stage, "/World/Sphere")
        self.UsdGeom.Scope.Define(stage, "/World/Looks")
        self.UsdShade.Material.Define(stage, "/World/Looks/Red")
        return stage

    def gateway(self, stage: Any) -> SceneGateway:  # noqa: ANN401 - a pxr Usd.Stage
        return cast("SceneGateway", self.gateway_module.UsdSceneGateway(stage))


def layer_text(stage: Any) -> str:  # noqa: ANN401 - a pxr Usd.Stage
    """The whole root layer as text: equal text means an unchanged stage."""
    return cast("str", stage.GetRootLayer().ExportToString())


# Provider-key variable names planted (with FAKE_KEY) in this process before the hostile
# server starts. GEMINI_API_KEY, GOOGLE_API_KEY and NVIDIA_API_KEY are deliberately not
# touched here; test_mcp_env covers them with a fake environment mapping.
PLANTED_KEY_NAMES = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LMCHAT20_PLANTED_KEY")


def pid_alive(pid: int) -> bool:
    if sys.platform == "win32":
        tasklist = os.path.join(os.environ.get("SYSTEMROOT", r"C:\Windows"), "System32", "tasklist.exe")
        out = subprocess.run(
            [tasklist, "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        return f'"{pid}"' in out
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@dataclass
class Hostile:
    """The started hostile MCP server: its hub, its tools by name, and its config."""

    hub: McpHub
    tools: dict[str, Tool]
    config: McpServerConfig
    pid_file: Path

    @property
    def pid(self) -> int:
        return int(self.pid_file.read_text(encoding="utf-8"))


@pytest.fixture
async def hostile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Hostile]:
    """Start ``hostile_mcp_server.py`` as a real child process; stop it and check it is gone."""
    for name in PLANTED_KEY_NAMES:
        monkeypatch.setenv(name, FAKE_KEY)
    pid_file = tmp_path / "hostile.pid"
    digest = hashlib.sha256(FAKE_KEY.encode()).hexdigest()
    config = McpServerConfig(
        "hostile",
        sys.executable,
        ("-I", HOSTILE_SERVER, str(pid_file), digest),
        env=(("MCP_CONFIGURED_VAR", "configured-for-this-server"),),
    )
    hub = McpHub((config,))
    hub.probe_timeout_s = 5.0
    hub.shutdown_grace_s = 1.0
    tools = await hub.start()
    started = Hostile(hub, {tool.spec.name: tool for tool in tools}, config, pid_file)
    pid = started.pid
    try:
        yield started
    finally:
        await hub.aclose()
        for _ in range(50):
            if not pid_alive(pid):
                break
            await asyncio.sleep(0.1)
        assert not pid_alive(pid), "the hostile MCP server outlived its hub"


@pytest.fixture
def usd() -> Iterator[Usd]:
    runtime = usd_runtime.load()
    if runtime is None:
        pytest.skip("usd-core is not installed")
    with usd_runtime.activated(runtime):
        yield Usd(
            Usd=runtime.module("pxr.Usd"),
            UsdGeom=runtime.module("pxr.UsdGeom"),
            UsdShade=runtime.module("pxr.UsdShade"),
            Sdf=runtime.module("pxr.Sdf"),
            Gf=runtime.module("pxr.Gf"),
            gateway_module=runtime.module("orlandodorival.lm_chat.scene.usd_gateway"),
        )


@pytest.fixture
async def server() -> AsyncIterator[FakeServer]:
    fake = FakeServer()
    await fake.start()
    try:
        yield fake
    finally:
        await fake.stop()
