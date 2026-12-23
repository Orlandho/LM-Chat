# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Shared pieces of the CLI tests: the sample stage, scripted settings and scene-op calls.

Everything runs on the real usd-core and the real agent loop; only the provider is
scripted (``tests/v2/agent/fakes.FakeProvider``), so no test opens a network connection.
"""

from __future__ import annotations

import importlib
import json
import os
import shutil
import sys
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from orlandodorival.lm_chat.app.compose import ProviderFactory
from orlandodorival.lm_chat.app.settings import AppSettings, ProviderProfile
from orlandodorival.lm_chat.cli.session import EditableStage
from orlandodorival.lm_chat.domain import JsonObject, PrimNotFoundError
from orlandodorival.lm_chat.providers import ChatProvider, ProviderConfig, ProviderKind

from ..agent.fakes import FakeProvider, Script

REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE_STAGE = REPO_ROOT / "examples" / "stages" / "gemini_industrial_cell.usda"

CRATE = "/World/Crate"
LID = "/World/Lid"
CREATE_CRATE: JsonObject = {"action": "create_prim", "path": CRATE, "prim_type": "Cube"}
CREATE_LID: JsonObject = {"action": "create_prim", "path": LID, "prim_type": "Cube"}


def pxr(module: str) -> ModuleType:
    """``pxr.<module>``; pxr has no type stubs, so its members are ``Any`` to the type checker."""
    return importlib.import_module(f"pxr.{module}")


@contextmanager
def unreadable(path: Path) -> Generator[None]:
    """``path`` exists but cannot be opened: locked on Windows, without permissions elsewhere."""
    if sys.platform == "win32":
        import _winapi  # noqa: PLC0415 - Windows only

        handle = _winapi.CreateFile(str(path), _winapi.GENERIC_READ, 0, 0, _winapi.OPEN_EXISTING, 0, 0)
        try:
            yield
        finally:
            _winapi.CloseHandle(handle)
    else:
        path.chmod(0)
        try:
            if os.access(path, os.R_OK):
                pytest.skip("this user can read every file")
            yield
        finally:
            path.chmod(0o644)


def next_tick() -> int:
    """Wait until the clock moves, and return ``time.time_ns()``.

    A file written before this call is older than the result, also where the clock advances
    in steps (about 16 ms on Windows).
    """
    start = time.time_ns()
    while time.time_ns() - start < 20_000_000:
        time.sleep(0.005)
    return time.time_ns()


def usd_stage(stage: EditableStage) -> Any:  # noqa: ANN401 - a pxr Usd.Stage; pxr has no stubs
    """The ``pxr.Usd.Stage`` behind ``stage``."""
    return stage.usd_stage


def copy_example(folder: Path, name: str = "cell.usda") -> Path:
    """A private copy of the sample stage, so a test may write to it."""
    target = folder / name
    shutil.copyfile(EXAMPLE_STAGE, target)
    return target


FORMATS = ("stage.usda", "stage.usdc", "stage.usd")
"""File names for ``sample_stage``: text, crate, and crate in a ``.usd``."""


def crate_stage(folder: Path, name: str) -> Path:
    """The sample stage as a crate file."""
    file = folder / name
    layer = pxr("Sdf").Layer.FindOrOpen(str(EXAMPLE_STAGE))
    assert layer.Export(str(file), args={"format": "usdc"} if file.suffix == ".usd" else {})
    assert file.read_bytes().startswith(b"PXR-USDC")
    return file


def sample_stage(folder: Path, name: str) -> Path:
    """The sample stage in the format of ``name``, one of ``FORMATS``."""
    return copy_example(folder, name) if name.endswith(".usda") else crate_stage(folder, name)


def on_disk(file: Path) -> str:
    """The content of a USD ``file`` as text, read from disk past the layer cache."""
    return str(pxr("Sdf").Layer.OpenAsAnonymous(str(file)).ExportToString())


def layered_stage(folder: Path) -> Path:
    """``root.usda`` over ``base.usda`` (a sublayer) that references ``part.usda``; sizes are 1."""
    (folder / "part.usda").write_text(
        '#usda 1.0\n(\n    defaultPrim = "Part"\n)\ndef Cube "Part"\n{\n    double size = 1\n}\n',
        encoding="utf-8",
    )
    (folder / "base.usda").write_text(
        '#usda 1.0\ndef Xform "World"\n{\n    def Cube "Box"\n    {\n        double size = 1\n    }\n'
        '    def "Part" (\n        references = @./part.usda@\n    )\n    {\n    }\n}\n',
        encoding="utf-8",
    )
    root = folder / "root.usda"
    root.write_text(
        '#usda 1.0\n(\n    subLayers = [@./base.usda@]\n)\nover "World"\n{\n}\n', encoding="utf-8"
    )
    return root


EDIT_SUBLAYER = """\
from pxr import Usd
stage.SetEditTarget(Usd.EditTarget(stage.GetLayerStack()[-1]))
stage.GetPrimAtPath('/World/Box').GetAttribute('size').Set(42.0)
"""
"""``run_python`` code that sets the box size in ``base.usda`` and leaves it as the edit target."""

EDIT_REFERENCE = """\
layer = next(l for l in stage.GetUsedLayers() if l.identifier.endswith('part.usda'))
layer.GetAttributeAtPath('/Part.size').default = 42.0
"""
"""``run_python`` code that sets the part size in the referenced ``part.usda``."""


def apply_call(call_id: str, *ops: JsonObject) -> tuple[str, str, str]:
    """An ``apply_scene_ops`` call for ``tool_round``."""
    return (call_id, "apply_scene_ops", json.dumps({"ops": list(ops)}))


def has_prim(stage: EditableStage, path: str) -> bool:
    """True when ``path`` exists on ``stage``."""
    try:
        stage.gateway.describe_prim(path)
    except PrimNotFoundError:
        return False
    return True


def scripted_settings(model: str = "m-1") -> AppSettings:
    """One OpenAI-compatible profile at an unused local port (the provider is scripted)."""
    config = ProviderConfig(ProviderKind.OPENAI_COMPAT, "http://127.0.0.1:9/v1")
    return AppSettings((ProviderProfile("Scripted", config, default_model=model),), "Scripted")


def write_settings(path: Path, model: str = "m-1", **extra: object) -> Path:
    """A v2 settings file with the ``Scripted`` profile; ``extra`` adds top-level fields."""
    profile: dict[str, object] = {
        "name": "Scripted",
        "kind": "openai_compat",
        "base_url": "http://127.0.0.1:9/v1",
    }
    if model:
        profile["default_model"] = model
    data: dict[str, object] = {
        "schema_version": 2,
        "active_profile": "Scripted",
        "profiles": [profile],
        **extra,
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class ClosingProvider(FakeProvider):
    """``FakeProvider`` that counts ``aclose`` calls."""

    def __init__(self, *scripts: Script) -> None:
        super().__init__(*scripts)
        self.closed = 0

    async def aclose(self) -> None:
        self.closed += 1


def factory_for(provider: ChatProvider) -> ProviderFactory:
    """A provider factory that always returns ``provider``."""

    def factory(_config: ProviderConfig) -> ChatProvider:
        return provider

    return factory


def offered_tools(provider: FakeProvider, request: int = 0) -> list[str]:
    """Names of the tools sent in the provider's ``request``-th request."""
    return [spec.name for spec in provider.requests[request].tools]
