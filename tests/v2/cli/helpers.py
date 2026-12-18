# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Shared pieces of the CLI tests: the sample stage, scripted settings and scene-op calls.

Everything runs on the real usd-core and the real agent loop; only the provider is
scripted (``tests/v2/agent/fakes.FakeProvider``), so no test opens a network connection.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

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
CREATE_CRATE: JsonObject = {"op": "create_prim", "path": CRATE, "prim_type": "Cube"}
CREATE_LID: JsonObject = {"op": "create_prim", "path": LID, "prim_type": "Cube"}


def copy_example(folder: Path, name: str = "cell.usda") -> Path:
    """A private copy of the sample stage, so a test may write to it."""
    target = folder / name
    shutil.copyfile(EXAMPLE_STAGE, target)
    return target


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
