# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What the tests of the scenes that move share: they write each operation as the Kit command does.

``Authored`` over ``plan_motion`` works with the USD of every tested Kit. ``UsdSceneGateway`` does not, so
only ``test_usd_motion_gateway`` uses it.
"""

from __future__ import annotations

from typing import Any, TypeAlias

from orlandodorival.lm_chat.domain.scene import MotionOp, SetScript

from .conftest import UsdApi

Stage: TypeAlias = Any  # a pxr Usd.Stage: pxr has no stubs
Prim: TypeAlias = Any


def author(usd: UsdApi, stage: Stage, *ops: MotionOp | SetScript) -> Any:  # noqa: ANN401 - Authored
    """Write ``ops``, each as one Kit command, and return the last one, which can undo itself."""
    written: Any = None
    for op in ops:
        written = usd.author.Authored(stage, usd.motion.plan_motion(stage, op))
        assert written.fault == "", op
    return written


def fault_of(usd: UsdApi, stage: Stage, op: MotionOp | SetScript) -> str:
    """Why ``op`` cannot be written once it is planned. It must leave everything as it was."""
    before = layer_texts(stage)
    fault = str(usd.author.Authored(stage, usd.motion.plan_motion(stage, op)).fault)
    assert layer_texts(stage) == before
    return fault


def layer_texts(stage: Stage) -> dict[str, str]:
    """The text of each layer that the stage uses."""
    return {layer.identifier: layer.ExportToString() for layer in stage.GetUsedLayers()}


def attribute(stage: Stage, path: str) -> Any:  # noqa: ANN401 - a Usd.Attribute
    """The attribute at ``/prim.name``."""
    return stage.GetAttributeAtPath(path)


def value(stage: Stage, path: str, code: float | None = None) -> Any:  # noqa: ANN401
    """The value of the attribute at ``/prim.name``, by default without a time."""
    found = attribute(stage, path)
    return found.Get() if code is None else found.Get(code)
