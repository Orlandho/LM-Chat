# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""What to check in the stage before the user's view changes (``kit.scene_view``, LMCHAT-151)."""

from __future__ import annotations

from collections.abc import Sequence

from pxr import Usd, UsdGeom

from ..domain.errors import PrimNotFoundError
from ..domain.scene import has_control_characters
from .usd_read import path_fault


def _prim_at(stage: Usd.Stage, path: str) -> Usd.Prim:
    if has_control_characters(path) or path_fault(path):  # USD would ignore the text after a newline
        raise PrimNotFoundError(path)
    return stage.GetPrimAtPath(path)


def require_prims(stage: Usd.Stage, paths: Sequence[str]) -> None:
    """Raise ``PrimNotFoundError`` for the first of ``paths`` that has no prim. ``/`` is none."""
    for path in paths:
        if not _prim_at(stage, path) or path == "/":
            raise PrimNotFoundError(path)


def is_camera(stage: Usd.Stage, path: str) -> bool:
    """Whether the prim at ``path`` is a camera. False if there is none."""
    prim = _prim_at(stage, path)
    return bool(prim) and prim.IsA(UsdGeom.Camera)
