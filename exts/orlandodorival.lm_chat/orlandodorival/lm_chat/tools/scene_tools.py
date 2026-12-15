# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Typed scene tools: the main path for scene changes.

Owner: work piece (c), agent and tools.
"""

from __future__ import annotations

from ..scene.gateway import SceneGateway
from .base import Tool


def make_scene_tools(scene: SceneGateway) -> tuple[Tool, ...]:
    """Build the scene tool set over ``scene``.

    READ: ``scene_snapshot``, ``describe_prim``, ``find_prims``.
    WRITE: ``apply_scene_ops`` (one batch of typed ops, one undo step).
    """
    raise NotImplementedError("work piece (c)")
