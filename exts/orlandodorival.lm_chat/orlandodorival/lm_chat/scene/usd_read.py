# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Read helpers over a ``pxr.Usd.Stage``, shared by the Kit and usd-core gateways.

Pure pxr: no omni imports. Owner: work piece (b), scene.
"""

from __future__ import annotations

from collections.abc import Sequence

from pxr import Usd

from ..domain.scene import PrimDetail, PrimQuery, SceneSnapshot, SnapshotLimits


def build_snapshot(stage: Usd.Stage, limits: SnapshotLimits, selection: Sequence[str] = ()) -> SceneSnapshot:
    """Traverse ``stage`` depth-first from ``limits.root`` within the limits."""
    raise NotImplementedError("work piece (b)")


def describe_prim(stage: Usd.Stage, path: str) -> PrimDetail:
    """Describe one prim. Raises PrimNotFoundError if ``path`` is missing."""
    raise NotImplementedError("work piece (b)")


def find_prims(stage: Usd.Stage, query: PrimQuery) -> tuple[str, ...]:
    """Return prim paths matching ``query``."""
    raise NotImplementedError("work piece (b)")
