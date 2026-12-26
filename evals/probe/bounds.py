# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""How large the shapes of a prim are, in its own space."""

from __future__ import annotations

from pxr import Gf, Usd, UsdGeom


def bounds_at(time: Usd.TimeCode) -> UsdGeom.BBoxCache:
    """What measures the prims of a stage at ``time``.

    It measures what is invisible too, because it can appear later. It does not trust an ``extent`` that is
    written down: an operation that changes a size leaves that one as it was.
    """
    tokens = UsdGeom.Tokens
    purposes = [tokens.default_, tokens.render, tokens.proxy]
    return UsdGeom.BBoxCache(time, purposes, useExtentsHint=False, ignoreVisibility=True)


def own_bound(cache: UsdGeom.BBoxCache, prim: Usd.Prim) -> Gf.Range3d:
    """The box around the shapes of ``prim`` in its own space, before its scale. Empty if it has none."""
    return cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
