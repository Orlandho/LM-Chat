# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Conversions from domain values to pxr values.

``kit/`` does not import pxr; it calls these helpers when a Kit command needs pxr
arguments. Owner: work piece (b), scene.
"""

from __future__ import annotations

from pxr import Gf, Usd

from ..domain.scene import AttrValue
from ..domain.values import Vec3


def to_vec3d(value: Vec3) -> Gf.Vec3d:
    """Convert a domain ``Vec3`` to ``Gf.Vec3d``."""
    raise NotImplementedError("work piece (b)")


def coerce_attribute_value(stage: Usd.Stage, path: str, name: str, value: AttrValue) -> object:
    """Convert ``value`` to the Python/pxr type of attribute ``path.name``.

    Raises:
        PrimNotFoundError: the prim does not exist.
        ValueError: the attribute does not exist or ``value`` cannot be converted.
    """
    raise NotImplementedError("work piece (b)")
