# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Scene layer: the ``SceneGateway`` port and pxr helpers.

The only layer that imports pxr. This ``__init__`` imports no pxr module, so the
port can be used where usd-core is not installed.
"""

from .gateway import SceneGateway

__all__ = ["SceneGateway"]
